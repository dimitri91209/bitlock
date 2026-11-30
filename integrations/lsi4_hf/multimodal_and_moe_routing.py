# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Single-purpose multimodal tied-output-head resolution, diverse `2D`/`3D` Mixture-of-Experts
topology discovery, and `1D`/`2D`/`3D` convolution passthrough & parent-module integration helpers
for `Lsi4HfQuantizer`.

Chronological execution order in this module (matching `Lsi4HfQuantizer._process_model_before_weight_loading`
and `_process_model_after_weight_loading`):
  1. Checkpoint header key normalization (`candidate_key_prefixes`, `apply_model_weight_renamings`,
     `compute_companion_flags`) aligning `.safetensors` header keys with HuggingFace
     `WeightRenaming` rules and `base_model_prefix` conventions.
  2. Architecture & Mixture-of-Experts discovery (`is_olmoe_model`, `is_topk_router_module`,
     `resolve_topk_router_config`, `discover_moe_module_spec`, `filter_moe_weight_conversions`)
     supporting per-expert `2D` (`gate_proj`/`up_proj`/`down_proj` and Mixtral `w1`/`w3`/`w2`),
     fused stacked `3D` (`gate_up_proj` + `down_proj`), and separate stacked `3D` payloads.
  3. Multimodal output-head and tied-embedding discovery (`collect_output_head_and_tied_map`,
     `is_output_head_module`, `resolve_module_key_prefix`, `resolve_tied_source_for_lm_head`,
     `pop_tied_keys_for_module`) across top-level and nested submodules (`language_model`,
     `text_model`, `llm`, `decoder`, `proj_out`, `embed_out`).
  4. Multimodal `1D`/`2D`/`3D` convolution companion-passthrough inspection
     (`inspect_conv_passthrough_meta`) and zero-byte parent-module `.weight.dtype` / `.device`
     forward shims (`bind_multimodal_conv_parent_shims`).

Used by:
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer`)
  - `integrations/lsi4_hf/weight_conversions.py` (`_lookup_passthrough_meta`)
Calls:
  - `integrations/lsi4_hf/abi.py` (`DESC_FLAG_HAS_*`, `DTYPE_NVFP4`, `DTYPE_U8`,
    `ROLE_CONV1D_WEIGHT`, `ROLE_MOE_EXPERT_3D`)
  - `integrations/lsi4_hf/checkpoint_loader.py` (`SAFETENSORS_DTYPE_ELEM_BYTES`, `SAFETENSORS_DTYPE_TO_LSI4_CODE`)
  - `integrations/lsi4_hf/companion_tensors.py` (`COMPANION_ATTRS`)
  - `integrations/lsi4_hf/{conv.py, embedding.py, linear.py, moe_experts.py}`
  - `transformers.conversion_mapping:get_model_conversion_mapping` and `transformers.core_model_loading`
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from transformers.core_model_loading import WeightConverter, WeightRenaming, dot_natural_key

from .abi import (
    DESC_FLAG_HAS_INPUT_SCALE,
    DESC_FLAG_HAS_QZEROS,
    DESC_FLAG_HAS_SCALE,
    DESC_FLAG_HAS_SCALE2,
    DESC_FLAG_HAS_WEIGHT_SCALE_INV,
    DTYPE_NVFP4,
    DTYPE_U8,
    ROLE_CONV1D_WEIGHT,
    ROLE_MOE_EXPERT_3D,
)
from .checkpoint_loader import (
    SAFETENSORS_DTYPE_ELEM_BYTES,
    SAFETENSORS_DTYPE_TO_LSI4_CODE,
)
from .companion_tensors import COMPANION_ATTRS
from .conv import _Lsi4ConvNdBase
from .embedding import Lsi4Embedding
from .linear import Lsi4Linear
from .moe_experts import Lsi4MoeExperts

_RAW_FLOAT_SAFETENSORS_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32", "F64"})
_WEIGHT_OR_DESC_SUFFIXES: tuple[str, ...] = ("lsi4_desc", "lsi4_planes", "qweight", "weight_packed", "weight")


# --- Stage 1: Checkpoint Key Normalization & Companion Flag Helpers ---


def candidate_key_prefixes(module_name: str, base_model_prefix: str) -> list[str]:
    """
    Return ordered candidate checkpoint prefixes for `module_name`, handling checkpoints saved with
    or without `base_model_prefix`.

    Used by:
      - `discover_moe_module_spec`, `resolve_module_key_prefix`, and
        `resolve_tied_source_for_lm_head` in this module
      - `integrations/lsi4_hf/weight_conversions.py`
    Calls:
      - Pure Python string prefix operations (`0` external calls).
    """
    out: list[str] = [module_name]
    bpfx = f"{base_model_prefix}." if base_model_prefix else ""
    if bpfx and module_name:
        if module_name.startswith(bpfx):
            stripped = module_name[len(bpfx) :]
            if stripped and stripped not in out:
                out.append(stripped)
        else:
            added = f"{bpfx}{module_name}"
            if added not in out:
                out.append(added)
    return out


def apply_model_weight_renamings(
    model: nn.Module,
    planes_lengths: dict[str, int],
    all_keys: set[str],
    tensor_meta: dict[str, tuple[str, list[int]]],
) -> tuple[dict[str, int], set[str], dict[str, tuple[str, list[int]]]]:
    """
    Apply any registered HuggingFace `WeightRenaming` rules for `model` onto the scanned
    `.safetensors` header dictionaries so pre-load module replacement sees the exact post-renaming
    key names that `convert_and_load_state_dict_in_model` passes into `WeightConverter`s.

    Returns `(eff_planes_lengths, eff_all_keys, eff_tensor_meta)`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `transformers.conversion_mapping:get_model_conversion_mapping`, `dot_natural_key`
    """
    renamings: list[WeightRenaming] = []
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping

        mappings = get_model_conversion_mapping(model, hf_quantizer=None)
        renamings = [m for m in mappings if isinstance(m, WeightRenaming)]
    except Exception:
        renamings = []

    eff_planes = dict(planes_lengths)
    eff_keys = set(all_keys)
    eff_meta = dict(tensor_meta)

    if not renamings:
        return eff_planes, eff_keys, eff_meta

    for raw_key in sorted(all_keys, key=dot_natural_key):
        rk = raw_key
        for ren in renamings:
            rk, _ = ren.rename_source_key(rk)
        eff_keys.add(rk)
        if raw_key in tensor_meta and rk not in eff_meta:
            eff_meta[rk] = tensor_meta[raw_key]
        if rk.endswith(".lsi4_planes") and raw_key.endswith(".lsi4_planes"):
            raw_pfx = raw_key[: -len(".lsi4_planes")]
            rk_pfx = rk[: -len(".lsi4_planes")]
            if raw_pfx in planes_lengths and rk_pfx not in eff_planes:
                eff_planes[rk_pfx] = planes_lengths[raw_pfx]

    return eff_planes, eff_keys, eff_meta


def compute_companion_flags(prefix: str, all_keys: set[str]) -> int:
    """
    Compute `DESC_FLAG_HAS_*` bit flags for companion scale and zero-point tensors attached under
    `<prefix>.*` in `all_keys`.

    Used by:
      - `discover_moe_module_spec` in this module
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - Set membership checks on `all_keys` (`0` external calls).
    """
    comp_flags = 0
    if any(f"{prefix}.{c}" in all_keys for c in ("weight_scale", "scales", "weight_scale_inv")):
        comp_flags |= DESC_FLAG_HAS_SCALE
    if f"{prefix}.weight_scale_inv" in all_keys:
        comp_flags |= DESC_FLAG_HAS_WEIGHT_SCALE_INV
    if f"{prefix}.weight_scale_2" in all_keys or f"{prefix}.weight_global_scale" in all_keys:
        comp_flags |= DESC_FLAG_HAS_SCALE2
    if f"{prefix}.qzeros" in all_keys:
        comp_flags |= DESC_FLAG_HAS_QZEROS
    if f"{prefix}.input_scale" in all_keys or f"{prefix}.input_global_scale" in all_keys:
        comp_flags |= DESC_FLAG_HAS_INPUT_SCALE
    return comp_flags


# --- Stage 2: Architecture & Mixture-of-Experts Topology Discovery ---


def is_olmoe_model(model: nn.Module) -> bool:
    """
    Detect `OlmoeForCausalLM` / `OlmoeModel` architectures (including nested multimodal `Olmoe`
    language backbones) that require `TORCH_STAGE_RNE` stage rounding and single-final-RNE
    `StickyAccI32` Mixture-of-Experts combine.

    Used by:
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_before_weight_loading`
        and `_process_model_after_weight_loading`).
    Calls:
      - `getattr`, `type` (`0` external calls).
    """
    cfg = getattr(model, "config", None)
    mt = str(getattr(cfg, "model_type", "") or "").lower()
    if "olmoe" in mt or "olmoe" in type(model).__name__.lower():
        return True
    txt_cfg = getattr(cfg, "text_config", None)
    txt_mt = str(getattr(txt_cfg, "model_type", "") or "").lower()
    return "olmoe" in txt_mt


def is_topk_router_module(mod: nn.Module) -> bool:
    """
    Detect HuggingFace Transformers `5.x` custom `*TopKRouter` modules (`OlmoeTopKRouter`,
    `Qwen2MoeTopKRouter`, `Qwen3MoeTopKRouter`, `MixtralTopKRouter`) that own a 2D `nn.Parameter`
    `weight` (`[num_experts, hidden_dim]`) directly rather than inheriting from `nn.Linear`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `isinstance`, `getattr`, `hasattr` (`0` external calls).
    """
    if isinstance(
        mod,
        (
            nn.Linear,
            nn.Embedding,
            nn.Conv1d,
            nn.Conv2d,
            nn.Conv3d,
            Lsi4Linear,
            Lsi4Embedding,
            _Lsi4ConvNdBase,
            Lsi4MoeExperts,
        ),
    ):
        return False
    w = getattr(mod, "weight", None)
    if not isinstance(w, nn.Parameter) or w.ndim != 2:
        return False
    return ("TopKRouter" in type(mod).__name__) or all(
        hasattr(mod, a) for a in ("top_k", "num_experts", "hidden_dim")
    )


def resolve_topk_router_config(mod: nn.Module) -> tuple[bool, bool]:
    """
    Resolve `(norm_topk_prob, scores_in_fp32)` for a custom `*TopKRouter` module so `MixtralTopKRouter`
    (which has no `norm_topk_prob` attribute, always normalizes `top_k` weights, and returns `FP32`
    routing scores) and `OlmoeTopKRouter` / `Qwen2MoeTopKRouter` / `Qwen3MoeTopKRouter` (which read
    `mod.norm_topk_prob` and cast scores to `router_logits.dtype`) both match upstream identically.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `hasattr`, `getattr`, `type` (`0` external calls).
    """
    cls_lower = type(mod).__name__.lower()
    if hasattr(mod, "norm_topk_prob"):
        return bool(getattr(mod, "norm_topk_prob")), ("mixtral" in cls_lower)
    is_mixtral = "mixtral" in cls_lower
    return is_mixtral, is_mixtral


def _inspect_3d_moe_proj(
    proj_prefix: str,
    expected_experts: int,
    expected_rows: int,
    expected_cols: int,
    planes_lengths: dict[str, int],
    all_keys: set[str],
    tensor_meta: dict[str, tuple[str, list[int]]],
    accuracy_code: int,
) -> dict[str, Any] | None:
    """
    Inspect `.safetensors` headers for a single 3D Mixture-of-Experts projection `<proj_prefix>`,
    supporting `.lsi4_desc` + `.lsi4_planes`, suffixed passthrough (`.qweight`, `.weight_packed`,
    `.weight`), and bare `nn.Parameter` passthrough (`<proj_prefix>`).

    Used by:
      - `discover_moe_module_spec` in this module.
    Calls:
      - `compute_companion_flags`
    """
    has_desc = f"{proj_prefix}.lsi4_desc" in all_keys
    if has_desc:
        return {
            "has_lsi4": True,
            "is_raw_uncompressed_float": False,
            "planes_bytes": int(planes_lengths.get(proj_prefix, 0)),
            "passthrough_meta": None,
        }

    src_key: str | None = None
    for cand in (
        f"{proj_prefix}.qweight",
        f"{proj_prefix}.weight_packed",
        f"{proj_prefix}.weight",
        proj_prefix,
    ):
        if cand in all_keys and cand in tensor_meta:
            src_key = cand
            break
    if src_key is None:
        return None

    w_dtype, w_shape = tensor_meta[src_key]
    if len(w_shape) != 3:
        return None

    has_comp = any(f"{proj_prefix}.{c}" in all_keys for c in COMPANION_ATTRS)
    comp_flags = compute_companion_flags(proj_prefix, all_keys)
    elem_bytes = SAFETENSORS_DTYPE_ELEM_BYTES.get(w_dtype, 1)
    raw_bytes = math.prod(w_shape) * elem_bytes

    num_exp = int(w_shape[0]) if int(w_shape[0]) > 0 else expected_experts
    if w_dtype == "U8" and expected_cols > 0 and int(w_shape[2]) * 2 == expected_cols and has_comp:
        native_code = DTYPE_NVFP4
        m_rows = int(w_shape[1])
        k_cols = int(w_shape[2]) * 2
    else:
        native_code = SAFETENSORS_DTYPE_TO_LSI4_CODE.get(w_dtype, DTYPE_U8)
        m_rows = int(w_shape[1]) if int(w_shape[1]) > 0 else expected_rows
        k_cols = int(w_shape[2]) if int(w_shape[2]) > 0 else expected_cols

    is_raw_float = (
        src_key == proj_prefix
        and w_dtype in _RAW_FLOAT_SAFETENSORS_DTYPES
        and not has_comp
    )
    return {
        "has_lsi4": False,
        "is_raw_uncompressed_float": is_raw_float,
        "planes_bytes": int(raw_bytes),
        "passthrough_meta": {
            "role": ROLE_MOE_EXPERT_3D,
            "num_experts": num_exp,
            "m_rows": m_rows,
            "k_cols": k_cols,
            "native_dtype": native_code,
            "flags": comp_flags,
            "accuracy_mode": int(accuracy_code),
            "is_stacked_moe_proj": True,
        },
    }


def discover_moe_module_spec(
    module_name: str,
    module: nn.Module,
    base_model_prefix: str,
    planes_lengths: dict[str, int],
    all_keys: set[str],
    tensor_meta: dict[str, tuple[str, list[int]]],
    accuracy_code: int,
) -> dict[str, Any] | None:
    """
    Classify a 3D Mixture-of-Experts `module` against `.safetensors` keys into one of:
      1. `"per_expert_2d"`: per-expert 2D keys `<cp>.0.{gate_proj|w1}.*` exist.
      2. `"fused_stacked_3d"`: fused 3D `<cp>.gate_up_proj.*` + `<cp>.down_proj.*` exist.
      3. `"separate_stacked_3d"`: separate 3D `<cp>.{gate_proj|w1}.*` + `<cp>.{up_proj|w3}.*` +
         `<cp>.{down_proj|w2}.*` exist.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `candidate_key_prefixes`, `_inspect_3d_moe_proj`
    """
    if isinstance(module, Lsi4MoeExperts) or not hasattr(module, "num_experts") or not hasattr(module, "act_fn"):
        return None

    gate_up = getattr(module, "gate_up_proj", None)
    down = getattr(module, "down_proj", None)
    has_fused_params = (
        isinstance(gate_up, nn.Parameter)
        and gate_up.ndim == 3
        and isinstance(down, nn.Parameter)
        and down.ndim == 3
    )
    sep_gate_p = getattr(module, "gate_proj", None)
    if sep_gate_p is None:
        sep_gate_p = getattr(module, "w1", None)
    sep_up_p = getattr(module, "up_proj", None)
    if sep_up_p is None:
        sep_up_p = getattr(module, "w3", None)
    sep_down_p = getattr(module, "down_proj", None)
    if sep_down_p is None:
        sep_down_p = getattr(module, "w2", None)
    has_sep_3d_params = (
        not has_fused_params
        and isinstance(sep_gate_p, nn.Parameter)
        and sep_gate_p.ndim == 3
        and isinstance(sep_up_p, nn.Parameter)
        and sep_up_p.ndim == 3
        and isinstance(sep_down_p, nn.Parameter)
        and sep_down_p.ndim == 3
    )
    if not has_fused_params and not has_sep_3d_params:
        return None

    anchor_param = gate_up if has_fused_params else sep_gate_p
    num_experts = int(module.num_experts)
    hidden_dim = int(getattr(module, "hidden_dim", anchor_param.shape[2]))
    intermediate_dim = int(
        getattr(
            module,
            "intermediate_dim",
            down.shape[2] if has_fused_params else sep_gate_p.shape[1],
        )
    )
    cand_pfxs = candidate_key_prefixes(module_name, base_model_prefix)

    # Case 1: Per-expert 2D (`{gate_proj, up_proj, down_proj}` or Mixtral `{w1, w3, w2}`).
    for cp in cand_pfxs:
        for proj_tuple in (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")):
            g_name = proj_tuple[0]
            if any(f"{cp}.0.{g_name}.{suf}" in all_keys for suf in ("lsi4_desc", "weight", "qweight", "weight_packed")):
                return {
                    "kind": "per_expert_2d",
                    "cp": cp,
                    "proj_names": proj_tuple,
                    "num_experts": num_experts,
                    "hidden_dim": hidden_dim,
                    "intermediate_dim": intermediate_dim,
                    "dtype": anchor_param.dtype,
                    "device": anchor_param.device,
                    "has_fused_params": has_fused_params,
                }

    # Case 2: Fused stacked 3D (`gate_up_proj` + `down_proj`).
    for cp in cand_pfxs:
        gu_info = _inspect_3d_moe_proj(
            f"{cp}.gate_up_proj",
            expected_experts=num_experts,
            expected_rows=2 * intermediate_dim,
            expected_cols=hidden_dim,
            planes_lengths=planes_lengths,
            all_keys=all_keys,
            tensor_meta=tensor_meta,
            accuracy_code=accuracy_code,
        )
        d_info = _inspect_3d_moe_proj(
            f"{cp}.down_proj",
            expected_experts=num_experts,
            expected_rows=hidden_dim,
            expected_cols=intermediate_dim,
            planes_lengths=planes_lengths,
            all_keys=all_keys,
            tensor_meta=tensor_meta,
            accuracy_code=accuracy_code,
        )
        if gu_info is not None and d_info is not None:
            is_raw_pair = (
                has_fused_params
                and bool(gu_info["is_raw_uncompressed_float"])
                and bool(d_info["is_raw_uncompressed_float"])
            )
            return {
                "kind": "fused_stacked_3d",
                "mode": "fused",
                "cp": cp,
                "projs": ("gate_up_proj", "down_proj"),
                "proj_infos": {"gate_up_proj": gu_info, "down_proj": d_info},
                "is_raw_uncompressed_float_pair": is_raw_pair,
                "stacked_planes_bytes": (int(gu_info["planes_bytes"]), 0, int(d_info["planes_bytes"])),
                "num_experts": num_experts,
                "hidden_dim": hidden_dim,
                "intermediate_dim": intermediate_dim,
                "dtype": anchor_param.dtype,
                "device": anchor_param.device,
                "has_fused_params": has_fused_params,
            }

    # Case 3: Separate stacked 3D (`{gate_proj, up_proj, down_proj}` or `{w1, w3, w2}`).
    for cp in cand_pfxs:
        for g_name, u_name, d_name in (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")):
            g_info = _inspect_3d_moe_proj(
                f"{cp}.{g_name}",
                expected_experts=num_experts,
                expected_rows=intermediate_dim,
                expected_cols=hidden_dim,
                planes_lengths=planes_lengths,
                all_keys=all_keys,
                tensor_meta=tensor_meta,
                accuracy_code=accuracy_code,
            )
            u_info = _inspect_3d_moe_proj(
                f"{cp}.{u_name}",
                expected_experts=num_experts,
                expected_rows=intermediate_dim,
                expected_cols=hidden_dim,
                planes_lengths=planes_lengths,
                all_keys=all_keys,
                tensor_meta=tensor_meta,
                accuracy_code=accuracy_code,
            )
            d_info = _inspect_3d_moe_proj(
                f"{cp}.{d_name}",
                expected_experts=num_experts,
                expected_rows=hidden_dim,
                expected_cols=intermediate_dim,
                planes_lengths=planes_lengths,
                all_keys=all_keys,
                tensor_meta=tensor_meta,
                accuracy_code=accuracy_code,
            )
            if g_info is not None and u_info is not None and d_info is not None:
                is_raw_triplet = (
                    has_sep_3d_params
                    and bool(g_info["is_raw_uncompressed_float"])
                    and bool(u_info["is_raw_uncompressed_float"])
                    and bool(d_info["is_raw_uncompressed_float"])
                )
                return {
                    "kind": "separate_stacked_3d",
                    "mode": "separate",
                    "cp": cp,
                    "projs": (g_name, u_name, d_name),
                    "proj_infos": {g_name: g_info, u_name: u_info, d_name: d_info},
                    "is_raw_uncompressed_float_triplet": is_raw_triplet,
                    "stacked_planes_bytes": (
                        int(g_info["planes_bytes"]),
                        int(u_info["planes_bytes"]),
                        int(d_info["planes_bytes"]),
                    ),
                    "num_experts": num_experts,
                    "hidden_dim": hidden_dim,
                    "intermediate_dim": intermediate_dim,
                    "dtype": anchor_param.dtype,
                    "device": anchor_param.device,
                    "has_fused_params": has_fused_params,
                }

    return None


def filter_moe_weight_conversions(
    weight_conversions: list[Any],
    should_filter: bool,
) -> list[Any]:
    """
    Strip upstream HuggingFace `experts.gate_up_proj` / `experts.down_proj` `WeightConverter`
    rules (`MergeModulelist`, `Concatenate`, `Transpose`) strictly when `Lsi4MoeExperts` or `.lsi4`
    3D Mixture-of-Experts handling is active, preserving native passthrough 3D Mixture-of-Experts
    mappings untouched when `should_filter` is `False`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer.update_weight_conversions`
    Calls:
      - `isinstance` and `getattr` inspection on `WeightConverter`.
    """
    convs = list(weight_conversions)
    if not should_filter:
        return convs
    filtered: list[Any] = []
    for conv in convs:
        if isinstance(conv, WeightConverter):
            targets: list[str] = []
            for attr in ("target_patterns", "_original_target_patterns"):
                tp = getattr(conv, attr, None)
                if isinstance(tp, str):
                    targets.append(tp)
                elif isinstance(tp, (list, tuple)):
                    targets.extend(str(x) for x in tp)
            if any("experts.gate_up_proj" in t or "experts.down_proj" in t for t in targets):
                continue
        filtered.append(conv)
    return filtered


# --- Stage 3: Nested Multimodal Output-Head & Tied-Embedding Discovery ---


def _resolve_submodule_path(model: nn.Module, sub_prefix: str, rel_or_full_param: str) -> str | None:
    """
    Resolve a `.weight`-suffixed parameter key `rel_or_full_param` (declared on `sub_prefix`) into
    its canonical module path inside `model`.

    Used by:
      - `collect_output_head_and_tied_map` in this module.
    Calls:
      - `nn.Module.get_submodule`
    """
    mod_cand = rel_or_full_param[: -len(".weight")] if rel_or_full_param.endswith(".weight") else rel_or_full_param
    candidates: list[str] = []
    if sub_prefix:
        if not mod_cand.startswith(f"{sub_prefix}."):
            candidates.append(f"{sub_prefix}.{mod_cand}")
        candidates.append(mod_cand)
    else:
        candidates.append(mod_cand)
    for c in candidates:
        try:
            model.get_submodule(c)
            return c
        except AttributeError:
            continue
    return None


def collect_output_head_and_tied_map(model: nn.Module) -> tuple[set[int], dict[str, str]]:
    """
    Walk `model` and all nested multimodal submodels (`language_model`, `text_model`, `llm`,
    `decoder`, etc.) to collect:
      1. `output_emb_ids`: Python object IDs of every module returned by `get_output_embeddings()`.
      2. `tied_target_to_source`: mapping from full output-head `nn.Linear` module path in `model`
         to its tied `nn.Embedding` module path in `model`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `_resolve_submodule_path`, `nn.Module.named_modules`, `get_output_embeddings`,
        `get_input_embeddings`
    """
    output_emb_ids: set[int] = set()
    mod_to_name: dict[int, str] = {}
    all_modules: list[tuple[str, nn.Module]] = list(model.named_modules())
    for name, mod in all_modules:
        mod_to_name.setdefault(id(mod), name)
        get_out = getattr(mod, "get_output_embeddings", None)
        if callable(get_out):
            try:
                out_m = get_out()
            except Exception:
                out_m = None
            if isinstance(out_m, nn.Module):
                output_emb_ids.add(id(out_m))

    tied_target_to_source: dict[str, str] = {}
    for sub_prefix, sub in all_modules:
        raw_tied = getattr(sub, "all_tied_weights_keys", None)
        if isinstance(raw_tied, dict) and raw_tied:
            sources = [raw_tied]
        else:
            sources = []
        sub_cfg = getattr(sub, "config", None)
        if bool(getattr(sub_cfg, "tie_word_embeddings", False)):
            decl_tied = getattr(sub, "_tied_weights_keys", None)
            if isinstance(decl_tied, dict) and decl_tied:
                sources.append(decl_tied)

        for mapping in sources:
            for tgt_k, src_k in mapping.items():
                if not isinstance(tgt_k, str) or not isinstance(src_k, str):
                    continue
                tgt_mod = _resolve_submodule_path(model, sub_prefix, tgt_k)
                src_mod = _resolve_submodule_path(model, sub_prefix, src_k)
                if tgt_mod is None or src_mod is None or tgt_mod == src_mod:
                    continue
                t_obj = model.get_submodule(tgt_mod)
                s_obj = model.get_submodule(src_mod)
                if isinstance(t_obj, (nn.Linear, Lsi4Linear)) and isinstance(s_obj, (nn.Embedding, Lsi4Embedding)):
                    tied_target_to_source.setdefault(tgt_mod, src_mod)
                elif isinstance(s_obj, (nn.Linear, Lsi4Linear)) and isinstance(t_obj, (nn.Embedding, Lsi4Embedding)):
                    tied_target_to_source.setdefault(src_mod, tgt_mod)

    # Fallback for custom multimodal wrappers whose submodel sets `config.tie_word_embeddings=True`
    # without populating `_tied_weights_keys`.
    for mod_name, mod in all_modules:
        if not isinstance(mod, nn.Linear) or mod_name in tied_target_to_source:
            continue
        if not is_output_head_module(mod_name, mod, output_emb_ids):
            continue
        parts = mod_name.split(".")
        anc_prefixes = [".".join(parts[:i]) for i in range(len(parts) - 1, -1, -1)]
        for anc_pfx in anc_prefixes:
            anc = model.get_submodule(anc_pfx) if anc_pfx else model
            anc_cfg = getattr(anc, "config", None)
            tie_flag = getattr(anc_cfg, "tie_word_embeddings", None)
            if tie_flag is None and anc_cfg is not None:
                txt_cfg = getattr(anc_cfg, "text_config", None)
                tie_flag = getattr(txt_cfg, "tie_word_embeddings", None)
            if not bool(tie_flag):
                continue

            cand_embeds: list[tuple[str, nn.Embedding]] = []
            get_in = getattr(anc, "get_input_embeddings", None)
            if callable(get_in):
                try:
                    in_m = get_in()
                except Exception:
                    in_m = None
                if isinstance(in_m, nn.Embedding) and id(in_m) in mod_to_name:
                    cand_embeds.append((mod_to_name[id(in_m)], in_m))
            for rel_emb in (
                "embed_tokens",
                "model.embed_tokens",
                "language_model.embed_tokens",
                "language_model.model.embed_tokens",
                "text_model.embed_tokens",
                "decoder.embed_tokens",
                "model.decoder.embed_tokens",
                "wte",
                "embed_in",
            ):
                full_emb = f"{anc_pfx}.{rel_emb}" if anc_pfx else rel_emb
                try:
                    emb_obj = model.get_submodule(full_emb)
                except AttributeError:
                    continue
                if isinstance(emb_obj, nn.Embedding):
                    cand_embeds.append((full_emb, emb_obj))

            matched_src: str | None = None
            for emb_name, emb_obj in cand_embeds:
                if emb_obj.num_embeddings == mod.out_features and emb_obj.embedding_dim == mod.in_features:
                    matched_src = emb_name
                    break
            if matched_src is not None:
                tied_target_to_source[mod_name] = matched_src
                break

    return output_emb_ids, tied_target_to_source


def is_output_head_module(
    module_name: str,
    module: nn.Module,
    output_emb_ids: set[int],
) -> bool:
    """
    Return `True` when `module` is a top-level or nested multimodal language-model output head
    (`lm_head`, `*.lm_head`, `embed_out`, `*.embed_out`, `proj_out`, `*.proj_out`, or any module
    returned by `get_output_embeddings()`).

    Used by:
      - `collect_output_head_and_tied_map` in this module
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - Set membership and string suffix checks (`0` external calls).
    """
    return (
        (id(module) in output_emb_ids)
        or (module_name in ("lm_head", "embed_out", "proj_out"))
        or module_name.endswith((".lm_head", ".embed_out", ".proj_out"))
    )


def resolve_module_key_prefix(
    module_name: str,
    base_model_prefix: str,
    is_lm_head: bool,
    all_keys: set[str],
) -> str:
    """
    Resolve the `.safetensors` key prefix corresponding to `module_name`, checking `base_model_prefix`
    stripping/addition and sibling `lm_head <-> embed_out` aliases within the same parent prefix.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `candidate_key_prefixes`
    """
    cands = candidate_key_prefixes(module_name, base_model_prefix)
    if is_lm_head:
        for c in list(cands):
            parent, dot, leaf = c.rpartition(".")
            pfx_dot = f"{parent}." if dot else ""
            if leaf == "lm_head":
                alt = f"{pfx_dot}embed_out"
                if alt not in cands:
                    cands.append(alt)
            elif leaf == "embed_out":
                alt = f"{pfx_dot}lm_head"
                if alt not in cands:
                    cands.append(alt)

    for cp in cands:
        if any(f"{cp}.{s}" in all_keys for s in _WEIGHT_OR_DESC_SUFFIXES):
            return cp
    return module_name


def resolve_tied_source_for_lm_head(
    module_name: str,
    is_lm_head: bool,
    has_lsi4: bool,
    key_prefix: str,
    tied_map: dict[str, str],
    base_model_prefix: str,
    all_keys: set[str],
) -> str | None:
    """
    Return the tied `nn.Embedding` module path in `model` when `module_name` is an output head with
    no standalone weights in `all_keys` whose tied embedding source has `<src>.lsi4_desc` in `all_keys`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `candidate_key_prefixes`
    """
    if not is_lm_head or has_lsi4:
        return None
    if any(f"{key_prefix}.{s}" in all_keys for s in ("qweight", "weight_packed", "weight")):
        return None
    tied_src = tied_map.get(module_name)
    if tied_src is None:
        return None
    for src_cp in candidate_key_prefixes(tied_src, base_model_prefix):
        if f"{src_cp}.lsi4_desc" in all_keys:
            return tied_src
    return None


def pop_tied_keys_for_module(model: nn.Module, module_name: str) -> None:
    """
    Remove any `all_tied_weights_keys` entry referencing `f"{module_name}.weight"` (either as
    target key or source value, full-path or submodel-relative) from `model` and every nested
    submodule so HuggingFace `mark_tied_weights_as_initialized` and `tie_weights` never attempt
    `get_parameter("...weight")` on a compressed `Lsi4Linear` or `Lsi4Embedding` module.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `nn.Module.named_modules`
    """
    full_w = f"{module_name}.weight"
    leaf = module_name.rpartition(".")[2]
    for sub_pfx, sub in model.named_modules():
        sub_tied = getattr(sub, "all_tied_weights_keys", None)
        if not isinstance(sub_tied, dict) or not sub_tied:
            continue
        match_names: set[str] = {full_w}
        if sub_pfx and module_name.startswith(f"{sub_pfx}."):
            match_names.add(f"{module_name[len(sub_pfx) + 1 :]}.weight")
        elif not sub_pfx and leaf in ("lm_head", "embed_out", "proj_out") and module_name == leaf:
            match_names.update({"lm_head.weight", "embed_out.weight", "proj_out.weight"})
        for tk in [k for k, v in sub_tied.items() if k in match_names or v in match_names]:
            sub_tied.pop(tk, None)


# --- Stage 4: Multimodal Convolution Passthrough Inspection & Vision/Audio Parent Shims ---


def inspect_conv_passthrough_meta(
    module: nn.Conv1d | nn.Conv2d | nn.Conv3d,
    key_prefix: str,
    all_keys: set[str],
    tensor_meta: dict[str, tuple[str, list[int]]],
    accuracy_code: int,
) -> tuple[dict[str, Any], int] | None:
    """
    Inspect `.safetensors` headers for a companion-scaled or quantized passthrough `nn.Conv1d`,
    `nn.Conv2d`, or `nn.Conv3d` module (`FP8`, `INT8`, `U8`, `GPTQ`, `NVFP4`) without `<key_prefix>.lsi4_desc`.

    Returns `(passthrough_meta, raw_byte_len)` with `ROLE_CONV1D_WEIGHT` and normalized flattened
    dimensions `[out_channels, (in_channels // groups) * prod(kernel_size)]`, or `None` when the
    checkpoint stores an uncompressed native floating-point `.weight` without companions (such as
    depthwise `Conv1d` layers kept native).

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `compute_companion_flags`, `math.prod`
    """
    q_key = f"{key_prefix}.qweight"
    wp_key = f"{key_prefix}.weight_packed"
    w_key = f"{key_prefix}.weight"
    src_key = (
        q_key
        if q_key in all_keys
        else (wp_key if wp_key in all_keys else (w_key if w_key in all_keys else None))
    )
    if src_key is None or src_key not in tensor_meta:
        return None

    w_dtype, w_shape = tensor_meta[src_key]
    has_comp = any(f"{key_prefix}.{c}" in all_keys for c in COMPANION_ATTRS)
    is_quantized_or_scaled_pt = (
        src_key.endswith(".qweight")
        or src_key.endswith(".weight_packed")
        or w_dtype in ("F8_E5M2", "F8_E4M3", "I8", "U8", "I32", "U32")
        or has_comp
    )
    if not is_quantized_or_scaled_pt:
        return None

    comp_flags = compute_companion_flags(key_prefix, all_keys)
    elem_bytes = SAFETENSORS_DTYPE_ELEM_BYTES.get(w_dtype, 1)
    raw_byte_len = math.prod(w_shape) * elem_bytes if w_shape else 0

    out_channels = int(module.out_channels)
    patch_cols = int((int(module.in_channels) // int(module.groups)) * math.prod(module.kernel_size))

    if src_key.endswith(".qweight") and len(w_shape) == 2 and w_dtype in ("I32", "U32"):
        native_code = SAFETENSORS_DTYPE_TO_LSI4_CODE[w_dtype]
    elif (
        w_dtype == "U8"
        and len(w_shape) >= 2
        and patch_cols > 0
        and math.prod(w_shape[1:]) * 2 == patch_cols
        and (
            f"{key_prefix}.weight_scale_2" in all_keys
            or f"{key_prefix}.weight_global_scale" in all_keys
            or f"{key_prefix}.weight_scale" in all_keys
        )
    ):
        native_code = DTYPE_NVFP4
    else:
        native_code = SAFETENSORS_DTYPE_TO_LSI4_CODE.get(w_dtype, DTYPE_U8)

    meta = {
        "m_rows": out_channels,
        "k_cols": patch_cols,
        "native_dtype": native_code,
        "flags": comp_flags,
        "role": ROLE_CONV1D_WEIGHT,
        "accuracy_mode": int(accuracy_code),
    }
    return meta, int(raw_byte_len)


class _ConvWeightMetaView:
    """
    Zero-byte non-tensor attribute proxy exposing `.dtype` and `.device` transiently while an
    upstream HuggingFace vision/audio parent block executes `self.<conv>.weight.dtype`.

    Used by:
      - `bind_multimodal_conv_parent_shims` in this module.
    Calls:
      - Stores `dtype` and `device` (`0` external calls, `0` tensor bytes).
    """

    __slots__ = ("dtype", "device")

    def __init__(self, dtype: torch.dtype, device: torch.device) -> None:
        self.dtype = dtype
        self.device = device


def bind_multimodal_conv_parent_shims(model: nn.Module) -> None:
    """
    Wrap `parent.forward` on non-container parent modules owning direct `_Lsi4ConvNdBase` children
    (such as `CLIPVisionEmbeddings`, `SiglipVisionEmbeddings`, `Qwen2VL` `PatchEmbed`, and
    `Qwen2AudioEncoder`) so upstream `self.patch_embedding.weight.dtype` / `self.proj.weight.dtype`
    queries succeed during `parent.forward` while `conv.weight` remains strictly `None` at rest.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_after_weight_loading`
    Calls:
      - `nn.Module.named_modules`, `nn.Module.named_children`, `_ConvWeightMetaView`
    """
    for _, parent in model.named_modules():
        if isinstance(parent, (_Lsi4ConvNdBase, nn.ModuleList, nn.ModuleDict, nn.Sequential)):
            continue
        if getattr(parent, "_lsi4_conv_shim_bound", False):
            continue
        conv_children = [
            child for _, child in parent.named_children() if isinstance(child, _Lsi4ConvNdBase)
        ]
        if not conv_children:
            continue

        orig_forward = parent.forward

        def _make_wrapped_forward(orig_fn: Any, children: list[_Lsi4ConvNdBase]) -> Any:
            def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
                injected: list[_Lsi4ConvNdBase] = []
                for ch in children:
                    if ch._parameters.get("weight") is None and "weight" not in ch.__dict__:
                        ch.__dict__["weight"] = _ConvWeightMetaView(ch.compute_dtype, ch.device)
                        injected.append(ch)
                try:
                    return orig_fn(*args, **kwargs)
                finally:
                    for ch in injected:
                        ch.__dict__.pop("weight", None)

            return _wrapped_forward

        parent.forward = _make_wrapped_forward(orig_forward, conv_children)
        parent._lsi4_conv_shim_bound = True


__all__ = [
    "apply_model_weight_renamings",
    "bind_multimodal_conv_parent_shims",
    "candidate_key_prefixes",
    "collect_output_head_and_tied_map",
    "compute_companion_flags",
    "discover_moe_module_spec",
    "filter_moe_weight_conversions",
    "inspect_conv_passthrough_meta",
    "is_olmoe_model",
    "is_output_head_module",
    "is_topk_router_module",
    "pop_tied_keys_for_module",
    "resolve_module_key_prefix",
    "resolve_tied_source_for_lm_head",
    "resolve_topk_router_config",
]
