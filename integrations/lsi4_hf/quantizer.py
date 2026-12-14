# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
HuggingFace Transformers `5.16.1` quantizer plugin (`Lsi4HfQuantizer`) registered under
`quant_method: "lsi4"` for dense, diverse Mixture-of-Experts, vision, audio, and multimodal
checkpoints.

Chronological execution order in this module (matching `AutoModel*.from_pretrained`):
  1. Pre-load `.safetensors` header discovery (`_scan_safetensors_lsi4_headers`).
  2. `Lsi4HfQuantizer` lifecycle:
       - `__init__` and `validate_environment` verify live `liblsi4.so` context initialization.
       - `_process_model_before_weight_loading` converts per-expert `2D` and stacked `3D`
         Mixture-of-Experts modules into `Lsi4MoeExperts`, replaces `nn.Linear`, `nn.Embedding`,
         `nn.Conv{1d,2d,3d}`, and `*TopKRouter` modules with compressed `Lsi4Linear`,
         `Lsi4Embedding`, `Lsi4Conv{1d,2d,3d}`, and `Lsi4TopKRouter`, detects top-level and nested
         multimodal tied language-model output heads, and wraps companion-scaled / quantized
         passthrough layers with zero dense weight unpacking (`dequantize=False` never emits
         `Lsi4Dequantize`; `Lsi4Dequantize` runs strictly when `dequantize=True`).
       - `_trie_node_to_regex`, `_prefix_alternation`, `get_weight_conversions`, and
         `update_weight_conversions` compile dot-segment prefix-trie regular expressions and
         register `WeightConverter` rules.
       - `_process_model_after_weight_loading` restores original 3D Mixture-of-Experts modules when
         `dequantize=True`, finalizes companion buffers across linear/embedding/convolution modules,
         binds zero-byte parent vision/audio `.weight.dtype` shims (`conv.weight is None`), binds
         tied output heads onto `embed_tokens` buffers, and assigns shared activation-cache
         `sibling_tag` identifiers across `{q_proj, k_proj, v_proj}`, `{query, key, value}`,
         `{gate_proj, up_proj}`, and `{w1, w3}` sibling projections.

Used by:
  - `integrations/lsi4_hf/__init__.py` (`register_lsi4`, `Lsi4HfQuantizer` re-export)
  - `integrations/bitlock/__init__.py` (`BitLockQuantizer` alias)
  - HuggingFace `AutoHfQuantizer` / `PreTrainedModel.from_pretrained`
Calls:
  - `integrations/lsi4_hf/abi.py` (`DTYPE_NVFP4`, `DTYPE_U8`, `ROLE_*`,
    `SIBLING_TAG_TORCH_STAGE_RNE`, `code_to_torch_dtype`, `get_runtime_context`)
  - `integrations/lsi4_hf/checkpoint_loader.py` (`SAFETENSORS_DTYPE_ELEM_BYTES`,
    `SAFETENSORS_DTYPE_TO_LSI4_CODE`, `scan_safetensors_lsi4_headers`)
  - `integrations/lsi4_hf/companion_tensors.py` (`COMPANION_ATTRS`, `ensure_precomputed_companions`)
  - `integrations/lsi4_hf/multimodal_and_moe_routing.py` (multimodal tied-head, 2D/3D MoE, and
    1D/2D/3D convolution passthrough & parent-shim helpers)
  - `integrations/lsi4_hf/weight_conversions.py` (`Lsi4Deserialize`, `Lsi4StackedMoeDeserialize`,
    `Lsi4Dequantize`)
  - `integrations/lsi4_hf/{conv.py, embedding.py, linear.py, moe_experts.py, options.py}`
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from transformers.core_model_loading import WeightConverter
from transformers.quantizers.auto import register_quantizer
from transformers.quantizers.base import HfQuantizer
from transformers.quantizers.quantizers_utils import should_convert_module

from .abi import (
    DTYPE_BF16,
    DTYPE_NVFP4,
    DTYPE_U8,
    ROLE_EMBED_OR_TIED_LM_HEAD,
    ROLE_LINEAR_WEIGHT_2D,
    ROLE_MOE_ROUTER_GATE,
    SIBLING_TAG_TORCH_STAGE_RNE,
    code_to_torch_dtype,
    get_runtime_context,
)
from .checkpoint_loader import (
    SAFETENSORS_DTYPE_ELEM_BYTES,
    SAFETENSORS_DTYPE_TO_LSI4_CODE,
    scan_safetensors_lsi4_headers,
)
from .companion_tensors import COMPANION_ATTRS, ensure_precomputed_companions
from .conv import _Lsi4ConvNdBase, build_lsi4_conv_from_torch_conv
from .embedding import Lsi4Embedding
from .linear import Lsi4Linear
from .moe_experts import Lsi4MoeExperts, Lsi4TopKRouter
from .multimodal_and_moe_routing import (
    apply_model_weight_renamings,
    bind_multimodal_conv_parent_shims,
    candidate_key_prefixes,
    collect_output_head_and_tied_map,
    compute_companion_flags,
    discover_moe_module_spec,
    filter_moe_weight_conversions,
    inspect_conv_passthrough_meta,
    is_olmoe_model,
    is_output_head_module,
    is_topk_router_module,
    pop_tied_keys_for_module,
    resolve_module_key_prefix,
    resolve_tied_source_for_lm_head,
    resolve_topk_router_config,
)
from .options import accuracy_mode_code, backend_pref_code, resolve_disabled_dtypes_mask
from .weight_conversions import (
    Lsi4Dequantize,
    Lsi4Deserialize,
    Lsi4StackedMoeDeserialize,
    _build_passthrough_desc_bytes,
    _unwrap_ops_dict,
)

if TYPE_CHECKING:
    from transformers.modeling_utils import PreTrainedModel

    from .config import Lsi4Config

# Backward-compatible private aliases retained for external callers importing from `quantizer.py`.
_accuracy_mode_code = accuracy_mode_code
_backend_pref_code = backend_pref_code
_is_olmoe_model = is_olmoe_model
_is_topk_router_module = is_topk_router_module

# Monotonic 28-bit counter assigning unique sibling-group tags `(group_id << 4) | slot_index`
# so `{q_proj, k_proj, v_proj}`, `{query, key, value}`, `{gate_proj, up_proj}`, and `{w1, w3}`
# share one online activation pack per block.
_NEXT_SIBLING_GROUP_ID = 1


# --- Stage 1: Pre-Load Header Discovery ---


def _scan_safetensors_lsi4_headers(
    checkpoint_files: list[str] | dict[str, Any] | None,
    model: "PreTrainedModel",
) -> tuple[dict[str, int], set[str], dict[str, tuple[str, list[int]]]]:
    """
    Delegate `.safetensors` JSON header inspection for `model` to the shared
    `checkpoint_loader.scan_safetensors_lsi4_headers` implementation.

    Used by:
      - `Lsi4HfQuantizer._process_model_before_weight_loading` in this module.
    Calls:
      - `integrations/lsi4_hf/checkpoint_loader.py:scan_safetensors_lsi4_headers`
    """
    name_or_path = getattr(getattr(model, "config", None), "_name_or_path", None)
    return scan_safetensors_lsi4_headers(checkpoint_files, model_dir=name_or_path)


# --- Stage 2: `Lsi4HfQuantizer` Lifecycle ---


@register_quantizer("lsi4")
class Lsi4HfQuantizer(HfQuantizer):
    """
    HuggingFace Transformers quantizer for lossless zero-decompression `lsi4` checkpoints across
    `BF16`, `FP16`, `FP32`, `FP8`, `NVFP4`, `INT8`, `INT4`, `GPTQ`, and `AWQ` weights (compact
    `0.0`-ULP output-referred `"compact"` and bitwise-exact `"strict"` accuracy modes).

    Supports dense causal language models, diverse `2D` and stacked `3D` Mixture-of-Experts models,
    vision-language models, and audio/speech multimodal models with zero missing or unexpected keys.

    Used by:
      - `integrations/lsi4_hf/__init__.py` (`register_lsi4`, `Lsi4HfQuantizer` re-export)
      - `integrations/bitlock/__init__.py` (`BitLockQuantizer` alias)
      - HuggingFace `AutoHfQuantizer.from_config` during `from_pretrained`
    Calls:
      - `_scan_safetensors_lsi4_headers`, `Lsi4Linear`, `Lsi4Embedding`, `Lsi4TopKRouter`,
        `Lsi4MoeExperts`, `Lsi4Deserialize`, `Lsi4StackedMoeDeserialize`, `Lsi4Dequantize`,
        `get_runtime_context`, `ensure_precomputed_companions`, `accuracy_mode_code`
    """

    requires_calibration = False
    quantization_config: "Lsi4Config"

    def __init__(self, quantization_config: "Lsi4Config", **kwargs: Any) -> None:
        """
        Initialize `Lsi4HfQuantizer` tracking sets for tied language-model heads, compressed `.lsi4`
        prefixes, stacked 3D Mixture-of-Experts specs, passthrough metadata, and explicit
        `dequantize=True` bare 3D parameter targets.

        Used by:
          - `AutoHfQuantizer.from_config` during `from_pretrained`.
        Calls:
          - `super().__init__`
        """
        super().__init__(quantization_config, **kwargs)
        self._tied_lsi4_pairs: list[tuple[str, str]] = []
        self._lsi4_prefixes: list[str] = []
        self._aliased_lsi4_pairs: list[tuple[str, str]] = []
        self._passthrough_meta: dict[str, dict[str, Any]] = {}
        self._stacked_moe_specs: dict[str, dict[str, Any]] = {}
        self._dequant_bare_prefixes: list[str] = []
        self._base_model_prefix: str = ""
        self._replaced_moe_experts: bool = False
        self._filter_moe_weight_converters: bool = False
        self._dequant_orig_moe_modules: dict[str, nn.Module] = {}

    def validate_environment(self, *args: Any, **kwargs: Any) -> None:
        """
        Eagerly verify that `liblsi4.so` is present and initializes a valid non-null runtime context
        matching `self.quantization_config` before model weights are opened.

        Used by:
          - `PreTrainedModel.from_pretrained` environment validation step.
        Calls:
          - `resolve_disabled_dtypes_mask`, `backend_pref_code`, `accuracy_mode_code` (`options.py`)
          - `get_runtime_context` (`abi.py`)
        """
        disabled_mask = resolve_disabled_dtypes_mask(
            self.quantization_config.disabled_dtypes_mask,
            self.quantization_config.disabled_dtypes,
        )
        get_runtime_context(
            disabled_dtypes_mask=disabled_mask,
            backend_pref=backend_pref_code(self.quantization_config.backend),
            accuracy_mode=accuracy_mode_code(self.quantization_config.accuracy_mode),
            device_id=0,
            vram_max=self.quantization_config.vram_max,
            mem_max=getattr(self.quantization_config, "max_memory", self.quantization_config.mem_max),
        )

    def is_serializable(self) -> bool:
        """
        Report that `lsi4` models can be saved in standard `.safetensors` format.

        Used by:
          - HuggingFace `PreTrainedModel.save_pretrained` / `HfQuantizer` serialization checks.
        Calls:
          - Returns constant `True` (`0` external calls).
        """
        return True

    @property
    def is_trainable(self) -> bool:
        """
        Report that `lsi4` compressed integer tiles are inference-only (`requires_grad=False`).

        Used by:
          - HuggingFace `PreTrainedModel` / `Trainer` fine-tuning capability checks.
        Calls:
          - Returns constant `False` (`0` external calls).
        """
        return False

    def param_element_size(self, model: "PreTrainedModel", param_name: str, param: "torch.Tensor") -> float:
        """
        Report exact `1.0`-byte element width for `uint8` `lsi4_planes` and `lsi4_desc` buffers
        (both 2D `.lsi4_*` and stacked 3D `_{gate,up,down}_lsi4_*`) during `accelerate` memory accounting.

        Used by:
          - `transformers` / `accelerate` device-map byte-accounting hooks.
        Calls:
          - `super().param_element_size` for non-`lsi4` parameters.
        """
        if param_name.endswith((".lsi4_planes", ".lsi4_desc", "_lsi4_planes", "_lsi4_desc")):
            return 1.0
        return super().param_element_size(model, param_name, param)

    def _runtime_opts_dict(self) -> dict[str, Any]:
        """
        Snapshot resolved lossless runtime configuration options (`accuracy_mode` code `0` or `1`,
        disabled dtype bitmask, backend preference, and memory budgets) passed into every
        `Lsi4Linear`, `Lsi4Embedding`, `Lsi4TopKRouter`, and `Lsi4MoeExperts` wrapper.

        Used by:
          - `_process_model_before_weight_loading` in this class.
        Calls:
          - `resolve_disabled_dtypes_mask`, `backend_pref_code`, `accuracy_mode_code` (`options.py`)
        """
        qcfg = self.quantization_config
        return {
            "disabled_dtypes_mask": resolve_disabled_dtypes_mask(qcfg.disabled_dtypes_mask, qcfg.disabled_dtypes),
            "backend_pref": backend_pref_code(qcfg.backend),
            "accuracy_mode": accuracy_mode_code(qcfg.accuracy_mode),
            "vram_max": qcfg.vram_max,
            "mem_max": getattr(qcfg, "max_memory", qcfg.mem_max),
            "max_memory": getattr(qcfg, "max_memory", qcfg.mem_max),
        }

    def _lookup_stacked_moe_spec(self, moe_prefix: str) -> dict[str, Any] | None:
        """
        Retrieve the stacked 3D Mixture-of-Experts specification registered for `moe_prefix`
        (matching both full module names and `base_model_prefix`-stripped checkpoint names).

        Used by:
          - `integrations/lsi4_hf/weight_conversions.py:Lsi4StackedMoeDeserialize.convert`
        Calls:
          - `candidate_key_prefixes`
        """
        if moe_prefix in self._stacked_moe_specs:
            return self._stacked_moe_specs[moe_prefix]
        for cand in candidate_key_prefixes(moe_prefix, self._base_model_prefix):
            if cand in self._stacked_moe_specs:
                return self._stacked_moe_specs[cand]
        for spec in self._stacked_moe_specs.values():
            if spec.get("cp") == moe_prefix:
                return spec
        return None

    def _process_model_before_weight_loading(
        self,
        model: "PreTrainedModel",
        checkpoint_files: list[str] | None = None,
        **kwargs: Any,
    ) -> "PreTrainedModel":
        """
        Scan `.safetensors` headers and replace `model` skeleton modules prior to tensor streaming:
          1. Replace 3D Mixture-of-Experts modules with per-expert or stacked `Lsi4MoeExperts`
             across `{gate_proj, up_proj, down_proj}`, Mixtral `{w1, w3, w2}`, and fused 3D
             `(gate_up_proj, down_proj)` checkpoints.
          2. Replace compressed `.lsi4_desc` `nn.Linear`, `nn.Embedding`, `nn.Conv{1d,2d,3d}`, and
             `*TopKRouter` modules with `Lsi4Linear`, `Lsi4Embedding`, `Lsi4Conv{1d,2d,3d}`, and
             `Lsi4TopKRouter` (`weight = None`, zero dense weight unpacking).
          3. Replace top-level and nested multimodal tied `lm_head` / `embed_out` / `proj_out`
             modules with `Lsi4Linear(tied_to_embed=True)`.
          4. Wrap companion-scaled / quantized passthrough layers (`FP8`, `INT8`, `U8`, `GPTQ`,
             `NVFP4`) while leaving plain native floating-point passthrough layers native.

        Used by:
          - `HfQuantizer.preprocess_model` during `PreTrainedModel.from_pretrained`.
        Calls:
          - `_scan_safetensors_lsi4_headers`, `apply_model_weight_renamings`,
            `discover_moe_module_spec`, `collect_output_head_and_tied_map`,
            `is_output_head_module`, `resolve_module_key_prefix`, `resolve_tied_source_for_lm_head`,
            `inspect_conv_passthrough_meta`, `pop_tied_keys_for_module`,
            `build_lsi4_conv_from_torch_conv`, `Lsi4MoeExperts`, `Lsi4Linear`, `Lsi4Embedding`,
            `Lsi4TopKRouter`
        """
        self._tied_lsi4_pairs = []
        self._lsi4_prefixes = []
        self._aliased_lsi4_pairs = []
        self._passthrough_meta = {}
        self._stacked_moe_specs = {}
        self._dequant_bare_prefixes = []
        self._base_model_prefix = str(getattr(model, "base_model_prefix", "") or "")
        self._replaced_moe_experts = False
        self._filter_moe_weight_converters = False
        self._dequant_orig_moe_modules = {}

        raw_planes, raw_keys, raw_meta = _scan_safetensors_lsi4_headers(checkpoint_files, model)
        planes_lengths, all_keys, tensor_meta = apply_model_weight_renamings(
            model, raw_planes, raw_keys, raw_meta
        )
        self.modules_to_not_convert = self.get_modules_to_not_convert(
            model, self.quantization_config.modules_to_not_convert, getattr(model, "_keep_in_fp32_modules", None)
        )
        user_skip_patterns = list(self.quantization_config.modules_to_not_convert or [])
        runtime_opts = self._runtime_opts_dict()
        weight_block_size = getattr(self.quantization_config, "weight_block_size", None)
        acc_code = int(runtime_opts["accuracy_mode"])
        olmoe_rne = is_olmoe_model(model)
        dequant_mode = bool(self.quantization_config.dequantize)

        # Pass 1: 3D Mixture-of-Experts modules (per-expert 2D, fused stacked 3D, or separate stacked 3D).
        for module_name, module in list(model.named_modules()):
            moe_spec = discover_moe_module_spec(
                module_name=module_name,
                module=module,
                base_model_prefix=self._base_model_prefix,
                planes_lengths=planes_lengths,
                all_keys=all_keys,
                tensor_meta=tensor_meta,
                accuracy_code=acc_code,
            )
            if moe_spec is None:
                continue

            kind = moe_spec["kind"]
            cp = moe_spec["cp"]
            if kind == "per_expert_2d":
                moe_mod = Lsi4MoeExperts(
                    num_experts=moe_spec["num_experts"],
                    hidden_dim=moe_spec["hidden_dim"],
                    intermediate_dim=moe_spec["intermediate_dim"],
                    act_fn=module.act_fn,
                    dtype=moe_spec["dtype"],
                    device=moe_spec["device"],
                    runtime_opts=runtime_opts,
                    layer_name=module_name,
                    create_submodules=True,
                    torch_stage_rne=olmoe_rne,
                    proj_names=moe_spec["proj_names"],
                    weight_block_size=weight_block_size,
                )
                if dequant_mode:
                    self._dequant_orig_moe_modules[module_name] = module
                model.set_submodule(module_name, moe_mod)
                self._replaced_moe_experts = True
                self._filter_moe_weight_converters = True
            elif kind == "fused_stacked_3d":
                if dequant_mode:
                    # Keep original 3D `module` in place so explicit `dequantize=True` populates `gate_up_proj` & `down_proj`.
                    for proj_name, p_info in moe_spec["proj_infos"].items():
                        if p_info["has_lsi4"]:
                            self._filter_moe_weight_converters = True
                            self._dequant_bare_prefixes.append(f"{module_name}.{proj_name}")
                            if cp != module_name:
                                self._dequant_bare_prefixes.append(f"{cp}.{proj_name}")
                        elif not p_info["is_raw_uncompressed_float"] and p_info["passthrough_meta"] is not None:
                            self._filter_moe_weight_converters = True
                            pt_entry = dict(p_info["passthrough_meta"])
                            self._passthrough_meta[f"{module_name}.{proj_name}"] = pt_entry
                            self._passthrough_meta[f"{cp}.{proj_name}"] = pt_entry
                            self._dequant_bare_prefixes.append(f"{module_name}.{proj_name}")
                            if cp != module_name:
                                self._dequant_bare_prefixes.append(f"{cp}.{proj_name}")
                elif not moe_spec["is_raw_uncompressed_float_pair"]:
                    moe_mod = Lsi4MoeExperts(
                        num_experts=moe_spec["num_experts"],
                        hidden_dim=moe_spec["hidden_dim"],
                        intermediate_dim=moe_spec["intermediate_dim"],
                        act_fn=module.act_fn,
                        dtype=moe_spec["dtype"],
                        device=moe_spec["device"],
                        runtime_opts=runtime_opts,
                        layer_name=module_name,
                        create_submodules=False,
                        torch_stage_rne=olmoe_rne,
                        weight_block_size=weight_block_size,
                        stacked_planes_bytes=moe_spec["stacked_planes_bytes"],
                        fused_gate_up=True,
                    )
                    model.set_submodule(module_name, moe_mod)
                    self._stacked_moe_specs[module_name] = moe_spec
                    self._replaced_moe_experts = True
                    self._filter_moe_weight_converters = True
                    for proj_name, p_info in moe_spec["proj_infos"].items():
                        if not p_info["has_lsi4"] and p_info["passthrough_meta"] is not None:
                            self._passthrough_meta[f"{module_name}.{proj_name}"] = p_info["passthrough_meta"]
                            self._passthrough_meta[f"{cp}.{proj_name}"] = p_info["passthrough_meta"]
            elif kind == "separate_stacked_3d":
                if dequant_mode:
                    if moe_spec["has_fused_params"]:
                        self._stacked_moe_specs[module_name] = {**moe_spec, "dequant_to_fused": True}
                        self._filter_moe_weight_converters = True
                        for proj_name, p_info in moe_spec["proj_infos"].items():
                            if not p_info["has_lsi4"] and p_info["passthrough_meta"] is not None:
                                self._passthrough_meta[f"{module_name}.{proj_name}"] = p_info["passthrough_meta"]
                                self._passthrough_meta[f"{cp}.{proj_name}"] = p_info["passthrough_meta"]
                    else:
                        for proj_name, p_info in moe_spec["proj_infos"].items():
                            if p_info["has_lsi4"]:
                                self._filter_moe_weight_converters = True
                                self._dequant_bare_prefixes.append(f"{module_name}.{proj_name}")
                                if cp != module_name:
                                    self._dequant_bare_prefixes.append(f"{cp}.{proj_name}")
                            elif not p_info["is_raw_uncompressed_float"] and p_info["passthrough_meta"] is not None:
                                self._filter_moe_weight_converters = True
                                pt_entry = dict(p_info["passthrough_meta"])
                                self._passthrough_meta[f"{module_name}.{proj_name}"] = pt_entry
                                self._passthrough_meta[f"{cp}.{proj_name}"] = pt_entry
                                self._dequant_bare_prefixes.append(f"{module_name}.{proj_name}")
                                if cp != module_name:
                                    self._dequant_bare_prefixes.append(f"{cp}.{proj_name}")
                elif not moe_spec["is_raw_uncompressed_float_triplet"]:
                    moe_mod = Lsi4MoeExperts(
                        num_experts=moe_spec["num_experts"],
                        hidden_dim=moe_spec["hidden_dim"],
                        intermediate_dim=moe_spec["intermediate_dim"],
                        act_fn=module.act_fn,
                        dtype=moe_spec["dtype"],
                        device=moe_spec["device"],
                        runtime_opts=runtime_opts,
                        layer_name=module_name,
                        create_submodules=False,
                        torch_stage_rne=olmoe_rne,
                        weight_block_size=weight_block_size,
                        stacked_planes_bytes=moe_spec["stacked_planes_bytes"],
                        fused_gate_up=False,
                    )
                    model.set_submodule(module_name, moe_mod)
                    self._stacked_moe_specs[module_name] = moe_spec
                    self._replaced_moe_experts = True
                    self._filter_moe_weight_converters = True
                    for proj_name, p_info in moe_spec["proj_infos"].items():
                        if not p_info["has_lsi4"] and p_info["passthrough_meta"] is not None:
                            self._passthrough_meta[f"{module_name}.{proj_name}"] = p_info["passthrough_meta"]
                            self._passthrough_meta[f"{cp}.{proj_name}"] = p_info["passthrough_meta"]

        # Pass 2: Top-level and nested multimodal output heads + tied embeddings.
        output_emb_ids, tied_map = collect_output_head_and_tied_map(model)

        def _resolve_linear_bias(mod: nn.Module, key_prefix: str) -> tuple[bool, torch.dtype]:
            """
            Determine `(has_bias, bias_dtype)` for `mod` (`nn.Linear`, `nn.Conv{1d,2d,3d}`, or
            `*TopKRouter`) from either its initialized `mod.bias` parameter or `<key_prefix>.bias`.

            Used by:
              - `_process_model_before_weight_loading` in this class.
            Calls:
              - `integrations/lsi4_hf/abi.py:code_to_torch_dtype`
            """
            bias_param = getattr(mod, "bias", None)
            if bias_param is not None:
                return True, bias_param.dtype
            out_feat = int(
                getattr(
                    mod,
                    "out_features",
                    getattr(mod, "out_channels", getattr(mod, "num_experts", 0)),
                )
            )
            bias_key = f"{key_prefix}.bias"
            if bias_key in tensor_meta:
                b_dt_str, b_shp = tensor_meta[bias_key]
                if (
                    len(b_shp) == 1
                    and out_feat > 0
                    and int(b_shp[0]) == out_feat
                    and b_dt_str in SAFETENSORS_DTYPE_TO_LSI4_CODE
                ):
                    return True, code_to_torch_dtype(SAFETENSORS_DTYPE_TO_LSI4_CODE[b_dt_str])
            return False, torch.bfloat16

        # Pass 3: `nn.Linear`, `nn.Embedding`, `nn.Conv{1d,2d,3d}`, and custom `*TopKRouter` modules.
        for module_name, module in list(model.named_modules()):
            is_conv = isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
            is_topk_router = is_topk_router_module(module)
            if not isinstance(module, (nn.Linear, nn.Embedding)) and not is_conv and not is_topk_router:
                continue

            is_lm_head = (not is_conv) and is_output_head_module(module_name, module, output_emb_ids)
            key_prefix = resolve_module_key_prefix(
                module_name=module_name,
                base_model_prefix=self._base_model_prefix,
                is_lm_head=is_lm_head,
                all_keys=all_keys,
            )
            has_lsi4 = f"{key_prefix}.lsi4_desc" in all_keys
            tied_src_mod = (
                None
                if is_conv
                else resolve_tied_source_for_lm_head(
                    module_name=module_name,
                    is_lm_head=is_lm_head,
                    has_lsi4=has_lsi4,
                    key_prefix=key_prefix,
                    tied_map=tied_map,
                    base_model_prefix=self._base_model_prefix,
                    all_keys=all_keys,
                )
            )

            if has_lsi4:
                if not dequant_mode and user_skip_patterns and not should_convert_module(module_name, user_skip_patterns):
                    continue
                self._lsi4_prefixes.append(module_name)
                if key_prefix not in candidate_key_prefixes(module_name, self._base_model_prefix):
                    self._aliased_lsi4_pairs.append((key_prefix, module_name))
                if dequant_mode:
                    continue
                planes_len = planes_lengths.get(key_prefix, planes_lengths.get(module_name, 0))
                if is_conv:
                    has_bias, bias_dt = _resolve_linear_bias(module, key_prefix)
                    new_mod = build_lsi4_conv_from_torch_conv(
                        module=module,
                        has_bias=has_bias,
                        bias_dtype=bias_dt,
                        planes_byte_len=planes_len,
                        runtime_opts=runtime_opts,
                        weight_block_size=weight_block_size,
                        layer_name=module_name,
                    )
                    model.set_submodule(module_name, new_mod)
                    pop_tied_keys_for_module(model, module_name)
                elif is_topk_router:
                    has_bias, bias_dt = _resolve_linear_bias(module, key_prefix)
                    norm_prob, scores_fp32 = resolve_topk_router_config(module)
                    new_mod = Lsi4TopKRouter(
                        hidden_dim=int(getattr(module, "hidden_dim", module.weight.shape[1])),
                        num_experts=int(getattr(module, "num_experts", module.weight.shape[0])),
                        top_k=int(getattr(module, "top_k", 1)),
                        norm_topk_prob=norm_prob,
                        bias=has_bias,
                        planes_byte_len=planes_len,
                        runtime_opts=runtime_opts,
                        weight_block_size=weight_block_size,
                        layer_name=module_name,
                        bias_dtype=bias_dt,
                        scores_in_fp32=scores_fp32,
                    )
                    model.set_submodule(module_name, new_mod)
                elif isinstance(module, nn.Linear):
                    has_bias, bias_dt = _resolve_linear_bias(module, key_prefix)
                    new_mod = Lsi4Linear(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        bias=has_bias,
                        planes_byte_len=planes_len,
                        is_lm_head=is_lm_head,
                        tied_to_embed=False,
                        runtime_opts=runtime_opts,
                        weight_block_size=weight_block_size,
                        layer_name=module_name,
                        bias_dtype=bias_dt,
                    )
                    model.set_submodule(module_name, new_mod)
                    pop_tied_keys_for_module(model, module_name)
                elif isinstance(module, nn.Embedding):
                    embed_dt = module.weight.dtype if module.weight.is_floating_point() else torch.bfloat16
                    new_mod = Lsi4Embedding(
                        num_embeddings=module.num_embeddings,
                        embedding_dim=module.embedding_dim,
                        padding_idx=module.padding_idx,
                        planes_byte_len=planes_len,
                        embed_dtype=embed_dt,
                        runtime_opts=runtime_opts,
                        layer_name=module_name,
                    )
                    model.set_submodule(module_name, new_mod)
                    pop_tied_keys_for_module(model, module_name)
                continue

            if is_conv:
                if user_skip_patterns and not should_convert_module(module_name, user_skip_patterns):
                    continue
                conv_pt = inspect_conv_passthrough_meta(
                    module=module,
                    key_prefix=key_prefix,
                    all_keys=all_keys,
                    tensor_meta=tensor_meta,
                    accuracy_code=acc_code,
                )
                if conv_pt is not None:
                    pt_meta, raw_byte_len = conv_pt
                    self._passthrough_meta[module_name] = pt_meta
                    if key_prefix != module_name:
                        self._passthrough_meta.setdefault(key_prefix, pt_meta)
                    if not dequant_mode:
                        has_bias, bias_dt = _resolve_linear_bias(module, key_prefix)
                        new_mod = build_lsi4_conv_from_torch_conv(
                            module=module,
                            has_bias=has_bias,
                            bias_dtype=bias_dt,
                            planes_byte_len=raw_byte_len,
                            runtime_opts=runtime_opts,
                            weight_block_size=weight_block_size,
                            layer_name=module_name,
                        )
                        model.set_submodule(module_name, new_mod)
                        pop_tied_keys_for_module(model, module_name)
                continue

            if tied_src_mod is not None:
                if dequant_mode or (user_skip_patterns and not should_convert_module(module_name, user_skip_patterns)):
                    continue
                if isinstance(module, nn.Linear):
                    has_bias, bias_dt = _resolve_linear_bias(module, key_prefix)
                    new_mod = Lsi4Linear(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        bias=has_bias,
                        planes_byte_len=0,
                        is_lm_head=True,
                        tied_to_embed=True,
                        runtime_opts=runtime_opts,
                        weight_block_size=weight_block_size,
                        layer_name=module_name,
                        bias_dtype=bias_dt,
                    )
                    model.set_submodule(module_name, new_mod)
                    pop_tied_keys_for_module(model, module_name)
                    self._tied_lsi4_pairs.append((module_name, tied_src_mod))
                continue

            # Detect native quantized/scaled passthrough layers (FP8, INT8, U8, GPTQ, NVFP4) kept verbatim without .lsi4_desc.
            q_key = f"{key_prefix}.qweight"
            wp_key = f"{key_prefix}.weight_packed"
            w_key = f"{key_prefix}.weight"
            src_key = (
                q_key
                if q_key in all_keys
                else (wp_key if wp_key in all_keys else (w_key if w_key in all_keys else None))
            )
            if src_key is None or src_key not in tensor_meta:
                continue

            w_dtype, w_shape = tensor_meta[src_key]
            has_comp = any(f"{key_prefix}.{c}" in all_keys for c in COMPANION_ATTRS)
            is_linear_pt = (
                (isinstance(module, nn.Linear) or is_topk_router)
                and module_name not in self.modules_to_not_convert
                and (not user_skip_patterns or should_convert_module(module_name, user_skip_patterns))
            )
            is_nonnative_pt = (
                src_key.endswith(".qweight")
                or src_key.endswith(".weight_packed")
                or w_dtype in ("F8_E5M2", "F8_E4M3", "I8", "U8", "I32", "U32")
                or has_comp
                or is_linear_pt
            )
            if not is_nonnative_pt:
                continue

            comp_flags = compute_companion_flags(key_prefix, all_keys)
            elem_bytes = SAFETENSORS_DTYPE_ELEM_BYTES.get(w_dtype, 1)
            raw_byte_len = math.prod(w_shape) * elem_bytes if w_shape else 0
            in_feat_pt = int(getattr(module, "in_features", getattr(module, "hidden_dim", 0)))

            if src_key.endswith(".qweight") and len(w_shape) == 2 and w_dtype in ("I32", "U32"):
                native_code = SAFETENSORS_DTYPE_TO_LSI4_CODE[w_dtype]
                m_rows = int(w_shape[1])
                k_cols = int(w_shape[0]) * 8
            elif (
                w_dtype == "U8"
                and len(w_shape) == 2
                and (isinstance(module, nn.Linear) or is_topk_router)
                and in_feat_pt > 0
                and w_shape[1] * 2 == in_feat_pt
                and (
                    f"{key_prefix}.weight_scale_2" in all_keys
                    or f"{key_prefix}.weight_global_scale" in all_keys
                    or f"{key_prefix}.weight_scale" in all_keys
                )
            ):
                native_code = DTYPE_NVFP4
                m_rows = int(w_shape[0])
                k_cols = int(w_shape[1]) * 2
            else:
                native_code = SAFETENSORS_DTYPE_TO_LSI4_CODE.get(w_dtype, DTYPE_U8)
                m_rows = int(w_shape[0]) if len(w_shape) >= 1 else 1
                k_cols = int(w_shape[1]) if len(w_shape) >= 2 else 1

            is_router_gate = is_topk_router or (
                module_name.endswith(".mlp.gate")
                or module_name.endswith(".block_sparse_moe.gate")
                or module_name.endswith(".router")
                or module_name == "gate"
            )
            role = (
                ROLE_EMBED_OR_TIED_LM_HEAD
                if (isinstance(module, nn.Embedding) or is_lm_head)
                else (ROLE_MOE_ROUTER_GATE if is_router_gate else ROLE_LINEAR_WEIGHT_2D)
            )
            self._passthrough_meta[module_name] = {
                "m_rows": m_rows,
                "k_cols": k_cols,
                "native_dtype": native_code,
                "flags": comp_flags,
                "role": role,
                "accuracy_mode": acc_code,
            }
            if key_prefix != module_name:
                self._passthrough_meta.setdefault(key_prefix, self._passthrough_meta[module_name])
            if dequant_mode:
                continue

            if is_topk_router:
                has_bias, bias_dt = _resolve_linear_bias(module, key_prefix)
                norm_prob, scores_fp32 = resolve_topk_router_config(module)
                new_mod = Lsi4TopKRouter(
                    hidden_dim=int(getattr(module, "hidden_dim", module.weight.shape[1])),
                    num_experts=int(getattr(module, "num_experts", module.weight.shape[0])),
                    top_k=int(getattr(module, "top_k", 1)),
                    norm_topk_prob=norm_prob,
                    bias=has_bias,
                    planes_byte_len=raw_byte_len,
                    runtime_opts=runtime_opts,
                    weight_block_size=weight_block_size,
                    layer_name=module_name,
                    bias_dtype=bias_dt,
                    scores_in_fp32=scores_fp32,
                )
                model.set_submodule(module_name, new_mod)
            elif isinstance(module, nn.Linear):
                has_bias, bias_dt = _resolve_linear_bias(module, key_prefix)
                new_mod = Lsi4Linear(
                    in_features=module.in_features,
                    out_features=module.out_features,
                    bias=has_bias,
                    planes_byte_len=raw_byte_len,
                    is_lm_head=is_lm_head,
                    tied_to_embed=False,
                    runtime_opts=runtime_opts,
                    weight_block_size=weight_block_size,
                    layer_name=module_name,
                    bias_dtype=bias_dt,
                )
                model.set_submodule(module_name, new_mod)
                pop_tied_keys_for_module(model, module_name)
            elif isinstance(module, nn.Embedding):
                embed_dt = module.weight.dtype if module.weight.is_floating_point() else torch.bfloat16
                new_mod = Lsi4Embedding(
                    num_embeddings=module.num_embeddings,
                    embedding_dim=module.embedding_dim,
                    padding_idx=module.padding_idx,
                    planes_byte_len=raw_byte_len,
                    embed_dtype=embed_dt,
                    runtime_opts=runtime_opts,
                    layer_name=module_name,
                )
                model.set_submodule(module_name, new_mod)
                pop_tied_keys_for_module(model, module_name)

        return model

    @staticmethod
    def _trie_node_to_regex(node: dict[str, Any]) -> str:
        """
        Recursively factor a dot-segment prefix trie into a compact non-capturing regular expression,
        merging common suffixes across thousands of Mixture-of-Experts expert prefixes so Python's
        `re` engine compiles in milliseconds instead of hitting linear alternation blowups.

        Used by:
          - `_prefix_alternation` in this class.
        Calls:
          - `re.escape` and recursive `_trie_node_to_regex`.
        """
        children = {k: v for k, v in node.items() if k != ""}
        if not children:
            return ""
        by_tail: dict[str, list[str]] = {}
        for seg, sub in children.items():
            has_term = "" in sub
            has_sub = any(k != "" for k in sub)
            if not has_sub:
                tail = ""
            else:
                inner = Lsi4HfQuantizer._trie_node_to_regex(sub)
                tail = rf"(?:\.{inner})?" if has_term else rf"\.{inner}"
            by_tail.setdefault(tail, []).append(re.escape(seg))
        parts: list[str] = []
        for tail, segs in by_tail.items():
            segs.sort(key=len, reverse=True)
            head = segs[0] if len(segs) == 1 else f"(?:{'|'.join(segs)})"
            parts.append(f"{head}{tail}")
        parts.sort(key=len, reverse=True)
        return parts[0] if len(parts) == 1 else f"(?:{'|'.join(parts)})"

    def _prefix_alternation(self, prefixes: list[str]) -> str:
        """
        Build a trie-factored regular-expression pattern matching all module `prefixes` (both with
        and without `self._base_model_prefix`).

        Used by:
          - `get_weight_conversions` in this class.
        Calls:
          - `_trie_node_to_regex`
        """
        cands: set[str] = set()
        bpfx = f"{self._base_model_prefix}." if self._base_model_prefix else ""
        for p in prefixes:
            if not p:
                continue
            cands.add(p)
            if bpfx and p.startswith(bpfx):
                cands.add(p[len(bpfx) :])
        if not cands:
            return ""
        root: dict[str, Any] = {}
        for p in cands:
            cur = root
            for seg in p.split("."):
                cur = cur.setdefault(seg, {})
            cur[""] = None
        return self._trie_node_to_regex(root)

    def get_weight_conversions(self) -> list[WeightConverter]:
        """
        Construct `WeightConverter` mappings routing compressed `Linear`, `Embedding`, `TopKRouter`,
        and `Conv{1d,2d,3d}` layers into `Lsi4Deserialize`, stacked 3D Mixture-of-Experts layers
        into `Lsi4StackedMoeDeserialize`, and explicit `dequantize=True` verification layers into
        `Lsi4Dequantize` (`0` `Lsi4Dequantize` converters are ever emitted when `dequantize=False`).

        Used by:
          - `update_weight_conversions` in this class (and HuggingFace `core_model_loading`).
        Calls:
          - `_prefix_alternation`, `Lsi4Deserialize`, `Lsi4StackedMoeDeserialize`, `Lsi4Dequantize`
        """
        lsi4_suffixes = ("lsi4_desc", "lsi4_planes", *COMPANION_ATTRS)
        pt_suffixes = ("weight", "qweight", "weight_packed", *COMPANION_ATTRS)
        dequant_suffixes = ("lsi4_desc", "lsi4_planes", "weight", "qweight", "weight_packed", *COMPANION_ATTRS)
        convs: list[WeightConverter] = []

        if self.quantization_config.dequantize:
            # Separate-3D-into-fused-3D Mixture-of-Experts dequantization (`dequant_to_fused=True`).
            deq_fused_pfxs: list[str] = []
            deq_fused_projs: set[str] = set()
            for m_name, spec in self._stacked_moe_specs.items():
                if spec.get("dequant_to_fused"):
                    deq_fused_pfxs.append(m_name)
                    if spec.get("cp"):
                        deq_fused_pfxs.append(spec["cp"])
                    deq_fused_projs.update(spec["projs"])
            if deq_fused_pfxs and deq_fused_projs:
                alt_df = self._prefix_alternation(deq_fused_pfxs)
                src_pats: list[str] = []
                for proj in sorted(deq_fused_projs, key=len, reverse=True):
                    src_pats.extend(rf"^({alt_df})\.{re.escape(proj)}\.{s}$" for s in dequant_suffixes)
                    src_pats.append(rf"^({alt_df})\.{re.escape(proj)}$")
                convs.append(
                    WeightConverter(
                        source_patterns=src_pats,
                        target_patterns=r"\1.gate_up_proj",
                        operations=[Lsi4StackedMoeDeserialize(self)],
                    )
                )

            for src_pfx, dst_mod in self._aliased_lsi4_pairs:
                convs.append(
                    WeightConverter(
                        source_patterns=[rf"^{re.escape(src_pfx)}\.{s}$" for s in dequant_suffixes],
                        target_patterns=f"{dst_mod}.weight",
                        operations=[Lsi4Dequantize(self)],
                    )
                )

            pt_non_moe_keys = [k for k, v in self._passthrough_meta.items() if not v.get("is_stacked_moe_proj")]
            weight_pfxs = list(dict.fromkeys([*self._lsi4_prefixes, *pt_non_moe_keys]))
            if weight_pfxs:
                alt_w = self._prefix_alternation(weight_pfxs)
                convs.append(
                    WeightConverter(
                        source_patterns=[rf"^({alt_w})\.{s}$" for s in dequant_suffixes],
                        target_patterns=r"\1.weight",
                        operations=[Lsi4Dequantize(self)],
                    )
                )

            if self._dequant_bare_prefixes:
                alt_b = self._prefix_alternation(self._dequant_bare_prefixes)
                convs.append(
                    WeightConverter(
                        source_patterns=[rf"^({alt_b})\.{s}$" for s in dequant_suffixes] + [rf"^({alt_b})$"],
                        target_patterns=r"\1",
                        operations=[Lsi4Dequantize(self)],
                    )
                )

            if not convs:
                convs.append(
                    WeightConverter(
                        source_patterns=[f"{s}$" for s in lsi4_suffixes] + ["weight$"],
                        target_patterns="weight",
                        operations=[Lsi4Dequantize(self)],
                    )
                )
            return convs

        # 1. Stacked 3D Mixture-of-Experts (`Lsi4StackedMoeDeserialize` -> `<moe_mod>.gate_lsi4_planes`).
        if self._stacked_moe_specs:
            stacked_pfxs: list[str] = []
            active_projs: set[str] = set()
            for m_name, spec in self._stacked_moe_specs.items():
                stacked_pfxs.append(m_name)
                if spec.get("cp") and spec["cp"] != m_name:
                    stacked_pfxs.append(spec["cp"])
                active_projs.update(spec["projs"])
            alt_stacked = self._prefix_alternation(stacked_pfxs)
            if alt_stacked and active_projs:
                stacked_srcs: list[str] = []
                for proj in sorted(active_projs, key=len, reverse=True):
                    stacked_srcs.extend(rf"^({alt_stacked})\.{re.escape(proj)}\.{s}$" for s in dequant_suffixes)
                    stacked_srcs.append(rf"^({alt_stacked})\.{re.escape(proj)}$")
                convs.append(
                    WeightConverter(
                        source_patterns=stacked_srcs,
                        target_patterns=r"\1.gate_lsi4_planes",
                        operations=[Lsi4StackedMoeDeserialize(self)],
                    )
                )

        # 2. Cross-name output-head aliases (`language_model.embed_out` -> `language_model.lm_head`).
        for src_pfx, dst_mod in self._aliased_lsi4_pairs:
            convs.append(
                WeightConverter(
                    source_patterns=[rf"^{re.escape(src_pfx)}\.{s}$" for s in lsi4_suffixes],
                    target_patterns=f"{dst_mod}.lsi4_planes",
                    operations=[Lsi4Deserialize(self)],
                )
            )

        # 3. Compressed `Lsi4Linear` / `Lsi4Embedding` / `Lsi4TopKRouter` / `Lsi4Conv{1d,2d,3d}` layers.
        if self._lsi4_prefixes:
            alt_lsi4 = self._prefix_alternation(self._lsi4_prefixes)
            convs.append(
                WeightConverter(
                    source_patterns=[rf"^({alt_lsi4})\.{s}$" for s in lsi4_suffixes],
                    target_patterns=r"\1.lsi4_planes",
                    operations=[Lsi4Deserialize(self)],
                )
            )

        # 4. Passthrough `Lsi4Linear` / `Lsi4Embedding` / `Lsi4TopKRouter` / `Lsi4Conv{1d,2d,3d}` layers.
        pt_non_moe_prefixes = [k for k, v in self._passthrough_meta.items() if not v.get("is_stacked_moe_proj")]
        if pt_non_moe_prefixes:
            alt_pt = self._prefix_alternation(pt_non_moe_prefixes)
            convs.append(
                WeightConverter(
                    source_patterns=[rf"^({alt_pt})\.{s}$" for s in pt_suffixes],
                    target_patterns=r"\1.lsi4_planes",
                    operations=[Lsi4Deserialize(self)],
                )
            )

        return convs

    def update_weight_conversions(self, weight_conversions: list[Any]) -> list[Any]:
        """
        Filter upstream `experts.gate_up_proj` / `experts.down_proj` converters when replaced or
        `.lsi4`-backed, and register `self.get_weight_conversions()` ahead of remaining upstream
        `WeightConverter`s so unanchored `.search()` patterns cannot hijack `.lsi4_desc` /
        `.lsi4_planes` tensors.

        Used by:
          - HuggingFace `core_model_loading` conversion-pipeline assembly.
        Calls:
          - `filter_moe_weight_conversions`, `get_weight_conversions`
        """
        filtered = filter_moe_weight_conversions(weight_conversions, should_filter=self._filter_moe_weight_converters)
        own = self.get_weight_conversions()
        if (
            self.quantization_config.dequantize
            and not self._lsi4_prefixes
            and not self._dequant_bare_prefixes
            and not self._passthrough_meta
            and not self._stacked_moe_specs
        ):
            return filtered + own
        return own + filtered

    def _process_model_after_weight_loading(self, model: "PreTrainedModel", **kwargs: Any) -> "PreTrainedModel":
        """
        Restore original 3D Mixture-of-Experts modules when `dequantize=True`, finalize companion
        buffers across linear/embedding/convolution modules, bind zero-byte parent `.weight.dtype`
        shims (`conv.weight is None`), share `lsi4_desc` / `lsi4_planes` from `embed_tokens` onto
        top-level and nested multimodal tied output heads, and assign shared `sibling_tag`
        identifiers across `{q_proj, k_proj, v_proj}`, `{query, key, value}`, `{gate_proj, up_proj}`,
        and `{w1, w3}`.

        Used by:
          - `HfQuantizer.postprocess_model` at the end of `PreTrainedModel.from_pretrained`.
        Calls:
          - `torch.cat`, `torch.stack`, `_Lsi4SingleExpertMLP.get_projections`,
            `Lsi4MoeExperts.close`, `ensure_precomputed_companions`,
            `bind_multimodal_conv_parent_shims`, `Lsi4Embedding._get_host_desc`,
            `Lsi4Linear._destroy_plan`
        """
        if self.quantization_config.dequantize and self._dequant_orig_moe_modules:
            for mod_name, orig_mod in self._dequant_orig_moe_modules.items():
                cur_mod = model.get_submodule(mod_name)
                if isinstance(cur_mod, Lsi4MoeExperts):
                    gu_slices: list[torch.Tensor] = []
                    g_slices: list[torch.Tensor] = []
                    u_slices: list[torch.Tensor] = []
                    dn_slices: list[torch.Tensor] = []
                    for e in range(cur_mod.num_experts):
                        g_m, u_m, d_m = cur_mod._modules[str(e)].get_projections()
                        g_w = g_m.weight.detach()
                        u_w = u_m.weight.detach()
                        g_slices.append(g_w)
                        u_slices.append(u_w)
                        gu_slices.append(torch.cat((g_w, u_w), dim=0))
                        dn_slices.append(d_m.weight.detach())
                    down_3d = torch.stack(dn_slices, dim=0).contiguous()
                    if hasattr(orig_mod, "gate_up_proj") and hasattr(orig_mod, "down_proj"):
                        gate_up_3d = torch.stack(gu_slices, dim=0).contiguous()
                        orig_mod._parameters["gate_up_proj"] = nn.Parameter(gate_up_3d, requires_grad=False)
                        orig_mod._parameters["down_proj"] = nn.Parameter(down_3d, requires_grad=False)
                    else:
                        g_attr, u_attr, d_attr = (
                            ("gate_proj", "up_proj", "down_proj")
                            if hasattr(orig_mod, "gate_proj")
                            else ("w1", "w3", "w2")
                        )
                        orig_mod._parameters[g_attr] = nn.Parameter(
                            torch.stack(g_slices, dim=0).contiguous(), requires_grad=False
                        )
                        orig_mod._parameters[u_attr] = nn.Parameter(
                            torch.stack(u_slices, dim=0).contiguous(), requires_grad=False
                        )
                        orig_mod._parameters[d_attr] = nn.Parameter(down_3d, requires_grad=False)
                    orig_mod._is_hf_initialized = True
                    cur_mod.close()
                    model.set_submodule(mod_name, orig_mod)

        for _, mod in model.named_modules():
            if isinstance(mod, (Lsi4Linear, Lsi4Embedding, _Lsi4ConvNdBase)):
                ensure_precomputed_companions(mod, force=True)

        if not self.quantization_config.dequantize:
            bind_multimodal_conv_parent_shims(model)

        for target_mod_name, src_mod_name in self._tied_lsi4_pairs:
            target_mod = model.get_submodule(target_mod_name)
            src_mod = model.get_submodule(src_mod_name)
            if isinstance(target_mod, Lsi4Linear) and isinstance(src_mod, Lsi4Embedding):
                target_mod._destroy_plan()
                target_mod._host_desc = src_mod._get_host_desc()
                target_mod.register_buffer("lsi4_desc", src_mod.lsi4_desc)
                target_mod.register_buffer("lsi4_planes", src_mod.lsi4_planes)
                for attr in COMPANION_ATTRS:
                    if hasattr(src_mod, attr):
                        target_mod.register_buffer(attr, getattr(src_mod, attr))
                ensure_precomputed_companions(target_mod, force=True)
                target_mod._is_hf_initialized = True

        global _NEXT_SIBLING_GROUP_ID
        sibling_groups = (
            ("q_proj", "k_proj", "v_proj"),
            ("query", "key", "value"),
            ("gate_proj", "up_proj"),
            ("w1", "w3"),
        )
        for _, parent in model.named_modules():
            for group_names in sibling_groups:
                matched: list[Lsi4Linear] = []
                in_feat: int | None = None
                for child_name in group_names:
                    child = getattr(parent, child_name, None)
                    if isinstance(child, Lsi4Linear) and not child.is_lm_head:
                        if in_feat is None:
                            in_feat = child.in_features
                        elif child.in_features != in_feat:
                            continue
                        matched.append(child)
                if len(matched) >= 2:
                    if _NEXT_SIBLING_GROUP_ID > 0x07FF_FFFF:
                        _NEXT_SIBLING_GROUP_ID = 1
                    gid = _NEXT_SIBLING_GROUP_ID
                    _NEXT_SIBLING_GROUP_ID += 1
                    for slot_idx, child in enumerate(matched[:16]):
                        child.sibling_tag = (gid << 4) | slot_idx
                        child._destroy_plan()

        olmoe_stage = is_olmoe_model(model)
        for _, mod in model.named_modules():
            if isinstance(mod, Lsi4MoeExperts) and olmoe_stage:
                mod.torch_stage_rne = True
            elif isinstance(mod, Lsi4Linear) and not bool(
                mod.use_exact_funnel or mod.is_lm_head or mod._desc_is_funnel
            ):
                hd = mod._get_host_desc()
                if olmoe_stage or (
                    hd is not None
                    and int(hd.native_dtype) == DTYPE_BF16
                    and int(mod.in_features) > 2048
                ):
                    mod.sibling_tag = int(mod.sibling_tag) | SIBLING_TAG_TORCH_STAGE_RNE
                    mod._destroy_plan()

        return model


__all__ = [
    "Lsi4Dequantize",
    "Lsi4Deserialize",
    "Lsi4HfQuantizer",
    "Lsi4StackedMoeDeserialize",
    "_accuracy_mode_code",
    "_backend_pref_code",
    "_build_passthrough_desc_bytes",
    "_is_olmoe_model",
    "_is_topk_router_module",
    "_scan_safetensors_lsi4_headers",
    "_unwrap_ops_dict",
]
