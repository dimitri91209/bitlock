# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Per-tensor and stacked-Mixture-of-Experts HuggingFace `ConversionOps` (`Lsi4Deserialize`,
`Lsi4StackedMoeDeserialize`, and `Lsi4Dequantize`) executed as `.safetensors` shards stream into
memory during `from_pretrained`.

Chronological execution order in this module:
  1. Source-pattern dictionary unwrappers (`_unwrap_ops_dict`, `_unwrap_stacked_moe_ops_dict`)
     normalizing regex-grouped `WeightConverter` inputs into `{suffix: tensor}` mappings.
  2. Shared passthrough descriptor builder, payload extractor, missing-key cleaner, and dense
     dequantizer (`_build_passthrough_desc_bytes`, `_lookup_passthrough_meta`,
     `_extract_desc_and_planes_or_passthrough`, `_discard_missing_keys`,
     `_dequantize_lsi4_payload`) shared across all three `ConversionOps` with zero duplicated code.
  3. `Lsi4Deserialize`: zero-decompression payload attachment onto `Lsi4Linear`, `Lsi4Embedding`,
     `Lsi4TopKRouter`, and `_Lsi4ConvNdBase` (`Lsi4Conv1d`, `Lsi4Conv2d`, `Lsi4Conv3d`) modules.
  4. `Lsi4StackedMoeDeserialize`: zero-decompression payload attachment of fused `3D`
     (`gate_up_proj` + `down_proj`) and separate `3D` (`gate`/`up`/`down` or `w1`/`w3`/`w2`)
     expert tensors onto `Lsi4MoeExperts` (`0` duplicate VRAM uploads on fused `gate_up_proj`).
  5. `Lsi4Dequantize`: lossless `lsi4_dequant_desc` reconstruction strictly for explicit
     `Lsi4Config(dequantize=True)` (`--verify-dequantize`) verification loads across `2D` `Linear`,
     `3D` `Conv1d` / Mixture-of-Experts, `4D` `Conv2d`, and `5D` `Conv3d` target shapes (`0`
     implicit weight unpacking when `dequantize=False`).

Used by:
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer.get_weight_conversions` and re-exports)
Calls:
  - `integrations/lsi4_hf/abi.py` (`DESC_FLAG_IS_PASSTHROUGH`, `DTYPE_NVFP4`, `LSI4_DESC_MAGIC_V3`,
    `MEM_FLAG_ALL_HOST`, `MEM_FLAG_HIP_DATA_HOST_DESC`, `TensorRuntimeDesc`, `code_to_torch_dtype`,
    `current_hip_stream`, `desc_from_tensor`, `get_runtime_context`, `torch_dtype_to_code`)
  - `integrations/lsi4_hf/companion_tensors.py` (`COMPANION_ATTRS`, `build_aux_struct_from_mapping`)
  - `integrations/lsi4_hf/multimodal_and_moe_routing.py` (`candidate_key_prefixes`)
  - `integrations/lsi4_hf/options.py` (`accuracy_mode_code`, `backend_pref_code`,
    `resolve_disabled_dtypes_mask`)
  - `integrations/lsi4_hf/{conv.py, embedding.py, linear.py, moe_experts.py}`
"""

from __future__ import annotations

import ctypes
import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from transformers.core_model_loading import ConversionOps, _IdentityOp
from transformers.quantizers.quantizers_utils import get_module_from_name

from .abi import (
    DESC_FLAG_IS_PASSTHROUGH,
    DTYPE_NVFP4,
    LSI4_DESC_MAGIC_V3,
    MEM_FLAG_ALL_HOST,
    MEM_FLAG_HIP_DATA_HOST_DESC,
    TensorRuntimeDesc,
    code_to_torch_dtype,
    current_hip_stream,
    desc_from_tensor,
    get_runtime_context,
    is_rocm_hip_tensor,
    torch_dtype_to_code,
)
from .companion_tensors import COMPANION_ATTRS, build_aux_struct_from_mapping
from .conv import _Lsi4ConvNdBase
from .embedding import Lsi4Embedding
from .linear import Lsi4Linear
from .moe_experts import Lsi4MoeExperts
from .multimodal_and_moe_routing import candidate_key_prefixes
from .options import accuracy_mode_code, backend_pref_code, resolve_disabled_dtypes_mask

if TYPE_CHECKING:
    from .quantizer import Lsi4HfQuantizer

_KNOWN_LEAF_SUFFIXES: frozenset[str] = frozenset(
    {"lsi4_desc", "lsi4_planes", "weight", "qweight", "weight_packed", *COMPANION_ATTRS}
)


# --- Stage 1: `WeightConverter` Input Dictionary Unwrappers ---


def _unwrap_ops_dict(input_dict: dict[str, Any]) -> dict[str, torch.Tensor]:
    """
    Normalize HuggingFace `WeightConverter` source-pattern keys (stripping regex anchors, stripping
    leading module prefixes, mapping bare parameter patterns to `"weight"`, and unwrapping
    single-element tensor lists) into a flat `{suffix_name: tensor}` dictionary.

    Used by:
      - `Lsi4Deserialize.convert` and `Lsi4Dequantize.convert` in this module.
    Calls:
      - Pure Python string partitioning (`0` external calls).
    """
    unwrapped: dict[str, torch.Tensor] = {}
    for key, val in input_dict.items():
        clean_k = key.rstrip("$").replace(r"\.", ".")
        if ")" in clean_k:
            after_group = clean_k.rpartition(")")[2].lstrip(".")
            leaf = after_group if after_group else "weight"
            if "." in leaf:
                leaf = leaf.rpartition(".")[2]
        elif "." in clean_k:
            cand_leaf = clean_k.rpartition(".")[2]
            if cand_leaf in _KNOWN_LEAF_SUFFIXES or cand_leaf.endswith("_scale"):
                leaf = cand_leaf
            else:
                leaf = "weight"
        else:
            leaf = clean_k.lstrip("^") or "weight"
        tensor = val[0] if isinstance(val, list) else val
        unwrapped[leaf] = tensor
    return unwrapped


def _unwrap_stacked_moe_ops_dict(
    input_dict: dict[str, Any],
    proj_names: tuple[str, ...],
) -> dict[str, dict[str, torch.Tensor]]:
    """
    Group multi-projection stacked 3D Mixture-of-Experts `WeightConverter` inputs into a nested
    `{proj_name: {suffix_name: tensor}}` dictionary across `proj_names` (such as
    `("gate_up_proj", "down_proj")` or `("gate_proj", "up_proj", "down_proj")`).

    Used by:
      - `Lsi4StackedMoeDeserialize.convert` in this module.
    Calls:
      - Pure Python string matching ordered longest-projection-first (`0` external calls).
    """
    grouped: dict[str, dict[str, torch.Tensor]] = {p: {} for p in proj_names}
    ordered_projs = sorted(proj_names, key=len, reverse=True)
    for key, val in input_dict.items():
        tensor = val[0] if isinstance(val, list) else val
        clean_k = key.rstrip("$").replace(r"\.", ".")
        tail = clean_k.rpartition(")")[2].lstrip(".") if ")" in clean_k else clean_k.lstrip("^")
        for proj in ordered_projs:
            if tail == proj or tail.endswith(f".{proj}"):
                grouped[proj]["weight"] = tensor
                break
            if tail.startswith(f"{proj}."):
                grouped[proj][tail[len(proj) + 1 :]] = tensor
                break
            marker = f".{proj}."
            if marker in tail:
                grouped[proj][tail.rpartition(marker)[2]] = tensor
                break
    return grouped


# --- Stage 2: Shared Passthrough Descriptor, Payload Extraction, Missing-Key & Dequant Helpers ---


def _build_passthrough_desc_bytes(meta: dict[str, Any], planes_byte_len: int) -> torch.Tensor:
    """
    Synthesize a `64`-byte `uint8` `TensorRuntimeDesc` (`DESC_FLAG_IS_PASSTHROUGH`) for native
    2D or stacked 3D weights kept verbatim without a `.lsi4_desc` sub-tensor on disk.

    Used by:
      - `_extract_desc_and_planes_or_passthrough` in this module.
    Calls:
      - `TensorRuntimeDesc` (`abi.py`), `ctypes.string_at`
    """
    desc = TensorRuntimeDesc()
    desc.magic_ver = LSI4_DESC_MAGIC_V3
    desc.role = int(meta["role"])
    desc.native_dtype = int(meta["native_dtype"])
    desc.transform_kind = 0
    desc.encoding_variant = 0
    desc.accuracy_mode = int(meta.get("accuracy_mode", 0))
    desc.residency_hint = 1
    desc.flags = int(meta["flags"]) | DESC_FLAG_IS_PASSTHROUGH
    desc.tier_mask = 1 << 7
    desc.basis_flags = 0
    desc.dispersion_mod_b = 0
    desc.m_rows = int(meta["m_rows"])
    desc.k_cols = int(meta["k_cols"])
    desc.num_experts = max(1, int(meta.get("num_experts", 1)))
    desc.disabled_dtypes_mask = 0
    desc.sign_seed_u64 = 0
    desc.tensor_scale_secondary = 1.0
    desc.post_scale_f32 = 1.0
    desc.input_scale_f32 = 1.0
    desc.downstream_alpha_f32 = 0.0
    desc.planes_byte_len = int(planes_byte_len)
    raw = bytes(ctypes.string_at(ctypes.byref(desc), 64))
    return torch.tensor(list(raw), dtype=torch.uint8)


def _lookup_passthrough_meta(hf_quantizer: "Lsi4HfQuantizer", prefix: str) -> dict[str, Any] | None:
    """
    Look up passthrough descriptor metadata for `prefix` (with or without `base_model_prefix`).

    Used by:
      - `_extract_desc_and_planes_or_passthrough` in this module.
    Calls:
      - `candidate_key_prefixes`
    """
    pt_map = hf_quantizer._passthrough_meta
    if prefix in pt_map:
        return pt_map[prefix]
    for cand in candidate_key_prefixes(prefix, getattr(hf_quantizer, "_base_model_prefix", "")):
        if cand in pt_map:
            return pt_map[cand]
    return None


def _extract_desc_and_planes_or_passthrough(
    unwrapped: dict[str, torch.Tensor],
    prefix: str,
    hf_quantizer: "Lsi4HfQuantizer",
    context_label: str,
    override_float_passthrough_dtype: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """
    Extract `(desc_tensor_u8, planes_tensor_u8, companions_dict)` from `unwrapped` for either a
    compressed `.lsi4_desc` + `.lsi4_planes` pair or a passthrough `qweight` / `weight_packed` /
    `weight` tensor backed by `hf_quantizer._passthrough_meta`.

    Used by:
      - `Lsi4Deserialize.convert`, `Lsi4StackedMoeDeserialize.convert`, and `Lsi4Dequantize.convert`.
    Calls:
      - `_lookup_passthrough_meta`, `_build_passthrough_desc_bytes`, `torch_dtype_to_code`
    """
    companions = {
        k: v
        for k, v in unwrapped.items()
        if isinstance(v, torch.Tensor) and (k in COMPANION_ATTRS or k.endswith("_scale"))
    }
    if "lsi4_desc" in unwrapped and "lsi4_planes" in unwrapped:
        desc_t = unwrapped["lsi4_desc"]
        planes_t = unwrapped["lsi4_planes"].contiguous().view(torch.uint8)
        return desc_t, planes_t, companions

    pt_meta = _lookup_passthrough_meta(hf_quantizer, prefix)
    if pt_meta is not None:
        raw_w = unwrapped.get("qweight")
        if raw_w is None:
            raw_w = unwrapped.get("weight_packed")
        if raw_w is None:
            raw_w = unwrapped.get("weight")
        if raw_w is None:
            raise RuntimeError(
                f"{context_label} missing passthrough weight/qweight/weight_packed in {list(unwrapped.keys())}"
            )
        planes_t = raw_w.contiguous().view(torch.uint8)
        eff_meta = dict(pt_meta)
        if override_float_passthrough_dtype and raw_w.is_floating_point() and eff_meta["native_dtype"] != DTYPE_NVFP4:
            eff_meta["native_dtype"] = torch_dtype_to_code(raw_w.dtype)
        desc_t = _build_passthrough_desc_bytes(eff_meta, planes_t.numel())
        return desc_t, planes_t, companions

    raise RuntimeError(f"{context_label} missing lsi4_desc/lsi4_planes in {list(unwrapped.keys())}")


def _discard_missing_keys(
    missing_keys: set[str] | list[str] | None,
    keys_to_discard: list[str] | tuple[str, ...],
) -> None:
    """
    Remove every key in `keys_to_discard` from HuggingFace's `missing_keys` container (`set` or `list`).

    Used by:
      - `Lsi4Deserialize.convert`, `Lsi4StackedMoeDeserialize.convert`, and `Lsi4Dequantize.convert`.
    Calls:
      - `set.discard` or `list.remove` (`0` external calls).
    """
    if missing_keys is None:
        return
    if isinstance(missing_keys, set):
        for k in keys_to_discard:
            missing_keys.discard(k)
    else:
        for k in keys_to_discard:
            if k in missing_keys:
                missing_keys.remove(k)


def _dequantize_lsi4_payload(
    desc_t: torch.Tensor,
    planes_t: torch.Tensor,
    companions: dict[str, torch.Tensor],
    hf_quantizer: "Lsi4HfQuantizer",
    target_key: str,
    ref_tensor: torch.Tensor | None = None,
    ref_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """
    Reconstruct a bit-exact floating-point weight tensor (`2D` Linear/Embedding, `3D` stacked
    Mixture-of-Experts or `Conv1d`, `4D` `Conv2d`, or `5D` `Conv3d`) via `liblsi4.so:lsi4_dequant_desc`.

    Used by:
      - `Lsi4Dequantize.convert` and `Lsi4StackedMoeDeserialize.convert` (`dequantize=True` separate
        3D fallback) in this module.
    Calls:
      - `desc_from_tensor`, `code_to_torch_dtype`, `torch_dtype_to_code`, `current_hip_stream`,
        `resolve_disabled_dtypes_mask`, `backend_pref_code`, `accuracy_mode_code`,
        `get_runtime_context`, `build_aux_struct_from_mapping`, `liblsi4.so:lsi4_dequant_desc`
    """
    host_desc = desc_from_tensor(desc_t)
    out_dt: torch.dtype | None = None
    if isinstance(ref_tensor, torch.Tensor) and ref_tensor.is_floating_point():
        out_dt = ref_tensor.dtype
    if out_dt is None:
        try:
            cand = code_to_torch_dtype(host_desc.native_dtype)
            out_dt = cand if cand.is_floating_point() else torch.bfloat16
        except ValueError:
            out_dt = torch.bfloat16

    num_exp = max(1, int(host_desc.num_experts))
    m_rows = int(host_desc.m_rows)
    k_cols = int(host_desc.k_cols)
    total_rows = num_exp * m_rows
    out_code = torch_dtype_to_code(out_dt)
    orig_planes_device = planes_t.device
    planes_cuda = is_rocm_hip_tensor(planes_t)
    stage_host = orig_planes_device.type != "cpu" and not planes_cuda
    planes_exec = planes_t.detach().to("cpu").contiguous() if stage_host else planes_t
    out_tensor = torch.empty(
        (total_rows, k_cols),
        dtype=out_dt,
        device="cpu" if stage_host else orig_planes_device,
    )

    mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC if planes_cuda else MEM_FLAG_ALL_HOST
    stream_ptr = current_hip_stream(planes_t.device) if planes_cuda else 0
    device_id = (planes_t.device.index or 0) if planes_cuda else 0

    qcfg = hf_quantizer.quantization_config
    disabled_mask = resolve_disabled_dtypes_mask(qcfg.disabled_dtypes_mask, qcfg.disabled_dtypes)
    lib, ctx = get_runtime_context(
        disabled_dtypes_mask=disabled_mask,
        backend_pref=backend_pref_code(qcfg.backend),
        accuracy_mode=accuracy_mode_code(qcfg.accuracy_mode),
        device_id=device_id,
        vram_max=qcfg.vram_max,
        mem_max=getattr(qcfg, "max_memory", qcfg.mem_max),
    )

    aux, _keep_refs = build_aux_struct_from_mapping(
        companions,
        out_features=total_rows,
        in_features=k_cols,
        planes_is_cuda=planes_cuda,
        weight_block_size=getattr(qcfg, "weight_block_size", None),
    )
    aux_ptr = ctypes.byref(aux) if aux is not None else None

    rc = lib.lib.lsi4_dequant_desc(
        ctx,
        ctypes.byref(host_desc),
        ctypes.c_void_p(planes_exec.data_ptr()),
        planes_exec.numel(),
        aux_ptr,
        ctypes.c_void_p(out_tensor.data_ptr()),
        out_code,
        mem_flags,
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"lsi4_dequant_desc failed on {target_key} (rc={rc}): {lib.last_error()}")
    if stage_host:
        out_tensor = out_tensor.to(orig_planes_device)

    eff_shape = (
        ref_shape
        if ref_shape is not None
        else (tuple(int(d) for d in ref_tensor.shape) if isinstance(ref_tensor, torch.Tensor) else None)
    )
    if eff_shape is not None and math.prod(eff_shape) == out_tensor.numel():
        out_tensor = out_tensor.reshape(eff_shape)
    elif num_exp > 1:
        out_tensor = out_tensor.reshape(num_exp, m_rows, k_cols)
    return out_tensor


# --- Stage 3: `Lsi4Deserialize` (Linear, Embedding, Router & 1D/2D/3D Convolution Modules) ---


class Lsi4Deserialize(ConversionOps):
    """
    Zero-decompression `WeightConverter` operation attaching `lsi4_desc`, `lsi4_planes`, and
    companion scale/zero-point buffers directly onto `Lsi4Linear`, `Lsi4Embedding`,
    `Lsi4TopKRouter`, or `_Lsi4ConvNdBase` (`Lsi4Conv1d`, `Lsi4Conv2d`, `Lsi4Conv3d`) modules.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer.get_weight_conversions`
    Calls:
      - `_unwrap_ops_dict`, `get_module_from_name`, `_extract_desc_and_planes_or_passthrough`,
        `set_lsi4_payload`, `_discard_missing_keys`
    """

    def __init__(self, hf_quantizer: "Lsi4HfQuantizer") -> None:
        """
        Bind the owning `Lsi4HfQuantizer` instance.

        Used by:
          - `Lsi4HfQuantizer.get_weight_conversions`
        Calls:
          - Stores `self.hf_quantizer` (`0` external calls).
        """
        self.hf_quantizer = hf_quantizer

    def convert(
        self,
        input_dict: dict[str, Any],
        model: nn.Module | None = None,
        full_layer_name: str | None = None,
        missing_keys: set[str] | list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """
        Attach streamed `lsi4_desc`, `lsi4_planes` (or passthrough weight bytes), and companion
        tensors onto the target `Lsi4Linear`, `Lsi4Embedding`, or `_Lsi4ConvNdBase` submodule.

        Used by:
          - HuggingFace `core_model_loading` per-tensor conversion pipeline.
        Calls:
          - `_unwrap_ops_dict`, `get_module_from_name`, `_extract_desc_and_planes_or_passthrough`,
            `set_lsi4_payload`, `_discard_missing_keys`
        """
        if model is None or full_layer_name is None:
            raise RuntimeError("Lsi4Deserialize requires model and full_layer_name")

        unwrapped = _unwrap_ops_dict(input_dict)
        module, _ = get_module_from_name(model, full_layer_name)
        prefix = full_layer_name.rpartition(".")[0]

        desc_t, planes_t, companions = _extract_desc_and_planes_or_passthrough(
            unwrapped,
            prefix=prefix,
            hf_quantizer=self.hf_quantizer,
            context_label=f"Lsi4Deserialize({full_layer_name})",
        )

        if not isinstance(module, (Lsi4Linear, Lsi4Embedding, _Lsi4ConvNdBase)):
            raise TypeError(
                f"Expected Lsi4Linear/Lsi4Embedding/Lsi4Conv for {full_layer_name}, got {type(module).__name__}"
            )

        module.set_lsi4_payload(desc_t, planes_t, companions=companions)
        module._is_hf_initialized = True

        discard_list = [full_layer_name, f"{prefix}.lsi4_desc" if prefix else "lsi4_desc"]
        for ck in companions:
            discard_list.append(f"{prefix}.{ck}" if prefix else ck)
        _discard_missing_keys(missing_keys, discard_list)
        return {}

    @property
    def reverse_op(self) -> ConversionOps:
        """
        Return `_IdentityOp()` so `.safetensors` serialization writes compressed buffers as-is.

        Used by:
          - HuggingFace `core_model_loading` reverse-conversion lookup.
        Calls:
          - `_IdentityOp`
        """
        return _IdentityOp()


# --- Stage 4: `Lsi4StackedMoeDeserialize` (Fused & Separate 3D Stacked Mixture-of-Experts) ---


class Lsi4StackedMoeDeserialize(ConversionOps):
    """
    Zero-decompression `WeightConverter` operation grouping fused `3D` (`gate_up_proj` + `down_proj`)
    or separate `3D` (`gate_proj`/`w1`, `up_proj`/`w3`, `down_proj`/`w2`) tensors onto
    `Lsi4MoeExperts` via `set_fused_stacked_lsi4_payload` or `set_stacked_lsi4_payload`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer.get_weight_conversions`
    Calls:
      - `_unwrap_stacked_moe_ops_dict`, `get_module_from_name`,
        `_extract_desc_and_planes_or_passthrough`, `_dequantize_lsi4_payload`,
        `Lsi4MoeExperts.set_fused_stacked_lsi4_payload`, `Lsi4MoeExperts.set_stacked_lsi4_payload`,
        `_discard_missing_keys`
    """

    def __init__(self, hf_quantizer: "Lsi4HfQuantizer") -> None:
        """
        Bind the owning `Lsi4HfQuantizer` instance.

        Used by:
          - `Lsi4HfQuantizer.get_weight_conversions`
        Calls:
          - Stores `self.hf_quantizer` (`0` external calls).
        """
        self.hf_quantizer = hf_quantizer

    def convert(
        self,
        input_dict: dict[str, Any],
        model: nn.Module | None = None,
        full_layer_name: str | None = None,
        missing_keys: set[str] | list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """
        Bind streamed 3D Mixture-of-Experts descriptors, planes, and companions onto `Lsi4MoeExperts`
        (or reconstruct fused `gate_up_proj` + `down_proj` when `dequant_to_fused=True`).

        Used by:
          - HuggingFace `core_model_loading` conversion pipeline.
        Calls:
          - `get_module_from_name`, `_unwrap_stacked_moe_ops_dict`,
            `_extract_desc_and_planes_or_passthrough`, `_dequantize_lsi4_payload`,
            `set_fused_stacked_lsi4_payload`, `set_stacked_lsi4_payload`, `_discard_missing_keys`
        """
        if model is None or full_layer_name is None:
            raise RuntimeError("Lsi4StackedMoeDeserialize requires model and full_layer_name")

        module, _ = get_module_from_name(model, full_layer_name)
        moe_prefix = full_layer_name.rpartition(".")[0]
        spec = self.hf_quantizer._lookup_stacked_moe_spec(moe_prefix)
        if spec is None:
            raise RuntimeError(f"Lsi4StackedMoeDeserialize missing stacked MoE spec for {moe_prefix!r}")

        projs: tuple[str, ...] = tuple(spec["projs"])
        grouped = _unwrap_stacked_moe_ops_dict(input_dict, projs)

        if bool(spec.get("dequant_to_fused", False)):
            g_name, u_name, d_name = projs
            gu_ref = getattr(module, "gate_up_proj", None)
            dn_ref = getattr(module, "down_proj", None)
            g_desc, g_planes, g_comp = _extract_desc_and_planes_or_passthrough(
                grouped[g_name],
                f"{moe_prefix}.{g_name}",
                self.hf_quantizer,
                f"Lsi4StackedMoeDeserialize({moe_prefix}.{g_name})",
                override_float_passthrough_dtype=True,
            )
            u_desc, u_planes, u_comp = _extract_desc_and_planes_or_passthrough(
                grouped[u_name],
                f"{moe_prefix}.{u_name}",
                self.hf_quantizer,
                f"Lsi4StackedMoeDeserialize({moe_prefix}.{u_name})",
                override_float_passthrough_dtype=True,
            )
            d_desc, d_planes, d_comp = _extract_desc_and_planes_or_passthrough(
                grouped[d_name],
                f"{moe_prefix}.{d_name}",
                self.hf_quantizer,
                f"Lsi4StackedMoeDeserialize({moe_prefix}.{d_name})",
                override_float_passthrough_dtype=True,
            )
            g_3d = _dequantize_lsi4_payload(g_desc, g_planes, g_comp, self.hf_quantizer, f"{moe_prefix}.{g_name}", gu_ref)
            u_3d = _dequantize_lsi4_payload(u_desc, u_planes, u_comp, self.hf_quantizer, f"{moe_prefix}.{u_name}", gu_ref)
            d_3d = _dequantize_lsi4_payload(d_desc, d_planes, d_comp, self.hf_quantizer, f"{moe_prefix}.{d_name}", dn_ref)
            gu_key = f"{moe_prefix}.gate_up_proj"
            dn_key = f"{moe_prefix}.down_proj"
            _discard_missing_keys(missing_keys, [gu_key, dn_key])
            return {
                gu_key: torch.cat((g_3d, u_3d), dim=1).contiguous(),
                dn_key: d_3d.contiguous(),
            }

        if not isinstance(module, Lsi4MoeExperts):
            raise TypeError(f"Expected Lsi4MoeExperts for {moe_prefix}, got {type(module).__name__}")

        if spec["mode"] == "fused":
            gu_desc, gu_planes, gu_comp = _extract_desc_and_planes_or_passthrough(
                grouped["gate_up_proj"],
                f"{moe_prefix}.gate_up_proj",
                self.hf_quantizer,
                f"Lsi4StackedMoeDeserialize({moe_prefix}.gate_up_proj)",
            )
            d_desc, d_planes, d_comp = _extract_desc_and_planes_or_passthrough(
                grouped["down_proj"],
                f"{moe_prefix}.down_proj",
                self.hf_quantizer,
                f"Lsi4StackedMoeDeserialize({moe_prefix}.down_proj)",
            )
            module.set_fused_stacked_lsi4_payload(
                gate_up_desc=gu_desc,
                gate_up_planes=gu_planes,
                down_desc=d_desc,
                down_planes=d_planes,
                gate_up_companions=gu_comp,
                down_companions=d_comp,
            )
        else:
            g_name, u_name, d_name = projs
            g_desc, g_planes, g_comp = _extract_desc_and_planes_or_passthrough(
                grouped[g_name],
                f"{moe_prefix}.{g_name}",
                self.hf_quantizer,
                f"Lsi4StackedMoeDeserialize({moe_prefix}.{g_name})",
            )
            u_desc, u_planes, u_comp = _extract_desc_and_planes_or_passthrough(
                grouped[u_name],
                f"{moe_prefix}.{u_name}",
                self.hf_quantizer,
                f"Lsi4StackedMoeDeserialize({moe_prefix}.{u_name})",
            )
            d_desc, d_planes, d_comp = _extract_desc_and_planes_or_passthrough(
                grouped[d_name],
                f"{moe_prefix}.{d_name}",
                self.hf_quantizer,
                f"Lsi4StackedMoeDeserialize({moe_prefix}.{d_name})",
            )
            module.set_stacked_lsi4_payload(
                gate_desc=g_desc,
                gate_planes=g_planes,
                up_desc=u_desc,
                up_planes=u_planes,
                down_desc=d_desc,
                down_planes=d_planes,
                gate_companions=g_comp,
                up_companions=u_comp,
                down_companions=d_comp,
            )

        module._is_hf_initialized = True
        discard_keys = [
            full_layer_name,
            *(
                f"{moe_prefix}.{buf}"
                for buf in (
                    "gate_lsi4_desc",
                    "gate_lsi4_planes",
                    "up_lsi4_desc",
                    "up_lsi4_planes",
                    "down_lsi4_desc",
                    "down_lsi4_planes",
                )
            ),
            *(f"{moe_prefix}.{p}" for p in projs),
            *(f"{moe_prefix}.{p}.lsi4_desc" for p in projs),
        ]
        _discard_missing_keys(missing_keys, discard_keys)
        return {}

    @property
    def reverse_op(self) -> ConversionOps:
        """
        Return `_IdentityOp()` so `.safetensors` serialization writes stacked buffers as-is.

        Used by:
          - HuggingFace `core_model_loading` reverse-conversion lookup.
        Calls:
          - `_IdentityOp`
        """
        return _IdentityOp()


# --- Stage 5: `Lsi4Dequantize` (Explicit `dequantize=True` Verification Only) ---


class Lsi4Dequantize(ConversionOps):
    """
    Lossless `WeightConverter` operation reconstructing bit-exact dense floating-point weight
    tensors (`2D`, `3D` Mixture-of-Experts / `Conv1d`, `4D` `Conv2d`, or `5D` `Conv3d`) at load time
    via `liblsi4.so:lsi4_dequant_desc`.

    Instantiated strictly when `Lsi4Config(dequantize=True)` (`--verify-dequantize`) is explicitly
    requested; never used during normal zero-decompression inference (`dequantize=False`).

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer.get_weight_conversions`
    Calls:
      - `_unwrap_ops_dict`, `_lookup_passthrough_meta`, `_extract_desc_and_planes_or_passthrough`,
        `get_module_from_name`, `_dequantize_lsi4_payload`, `_discard_missing_keys`
    """

    def __init__(self, hf_quantizer: "Lsi4HfQuantizer") -> None:
        """
        Bind the owning `Lsi4HfQuantizer` instance.

        Used by:
          - `Lsi4HfQuantizer.get_weight_conversions`
        Calls:
          - Stores `self.hf_quantizer` (`0` external calls).
        """
        self.hf_quantizer = hf_quantizer

    def convert(
        self,
        input_dict: dict[str, Any],
        model: nn.Module | None = None,
        full_layer_name: str | None = None,
        missing_keys: set[str] | list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """
        Dequantize streamed `lsi4_desc` + `lsi4_planes` (or passthrough weights) into a dense
        floating-point tensor matching the target parameter's shape (`[m_rows, k_cols]`,
        `[num_experts, m_rows, k_cols]`, or `3D`/`4D`/`5D` `ref.shape`) via `lsi4_dequant_desc`.

        Used by:
          - HuggingFace `core_model_loading` per-tensor conversion pipeline when `dequantize=True`.
        Calls:
          - `_unwrap_ops_dict`, `_lookup_passthrough_meta`, `_extract_desc_and_planes_or_passthrough`,
            `get_module_from_name`, `_dequantize_lsi4_payload`, `_discard_missing_keys`
        """
        unwrapped = _unwrap_ops_dict(input_dict)
        target_key = full_layer_name if full_layer_name is not None else "weight"

        if _lookup_passthrough_meta(self.hf_quantizer, target_key) is not None:
            prefix = target_key
        elif target_key == "weight":
            prefix = ""
        elif target_key.endswith(".weight"):
            prefix = target_key[: -len(".weight")]
        else:
            prefix = target_key

        has_lsi4_pair = "lsi4_desc" in unwrapped and "lsi4_planes" in unwrapped
        has_pt = _lookup_passthrough_meta(self.hf_quantizer, prefix) is not None and any(
            k in unwrapped for k in ("qweight", "weight_packed", "weight")
        )
        if not has_lsi4_pair and not has_pt:
            if "weight" in unwrapped:
                _discard_missing_keys(missing_keys, [target_key])
                return {target_key: unwrapped["weight"]}
            raise RuntimeError(f"Lsi4Dequantize({target_key}) missing lsi4_desc/lsi4_planes")

        desc_t, planes_t, companions = _extract_desc_and_planes_or_passthrough(
            unwrapped,
            prefix=prefix,
            hf_quantizer=self.hf_quantizer,
            context_label=f"Lsi4Dequantize({target_key})",
            override_float_passthrough_dtype=True,
        )

        ref_tensor: torch.Tensor | None = None
        ref_shape: tuple[int, ...] | None = None
        if model is not None and full_layer_name is not None:
            try:
                mod, param_attr = get_module_from_name(model, full_layer_name)
                cand_ref = getattr(mod, param_attr, None)
                if isinstance(cand_ref, torch.Tensor):
                    ref_tensor = cand_ref
                    ref_shape = tuple(int(d) for d in cand_ref.shape)
                elif param_attr == "weight" and isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                    ref_shape = (
                        int(mod.out_channels),
                        int(mod.in_channels) // int(mod.groups),
                        *(int(k) for k in mod.kernel_size),
                    )
            except Exception:
                ref_tensor = None

        out_tensor = _dequantize_lsi4_payload(
            desc_t=desc_t,
            planes_t=planes_t,
            companions=companions,
            hf_quantizer=self.hf_quantizer,
            target_key=target_key,
            ref_tensor=ref_tensor,
            ref_shape=ref_shape,
        )

        discard_list = [target_key, f"{prefix}.lsi4_desc" if prefix else "lsi4_desc"]
        for ck in companions:
            discard_list.append(f"{prefix}.{ck}" if prefix else ck)
        _discard_missing_keys(missing_keys, discard_list)
        return {target_key: out_tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        """
        Return `_IdentityOp()` as the no-op inverse conversion for `Lsi4Dequantize`.

        Used by:
          - HuggingFace `core_model_loading` reverse-conversion lookup.
        Calls:
          - `_IdentityOp`
        """
        return _IdentityOp()


__all__ = [
    "Lsi4Dequantize",
    "Lsi4Deserialize",
    "Lsi4StackedMoeDeserialize",
    "_build_passthrough_desc_bytes",
    "_discard_missing_keys",
    "_extract_desc_and_planes_or_passthrough",
    "_unwrap_ops_dict",
    "_unwrap_stacked_moe_ops_dict",
]
