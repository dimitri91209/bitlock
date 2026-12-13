# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Shared companion-tensor preparation, `Lsi4AuxTensors` descriptor construction, and
device-placement / stream-pointer resolution across PyTorch, HuggingFace Transformers, and vLLM.

Chronological execution order in this module:
  1. `COMPANION_ATTRS` and `CACHED_COMPANION_BUFFERS` list all checkpoint companion tensor names
     and pre-cached 32-bit floating-point scalar buffers.
  2. `_store_nonpersistent_buffer`, `ensure_precomputed_companions`, and `clear_cached_companions`
     enforce contiguous memory layout on companion buffers and pre-cache 32-bit floating-point
     scalar scales (`weight_scale_2`, `1.0 / weight_global_scale`, `input_scale`,
     `1.0 / input_global_scale`, `k_scale`, and `v_scale`) once at weight-load or device-transfer
     time with zero device-to-host `.item()` synchronizations and zero per-token allocations.
  3. `build_aux_struct` and `build_aux_struct_from_mapping` populate a `96`-byte `Lsi4AuxTensors`
     C-application-binary-interface structure with explicit `AUX_MEM_HIP_DEVICE` / `AUX_MEM_HOST`
     residency flags (eliminating `hipPointerGetAttributes` driver queries) while retaining live
     Python tensor references across foreign-function-interface calls and cached execution plans.
  4. `resolve_exec_placement` determines `(mem_flags, stream_ptr, device_id, input_is_cuda,
     planes_is_cuda)` for linear, embedding, and Mixture-of-Experts execution calls.

Used by:
  - `integrations/lsi4_hf/linear.py` (`Lsi4Linear`)
  - `integrations/lsi4_hf/embedding.py` (`Lsi4Embedding`)
  - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeGroupedLinear`, `Lsi4MoeExperts`, `build_moe_proj_input`)
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer`, `Lsi4Deserialize`, `Lsi4Dequantize`)
  - `integrations/lsi4_hf/modules.py` (backward-compatible re-exports)
  - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
Calls:
  - `integrations/lsi4_hf/abi.py` (`Lsi4AuxTensors`, `SCALE_KIND_*`, `AUX_MEM_*`, `MEM_FLAG_*`,
    `current_hip_stream`, `torch_dtype_to_code`)
"""

from __future__ import annotations

import ctypes

import torch
import torch.nn as nn

from .abi import (
    AUX_MEM_HIP_DEVICE,
    AUX_MEM_HOST,
    AUX_MEM_INHERIT,
    Lsi4AuxTensors,
    MEM_FLAG_ALL_HOST,
    MEM_FLAG_AUTO,
    MEM_FLAG_HIP_DATA_HOST_DESC,
    SCALE_KIND_BLOCK2D_INV,
    SCALE_KIND_GROUP_WISE,
    SCALE_KIND_PER_BLK16,
    SCALE_KIND_PER_ROW,
    SCALE_KIND_SCALAR,
    current_hip_stream,
    is_rocm_hip_tensor,
    torch_dtype_to_code,
)

# Canonical companion buffer names attached alongside compressed or passthrough weights in `.safetensors`.
COMPANION_ATTRS: tuple[str, ...] = (
    "weight_scale",
    "weight_scale_2",
    "weight_global_scale",
    "weight_scale_inv",
    "input_scale",
    "input_global_scale",
    "scales",
    "qzeros",
    "g_idx",
    "SCB",
    "k_scale",
    "v_scale",
)


# Non-persistent pre-cached 32-bit floating-point scalar companion buffers stored on `nn.Module` instances.
CACHED_COMPANION_BUFFERS: tuple[str, ...] = (
    "_cached_inv_wgs",
    "_cached_inv_ings",
    "_cached_ws2_f32",
    "_cached_in_sc_f32",
    "_cached_k_sc_f32",
    "_cached_v_sc_f32",
)


def _store_nonpersistent_buffer(module: nn.Module, name: str, tensor: torch.Tensor) -> None:
    """
    Attach or update a non-persistent `torch.Tensor` buffer `name` on `module` so PyTorch `.to(...)`
    transfers move it cleanly without writing auxiliary cache keys into `.safetensors` state dicts.

    Used by:
      - `ensure_precomputed_companions` in this module.
    Calls:
      - `nn.Module.register_buffer`
    """
    if name in module._buffers:
        module._buffers[name] = tensor
    else:
        module.register_buffer(name, tensor, persistent=False)


def ensure_precomputed_companions(module: nn.Module, force: bool = False) -> None:
    """
    Ensure all companion tensor buffers on `module` are contiguous in memory and pre-cache
    contiguous 32-bit IEEE-754 floating-point scalar scale buffers (`weight_scale_2`,
    `1.0 / weight_global_scale`, `input_scale`, `1.0 / input_global_scale`, `k_scale`, and
    `v_scale`) once at weight-load or device-move time with zero `.item()` synchronizations.

    Compressed-tensors `NVFP4` checkpoints store `weight_global_scale` as a divisor rather than a
    direct multiplier `weight_scale_2`; pre-inverting non-zero values and normalizing scalar
    float companions to 4-byte `float32` on their resident device avoids per-token allocations
    and matches the 4-byte scalar pointers expected by `Lsi4AuxTensors`.

    Used by:
      - `build_aux_struct` in this module
      - `integrations/lsi4_hf/linear.py` (`Lsi4Linear.set_lsi4_payload`, `Lsi4Linear._apply`, `Lsi4Linear.forward`)
      - `integrations/lsi4_hf/embedding.py` (`Lsi4Embedding.set_lsi4_payload`, `Lsi4Embedding._apply`, `Lsi4Embedding.forward`)
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_after_weight_loading`)
      - `integrations/lsi4_vllm/linear_method.py` (`Lsi4VllmLinearMethod.process_weights_after_loading`)
    Calls:
      - `_store_nonpersistent_buffer`, `torch.Tensor.contiguous`, `torch.where`
    """
    for attr in COMPANION_ATTRS:
        val = getattr(module, attr, None)
        if isinstance(val, torch.Tensor) and not val.is_contiguous():
            if attr in module._buffers:
                module._buffers[attr] = val.contiguous()
            elif attr in module._parameters and isinstance(val, nn.Parameter):
                val.data = val.data.contiguous()
            else:
                setattr(module, attr, val.contiguous())

    ws2 = getattr(module, "weight_scale_2", None)
    wgs = getattr(module, "weight_global_scale", None)
    if isinstance(ws2, torch.Tensor):
        cached_ws2 = getattr(module, "_cached_ws2_f32", None)
        if (
            force
            or not isinstance(cached_ws2, torch.Tensor)
            or cached_ws2.device != ws2.device
            or cached_ws2.dtype != torch.float32
            or not cached_ws2.is_contiguous()
        ):
            ws2_f32 = (
                ws2.detach()
                if (ws2.dtype == torch.float32 and ws2.is_contiguous())
                else ws2.detach().to(dtype=torch.float32).contiguous()
            )
            _store_nonpersistent_buffer(module, "_cached_ws2_f32", ws2_f32)
    elif isinstance(wgs, torch.Tensor):
        cached = getattr(module, "_cached_inv_wgs", None)
        if (
            force
            or not isinstance(cached, torch.Tensor)
            or cached.device != wgs.device
            or not cached.is_contiguous()
        ):
            wgs_f32 = wgs.detach().to(dtype=torch.float32)
            inv_wgs = torch.where(wgs_f32 != 0.0, 1.0 / wgs_f32, torch.ones_like(wgs_f32)).contiguous()
            _store_nonpersistent_buffer(module, "_cached_inv_wgs", inv_wgs)

    in_sc = getattr(module, "input_scale", None)
    in_gs = getattr(module, "input_global_scale", None)
    if isinstance(in_sc, torch.Tensor):
        cached_isc = getattr(module, "_cached_in_sc_f32", None)
        if (
            force
            or not isinstance(cached_isc, torch.Tensor)
            or cached_isc.device != in_sc.device
            or cached_isc.dtype != torch.float32
            or not cached_isc.is_contiguous()
        ):
            isc_f32 = (
                in_sc.detach()
                if (in_sc.dtype == torch.float32 and in_sc.is_contiguous())
                else in_sc.detach().to(dtype=torch.float32).contiguous()
            )
            _store_nonpersistent_buffer(module, "_cached_in_sc_f32", isc_f32)
    elif isinstance(in_gs, torch.Tensor):
        cached_in = getattr(module, "_cached_inv_ings", None)
        if (
            force
            or not isinstance(cached_in, torch.Tensor)
            or cached_in.device != in_gs.device
            or not cached_in.is_contiguous()
        ):
            ings_f32 = in_gs.detach().to(dtype=torch.float32)
            inv_ings = torch.where(ings_f32 != 0.0, 1.0 / ings_f32, torch.ones_like(ings_f32)).contiguous()
            _store_nonpersistent_buffer(module, "_cached_inv_ings", inv_ings)

    for src_attr, cache_attr in (("k_scale", "_cached_k_sc_f32"), ("v_scale", "_cached_v_sc_f32")):
        sc_val = getattr(module, src_attr, None)
        if isinstance(sc_val, torch.Tensor):
            cached_sc = getattr(module, cache_attr, None)
            if (
                force
                or not isinstance(cached_sc, torch.Tensor)
                or cached_sc.device != sc_val.device
                or cached_sc.dtype != torch.float32
                or not cached_sc.is_contiguous()
            ):
                sc_f32 = (
                    sc_val.detach()
                    if (sc_val.dtype == torch.float32 and sc_val.is_contiguous())
                    else sc_val.detach().to(dtype=torch.float32).contiguous()
                )
                _store_nonpersistent_buffer(module, cache_attr, sc_f32)


# Backward-compatible underscore alias preserved for callers importing `_ensure_precomputed_companions`.
_ensure_precomputed_companions = ensure_precomputed_companions


def clear_cached_companions(module: nn.Module) -> None:
    """
    Remove all pre-cached non-persistent scalar companion buffers from `module` prior to device
    relocation (`.to(...)`) or layer teardown.

    Used by:
      - `integrations/lsi4_hf/linear.py:Lsi4Linear._apply`
      - `integrations/lsi4_hf/embedding.py:Lsi4Embedding._apply`
      - `integrations/lsi4_vllm/linear_method.py:_destroy_vllm_plan`
    Calls:
      - `dict.pop` on `module._buffers`
    """
    buffers = getattr(module, "_buffers", None)
    if isinstance(buffers, dict):
        for cache_name in CACHED_COMPANION_BUFFERS:
            buffers.pop(cache_name, None)


def _infer_group_size(dim_len: int, n_groups: int) -> int:
    """
    Infer exact group size from `(dim_len, n_groups)` when `dim_len` is padded or unaligned
    to `16`-column sub-blocks (for example `in_features=4304` with `34` `GPTQ` groups -> `128`).
    """
    if n_groups <= 1:
        return max(1, dim_len)
    if dim_len % n_groups == 0 and (dim_len // n_groups) % 16 == 0:
        return dim_len // n_groups
    for cand in (16, 32, 64, 128, 256, 512, 1024):
        if (dim_len + cand - 1) // cand == n_groups:
            return cand
    if dim_len % n_groups == 0:
        return dim_len // n_groups
    raw_ceil = (dim_len + n_groups - 1) // n_groups
    aligned16 = (raw_ceil + 15) & ~15
    if (dim_len + aligned16 - 1) // aligned16 == n_groups:
        return aligned16
    return max(1, raw_ceil)


def build_aux_struct(
    module: nn.Module,
    out_features: int,
    in_features: int,
    planes_is_cuda: bool,
    bias_tensor: torch.Tensor | None = None,
    weight_block_size: tuple[int, int] | list[int] | None = None,
) -> tuple[Lsi4AuxTensors | None, list[torch.Tensor]]:
    """
    Construct a `96`-byte `Lsi4AuxTensors` descriptor pointing directly to contiguous companion
    scale, zero-point, group-index, and bias buffers on `module`, returning `(aux_or_none, keep_refs)`.

    The returned `keep_refs` list holds strong Python references to every contiguous tensor whose
    raw `data_ptr()` was stored inside `Lsi4AuxTensors`, preventing premature garbage collection
    before `liblsi4.so` finishes reading those pointers.

    Used by:
      - `build_aux_struct_from_mapping` in this module
      - `integrations/lsi4_hf/linear.py:Lsi4Linear.forward`
      - `integrations/lsi4_hf/embedding.py:Lsi4Embedding.forward`
      - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
    Calls:
      - `ensure_precomputed_companions`
      - `integrations/lsi4_hf/abi.py:torch_dtype_to_code`
    """
    ensure_precomputed_companions(module)
    keep_refs: list[torch.Tensor] = []
    aux = Lsi4AuxTensors()
    aux.size_bytes = ctypes.sizeof(Lsi4AuxTensors)

    present = False
    aux_devices_cuda: set[bool] = set()

    def _ptr(t: torch.Tensor | None) -> int:
        """
        Ensure `t` is contiguous, retain a strong reference in `keep_refs`, record its CUDA/host
        residency in `aux_devices_cuda`, and return its raw integer `data_ptr()` (`0` when `None`).

        Used by:
          - `build_aux_struct` in this module.
        Calls:
          - `torch.Tensor.is_contiguous`, `torch.Tensor.contiguous`, `torch.Tensor.data_ptr`
        """
        if t is None:
            return 0
        # Non-ROCm GPU tensors (NVIDIA CUDA, Apple MPS, Intel XPU) cannot be read directly by
        # liblsi4's HIP/HSA DMA-BUF path; stage them onto contiguous host CPU memory cleanly.
        if t.device.type != "cpu" and not is_rocm_hip_tensor(t):
            tc = t.detach().to("cpu").contiguous()
        else:
            tc = t if t.is_contiguous() else t.contiguous()
        keep_refs.append(tc)
        aux_devices_cuda.add(is_rocm_hip_tensor(tc))
        return int(tc.data_ptr())

    ws_inv = getattr(module, "weight_scale_inv", None)
    ws = getattr(module, "weight_scale", None)
    scales = getattr(module, "scales", None)
    ws2 = getattr(module, "_cached_ws2_f32", None)
    if ws2 is None:
        ws2 = getattr(module, "weight_scale_2", None)
    inv_wgs = getattr(module, "_cached_inv_wgs", None)
    qz = getattr(module, "qzeros", None)
    gidx = getattr(module, "g_idx", None)
    in_sc = getattr(module, "_cached_in_sc_f32", None)
    if in_sc is None:
        in_sc = getattr(module, "input_scale", None)
    inv_ings = getattr(module, "_cached_inv_ings", None)
    k_sc = getattr(module, "_cached_k_sc_f32", None)
    if k_sc is None:
        k_sc = getattr(module, "k_scale", None)
    v_sc = getattr(module, "_cached_v_sc_f32", None)
    if v_sc is None:
        v_sc = getattr(module, "v_scale", None)

    if ws_inv is not None:
        present = True
        aux.weight_scale_ptr = _ptr(ws_inv)
        aux.scale_dtype = torch_dtype_to_code(ws_inv.dtype)
        aux.scale_kind = SCALE_KIND_BLOCK2D_INV
        aux.scale_rows = int(ws_inv.shape[0]) if ws_inv.ndim >= 1 else 1
        aux.scale_cols = int(ws_inv.shape[1]) if ws_inv.ndim >= 2 else 1
        if weight_block_size and len(weight_block_size) == 2:
            aux.scale_inv_block_n = int(weight_block_size[0])
            aux.scale_inv_block_k = int(weight_block_size[1])
        else:
            aux.scale_inv_block_n = _infer_group_size(out_features, aux.scale_rows)
            aux.scale_inv_block_k = _infer_group_size(in_features, aux.scale_cols)
    elif ws is not None:
        present = True
        aux.weight_scale_ptr = _ptr(ws)
        aux.scale_dtype = torch_dtype_to_code(ws.dtype)
        if ws.numel() == 1:
            aux.scale_kind = SCALE_KIND_SCALAR
            aux.scale_rows = 1
            aux.scale_cols = 1
        elif ws.ndim == 2 and ws.shape[0] == out_features and ws.shape[1] * 16 == in_features:
            aux.scale_kind = SCALE_KIND_PER_BLK16
            aux.scale_rows = int(ws.shape[0])
            aux.scale_cols = int(ws.shape[1])
            aux.group_size = 16
        else:
            aux.scale_kind = SCALE_KIND_PER_ROW
            aux.scale_rows = int(ws.shape[0]) if ws.ndim >= 1 else out_features
            aux.scale_cols = int(ws.shape[1]) if ws.ndim >= 2 else 1
    elif scales is not None:
        present = True
        aux.weight_scale_ptr = _ptr(scales)
        aux.scale_dtype = torch_dtype_to_code(scales.dtype)
        aux.scale_kind = SCALE_KIND_GROUP_WISE
        aux.scale_rows = int(scales.shape[0]) if scales.ndim >= 1 else 1
        aux.scale_cols = int(scales.shape[1]) if scales.ndim >= 2 else 1
        n_groups = (
            aux.scale_rows
            if (
                (aux.scale_cols == out_features and aux.scale_rows != out_features)
                or (qz is not None and qz.dtype in (torch.int32, torch.uint32))
            )
            else aux.scale_cols
        )
        aux.group_size = _infer_group_size(in_features, n_groups)

    if ws2 is not None:
        present = True
        aux.weight_scale_2_ptr = _ptr(ws2)
    elif inv_wgs is not None:
        present = True
        aux.weight_scale_2_ptr = _ptr(inv_wgs)
    if qz is not None:
        present = True
        aux.qzeros_ptr = _ptr(qz)
        aux.zero_dtype = torch_dtype_to_code(qz.dtype)
    if gidx is not None:
        present = True
        aux.g_idx_ptr = _ptr(gidx)
    if in_sc is not None:
        present = True
        aux.input_scale_ptr = _ptr(in_sc)
    elif inv_ings is not None:
        present = True
        aux.input_scale_ptr = _ptr(inv_ings)
    if k_sc is not None:
        present = True
        aux.k_scale_ptr = _ptr(k_sc)
    if v_sc is not None:
        present = True
        aux.v_scale_ptr = _ptr(v_sc)
    if bias_tensor is not None:
        present = True
        aux.bias_ptr = _ptr(bias_tensor)
        aux.bias_dtype = torch_dtype_to_code(bias_tensor.dtype)

    if not present:
        return None, keep_refs

    # Always stamp explicit device or host residency when all companion pointers share one memory
    # space so Rust `classify_aux_ptr_safe` resolves pointers in O(1) with zero `hipPointerGetAttributes` calls.
    if len(aux_devices_cuda) == 1:
        only_cuda = next(iter(aux_devices_cuda))
        aux.aux_mem_flags = AUX_MEM_HIP_DEVICE if only_cuda else AUX_MEM_HOST
    else:
        aux.aux_mem_flags = AUX_MEM_INHERIT
    return aux, keep_refs


def build_aux_struct_from_mapping(
    tensors: dict[str, torch.Tensor],
    out_features: int,
    in_features: int,
    planes_is_cuda: bool,
    bias_tensor: torch.Tensor | None = None,
    weight_block_size: tuple[int, int] | list[int] | None = None,
) -> tuple[Lsi4AuxTensors | None, list[torch.Tensor]]:
    """
    Build `Lsi4AuxTensors` directly from an unwrapped tensor dictionary (used during load-time
    `dequantize=True` weight conversion when no persistent `Lsi4Linear` module exists).

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4Dequantize.convert`
    Calls:
      - `build_aux_struct`
    """
    holder = nn.Module()
    for comp_key in COMPANION_ATTRS:
        if comp_key in tensors:
            holder.register_buffer(comp_key, tensors[comp_key].contiguous())
    return build_aux_struct(
        holder,
        out_features=out_features,
        in_features=in_features,
        planes_is_cuda=planes_is_cuda,
        bias_tensor=bias_tensor,
        weight_block_size=weight_block_size,
    )


def resolve_exec_placement(
    input_tensor: torch.Tensor,
    planes_tensor: torch.Tensor,
) -> tuple[int, int, int, bool, bool]:
    """
    Determine `(mem_flags, stream_ptr, device_id, input_is_cuda, planes_is_cuda)` from the runtime
    device residency of `input_tensor` (activations or token indices) and `planes_tensor` (`lsi4_planes`).

    When both reside on GPU, selects `MEM_FLAG_HIP_DATA_HOST_DESC` with PyTorch's active stream on
    `input_tensor.device`; when both reside on host CPU, selects `MEM_FLAG_ALL_HOST` with stream `0`;
    when mixed (hybrid host-to-GPU offload), selects `MEM_FLAG_AUTO` on the active GPU stream.

    Used by:
      - `integrations/lsi4_hf/linear.py:Lsi4Linear.forward`
      - `integrations/lsi4_hf/embedding.py:Lsi4Embedding.forward`
      - `integrations/lsi4_vllm/linear_method.py:Lsi4VllmLinearMethod.apply`
      - `integrations/lsi4_vllm/moe_method.py:Lsi4VllmMoeMethod.apply`
    Calls:
      - `integrations/lsi4_hf/abi.py:current_hip_stream`
    """
    planes_cuda = is_rocm_hip_tensor(planes_tensor)
    input_cuda = is_rocm_hip_tensor(input_tensor)
    if input_cuda and planes_cuda:
        mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC
        stream_ptr = current_hip_stream(input_tensor.device)
    elif not input_cuda and not planes_cuda:
        mem_flags = MEM_FLAG_ALL_HOST
        stream_ptr = 0
    else:
        mem_flags = MEM_FLAG_AUTO
        stream_ptr = current_hip_stream(input_tensor.device if input_cuda else planes_tensor.device)

    device_id = (
        (input_tensor.device.index or 0)
        if input_cuda
        else ((planes_tensor.device.index or 0) if planes_cuda else 0)
    )
    return mem_flags, stream_ptr, int(device_id), input_cuda, planes_cuda


__all__ = [
    "CACHED_COMPANION_BUFFERS",
    "COMPANION_ATTRS",
    "_ensure_precomputed_companions",
    "build_aux_struct",
    "build_aux_struct_from_mapping",
    "clear_cached_companions",
    "ensure_precomputed_companions",
    "resolve_exec_placement",
]
