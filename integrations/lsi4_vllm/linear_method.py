# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
`vLLM` zero-decompression linear execution method (`Lsi4VllmLinearMethod`) dispatching
compressed `<prefix>.lsi4_desc` + `<prefix>.lsi4_planes` parameters directly through `liblsi4.so`.

Chronological lifecycle execution order in this module:
  1. `_raw_destroy_linear_plan` and `_destroy_vllm_plan`: cycle-free `weakref.finalize` and explicit
     teardown helpers releasing native `Lsi4LinearPlan` handles via `lsi4_linear_plan_destroy`.
  2. `Lsi4VllmLinearMethod.__init__`: records `quant_config` and whether the projection is `lm_head`.
  3. `Lsi4VllmLinearMethod.create_weights`: registers non-trainable `uint8` `lsi4_desc` (`64` bytes)
     and `lsi4_planes` parameters plus plan/auxiliary cache slots on `layer`.
  4. `Lsi4VllmLinearMethod._compile_gpu_plan`: binds a reusable `Lsi4LinearPlan` (`MEM_FLAG_HIP_DATA_HOST_DESC`)
     for either standard linear layers or Two-Plane Exact-Funnel (`lm_head`) layers and attaches an
     idempotent `weakref.finalize` destructor.
  5. `Lsi4VllmLinearMethod.process_weights_after_loading`: decodes `TensorRuntimeDesc` on host CPU,
     makes `lsi4_planes` contiguous once, prepares companion scales, and pre-compiles `Lsi4LinearPlan`
     immediately when weights already reside on GPU.
  6. `Lsi4VllmLinearMethod.apply`: dispatches cached `lsi4_exec_linear_plan` /
     `lsi4_exec_lm_head_funnel_plan` on GPU with zero per-token `planes.contiguous()` copies, zero
     `build_aux_struct` calls, and zero host synchronizations, or caches `Lsi4AuxTensors` once for
     host/hybrid fallback (`lsi4_exec_lm_head_funnel_desc` / `lsi4_exec_linear_desc`).

Used by:
  - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig.get_quant_method`
  - `integrations/lsi4_vllm/__init__.py` (public re-export)
  - `integrations/lsi4_vllm/test_vllm_plugin.py`
Calls:
  - `integrations/lsi4_hf/abi.py` (`DESC_FLAG_HAS_SIMHASH_FUNNEL`, `LSI4_DESC_MAGIC_V3`,
    `MEM_FLAG_HIP_DATA_HOST_DESC`, `ROLE_EMBED_OR_TIED_LM_HEAD`, `desc_from_tensor`,
    `get_runtime_context`, `linear_desc_exec`, `linear_plan_create`, `linear_plan_destroy`,
    `linear_plan_exec`, `query_v3_plane_b_split`, `torch_dtype_to_code`)
  - `integrations/lsi4_hf/companion_tensors.py` (`build_aux_struct`, `clear_cached_companions`,
    `ensure_precomputed_companions`, `resolve_exec_placement`)
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

import torch

from lsi4_hf.abi import (
    ACCURACY_OUTPUT_REFERRED,
    ACCURACY_STRICT_BITWISE,
    DESC_FLAG_HAS_SIMHASH_FUNNEL,
    LSI4_DESC_MAGIC_V3,
    MEM_FLAG_HIP_DATA_HOST_DESC,
    ROLE_EMBED_OR_TIED_LM_HEAD,
    ROLE_MOE_ROUTER_GATE,
    TensorRuntimeDesc,
    current_hip_stream,
    desc_from_tensor,
    get_runtime_context,
    is_rocm_hip_tensor,
    linear_desc_exec,
    linear_plan_create,
    linear_plan_destroy,
    linear_plan_exec,
    query_v3_plane_b_split,
    torch_dtype_to_code,
)
from lsi4_hf.companion_tensors import (
    build_aux_struct,
    clear_cached_companions,
    ensure_precomputed_companions,
    resolve_exec_placement,
)

from .shims import _VllmLinearMethodBase

if TYPE_CHECKING:
    from .config import Lsi4VllmConfig


def _raw_destroy_linear_plan(lib: Any, plan_ptr: int) -> None:
    """
    Free a native `Lsi4LinearPlan` handle via `linear_plan_destroy` without retaining any reference
    to the owning PyTorch `nn.Module` (preventing reference cycles during garbage collection).

    Used by:
      - `weakref.finalize` registered in `Lsi4VllmLinearMethod._compile_gpu_plan`
      - `_destroy_vllm_plan`
    Calls:
      - `integrations/lsi4_hf/abi.py:linear_plan_destroy`
    """
    linear_plan_destroy(plan_ptr, lib=lib)


def _destroy_vllm_plan(layer: torch.nn.Module) -> None:
    """
    Idempotently destroy any compiled `Lsi4LinearPlan` attached to `layer` and reset all GPU
    fast-path and host/hybrid fallback `Lsi4AuxTensors` caches on `layer`.

    Used by:
      - `Lsi4VllmLinearMethod.process_weights_after_loading`, `_compile_gpu_plan`, and `apply`
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
    Calls:
      - `weakref.finalize.__call__` -> `_raw_destroy_linear_plan`
    """
    layer._lsi4_fallback_aux_key = None
    layer._lsi4_fallback_lib = None
    layer._lsi4_fallback_ctx = None
    layer._lsi4_cached_aux = None
    layer._lsi4_cached_aux_refs = []

    fin = getattr(layer, "_lsi4_plan_finalizer", None)
    ptr = getattr(layer, "_lsi4_plan_ptr", 0)
    lib = getattr(layer, "_lsi4_cached_lib", None)
    layer._lsi4_plan_finalizer = None
    layer._lsi4_plan_ptr = 0
    layer._lsi4_plan_key = None
    layer._lsi4_plan_is_funnel = False
    layer._lsi4_plan_keep_refs = []
    layer._lsi4_fast_exec_fn = None
    layer._lsi4_fast_planes_ptr = 0
    layer._lsi4_fast_bias_ptr = 0
    layer._lsi4_fast_dev_idx = -1
    if fin is not None:
        try:
            fin()
        except Exception:
            pass
    elif ptr:
        _raw_destroy_linear_plan(lib, ptr)


class Lsi4VllmLinearMethod(_VllmLinearMethodBase):
    """
    `vLLM` `LinearMethodBase` implementation executing compressed `uint8` `lsi4_desc` and
    `lsi4_planes` tensors directly on GPU Matrix Cores or CPU via precompiled `Lsi4LinearPlan`
    handles in `liblsi4.so`.

    Used by:
      - `Lsi4VllmConfig.get_quant_method` and `test_vllm_plugin.py`.
    Calls:
      - `_destroy_vllm_plan`, `desc_from_tensor`, `get_runtime_context`, `torch_dtype_to_code`
      - `ensure_precomputed_companions`, `clear_cached_companions`, `build_aux_struct`,
        `resolve_exec_placement` (`lsi4_hf.companion_tensors`)
      - `liblsi4.so` (`lsi4_linear_plan_create`, `lsi4_exec_linear_plan`,
        `lsi4_exec_lm_head_funnel_plan`, `lsi4_exec_lm_head_funnel_desc`, `lsi4_exec_linear_desc`)
    """

    def __init__(
        self,
        quant_config: "Lsi4VllmConfig",
        is_lm_head: bool = False,
        is_router_gate: bool = False,
    ) -> None:
        """
        Validate lossless `quant_config.accuracy_mode_code` (`0` or `1`) and record `is_lm_head`
        and `is_router_gate` routing flags.

        Used by:
          - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig.get_quant_method`
        Calls:
          - Validates `quant_config.accuracy_mode_code` (`0` external calls).
        """
        if int(quant_config.accuracy_mode_code) not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
            raise ValueError(
                f"Lsi4VllmLinearMethod requires lossless accuracy_mode_code in (0, 1), got {quant_config.accuracy_mode_code}"
            )
        self.quant_config = quant_config
        self.is_lm_head = bool(is_lm_head)
        self.is_router_gate = bool(is_router_gate)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        """
        Register `64`-byte `lsi4_desc` and `planes_byte_len`-byte `lsi4_planes` `uint8` parameters
        plus compiled-plan cache attributes on `layer` prior to checkpoint tensor loading.

        Used by:
          - `vLLM` linear layer construction and `test_vllm_plugin.py`.
        Calls:
          - `torch.nn.Parameter`, `torch.nn.Module.register_parameter`
        """
        out_features = sum(output_partition_sizes)
        layer.in_features = int(input_size_per_partition)
        layer.out_features = int(out_features)
        planes_len = int(extra_weight_attrs.get("planes_byte_len", 0))

        desc_param = torch.nn.Parameter(torch.empty(64, dtype=torch.uint8), requires_grad=False)
        planes_param = torch.nn.Parameter(torch.empty(max(0, planes_len), dtype=torch.uint8), requires_grad=False)
        for k, v in extra_weight_attrs.items():
            if k != "planes_byte_len":
                setattr(desc_param, k, v)
                setattr(planes_param, k, v)
        layer.register_parameter("lsi4_desc", desc_param)
        layer.register_parameter("lsi4_planes", planes_param)
        layer._lsi4_host_desc = None
        layer._lsi4_desc_is_funnel = False
        layer._lsi4_plan_ptr = 0
        layer._lsi4_plan_key = None
        layer._lsi4_plan_is_funnel = False
        layer._lsi4_plan_keep_refs = []
        layer._lsi4_cached_lib = None
        layer._lsi4_cached_ctx = None
        layer._lsi4_fast_exec_fn = None
        layer._lsi4_fast_planes_ptr = 0
        layer._lsi4_fast_bias_ptr = 0
        layer._lsi4_fast_dev_idx = -1
        layer._lsi4_plan_finalizer = None
        layer._lsi4_fallback_aux_key = None
        layer._lsi4_fallback_lib = None
        layer._lsi4_fallback_ctx = None
        layer._lsi4_cached_aux = None
        layer._lsi4_cached_aux_refs = []
        layer._lsi4_plane_b_host = None
        layer._lsi4_plane_b_base_off = 0

    def _compile_gpu_plan(
        self,
        layer: torch.nn.Module,
        host_desc: TensorRuntimeDesc,
        planes: torch.Tensor,
        bias_c: torch.Tensor | None,
        device_id: int,
        want_funnel: bool,
    ) -> None:
        """
        Compile and cache a zero-allocation `Lsi4LinearPlan` (`MEM_FLAG_HIP_DATA_HOST_DESC`) on
        `layer` for either standard linear projection or Two-Plane `ExactFunnel` (`lm_head`)
        execution (supporting split host `Plane-B` tails), registering an idempotent
        `weakref.finalize` cleanup callback.

        Used by:
          - `process_weights_after_loading` (when weights are already on GPU) and `apply`.
        Calls:
          - `_destroy_vllm_plan`, `ensure_precomputed_companions`, `get_runtime_context`,
            `build_aux_struct`, `linear_plan_create`, and `weakref.finalize`.
        """
        bias_ptr = int(bias_c.data_ptr()) if bias_c is not None else 0
        sibling_tag = 0 if want_funnel else int(getattr(layer, "sibling_tag", 0))
        plane_b_host = getattr(layer, "_lsi4_plane_b_host", None)
        plane_b_ptr = int(plane_b_host.data_ptr()) if plane_b_host is not None else 0
        plan_key = (
            device_id,
            int(planes.data_ptr()),
            int(planes.numel()),
            plane_b_ptr,
            bias_ptr,
            sibling_tag,
            want_funnel,
        )
        if getattr(layer, "_lsi4_plan_ptr", 0) != 0 and getattr(layer, "_lsi4_plan_key", None) == plan_key:
            return

        _destroy_vllm_plan(layer)
        ensure_precomputed_companions(layer, force=True)
        lib, ctx = get_runtime_context(
            disabled_dtypes_mask=self.quant_config.disabled_dtypes_mask,
            backend_pref=self.quant_config.backend_pref,
            accuracy_mode=self.quant_config.accuracy_mode_code,
            device_id=device_id,
            vram_max=self.quant_config.vram_max,
            mem_max=getattr(self.quant_config, "max_memory", self.quant_config.mem_max),
        )
        aux, keep_refs = build_aux_struct(
            layer,
            int(host_desc.m_rows),
            int(host_desc.k_cols),
            True,
            bias_tensor=bias_c,
        )
        if plane_b_host is not None and not plane_b_host.is_contiguous():
            plane_b_host = plane_b_host.contiguous()
            layer._lsi4_plane_b_host = plane_b_host
        ptr_int = linear_plan_create(
            ctx=ctx,
            desc=host_desc,
            planes_ptr=int(planes.data_ptr()),
            planes_len=int(planes.numel()),
            aux_opt=aux,
            mem_flags=MEM_FLAG_HIP_DATA_HOST_DESC,
            sibling_tag=sibling_tag,
            plane_b_host=plane_b_host,
            plane_b_base_off=int(getattr(layer, "_lsi4_plane_b_base_off", planes.numel())),
            keep_refs=keep_refs,
            lib=lib,
        )
        if ptr_int:
            layer._lsi4_plan_ptr = ptr_int
            layer._lsi4_plan_key = plan_key
            layer._lsi4_plan_is_funnel = want_funnel
            layer._lsi4_plan_keep_refs = keep_refs
            layer._lsi4_cached_lib = lib
            layer._lsi4_cached_ctx = ctx
            layer._lsi4_fast_exec_fn = (
                lib.lib.lsi4_exec_lm_head_funnel_plan
                if want_funnel
                else lib.lib.lsi4_exec_linear_plan
            )
            layer._lsi4_fast_planes_ptr = int(planes.data_ptr())
            layer._lsi4_fast_bias_ptr = bias_ptr
            layer._lsi4_fast_dev_idx = device_id
            layer._lsi4_plan_finalizer = weakref.finalize(layer, _raw_destroy_linear_plan, lib, ptr_int)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """
        Decode `layer.lsi4_desc` into a cached host `TensorRuntimeDesc`, ensure `layer.lsi4_planes`
        and companion scales are contiguous once weight loading completes, optionally split physical-tail
        `Plane-B` on host when `layer._lsi4_split_plane_b` is set, and pre-compile `Lsi4LinearPlan`
        immediately when `layer.lsi4_planes` already resides in GPU memory.

        Used by:
          - `vLLM` post-load hook and `test_vllm_plugin.py`.
        Calls:
          - `_destroy_vllm_plan`, `desc_from_tensor`, `query_v3_plane_b_split`,
            `ensure_precomputed_companions`, `_compile_gpu_plan`
        """
        _destroy_vllm_plan(layer)
        layer._lsi4_plane_b_host = None
        layer._lsi4_plane_b_base_off = 0
        host_desc: TensorRuntimeDesc | None = None
        if hasattr(layer, "lsi4_desc") and layer.lsi4_desc is not None and layer.lsi4_desc.numel() == 64:
            host_desc = desc_from_tensor(layer.lsi4_desc)
            layer._lsi4_host_desc = host_desc
            layer._lsi4_desc_is_funnel = bool(
                (not self.is_router_gate)
                and (int(host_desc.role) != ROLE_MOE_ROUTER_GATE)
                and (
                    ((host_desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL) != 0)
                    or (host_desc.role == ROLE_EMBED_OR_TIED_LM_HEAD)
                )
            )
            layer.in_features = int(host_desc.k_cols)
            layer.out_features = int(host_desc.m_rows)
        if hasattr(layer, "lsi4_planes") and layer.lsi4_planes is not None:
            if not layer.lsi4_planes.is_contiguous():
                layer.lsi4_planes.data = layer.lsi4_planes.data.contiguous()
        want_funnel = bool(
            (not self.is_router_gate)
            and (self.is_lm_head or getattr(layer, "_lsi4_desc_is_funnel", False))
        )
        planes = getattr(layer, "lsi4_planes", None)
        if (
            want_funnel
            and bool(getattr(layer, "_lsi4_split_plane_b", False))
            and host_desc is not None
            and isinstance(planes, torch.Tensor)
            and not planes.is_cuda
            and planes.numel() > 0
        ):
            lib, ctx = get_runtime_context(
                disabled_dtypes_mask=self.quant_config.disabled_dtypes_mask,
                backend_pref=self.quant_config.backend_pref,
                accuracy_mode=self.quant_config.accuracy_mode_code,
                device_id=0,
                vram_max=self.quant_config.vram_max,
                mem_max=getattr(self.quant_config, "max_memory", self.quant_config.mem_max),
            )
            planes_head, pb_host, pb_off = query_v3_plane_b_split(
                ctx, host_desc, planes.view(torch.uint8), lib=lib
            )
            if pb_host is not None:
                layer._lsi4_plane_b_host = pb_host
                layer._lsi4_plane_b_base_off = pb_off
                layer.lsi4_planes = torch.nn.Parameter(planes_head, requires_grad=False)
                planes = layer.lsi4_planes
        ensure_precomputed_companions(layer, force=True)

        if host_desc is not None and isinstance(planes, torch.Tensor) and is_rocm_hip_tensor(planes) and planes.numel() > 0:
            layer_bias = getattr(layer, "bias", None)
            bias_c: torch.Tensor | None = None
            if isinstance(layer_bias, torch.Tensor) and is_rocm_hip_tensor(layer_bias):
                if not layer_bias.is_contiguous():
                    layer_bias.data = layer_bias.data.contiguous()
                bias_c = layer_bias
            self._compile_gpu_plan(
                layer,
                host_desc,
                planes,
                bias_c,
                int(planes.device.index or 0),
                want_funnel,
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Execute compressed linear projection `y = x @ W^T + bias` (or Two-Plane Exact-Funnel output
        head projection when `is_lm_head` is set) directly via `liblsi4.so`.

        Fast path: dispatches precompiled `lsi4_exec_linear_plan` or `lsi4_exec_lm_head_funnel_plan`
        on PyTorch's active GPU stream with zero per-token `planes.contiguous()` copies, zero
        `build_aux_struct` calls, and zero host synchronizations.

        Used by:
          - `vLLM` linear `forward` pass and `test_vllm_plugin.py`.
        Calls:
          - `_compile_gpu_plan`, `_destroy_vllm_plan`, `clear_cached_companions`,
            `desc_from_tensor`, `torch_dtype_to_code`, `get_runtime_context`,
            `resolve_exec_placement`, `build_aux_struct`, and `liblsi4.so` plan/descriptor executors.
        """
        planes = getattr(layer, "lsi4_planes", None)
        plan_ptr = getattr(layer, "_lsi4_plan_ptr", 0)
        if plan_ptr != 0 and is_rocm_hip_tensor(x) and planes is not None and is_rocm_hip_tensor(planes):
            cur_bias_ptr = (
                0
                if bias is None
                else (int(bias.data_ptr()) if bias.is_contiguous() else -1)
            )
            want_funnel_fast = bool(
                (not self.is_router_gate)
                and (self.is_lm_head or getattr(layer, "_lsi4_desc_is_funnel", False))
            )
            if (
                want_funnel_fast == getattr(layer, "_lsi4_plan_is_funnel", False)
                and planes.data_ptr() == getattr(layer, "_lsi4_fast_planes_ptr", 0)
                and cur_bias_ptr == getattr(layer, "_lsi4_fast_bias_ptr", -1)
            ):
                orig_shape = x.shape
                in_f = int(layer.in_features)
                out_f = int(layer.out_features)
                if (
                    len(orig_shape) >= 1
                    and orig_shape[-1] == in_f
                    and (x.device.index or 0) == getattr(layer, "_lsi4_fast_dev_idx", -1)
                ):
                    x_c = x if x.is_contiguous() else x.reshape(-1, in_f).contiguous()
                    n_tokens = x_c.numel() // in_f
                    if n_tokens == 0:
                        return torch.empty((*orig_shape[:-1], out_f), dtype=x_c.dtype, device=x_c.device)
                    act_code = torch_dtype_to_code(x_c.dtype)
                    y = torch.empty((*orig_shape[:-1], out_f), dtype=x_c.dtype, device=x_c.device)
                    stream_ptr = current_hip_stream(x_c.device)
                    linear_plan_exec(
                        layer._lsi4_cached_ctx,
                        plan_ptr,
                        x_c.data_ptr(),
                        y.data_ptr(),
                        act_code,
                        act_code,
                        n_tokens,
                        stream_ptr,
                        bool(layer._lsi4_plan_is_funnel),
                        layer._lsi4_fast_exec_fn,
                        layer._lsi4_cached_lib,
                    )
                    return y

        desc_t = getattr(layer, "lsi4_desc", None)
        if (planes is None or desc_t is None or planes.numel() == 0) and self.is_router_gate:
            router_w = getattr(layer, "weight", None)
            if isinstance(router_w, torch.Tensor) and router_w.ndim == 2 and router_w.is_floating_point():
                eff_bias = bias if bias is not None else getattr(layer, "bias", None)
                return torch.nn.functional.linear(x, router_w, eff_bias)
        if planes is None or desc_t is None:
            raise RuntimeError("Lsi4VllmLinearMethod missing lsi4_desc/lsi4_planes; dense fallback forbidden.")

        host_desc = getattr(layer, "_lsi4_host_desc", None)
        if host_desc is None:
            host_desc = desc_from_tensor(desc_t)
            layer._lsi4_host_desc = host_desc
        if host_desc.magic_ver != LSI4_DESC_MAGIC_V3:
            raise RuntimeError("Lsi4VllmLinearMethod invalid TensorRuntimeDesc magic.")
        if int(host_desc.accuracy_mode) not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
            raise ValueError(f"Non-lossless TensorRuntimeDesc.accuracy_mode {int(host_desc.accuracy_mode)} is forbidden.")
        desc_is_funnel = bool(
            (not self.is_router_gate)
            and (int(host_desc.role) != ROLE_MOE_ROUTER_GATE)
            and (
                ((host_desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL) != 0)
                or (host_desc.role == ROLE_EMBED_OR_TIED_LM_HEAD)
            )
        )
        layer._lsi4_desc_is_funnel = desc_is_funnel

        in_features = int(host_desc.k_cols)
        out_features = int(host_desc.m_rows)
        layer.in_features = in_features
        layer.out_features = out_features
        orig_shape = x.shape
        if len(orig_shape) == 0 or orig_shape[-1] != in_features:
            raise ValueError(
                f"Lsi4VllmLinearMethod: expected last dim {in_features}, got {tuple(orig_shape)}"
            )

        x_2d = x.reshape(-1, in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        n_tokens = int(x_2d.shape[0])
        if n_tokens == 0:
            return torch.empty((*orig_shape[:-1], out_features), dtype=x_2d.dtype, device=x_2d.device)

        if not planes.is_contiguous():
            planes.data = planes.data.contiguous()
        bias_c = bias if (bias is None or bias.is_contiguous()) else bias.contiguous()
        bias_ptr = int(bias_c.data_ptr()) if bias_c is not None else 0

        y_2d = torch.empty((n_tokens, out_features), dtype=x_2d.dtype, device=x_2d.device)
        act_code = torch_dtype_to_code(x_2d.dtype)

        mem_flags, stream_ptr, device_id, x_cuda, planes_cuda = resolve_exec_placement(x_2d, planes)
        want_funnel = bool((not self.is_router_gate) and (self.is_lm_head or desc_is_funnel))

        if x_cuda and planes_cuda:
            self._compile_gpu_plan(layer, host_desc, planes, bias_c, device_id, want_funnel)
            plan_ptr = getattr(layer, "_lsi4_plan_ptr", 0)
            if plan_ptr != 0:
                linear_plan_exec(
                    layer._lsi4_cached_ctx,
                    plan_ptr,
                    x_2d.data_ptr(),
                    y_2d.data_ptr(),
                    act_code,
                    act_code,
                    n_tokens,
                    stream_ptr,
                    bool(layer._lsi4_plan_is_funnel),
                    layer._lsi4_fast_exec_fn,
                    layer._lsi4_cached_lib,
                )
                return y_2d.view(*orig_shape[:-1], out_features)

        if not planes_cuda and getattr(layer, "_lsi4_plan_ptr", 0) != 0:
            _destroy_vllm_plan(layer)
            clear_cached_companions(layer)

        plane_b_host = getattr(layer, "_lsi4_plane_b_host", None)
        if plane_b_host is not None:
            planes = torch.cat([planes.detach().cpu(), plane_b_host], dim=0).contiguous()
            planes_cuda = False
            mem_flags, stream_ptr, device_id, x_cuda, planes_cuda = resolve_exec_placement(x_2d, planes)

        orig_x_device = x_2d.device
        stage_x_host = orig_x_device.type != "cpu" and not x_cuda
        if planes.device.type != "cpu" and not planes_cuda:
            planes = planes.detach().to("cpu").contiguous()
        if stage_x_host:
            x_exec = x_2d.detach().to("cpu").contiguous()
            y_exec = torch.empty((n_tokens, out_features), dtype=x_exec.dtype, device="cpu")
        else:
            x_exec = x_2d
            y_exec = y_2d

        fallback_key = (device_id, planes_cuda, int(planes.data_ptr()), int(planes.numel()), bias_ptr)
        if (
            getattr(layer, "_lsi4_fallback_aux_key", None) != fallback_key
            or getattr(layer, "_lsi4_fallback_lib", None) is None
            or getattr(layer, "_lsi4_fallback_ctx", None) is None
        ):
            ensure_precomputed_companions(layer, force=True)
            lib, ctx = get_runtime_context(
                disabled_dtypes_mask=self.quant_config.disabled_dtypes_mask,
                backend_pref=self.quant_config.backend_pref,
                accuracy_mode=self.quant_config.accuracy_mode_code,
                device_id=device_id,
                vram_max=self.quant_config.vram_max,
                mem_max=getattr(self.quant_config, "max_memory", self.quant_config.mem_max),
            )
            aux, keep_refs = build_aux_struct(
                layer,
                out_features,
                in_features,
                planes_cuda,
                bias_tensor=bias_c,
            )
            layer._lsi4_fallback_lib = lib
            layer._lsi4_fallback_ctx = ctx
            layer._lsi4_cached_aux = aux
            layer._lsi4_cached_aux_refs = keep_refs
            layer._lsi4_fallback_aux_key = fallback_key

        linear_desc_exec(
            ctx=layer._lsi4_fallback_ctx,
            desc=host_desc,
            planes_ptr=int(planes.data_ptr()),
            planes_len=int(planes.numel()),
            aux_opt=getattr(layer, "_lsi4_cached_aux", None),
            x_ptr=int(x_exec.data_ptr()),
            y_ptr=int(y_exec.data_ptr()),
            act_dtype=act_code,
            out_dtype=act_code,
            n_tokens=n_tokens,
            mem_flags=mem_flags,
            hip_stream=stream_ptr,
            is_funnel=want_funnel,
            lib=layer._lsi4_fallback_lib,
        )
        y_final = y_exec.to(orig_x_device) if stage_x_host else y_exec
        return y_final.view(*orig_shape[:-1], out_features)


__all__ = ["Lsi4VllmLinearMethod", "_destroy_vllm_plan"]
