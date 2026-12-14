# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Zero-decompression PyTorch linear projection module (`Lsi4Linear`) backed by compressed
`uint8` `lsi4_desc` + `lsi4_planes` buffers and live `liblsi4.so` Matrix-Core execution.

Chronological lifecycle execution order inside `Lsi4Linear`:
  1. `__init__`: allocates placeholder `uint8` `lsi4_desc` / `lsi4_planes` buffers (or `None`
     placeholders when tied to input embeddings) during pre-load model skeleton construction.
  2. `set_lsi4_payload`: attaches loaded `64`-byte `lsi4_desc`, compressed `lsi4_planes`, and
     companion scale/zero-point buffers during `.safetensors` deserialization.
  3. `_apply`: invalidates stale compiled GPU execution plans and refreshes pre-inverted global
     scales whenever `.to(device)` moves the module across CPU and GPU memory.
  4. `_get_host_desc`: decodes and caches the `64`-byte `TensorRuntimeDesc` header on host CPU.
  5. `forward`: executes the fast cached `lsi4_exec_linear_plan` or `lsi4_exec_lm_head_funnel_plan`
     path on GPU, compiles and caches `lsi4_linear_plan_create` on first GPU call across both
     standard linear layers and Two-Plane Exact-Funnel (`lm_head`) layers, or dispatches host and
     hybrid calls via cached `Lsi4AuxTensors` descriptors (`lsi4_exec_lm_head_funnel_desc` /
     `lsi4_exec_linear_desc`) with zero per-token companion reflection.
  6. `_destroy_plan` and `__del__`: release native `Lsi4LinearPlan` pointers and auxiliary caches
     cleanly upon device relocation, payload replacement, or garbage collection.

Used by:
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer`, `Lsi4Deserialize`)
  - `integrations/lsi4_hf/modules.py`, `integrations/lsi4_hf/__init__.py`, `integrations/bitlock/__init__.py`
  - `integrations/lsi4_hf/checkpoint_loader.py` (`audit_loaded_lsi4_model`)
  - `scripts/{run_checkpoint.py, verify_model_equivalence.py, verify_external_checkpoint.py}`
Calls:
  - `integrations/lsi4_hf/abi.py` (`DESC_FLAG_HAS_SIMHASH_FUNNEL`, `LSI4_DESC_MAGIC_V3`,
    `Lsi4AuxTensors`, `MEM_FLAG_HIP_DATA_HOST_DESC`, `ROLE_EMBED_OR_TIED_LM_HEAD`,
    `TensorRuntimeDesc`, `desc_from_tensor`, `get_runtime_context`, `linear_desc_exec`,
    `linear_plan_create`, `linear_plan_destroy`, `linear_plan_exec`,
    `query_v3_plane_b_split`, `torch_dtype_to_code`)
  - `integrations/lsi4_hf/companion_tensors.py` (`build_aux_struct`, `clear_cached_companions`,
    `ensure_precomputed_companions`, `resolve_exec_placement`)
"""

from __future__ import annotations

import ctypes
from typing import Any

import torch
import torch.nn as nn

from .abi import (
    DESC_FLAG_HAS_SIMHASH_FUNNEL,
    LSI4_DESC_MAGIC_V3,
    Lsi4AuxTensors,
    MEM_FLAG_HIP_DATA_HOST_DESC,
    ROLE_EMBED_OR_TIED_LM_HEAD,
    TORCH_TO_DTYPE_CODE,
    TensorRuntimeDesc,
    code_to_torch_dtype,
    current_hip_stream,
    desc_from_tensor,
    ensure_torch_custom_ops_registered,
    get_runtime_context,
    is_rocm_hip_tensor,
    linear_desc_exec,
    linear_plan_create,
    linear_plan_destroy,
    linear_plan_exec,
    query_v3_plane_b_split,
    torch_dtype_to_code,
)
from .companion_tensors import (
    build_aux_struct,
    clear_cached_companions,
    ensure_precomputed_companions,
    resolve_exec_placement,
)


class Lsi4Linear(nn.Module):
    """
    Compressed `uint8` zero-decompression linear layer executing pre-swizzled integer tiles
    directly through `liblsi4.so`.

    Never expands compressed weights into dense floating-point matrices in graphics-processor
    video memory (`self.weight` is absent) and never silently falls back to `torch.nn.functional.linear`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_before_weight_loading`,
        `Lsi4HfQuantizer._process_model_after_weight_loading`, `Lsi4Deserialize.convert`)
      - Re-exported as `lsi4_hf.Lsi4Linear`, `lsi4_hf.modules.Lsi4Linear`, and `bitlock.BitLockLinear`
    Calls:
      - `desc_from_tensor`, `get_runtime_context`, `torch_dtype_to_code` (`abi.py`)
      - `ensure_precomputed_companions`, `build_aux_struct`, `resolve_exec_placement` (`companion_tensors.py`)
      - `liblsi4.so` C-application-binary-interface linear and Exact-Funnel execution functions
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        planes_byte_len: int = 0,
        is_lm_head: bool = False,
        tied_to_embed: bool = False,
        runtime_opts: dict[str, Any] | None = None,
        weight_block_size: tuple[int, int] | list[int] | None = None,
        layer_name: str = "",
        bias_dtype: torch.dtype = torch.bfloat16,
        use_exact_funnel: bool = False,
    ) -> None:
        """
        Initialize placeholder `64`-byte `lsi4_desc` and `lsi4_planes` `uint8` buffers (or `None`
        buffers when `tied_to_embed=True`), optional `bias` parameter, and empty `Lsi4LinearPlan`
        fast-path caches prior to `.safetensors` payload binding.

        Used by:
          - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
          - Direct callers constructing `Lsi4Linear` / `BitLockLinear` instances.
        Calls:
          - `super().__init__`, `self.register_buffer`, `self.register_parameter`, `torch.empty`
        """
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.is_lm_head = bool(is_lm_head)
        self.tied_to_embed = bool(tied_to_embed)
        self.use_exact_funnel = bool(use_exact_funnel)
        self.runtime_opts = dict(runtime_opts or {})
        self.weight_block_size = weight_block_size
        self.layer_name = layer_name
        self.sibling_tag: int = 0

        if self.tied_to_embed:
            self.register_buffer("lsi4_desc", None)
            self.register_buffer("lsi4_planes", None)
        else:
            self.register_buffer("lsi4_desc", torch.empty(64, dtype=torch.uint8))
            self.register_buffer("lsi4_planes", torch.empty(max(0, int(planes_byte_len)), dtype=torch.uint8))

        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, dtype=bias_dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self._host_desc: TensorRuntimeDesc | None = None
        self._desc_is_funnel: bool = False
        self._plan_ptr: int = 0
        self._plan_key: tuple[Any, ...] | None = None
        self._plan_is_funnel: bool = False
        self._plan_keep_refs: list[torch.Tensor] = []
        self._cached_lib: Any = None
        self._cached_ctx: ctypes.c_void_p | None = None
        self._ctx_ptr_int: int = 0
        self._fast_exec_fn: Any = None
        self._fast_planes_ptr: int = 0
        self._fast_bias_ptr: int = 0
        self._fast_dev_idx: int = -1
        self._fallback_aux_key: tuple[Any, ...] | None = None
        self._fallback_lib: Any = None
        self._fallback_ctx: ctypes.c_void_p | None = None
        self._cached_aux: Lsi4AuxTensors | None = None
        self._cached_aux_refs: list[torch.Tensor] = []
        self._lsi4_plane_b_host: torch.Tensor | None = None
        self._lsi4_plane_b_base_off: int = 0

    def set_lsi4_payload(
        self,
        desc_tensor: torch.Tensor,
        planes_tensor: torch.Tensor,
        companions: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """
        Bind the `64`-byte `lsi4_desc` tensor, compressed `lsi4_planes` byte stream, and optional
        companion scale/zero-point tensors onto this module during weight loading.

        Used by:
          - `integrations/lsi4_hf/quantizer.py:Lsi4Deserialize.convert`
        Calls:
          - `_destroy_plan`, `desc_from_tensor`, `ensure_precomputed_companions`
        """
        self._destroy_plan()
        self._lsi4_plane_b_host = None
        self._lsi4_plane_b_base_off = 0
        host_desc = desc_from_tensor(desc_tensor)
        self._host_desc = host_desc
        self._desc_is_funnel = bool(
            ((host_desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL) != 0)
            or (host_desc.role == ROLE_EMBED_OR_TIED_LM_HEAD)
        )
        planes_u8 = planes_tensor.contiguous().view(torch.uint8)
        want_exact_funnel = bool(self.use_exact_funnel or self.is_lm_head or self._desc_is_funnel)
        if want_exact_funnel and planes_u8.device.type == "cpu" and planes_u8.numel() > 0:
            lib, ctx = get_runtime_context(
                disabled_dtypes_mask=int(self.runtime_opts.get("disabled_dtypes_mask", 0)),
                backend_pref=int(self.runtime_opts.get("backend_pref", 0)),
                accuracy_mode=int(self.runtime_opts.get("accuracy_mode", 1)),
                device_id=int(self.runtime_opts.get("device_id", 0)),
                vram_max=self.runtime_opts.get("vram_max"),
                mem_max=self.runtime_opts.get("max_memory") or self.runtime_opts.get("mem_max"),
            )
            planes_u8, self._lsi4_plane_b_host, self._lsi4_plane_b_base_off = query_v3_plane_b_split(
                ctx, host_desc, planes_u8, lib=lib
            )
        self.register_buffer("lsi4_desc", desc_tensor.contiguous().view(torch.uint8))
        self.register_buffer("lsi4_planes", planes_u8)
        if companions:
            for attr, val in companions.items():
                self.register_buffer(attr, val.contiguous())
        ensure_precomputed_companions(self, force=True)

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> "Lsi4Linear":
        """
        Invalidate any compiled device plan before PyTorch relocates buffers (`.to(...)` / `.cuda()`),
        then ensure companion scales remain contiguous and pre-inverted on the destination device.

        Used by:
          - `torch.nn.Module._apply` during `.to(...)`, `.cuda()`, or `.cpu()` transfers.
        Calls:
          - `_destroy_plan`, `clear_cached_companions`, `super()._apply`, `ensure_precomputed_companions`
        """
        self._destroy_plan()
        clear_cached_companions(self)
        res = super()._apply(fn, *args, **kwargs)
        ensure_precomputed_companions(self)
        return res

    def _get_host_desc(self) -> TensorRuntimeDesc:
        """
        Decode and cache the host-side `64`-byte `TensorRuntimeDesc` structure from `self.lsi4_desc`.

        Used by:
          - `forward` in this class.
        Calls:
          - `integrations/lsi4_hf/abi.py:desc_from_tensor`
        """
        if self._host_desc is None:
            if self.lsi4_desc is None or self.lsi4_desc.numel() != 64:
                raise RuntimeError(f"Lsi4Linear({self.layer_name}) missing 64B lsi4_desc; dense fallback forbidden.")
            self._host_desc = desc_from_tensor(self.lsi4_desc)
        if self._host_desc.magic_ver != LSI4_DESC_MAGIC_V3:
            raise RuntimeError(f"Lsi4Linear({self.layer_name}) invalid TensorRuntimeDesc magic.")
        self._desc_is_funnel = bool(
            ((self._host_desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL) != 0)
            or (self._host_desc.role == ROLE_EMBED_OR_TIED_LM_HEAD)
        )
        return self._host_desc

    def prebuild_gpu_plan(self, device: torch.device | str | None = None) -> bool:
        """
        Precompile this layer's GPU execution plan (and register `@torch.library.custom_op`
        wrappers) via one inference-mode dummy forward pass when resident on CUDA.

        Used by:
          - `integrations/lsi4_hf/modules.py:prebuild_all_lsi4_gpu_plans`
        Calls:
          - `ensure_torch_custom_ops_registered`, `code_to_torch_dtype`, `self.forward`
        """
        ensure_torch_custom_ops_registered()
        if self._plan_ptr != 0:
            return True
        p_buf = self._buffers.get("lsi4_planes")
        d_buf = self._buffers.get("lsi4_desc")
        if p_buf is None or d_buf is None or p_buf.numel() == 0 or p_buf.device.type == "meta":
            return False
        target_dev = torch.device(device) if device is not None else p_buf.device
        if target_dev.type != "cuda" or not is_rocm_hip_tensor(p_buf):
            return False
        hd = self._get_host_desc()
        act_dt: torch.dtype | None = None
        try:
            act_dt = code_to_torch_dtype(int(hd.activation_dtype))
        except Exception:
            act_dt = None
        if act_dt not in (torch.bfloat16, torch.float16, torch.float32):
            try:
                nat_dt = code_to_torch_dtype(int(hd.native_dtype))
            except Exception:
                nat_dt = None
            if self.bias is not None and self.bias.dtype in (torch.bfloat16, torch.float16, torch.float32):
                act_dt = self.bias.dtype
            elif nat_dt in (torch.bfloat16, torch.float16, torch.float32):
                act_dt = nat_dt
            else:
                act_dt = torch.bfloat16
        with torch.inference_mode():
            _ = self.forward(torch.zeros((1, self.in_features), dtype=act_dt, device=target_dev))
        return self._plan_ptr != 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute `y = x @ W^T + bias` directly over compressed `lsi4_planes` via `liblsi4.so`.

        Fast path: when a compiled GPU `Lsi4LinearPlan` is cached (for either standard linear layers
        or Two-Plane Exact-Funnel `lm_head` layers) and `lsi4_planes` / `bias` have not moved,
        dispatches `lsi4_exec_linear_plan` or `lsi4_exec_lm_head_funnel_plan` directly on PyTorch's
        active GPU stream with zero Python structure building and zero device synchronizations
        (or via `torch.ops.lsi4.exec_*_plan` when compiling under `torch.compile`).
        First-call / fallback path: compiles `lsi4_linear_plan_create` on GPU, or caches
        `Lsi4AuxTensors` once for host/hybrid execution via `lsi4_exec_lm_head_funnel_desc` /
        `lsi4_exec_linear_desc`.

        Used by:
          - PyTorch `nn.Module.__call__` during Transformer attention, feed-forward, Mixture-of-Experts,
            and language-model output-head forward passes.
        Calls:
          - `torch_dtype_to_code`, `get_runtime_context` (`abi.py`)
          - `ensure_precomputed_companions`, `build_aux_struct`, `resolve_exec_placement` (`companion_tensors.py`)
          - `liblsi4.so` (`lsi4_exec_linear_plan`, `lsi4_exec_lm_head_funnel_plan`,
            `lsi4_linear_plan_create`, `lsi4_exec_lm_head_funnel_desc`, `lsi4_exec_linear_desc`)
        """
        if torch.compiler.is_compiling():
            if self._plan_ptr == 0 or self._ctx_ptr_int == 0:
                raise RuntimeError(
                    f"Lsi4Linear({self.layer_name}): call prebuild_gpu_plan() before torch.compile."
                )
            act_code = TORCH_TO_DTYPE_CODE[x.dtype]
            if self._plan_is_funnel:
                return torch.ops.lsi4.exec_lm_head_funnel_plan(
                    x,
                    self._ctx_ptr_int,
                    self._plan_ptr,
                    self.out_features,
                    act_code,
                    act_code,
                )
            return torch.ops.lsi4.exec_linear_plan(
                x,
                self._ctx_ptr_int,
                self._plan_ptr,
                self.out_features,
                act_code,
                act_code,
            )

        if self._plan_ptr != 0 and is_rocm_hip_tensor(x):
            want_funnel_fast = bool(self.use_exact_funnel or self.is_lm_head or self._desc_is_funnel)
            p_buf = self._buffers.get("lsi4_planes")
            cur_bias_ptr = (
                0
                if self.bias is None
                else (int(self.bias.data_ptr()) if self.bias.is_contiguous() else -1)
            )
            if (
                want_funnel_fast == self._plan_is_funnel
                and p_buf is not None
                and p_buf.data_ptr() == self._fast_planes_ptr
                and cur_bias_ptr == self._fast_bias_ptr
            ):
                orig_shape = x.shape
                in_f = self.in_features
                if len(orig_shape) >= 1 and orig_shape[-1] == in_f and (x.device.index or 0) == self._fast_dev_idx:
                    x_c = x if x.is_contiguous() else x.reshape(-1, in_f).contiguous()
                    n_tokens = x_c.numel() // in_f
                    if n_tokens == 0:
                        return torch.empty((*orig_shape[:-1], self.out_features), dtype=x_c.dtype, device=x_c.device)
                    act_code = torch_dtype_to_code(x_c.dtype)
                    y = torch.empty((*orig_shape[:-1], self.out_features), dtype=x_c.dtype, device=x_c.device)
                    stream_ptr = current_hip_stream(x_c.device)
                    linear_plan_exec(
                        self._cached_ctx,
                        self._plan_ptr,
                        x_c.data_ptr(),
                        y.data_ptr(),
                        act_code,
                        act_code,
                        n_tokens,
                        stream_ptr,
                        self._plan_is_funnel,
                        self._fast_exec_fn,
                        self._cached_lib,
                        self.layer_name,
                    )
                    return y

        if self.lsi4_planes is None or self.lsi4_desc is None:
            raise RuntimeError(f"Lsi4Linear({self.layer_name}) uninitialized lsi4_planes; dense fallback forbidden.")
        host_desc = self._get_host_desc()

        orig_shape = x.shape
        if len(orig_shape) == 0 or orig_shape[-1] != self.in_features:
            raise ValueError(
                f"Lsi4Linear({self.layer_name}): expected last dim {self.in_features}, got {tuple(orig_shape)}"
            )

        x_2d = x.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        n_tokens = int(x_2d.shape[0])
        if n_tokens == 0:
            return torch.empty((*orig_shape[:-1], self.out_features), dtype=x_2d.dtype, device=x_2d.device)

        if not self.lsi4_planes.is_contiguous():
            self.lsi4_planes = self.lsi4_planes.contiguous()
        planes = self.lsi4_planes
        y_2d = torch.empty((n_tokens, self.out_features), dtype=x_2d.dtype, device=x_2d.device)
        act_code = torch_dtype_to_code(x_2d.dtype)

        bias_ptr = 0
        if self.bias is not None:
            if not self.bias.is_contiguous():
                self.bias.data = self.bias.data.contiguous()
            bias_ptr = int(self.bias.data_ptr())

        mem_flags, stream_ptr, device_id, x_cuda, planes_cuda = resolve_exec_placement(x_2d, planes)
        want_exact_funnel = bool(self.use_exact_funnel or self.is_lm_head or self._desc_is_funnel)

        if x_cuda and planes_cuda:
            sibling_tag_eff = 0 if want_exact_funnel else int(self.sibling_tag)
            plane_b_host = getattr(self, "_lsi4_plane_b_host", None)
            plane_b_ptr = int(plane_b_host.data_ptr()) if plane_b_host is not None else 0
            plan_key = (
                device_id,
                int(planes.data_ptr()),
                int(planes.numel()),
                plane_b_ptr,
                bias_ptr,
                sibling_tag_eff,
                want_exact_funnel,
            )

            if self._plan_ptr == 0 or self._plan_key != plan_key:
                self._destroy_plan()
                ensure_precomputed_companions(self, force=True)
                lib, ctx = get_runtime_context(
                    disabled_dtypes_mask=int(self.runtime_opts.get("disabled_dtypes_mask", 0)),
                    backend_pref=int(self.runtime_opts.get("backend_pref", 0)),
                    accuracy_mode=int(self.runtime_opts.get("accuracy_mode", 1)),
                    device_id=device_id,
                    vram_max=self.runtime_opts.get("vram_max"),
                    mem_max=self.runtime_opts.get("max_memory") or self.runtime_opts.get("mem_max"),
                )
                aux, keep_refs = build_aux_struct(
                    self,
                    self.out_features,
                    self.in_features,
                    True,
                    bias_tensor=self.bias,
                    weight_block_size=self.weight_block_size,
                )
                if plane_b_host is not None and not plane_b_host.is_contiguous():
                    plane_b_host = plane_b_host.contiguous()
                    self._lsi4_plane_b_host = plane_b_host
                plan_ptr = linear_plan_create(
                    ctx=ctx,
                    desc=host_desc,
                    planes_ptr=int(planes.data_ptr()),
                    planes_len=int(planes.numel()),
                    aux_opt=aux,
                    mem_flags=MEM_FLAG_HIP_DATA_HOST_DESC,
                    sibling_tag=sibling_tag_eff,
                    plane_b_host=plane_b_host,
                    plane_b_base_off=int(getattr(self, "_lsi4_plane_b_base_off", planes.numel())),
                    keep_refs=keep_refs,
                    lib=lib,
                )
                if plan_ptr:
                    ensure_torch_custom_ops_registered()
                    self._plan_ptr = plan_ptr
                    self._plan_key = plan_key
                    self._plan_is_funnel = want_exact_funnel
                    self._plan_keep_refs = keep_refs
                    self._cached_lib = lib
                    self._cached_ctx = ctx
                    self._ctx_ptr_int = int(ctx.value if isinstance(ctx, ctypes.c_void_p) else (ctx or 0))
                    self._fast_exec_fn = (
                        lib.lib.lsi4_exec_lm_head_funnel_plan
                        if want_exact_funnel
                        else lib.lib.lsi4_exec_linear_plan
                    )
                    self._fast_planes_ptr = int(planes.data_ptr())
                    self._fast_bias_ptr = bias_ptr
                    self._fast_dev_idx = device_id

            if self._plan_ptr != 0:
                linear_plan_exec(
                    self._cached_ctx,
                    self._plan_ptr,
                    x_2d.data_ptr(),
                    y_2d.data_ptr(),
                    act_code,
                    act_code,
                    n_tokens,
                    stream_ptr,
                    self._plan_is_funnel,
                    self._fast_exec_fn,
                    self._cached_lib,
                    self.layer_name,
                )
                return y_2d.view(*orig_shape[:-1], self.out_features)

        if not planes_cuda and self._plan_ptr != 0:
            self._destroy_plan()

        plane_b_host = getattr(self, "_lsi4_plane_b_host", None)
        if plane_b_host is not None:
            planes = torch.cat([planes.detach().cpu(), plane_b_host], dim=0).contiguous()
            planes_cuda = False
            mem_flags, stream_ptr, device_id, x_cuda, planes_cuda = resolve_exec_placement(x_2d, planes)

        # Non-ROCm PyTorch accelerators (NVIDIA CUDA, Apple MPS, Intel XPU) cannot share raw
        # device pointers with HIP/HSA; stage via host/Vulkan buffers and copy output back.
        orig_x_device = x_2d.device
        stage_x_host = orig_x_device.type != "cpu" and not x_cuda
        if planes.device.type != "cpu" and not planes_cuda:
            planes = planes.detach().to("cpu").contiguous()
        if stage_x_host:
            x_exec = x_2d.detach().to("cpu").contiguous()
            y_exec = torch.empty((n_tokens, self.out_features), dtype=x_exec.dtype, device="cpu")
        else:
            x_exec = x_2d
            y_exec = y_2d

        fallback_key = (device_id, planes_cuda, int(planes.data_ptr()), int(planes.numel()), bias_ptr)
        if self._fallback_aux_key != fallback_key or self._fallback_lib is None or self._fallback_ctx is None:
            ensure_precomputed_companions(self, force=True)
            lib, ctx = get_runtime_context(
                disabled_dtypes_mask=int(self.runtime_opts.get("disabled_dtypes_mask", 0)),
                backend_pref=int(self.runtime_opts.get("backend_pref", 0)),
                accuracy_mode=int(self.runtime_opts.get("accuracy_mode", 1)),
                device_id=device_id,
                vram_max=self.runtime_opts.get("vram_max"),
                mem_max=self.runtime_opts.get("max_memory") or self.runtime_opts.get("mem_max"),
            )
            aux, keep_refs = build_aux_struct(
                self,
                self.out_features,
                self.in_features,
                planes_cuda,
                bias_tensor=self.bias,
                weight_block_size=self.weight_block_size,
            )
            self._fallback_lib = lib
            self._fallback_ctx = ctx
            self._cached_aux = aux
            self._cached_aux_refs = keep_refs
            self._fallback_aux_key = fallback_key

        linear_desc_exec(
            ctx=self._fallback_ctx,
            desc=host_desc,
            planes_ptr=int(planes.data_ptr()),
            planes_len=int(planes.numel()),
            aux_opt=self._cached_aux,
            x_ptr=int(x_exec.data_ptr()),
            y_ptr=int(y_exec.data_ptr()),
            act_dtype=act_code,
            out_dtype=act_code,
            n_tokens=n_tokens,
            mem_flags=mem_flags,
            hip_stream=stream_ptr,
            is_funnel=want_exact_funnel,
            lib=self._fallback_lib,
            layer_name=self.layer_name,
        )
        y_final = y_exec.to(orig_x_device) if stage_x_host else y_exec
        return y_final.view(*orig_shape[:-1], self.out_features)

    def _destroy_plan(self) -> None:
        """
        Free any cached native `Lsi4LinearPlan` handle via `linear_plan_destroy` and clear
        both GPU fast-path and host/hybrid fallback `Lsi4AuxTensors` caches.

        Used by:
          - `set_lsi4_payload`, `_apply`, `forward`, `__del__`, and
            `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_after_weight_loading`.
        Calls:
          - `integrations/lsi4_hf/abi.py:linear_plan_destroy`
        """
        self._fallback_aux_key = None
        self._fallback_lib = None
        self._fallback_ctx = None
        self._cached_aux = None
        self._cached_aux_refs = []
        ptr = getattr(self, "_plan_ptr", 0)
        if ptr:
            self._plan_ptr = 0
            self._ctx_ptr_int = 0
            self._plan_key = None
            self._plan_is_funnel = False
            self._plan_keep_refs = []
            self._fast_exec_fn = None
            self._fast_planes_ptr = 0
            self._fast_bias_ptr = 0
            self._fast_dev_idx = -1
            linear_plan_destroy(ptr, lib=getattr(self, "_cached_lib", None))

    def __del__(self) -> None:
        """
        Ensure native `Lsi4LinearPlan` resources are released when the module is garbage-collected.

        Used by:
          - Python garbage collector upon `Lsi4Linear` finalization.
        Calls:
          - `self._destroy_plan`
        """
        try:
            self._destroy_plan()
        except Exception:
            pass


__all__ = ["Lsi4Linear"]
