# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Zero-decompression PyTorch token-embedding module (`Lsi4Embedding`) backed by compressed
`uint8` `lsi4_desc` + `lsi4_planes` buffers and live `liblsi4.so` GPU/CPU row gathering.

Chronological lifecycle execution order inside `Lsi4Embedding`:
  1. `__init__`: allocates placeholder `64`-byte `lsi4_desc` and `lsi4_planes` `uint8` buffers
     during model skeleton construction before `.safetensors` weights are streamed.
  2. `set_lsi4_payload`: attaches loaded `lsi4_desc`, compressed `lsi4_planes` (such as
     Two-Plane Exact-Funnel `Plane-A | Plane-B` or swizzled tiles), and optional companion scales.
  3. `_apply`: destroys any compiled native `Lsi4EmbedPlan`, clears cached companion pointers, and
     refreshes pre-inverted companion scales whenever PyTorch relocates buffers across host CPU and
     GPU video memory.
  4. `_get_host_desc`: decodes and caches the `64`-byte `TensorRuntimeDesc` header on host CPU.
  5. `forward`: normalizes token-index tensors to contiguous `int64` / `int32` buffers, executes
     the cached `lsi4_exec_embed_plan` fast path with zero per-token companion reflection and zero
     host synchronizations, or compiles `lsi4_embed_plan_create` on first call (with fallback to
     `lsi4_exec_embed_desc`).
  6. `_destroy_plan` and `__del__`: release native `Lsi4EmbedPlan` pointers cleanly upon device
     relocation, payload replacement, or garbage collection.

Used by:
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer`, `Lsi4Deserialize`)
  - `integrations/lsi4_hf/modules.py`, `integrations/lsi4_hf/__init__.py`, `integrations/bitlock/__init__.py`
  - `integrations/lsi4_hf/checkpoint_loader.py` (`audit_loaded_lsi4_model`)
  - `scripts/{run_checkpoint.py, verify_model_equivalence.py, verify_external_checkpoint.py}`
Calls:
  - `integrations/lsi4_hf/abi.py` (`DTYPE_I32`, `DTYPE_I64`, `LSI4_DESC_MAGIC_V3`, `Lsi4AuxTensors`,
    `MEM_FLAG_ALL_HOST`, `MEM_FLAG_AUTO`, `MEM_FLAG_HIP_DATA_HOST_DESC`, `TensorRuntimeDesc`,
    `desc_from_tensor`, `get_runtime_context`, `torch_dtype_to_code`)
  - `integrations/lsi4_hf/companion_tensors.py` (`build_aux_struct`, `clear_cached_companions`,
    `ensure_precomputed_companions`, `resolve_exec_placement`)
  - `liblsi4.so` (`lsi4_embed_plan_create`, `lsi4_exec_embed_plan`, `lsi4_embed_plan_destroy`,
    `lsi4_exec_embed_desc`)
"""

from __future__ import annotations

import ctypes
from typing import Any

import torch
import torch.nn as nn

from .abi import (
    DTYPE_I32,
    DTYPE_I64,
    LSI4_DESC_MAGIC_V3,
    Lsi4AuxTensors,
    MEM_FLAG_ALL_HOST,
    MEM_FLAG_AUTO,
    MEM_FLAG_HIP_DATA_HOST_DESC,
    TORCH_TO_DTYPE_CODE,
    TensorRuntimeDesc,
    current_hip_stream,
    desc_from_tensor,
    ensure_torch_custom_ops_registered,
    get_runtime_context,
    is_rocm_hip_tensor,
    torch_dtype_to_code,
)
from .companion_tensors import (
    build_aux_struct,
    clear_cached_companions,
    ensure_precomputed_companions,
    resolve_exec_placement,
)


class Lsi4Embedding(nn.Module):
    """
    Compressed `uint8` zero-decompression token-embedding layer compiling a reusable
    `Lsi4EmbedPlan` (`lsi4_embed_plan_create` / `lsi4_exec_embed_plan`) in `liblsi4.so` to gather
    active token rows directly into the target activation data type.

    Also serves as the shared weight owner when a model ties its output language-model head
    (`lm_head` / `embed_out`) to `embed_tokens` (`DESC_FLAG_TIED_EMBED_LM_HEAD`).

    Used by:
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_before_weight_loading`,
        `Lsi4HfQuantizer._process_model_after_weight_loading`, `Lsi4Deserialize.convert`)
      - Re-exported as `lsi4_hf.Lsi4Embedding`, `lsi4_hf.modules.Lsi4Embedding`, and `bitlock.BitLockEmbedding`
    Calls:
      - `desc_from_tensor`, `get_runtime_context`, `torch_dtype_to_code` (`abi.py`)
      - `ensure_precomputed_companions`, `build_aux_struct`, `resolve_exec_placement` (`companion_tensors.py`)
      - `liblsi4.so` (`lsi4_embed_plan_create`, `lsi4_exec_embed_plan`, `lsi4_embed_plan_destroy`,
        `lsi4_exec_embed_desc`)
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        planes_byte_len: int = 0,
        embed_dtype: torch.dtype = torch.bfloat16,
        runtime_opts: dict[str, Any] | None = None,
        layer_name: str = "",
    ) -> None:
        """
        Initialize placeholder `64`-byte `lsi4_desc` and `lsi4_planes` `uint8` buffers along with
        empty `Lsi4EmbedPlan` fast-path caches prior to `.safetensors` payload binding.

        Used by:
          - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
          - Direct callers constructing `Lsi4Embedding` / `BitLockEmbedding` instances.
        Calls:
          - `super().__init__`, `self.register_buffer`, `torch.empty`
        """
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.embed_dtype = embed_dtype
        self.runtime_opts = dict(runtime_opts or {})
        self.layer_name = layer_name

        self.register_buffer("lsi4_desc", torch.empty(64, dtype=torch.uint8))
        self.register_buffer("lsi4_planes", torch.empty(max(0, int(planes_byte_len)), dtype=torch.uint8))
        self._host_desc: TensorRuntimeDesc | None = None
        self._plan_ptr: int = 0
        self._plan_key: tuple[Any, ...] | None = None
        self._plan_keep_refs: list[torch.Tensor] = []
        self._cached_lib: Any = None
        self._cached_ctx: ctypes.c_void_p | None = None
        self._ctx_ptr_int: int = 0
        self._fast_exec_fn: Any = None
        self._fast_planes_ptr: int = 0
        self._fast_planes_cuda: bool = False
        self._fast_planes_dev_idx: int = 0
        self._fast_dev_idx: int = -1
        self._embed_cache_key: tuple[Any, ...] | None = None
        self._cached_aux: Lsi4AuxTensors | None = None
        self._aux_keep_refs: list[torch.Tensor] = []

    def set_lsi4_payload(
        self,
        desc_tensor: torch.Tensor,
        planes_tensor: torch.Tensor,
        companions: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """
        Attach the `64`-byte `lsi4_desc` tensor, compressed `lsi4_planes` byte array, and any
        companion scale tensors onto this embedding module during `.safetensors` deserialization.

        Used by:
          - `integrations/lsi4_hf/quantizer.py:Lsi4Deserialize.convert`
        Calls:
          - `_destroy_plan`, `desc_from_tensor`, `ensure_precomputed_companions`
        """
        self._destroy_plan()
        self._host_desc = desc_from_tensor(desc_tensor)
        self.register_buffer("lsi4_desc", desc_tensor.contiguous().view(torch.uint8))
        self.register_buffer("lsi4_planes", planes_tensor.contiguous().view(torch.uint8))
        if companions:
            for attr, val in companions.items():
                self.register_buffer(attr, val.contiguous())
        ensure_precomputed_companions(self, force=True)

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> "Lsi4Embedding":
        """
        Destroy any compiled `Lsi4EmbedPlan` and clear cached companion buffers before PyTorch
        device transfers (`.to(...)`), then refresh pre-inverted companion scales on the new device.

        Used by:
          - `torch.nn.Module._apply`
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
        Decode and cache the `64`-byte `TensorRuntimeDesc` structure from `self.lsi4_desc`.

        Used by:
          - `forward` in this class
          - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_after_weight_loading`
            (when sharing the embedding descriptor with a tied `lm_head` layer)
        Calls:
          - `integrations/lsi4_hf/abi.py:desc_from_tensor`
        """
        if self._host_desc is None:
            if self.lsi4_desc is None or self.lsi4_desc.numel() != 64:
                raise RuntimeError(f"Lsi4Embedding({self.layer_name}) missing 64B lsi4_desc.")
            self._host_desc = desc_from_tensor(self.lsi4_desc)
        if self._host_desc.magic_ver != LSI4_DESC_MAGIC_V3:
            raise RuntimeError(f"Lsi4Embedding({self.layer_name}) invalid TensorRuntimeDesc magic.")
        return self._host_desc

    def prebuild_gpu_plan(self, device: torch.device | str | None = None) -> bool:
        """
        Precompile this embedding layer's cached execution plan (and register `@torch.library.custom_op`
        wrappers) via one inference-mode dummy lookup on `device`.

        Used by:
          - `integrations/lsi4_hf/modules.py:prebuild_all_lsi4_gpu_plans`
        Calls:
          - `ensure_torch_custom_ops_registered`, `self.forward`
        """
        ensure_torch_custom_ops_registered()
        if self._plan_ptr != 0:
            return True
        p_buf = self._buffers.get("lsi4_planes")
        d_buf = self._buffers.get("lsi4_desc")
        if p_buf is None or d_buf is None or p_buf.numel() == 0 or p_buf.device.type == "meta":
            return False
        target_dev = torch.device(device) if device is not None else p_buf.device
        with torch.inference_mode():
            _ = self.forward(torch.zeros((1, 1), dtype=torch.int64, device=target_dev))
        return self._plan_ptr != 0

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Gather embedding rows for `input_ids` directly from compressed `lsi4_planes` into an
        output tensor of shape `(*input_ids.shape, self.embedding_dim)` and data type `self.embed_dtype`.

        Fast path: when a compiled `Lsi4EmbedPlan` is cached and `lsi4_planes` has not moved,
        dispatches `lsi4_exec_embed_plan` directly with explicit pointer-residency flags and active
        GPU stream (`0` per-token `build_aux_struct` calls and `0` host synchronizations; or via
        `torch.ops.lsi4.exec_embed_plan` when compiling under `torch.compile`).

        Used by:
          - PyTorch `nn.Module.__call__` at the input stage of every Transformer forward pass.
        Calls:
          - `torch_dtype_to_code`, `get_runtime_context` (`abi.py`)
          - `ensure_precomputed_companions`, `build_aux_struct`, `resolve_exec_placement` (`companion_tensors.py`)
          - `liblsi4.so` (`lsi4_exec_embed_plan`, `lsi4_embed_plan_create`, `lsi4_exec_embed_desc`)
        """
        if torch.compiler.is_compiling():
            if self._plan_ptr == 0 or self._ctx_ptr_int == 0:
                raise RuntimeError(
                    f"Lsi4Embedding({self.layer_name}): call prebuild_gpu_plan() before torch.compile."
                )
            ids_c = input_ids
            id_code = DTYPE_I32 if ids_c.dtype == torch.int32 else DTYPE_I64
            if ids_c.dtype not in (torch.int64, torch.int32):
                ids_c = ids_c.to(torch.int64)
                id_code = DTYPE_I64
            ids_is_hip = is_rocm_hip_tensor(ids_c)
            exec_mem_flags = (
                MEM_FLAG_HIP_DATA_HOST_DESC
                if (ids_is_hip and self._fast_planes_cuda)
                else (MEM_FLAG_ALL_HOST if (not ids_is_hip and not self._fast_planes_cuda) else MEM_FLAG_AUTO)
            )
            out_code = TORCH_TO_DTYPE_CODE[self.embed_dtype]
            return torch.ops.lsi4.exec_embed_plan(
                ids_c,
                self._ctx_ptr_int,
                self._plan_ptr,
                self.embedding_dim,
                id_code,
                out_code,
                self.embed_dtype,
                exec_mem_flags,
            )

        orig_shape = input_ids.shape
        ids_flat = input_ids.reshape(-1)
        if not ids_flat.is_contiguous():
            ids_flat = ids_flat.contiguous()
        if ids_flat.dtype == torch.int64:
            id_code = DTYPE_I64
        elif ids_flat.dtype == torch.int32:
            id_code = DTYPE_I32
        else:
            ids_flat = ids_flat.to(torch.int64)
            id_code = DTYPE_I64

        n_tokens = int(ids_flat.numel())
        if n_tokens == 0:
            return torch.empty((*orig_shape, self.embedding_dim), dtype=self.embed_dtype, device=ids_flat.device)

        if self._plan_ptr != 0:
            p_buf = self._buffers.get("lsi4_planes")
            if p_buf is not None and p_buf.data_ptr() == self._fast_planes_ptr:
                ids_cuda = is_rocm_hip_tensor(ids_flat)
                planes_cuda = self._fast_planes_cuda
                # Only use the direct pointer fast path when ids_flat is either CPU or ROCm HIP
                if ids_cuda or ids_flat.device.type == "cpu":
                    dev_idx = (
                        (ids_flat.device.index or 0)
                        if ids_cuda
                        else (self._fast_planes_dev_idx if planes_cuda else 0)
                    )
                    if dev_idx == self._fast_dev_idx:
                        if ids_cuda and planes_cuda:
                            exec_mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC
                            stream_ptr = current_hip_stream(ids_flat.device)
                        elif not ids_cuda and not planes_cuda:
                            exec_mem_flags = MEM_FLAG_ALL_HOST
                            stream_ptr = 0
                        else:
                            exec_mem_flags = MEM_FLAG_AUTO
                            stream_dev = ids_flat.device if ids_cuda else p_buf.device
                            stream_ptr = current_hip_stream(stream_dev)
                        out = torch.empty(
                            (*orig_shape, self.embedding_dim),
                            dtype=self.embed_dtype,
                            device=ids_flat.device,
                        )
                        out_code = torch_dtype_to_code(self.embed_dtype)
                        rc = self._fast_exec_fn(
                            self._cached_ctx,
                            self._plan_ptr,
                            ids_flat.data_ptr(),
                            id_code,
                            out.data_ptr(),
                            out_code,
                            n_tokens,
                            exec_mem_flags,
                            stream_ptr,
                        )
                        if rc != 0:
                            raise RuntimeError(
                                f"liblsi4 exec_embed_plan failed on {self.layer_name} (rc={rc}): "
                                f"{self._cached_lib.last_error()}"
                            )
                        return out

        if self.lsi4_planes is None or self.lsi4_desc is None:
            raise RuntimeError(f"Lsi4Embedding({self.layer_name}) uninitialized lsi4_planes.")
        host_desc = self._get_host_desc()

        if not self.lsi4_planes.is_contiguous():
            self.lsi4_planes = self.lsi4_planes.contiguous()
        planes = self.lsi4_planes
        orig_ids_device = ids_flat.device
        mem_flags, stream_ptr, device_id, ids_cuda, planes_cuda = resolve_exec_placement(ids_flat, planes)
        stage_ids_host = orig_ids_device.type != "cpu" and not ids_cuda
        if planes.device.type != "cpu" and not planes_cuda:
            planes = planes.detach().to("cpu").contiguous()
        ids_exec = ids_flat.detach().to("cpu").contiguous() if stage_ids_host else ids_flat
        out_2d = torch.empty(
            (n_tokens, self.embedding_dim),
            dtype=self.embed_dtype,
            device="cpu" if stage_ids_host else orig_ids_device,
        )
        out_code = torch_dtype_to_code(self.embed_dtype)
        ckey = (device_id, planes_cuda, int(planes.data_ptr()), int(planes.numel()))
        if self._embed_cache_key != ckey or self._cached_lib is None or self._cached_ctx is None:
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
            aux, keep_refs = build_aux_struct(self, self.num_embeddings, self.embedding_dim, planes_cuda)
            aux_ptr_create = ctypes.byref(aux) if aux is not None else None
            plan_mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC if planes_cuda else MEM_FLAG_ALL_HOST
            plan_vp = lib.lib.lsi4_embed_plan_create(
                ctx,
                ctypes.byref(host_desc),
                ctypes.c_void_p(planes.data_ptr()),
                planes.numel(),
                aux_ptr_create,
                plan_mem_flags,
            )
            self._cached_lib = lib
            self._cached_ctx = ctx
            self._cached_aux = aux
            self._aux_keep_refs = keep_refs
            self._embed_cache_key = ckey
            if plan_vp:
                ensure_torch_custom_ops_registered()
                self._plan_ptr = int(plan_vp)
                self._ctx_ptr_int = int(ctx.value if isinstance(ctx, ctypes.c_void_p) else (ctx or 0))
                self._plan_key = ckey
                self._plan_keep_refs = keep_refs
                self._fast_exec_fn = lib.lib.lsi4_exec_embed_plan
                self._fast_planes_ptr = int(planes.data_ptr())
                self._fast_planes_cuda = planes_cuda
                self._fast_planes_dev_idx = int((planes.device.index or 0) if planes_cuda else 0)
                self._fast_dev_idx = device_id

        if self._plan_ptr != 0:
            rc = self._fast_exec_fn(
                self._cached_ctx,
                self._plan_ptr,
                ids_exec.data_ptr(),
                id_code,
                out_2d.data_ptr(),
                out_code,
                n_tokens,
                mem_flags,
                stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(
                    f"liblsi4 exec_embed_plan failed on {self.layer_name} (rc={rc}): {self._cached_lib.last_error()}"
                )
            out_final = out_2d.to(orig_ids_device) if stage_ids_host else out_2d
            return out_final.view(*orig_shape, self.embedding_dim)

        aux_ptr = ctypes.byref(self._cached_aux) if self._cached_aux is not None else None
        rc = self._cached_lib.lib.lsi4_exec_embed_desc(
            self._cached_ctx,
            ctypes.byref(host_desc),
            ctypes.c_void_p(planes.data_ptr()),
            planes.numel(),
            aux_ptr,
            ctypes.c_void_p(ids_exec.data_ptr()),
            id_code,
            ctypes.c_void_p(out_2d.data_ptr()),
            out_code,
            n_tokens,
            mem_flags,
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"liblsi4 embed failed on {self.layer_name} (rc={rc}): {self._cached_lib.last_error()}"
            )
        out_final = out_2d.to(orig_ids_device) if stage_ids_host else out_2d
        return out_final.view(*orig_shape, self.embedding_dim)

    def _destroy_plan(self) -> None:
        """
        Free any cached native `Lsi4EmbedPlan` handle via `lsi4_embed_plan_destroy` and clear
        fast-path and fallback `Lsi4AuxTensors` pointer caches.

        Used by:
          - `set_lsi4_payload`, `_apply`, `forward`, and `__del__` in this class.
        Calls:
          - `liblsi4.so:lsi4_embed_plan_destroy`
        """
        self._embed_cache_key = None
        self._cached_aux = None
        self._aux_keep_refs = []
        ptr = getattr(self, "_plan_ptr", 0)
        if ptr:
            self._plan_ptr = 0
            self._ctx_ptr_int = 0
            self._plan_key = None
            self._plan_keep_refs = []
            self._fast_exec_fn = None
            self._fast_planes_ptr = 0
            self._fast_planes_cuda = False
            self._fast_planes_dev_idx = 0
            self._fast_dev_idx = -1
            lib = getattr(self, "_cached_lib", None)
            if lib is not None:
                try:
                    lib.lib.lsi4_embed_plan_destroy(ctypes.c_void_p(ptr))
                except Exception:
                    pass

    def __del__(self) -> None:
        """
        Ensure native `Lsi4EmbedPlan` resources are released when the module is garbage-collected.

        Used by:
          - Python garbage collector upon `Lsi4Embedding` finalization.
        Calls:
          - `self._destroy_plan`
        """
        try:
            self._destroy_plan()
        except Exception:
            pass


__all__ = ["Lsi4Embedding"]
