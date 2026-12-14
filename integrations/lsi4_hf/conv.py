# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Zero-decompression PyTorch 1D, 2D, and 3D grouped convolution modules (`Lsi4Conv1d`, `Lsi4Conv2d`,
`Lsi4Conv3d` and `BitLockConv1d`, `BitLockConv2d`, `BitLockConv3d` aliases) backed by compressed
`uint8` `lsi4_desc` + `lsi4_planes` buffers and live `liblsi4.so` Matrix-Core execution.

Chronological execution order in this module:
  1. Cycle-free native plan destructor callback (`_raw_free_conv_plan`) and spatial parameter
     tuple / padding normalization helpers (`_normalize_spatial_tuple`, `_pad_spatial_to_3d`,
     `_resolve_conv_padding`).
  2. Shared `_Lsi4ConvNdBase(nn.Module)` base class implementing zero-weight-unpacking payload
     binding (`set_lsi4_payload`), device relocation invalidation (`_apply`), one-time device plan
     compilation (`prebuild_gpu_plan`, `_compile_plan` -> `lsi4_conv_plan_create`), stream-ordered
     5D normalized execution (`forward` -> `lsi4_conv_plan_exec`), and `weakref.finalize` teardown
     (`close`, `_destroy_plan`, `__del__`).
  3. Thin subclasses `Lsi4Conv1d` (`spatial_dims = 1`), `Lsi4Conv2d` (`spatial_dims = 2`), and
     `Lsi4Conv3d` (`spatial_dims = 3`), public `BitLockConv{1d,2d,3d}` aliases, and shared factory
     `build_lsi4_conv_from_torch_conv` converting `nn.Conv{1d,2d,3d}` instances without duplication.

Used by:
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_before_weight_loading`,
    `Lsi4HfQuantizer._process_model_after_weight_loading`)
  - `integrations/lsi4_hf/weight_conversions.py` (`Lsi4Deserialize.convert`)
  - `integrations/lsi4_hf/multimodal_and_moe_routing.py` (`bind_multimodal_conv_parent_shims`)
  - `integrations/lsi4_hf/checkpoint_loader.py` (`audit_loaded_lsi4_model`)
  - `integrations/lsi4_hf/modules.py`, `integrations/lsi4_hf/__init__.py`, `integrations/bitlock/__init__.py`
Calls:
  - `integrations/lsi4_hf/abi.py` (`ACCURACY_OUTPUT_REFERRED`, `ACCURACY_STRICT_BITWISE`,
    `CONV_PAD_ZERO`, `LSI4_DESC_MAGIC_V3`, `Lsi4AuxTensors`, `Lsi4Conv3dShapeC`,
    `MEM_FLAG_ALL_HOST`, `MEM_FLAG_HIP_DATA_HOST_DESC`, `TORCH_TO_DTYPE_CODE`, `TensorRuntimeDesc`,
    `code_to_torch_dtype`, `conv_plan_create`, `conv_plan_destroy`, `conv_plan_exec`,
    `current_hip_stream`, `desc_from_tensor`, `ensure_torch_custom_ops_registered`,
    `exec_conv3d_desc`, `get_runtime_context`, `torch_dtype_to_code`)
  - `integrations/lsi4_hf/companion_tensors.py` (`build_aux_struct`, `clear_cached_companions`,
    `ensure_precomputed_companions`)
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .abi import (
    ACCURACY_OUTPUT_REFERRED,
    ACCURACY_STRICT_BITWISE,
    CONV_PAD_ZERO,
    LSI4_DESC_MAGIC_V3,
    Lsi4AuxTensors,
    Lsi4Conv3dShapeC,
    MEM_FLAG_ALL_HOST,
    MEM_FLAG_HIP_DATA_HOST_DESC,
    TORCH_TO_DTYPE_CODE,
    TensorRuntimeDesc,
    code_to_torch_dtype,
    conv_plan_create,
    conv_plan_destroy,
    conv_plan_exec,
    current_hip_stream,
    desc_from_tensor,
    ensure_torch_custom_ops_registered,
    exec_conv3d_desc,
    get_runtime_context,
    is_rocm_hip_tensor,
    torch_dtype_to_code,
)
from .companion_tensors import (
    build_aux_struct,
    clear_cached_companions,
    ensure_precomputed_companions,
)

_VALID_PADDING_STRINGS: frozenset[str] = frozenset({"valid", "same"})
_VALID_PADDING_MODES: frozenset[str] = frozenset({"zeros", "reflect", "replicate", "circular"})


# --- Stage 1: Native Plan Finalizer & Spatial Geometry Normalization Helpers ---


def _raw_free_conv_plan(lib: Any, plan_ptr: int) -> None:
    """
    Release a native `Lsi4ConvPlan` handle without retaining a strong reference to `nn.Module`.

    Used by:
      - `weakref.finalize` inside `_Lsi4ConvNdBase._compile_plan` and `_Lsi4ConvNdBase._destroy_plan`.
    Calls:
      - `integrations/lsi4_hf/abi.py:conv_plan_destroy`
    """
    conv_plan_destroy(plan_ptr, lib=lib)


def _normalize_spatial_tuple(
    value: int | Iterable[int],
    spatial_dims: int,
    param_name: str,
    min_value: int = 1,
) -> tuple[int, ...]:
    """
    Normalize a scalar `int` or `spatial_dims`-element sequence into a validated `tuple[int, ...]`.

    Used by:
      - `_Lsi4ConvNdBase.__init__` and `_resolve_conv_padding` in this module.
    Calls:
      - Built-in `isinstance`, `tuple`, `int` (`0` external calls).
    """
    if isinstance(value, int) and not isinstance(value, bool):
        tup = (int(value),) * spatial_dims
    elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        tup = tuple(int(v) for v in value)
        if len(tup) != spatial_dims:
            raise ValueError(
                f"{param_name} must be an int or {spatial_dims}-tuple, got length {len(tup)}: {tup!r}"
            )
    else:
        raise TypeError(f"{param_name} must be an int or {spatial_dims}-tuple, got {value!r}")

    if any(v < min_value for v in tup):
        raise ValueError(f"{param_name} entries must be >= {min_value}, got {tup!r}")
    return tup


def _pad_spatial_to_3d(values: tuple[int, ...], fill: int) -> tuple[int, int, int]:
    """
    Left-pad a `1`-tuple (`Conv1d`), `2`-tuple (`Conv2d`), or `3`-tuple (`Conv3d`) with `fill`
    into a canonical `3`-tuple `(depth, height, width)`.

    Used by:
      - `_Lsi4ConvNdBase.__init__` and `_resolve_conv_padding` in this module.
    Calls:
      - Pure tuple construction (`0` external calls).
    """
    n = len(values)
    if n == 1:
        return (fill, fill, values[0])
    if n == 2:
        return (fill, values[0], values[1])
    if n == 3:
        return (values[0], values[1], values[2])
    raise ValueError(f"Expected 1..3 spatial dimensions, got {n}")


def _resolve_conv_padding(
    padding: int | str | Iterable[int],
    spatial_dims: int,
    kernel_size: tuple[int, ...],
    stride: tuple[int, ...],
    dilation: tuple[int, ...],
    padding_mode: str,
) -> tuple[str | tuple[int, ...], tuple[int, ...], bool, tuple[int, int, int]]:
    """
    Resolve PyTorch convolution padding (`int`, `tuple`, `"valid"`, or `"same"`) and `padding_mode`
    into `(stored_padding, reversed_padding_repeated_twice, needs_explicit_f_pad, shape_pad_3d)`:
      - Symmetric `"zeros"` padding (including symmetric `"same"` when `dilation * (k - 1)` is even)
        sets `needs_explicit_f_pad = False` and passes `shape_pad_3d` directly to `Lsi4Conv3dShapeC`
        so `im2col` handles zero-padding in registers with zero extra tensor allocations.
      - Asymmetric `"same"` padding or non-zero `padding_mode != "zeros"` (`"reflect"`,
        `"replicate"`, `"circular"`) sets `needs_explicit_f_pad = True` and `shape_pad_3d = (0, 0, 0)`
        so `forward` applies exact PyTorch `F.pad` once prior to `pad = 0` `conv_plan_exec`.

    Used by:
      - `_Lsi4ConvNdBase.__init__` in this module.
    Calls:
      - `_normalize_spatial_tuple`, `_pad_spatial_to_3d`
    """
    if padding_mode not in _VALID_PADDING_MODES:
        raise ValueError(
            f"padding_mode must be one of {sorted(_VALID_PADDING_MODES)}, got {padding_mode!r}"
        )

    if isinstance(padding, str):
        if padding not in _VALID_PADDING_STRINGS:
            raise ValueError(
                f"Invalid padding string {padding!r}; expected one of {sorted(_VALID_PADDING_STRINGS)}"
            )
        if padding == "same" and any(s != 1 for s in stride):
            raise ValueError("padding='same' is not supported for strided convolutions")

        rev_pads = [0] * (2 * spatial_dims)
        sym_pads: list[int] = [0] * spatial_dims
        is_asymmetric = False
        if padding == "same":
            for dim_idx in range(spatial_dims):
                total_pad = dilation[dim_idx] * (kernel_size[dim_idx] - 1)
                left_pad = total_pad // 2
                right_pad = total_pad - left_pad
                rev_slot = 2 * (spatial_dims - 1 - dim_idx)
                rev_pads[rev_slot] = left_pad
                rev_pads[rev_slot + 1] = right_pad
                sym_pads[dim_idx] = left_pad
                if left_pad != right_pad:
                    is_asymmetric = True
        rev_tuple = tuple(rev_pads)
        any_nonzero = any(p > 0 for p in rev_tuple)
        needs_f_pad = any_nonzero and (is_asymmetric or padding_mode != "zeros")
        shape_pad_3d = (0, 0, 0) if needs_f_pad else _pad_spatial_to_3d(tuple(sym_pads), 0)
        return padding, rev_tuple, needs_f_pad, shape_pad_3d

    pad_tuple = _normalize_spatial_tuple(padding, spatial_dims, "padding", min_value=0)
    rev_list: list[int] = []
    for p_val in reversed(pad_tuple):
        rev_list.extend((p_val, p_val))
    rev_tuple = tuple(rev_list)
    any_nonzero = any(p > 0 for p in pad_tuple)
    needs_f_pad = any_nonzero and (padding_mode != "zeros")
    shape_pad_3d = (0, 0, 0) if needs_f_pad else _pad_spatial_to_3d(pad_tuple, 0)
    return pad_tuple, rev_tuple, needs_f_pad, shape_pad_3d


# --- Stage 2: Shared `_Lsi4ConvNdBase` Zero-Decompression Convolution Implementation ---


class _Lsi4ConvNdBase(nn.Module):
    """
    Shared compressed `uint8` zero-decompression `N`-dimensional grouped convolution base module
    executing pre-swizzled integer tiles directly through `liblsi4.so` (`lsi4_conv_plan_create` /
    `lsi4_conv_plan_exec`).

    Never unpacks compressed weights into dense floating-point convolution kernels (`self.weight` is
    strictly `None`) and normalizes `1D` (`3D` input), `2D` (`4D` input), and `3D` (`5D` input)
    spatial activations into a single canonical `5D` `[B, C_in, D_in, H_in, W_in]` C-ABI path.

    Used by:
      - `Lsi4Conv1d`, `Lsi4Conv2d`, and `Lsi4Conv3d` in this module
      - `integrations/lsi4_hf/{weight_conversions.py, checkpoint_loader.py, modules.py, quantizer.py}`
    Calls:
      - `desc_from_tensor`, `get_runtime_context`, `conv_plan_create`, `conv_plan_exec`,
        `conv_plan_destroy`, `exec_conv3d_desc`, `current_hip_stream`, `torch_dtype_to_code` (`abi.py`)
      - `ensure_precomputed_companions`, `clear_cached_companions`, `build_aux_struct` (`companion_tensors.py`)
    """

    spatial_dims: int = 0

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Iterable[int],
        stride: int | Iterable[int] = 1,
        padding: int | str | Iterable[int] = 0,
        dilation: int | Iterable[int] = 1,
        groups: int = 1,
        bias: bool = False,
        padding_mode: str = "zeros",
        planes_byte_len: int = 0,
        runtime_opts: dict[str, Any] | None = None,
        weight_block_size: tuple[int, int] | list[int] | None = None,
        layer_name: str = "",
        bias_dtype: torch.dtype = torch.bfloat16,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """
        Initialize normalized spatial convolution geometry, set `self.weight = None`, allocate
        placeholder `64`-byte `lsi4_desc` and `lsi4_planes` `uint8` buffers, and initialize empty
        `Lsi4ConvPlan` caches prior to `.safetensors` payload binding.

        Used by:
          - `Lsi4Conv1d`, `Lsi4Conv2d`, `Lsi4Conv3d`, and `build_lsi4_conv_from_torch_conv`.
        Calls:
          - `super().__init__`, `_normalize_spatial_tuple`, `_pad_spatial_to_3d`,
            `_resolve_conv_padding`, `self.register_parameter`, `self.register_buffer`
        """
        super().__init__()
        if self.spatial_dims not in (1, 2, 3):
            raise TypeError(
                f"{type(self).__name__} cannot be instantiated directly without spatial_dims in (1, 2, 3)"
            )
        in_c = int(in_channels)
        out_c = int(out_channels)
        grp = int(groups)
        if in_c <= 0 or out_c <= 0:
            raise ValueError(f"in_channels ({in_c}) and out_channels ({out_c}) must be positive")
        if grp <= 0:
            raise ValueError(f"groups ({grp}) must be positive")
        if in_c % grp != 0:
            raise ValueError(f"in_channels ({in_c}) must be divisible by groups ({grp})")
        if out_c % grp != 0:
            raise ValueError(f"out_channels ({out_c}) must be divisible by groups ({grp})")

        k_tup = _normalize_spatial_tuple(kernel_size, self.spatial_dims, "kernel_size", min_value=1)
        s_tup = _normalize_spatial_tuple(stride, self.spatial_dims, "stride", min_value=1)
        d_tup = _normalize_spatial_tuple(dilation, self.spatial_dims, "dilation", min_value=1)
        stored_pad, rev_pad_twice, needs_f_pad, shape_pad_3d = _resolve_conv_padding(
            padding=padding,
            spatial_dims=self.spatial_dims,
            kernel_size=k_tup,
            stride=s_tup,
            dilation=d_tup,
            padding_mode=padding_mode,
        )

        self.in_channels = in_c
        self.out_channels = out_c
        self.groups = grp
        self.padding_mode = padding_mode
        self.transposed = False
        self.output_padding = (0,) * self.spatial_dims

        # Preserve PyTorch N-tuple attributes (`conv.stride[0]`, `conv.kernel_size`) alongside
        # canonical 3-tuples `(d, h, w)` consumed by `Lsi4Conv3dShapeC`.
        self.kernel_size: tuple[int, ...] = k_tup
        self.stride: tuple[int, ...] = s_tup
        self.padding: str | tuple[int, ...] = stored_pad
        self.dilation: tuple[int, ...] = d_tup

        self.kernel_size_3d: tuple[int, int, int] = _pad_spatial_to_3d(k_tup, 1)
        self.stride_3d: tuple[int, int, int] = _pad_spatial_to_3d(s_tup, 1)
        self.dilation_3d: tuple[int, int, int] = _pad_spatial_to_3d(d_tup, 1)
        self.pad_3d: tuple[int, int, int] = shape_pad_3d
        self._reversed_padding_repeated_twice: tuple[int, ...] = rev_pad_twice
        self._needs_explicit_f_pad: bool = needs_f_pad
        self._shape_pad_3d: tuple[int, int, int] = shape_pad_3d

        k_d, k_h, k_w = self.kernel_size_3d
        self.patch_features: int = (self.in_channels // self.groups) * k_d * k_h * k_w
        self.runtime_opts = dict(runtime_opts or {})
        self.weight_block_size = weight_block_size
        self.layer_name = layer_name
        self.compute_dtype: torch.dtype = compute_dtype

        # Strict zero-unpack invariant: `self.weight` is always `None` (`0` dense weight bytes).
        self.register_parameter("weight", None)
        self.register_buffer("lsi4_desc", torch.empty(64, dtype=torch.uint8))
        self.register_buffer("lsi4_planes", torch.empty(max(0, int(planes_byte_len)), dtype=torch.uint8))

        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_channels, dtype=bias_dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self._host_desc: TensorRuntimeDesc | None = None
        self._plan_ptr: int = 0
        self._plan_key: tuple[Any, ...] | None = None
        self._plan_keep_refs: list[Any] = []
        self._cached_lib: Any = None
        self._cached_ctx: ctypes.c_void_p | None = None
        self._ctx_ptr_int: int = 0
        self._fast_exec_fn: Any = None
        self._fast_planes_ptr: int = 0
        self._fast_bias_ptr: int = 0
        self._fast_dev_idx: int = -1
        self._plan_on_gpu: bool = False
        self._finalizer: weakref.finalize | None = None
        self._fallback_aux_key: tuple[Any, ...] | None = None
        self._fallback_lib: Any = None
        self._fallback_ctx: ctypes.c_void_p | None = None
        self._cached_aux: Lsi4AuxTensors | None = None
        self._cached_aux_refs: list[torch.Tensor] = []

    @property
    def device(self) -> torch.device:
        """
        Return the resident `torch.device` of `self.lsi4_planes` (or CPU when uninitialized).

        Used by:
          - `prebuild_gpu_plan` and multimodal vision/audio parent wrapper helpers.
        Calls:
          - `torch.device`
        """
        p_buf = self._buffers.get("lsi4_planes")
        if isinstance(p_buf, torch.Tensor):
            return p_buf.device
        return torch.device("cpu")

    def set_lsi4_payload(
        self,
        desc_tensor: torch.Tensor,
        planes_tensor: torch.Tensor,
        companions: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """
        Bind the `64`-byte `lsi4_desc` header, compressed `lsi4_planes` `uint8` payload, and
        optional companion scale/zero-point tensors onto this convolution module at load time.

        Used by:
          - `integrations/lsi4_hf/weight_conversions.py:Lsi4Deserialize.convert`
        Calls:
          - `_destroy_plan`, `desc_from_tensor`, `code_to_torch_dtype`, `ensure_precomputed_companions`
        """
        self._destroy_plan()
        host_desc = desc_from_tensor(desc_tensor)
        self._host_desc = host_desc
        try:
            nat_dt = code_to_torch_dtype(int(host_desc.native_dtype))
            if nat_dt in (torch.bfloat16, torch.float16, torch.float32):
                self.compute_dtype = nat_dt
        except ValueError:
            pass
        self.register_buffer("lsi4_desc", desc_tensor.contiguous().view(torch.uint8))
        self.register_buffer("lsi4_planes", planes_tensor.contiguous().view(torch.uint8))
        if companions:
            for attr, val in companions.items():
                self.register_buffer(attr, val.contiguous())
        ensure_precomputed_companions(self, force=True)

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> "_Lsi4ConvNdBase":
        """
        Invalidate any compiled `Lsi4ConvPlan` and clear cached scalar companions before PyTorch
        relocates buffers across devices (`.to(...)` / `.cuda()` / `.cpu()`), then refresh
        pre-inverted companion scales on the destination device.

        Used by:
          - `torch.nn.Module._apply` during device or dtype transfers.
        Calls:
          - `_destroy_plan`, `clear_cached_companions`, `super()._apply`, `ensure_precomputed_companions`
        """
        self._destroy_plan()
        clear_cached_companions(self)
        res = super()._apply(fn, *args, **kwargs)
        if self.bias is not None and self.bias.dtype in (torch.bfloat16, torch.float16, torch.float32):
            self.compute_dtype = self.bias.dtype
        ensure_precomputed_companions(self)
        return res

    def _get_host_desc(self) -> TensorRuntimeDesc:
        """
        Decode and cache the `64`-byte `TensorRuntimeDesc` structure from `self.lsi4_desc`.

        Used by:
          - `_compile_plan` and `forward` in this class.
        Calls:
          - `integrations/lsi4_hf/abi.py:desc_from_tensor`
        """
        if self._host_desc is None:
            if self.lsi4_desc is None or self.lsi4_desc.numel() != 64:
                raise RuntimeError(
                    f"{type(self).__name__}({self.layer_name}) missing 64B lsi4_desc; dense fallback forbidden."
                )
            self._host_desc = desc_from_tensor(self.lsi4_desc)
        if self._host_desc.magic_ver != LSI4_DESC_MAGIC_V3:
            raise RuntimeError(f"{type(self).__name__}({self.layer_name}) invalid TensorRuntimeDesc magic.")
        return self._host_desc

    def _make_shape_c(self, batch_size: int, d_in: int, h_in: int, w_in: int) -> Lsi4Conv3dShapeC:
        """
        Populate an `80`-byte `Lsi4Conv3dShapeC` descriptor for `(batch_size, d_in, h_in, w_in)`.

        Used by:
          - `_compile_plan` and `forward` in this class.
        Calls:
          - `Lsi4Conv3dShapeC` (`abi.py`)
        """
        k_d, k_h, k_w = self.kernel_size_3d
        s_d, s_h, s_w = self.stride_3d
        p_d, p_h, p_w = self._shape_pad_3d
        dil_d, dil_h, dil_w = self.dilation_3d

        shape = Lsi4Conv3dShapeC()
        shape.batch_size = int(batch_size)
        shape.in_channels = self.in_channels
        shape.out_channels = self.out_channels
        shape.groups = self.groups
        shape.d_in = int(d_in)
        shape.h_in = int(h_in)
        shape.w_in = int(w_in)
        shape.k_d = k_d
        shape.k_h = k_h
        shape.k_w = k_w
        shape.stride_d = s_d
        shape.stride_h = s_h
        shape.stride_w = s_w
        shape.pad_d = p_d
        shape.pad_h = p_h
        shape.pad_w = p_w
        shape.dil_d = dil_d
        shape.dil_h = dil_h
        shape.dil_w = dil_w
        shape.padding_mode = CONV_PAD_ZERO
        return shape

    def _min_valid_spatial_3d(self) -> tuple[int, int, int]:
        """
        Compute minimum valid 5D input spatial dimensions `(d_in, h_in, w_in)` producing `>= 1`
        output elements along each axis when compiling a reusable `Lsi4ConvPlan` template.

        Used by:
          - `_compile_plan` in this class.
        Calls:
          - Pure integer arithmetic (`0` external calls).
        """
        k_d, k_h, k_w = self.kernel_size_3d
        p_d, p_h, p_w = self._shape_pad_3d
        dil_d, dil_h, dil_w = self.dilation_3d
        min_d = 1 if self.spatial_dims < 3 else max(1, dil_d * (k_d - 1) + 1 - 2 * p_d)
        min_h = 1 if self.spatial_dims < 2 else max(1, dil_h * (k_h - 1) + 1 - 2 * p_h)
        min_w = max(1, dil_w * (k_w - 1) + 1 - 2 * p_w)
        return (min_d, min_h, min_w)

    def _compute_output_spatial_3d(self, d_in: int, h_in: int, w_in: int) -> tuple[int, int, int]:
        """
        Compute 5D output spatial dimensions `(d_out, h_out, w_out)` and validate non-empty output.

        Used by:
          - `forward` in this class.
        Calls:
          - Pure integer arithmetic (`0` external calls).
        """
        k_d, k_h, k_w = self.kernel_size_3d
        s_d, s_h, s_w = self.stride_3d
        p_d, p_h, p_w = self._shape_pad_3d
        dil_d, dil_h, dil_w = self.dilation_3d

        num_d = d_in + 2 * p_d - dil_d * (k_d - 1) - 1
        num_h = h_in + 2 * p_h - dil_h * (k_h - 1) - 1
        num_w = w_in + 2 * p_w - dil_w * (k_w - 1) - 1
        if num_d < 0 or num_h < 0 or num_w < 0:
            raise ValueError(
                f"{type(self).__name__}({self.layer_name}): padded 5D input {(d_in, h_in, w_in)} "
                f"is smaller than effective dilated kernel {(k_d, k_h, k_w)} (dilation={self.dilation_3d})"
            )
        return (num_d // s_d + 1, num_h // s_h + 1, num_w // s_w + 1)

    def _compile_plan(
        self,
        device_id: int,
        planes: torch.Tensor,
        planes_cuda: bool,
        bias_ptr: int,
        allow_fallback: bool = False,
    ) -> bool:
        """
        Compile and cache `Lsi4ConvPlan` once via `conv_plan_create` and attach a cycle-free
        `weakref.finalize` teardown callback.

        Used by:
          - `prebuild_gpu_plan` and `forward` in this class.
        Calls:
          - `_destroy_plan`, `_get_host_desc`, `_min_valid_spatial_3d`, `_make_shape_c`,
            `ensure_precomputed_companions`, `get_runtime_context`, `build_aux_struct`,
            `conv_plan_create`, `ensure_torch_custom_ops_registered`, `weakref.finalize`
        """
        plan_key = (device_id, planes_cuda, int(planes.data_ptr()), int(planes.numel()), bias_ptr)
        if self._plan_ptr != 0 and self._plan_key == plan_key:
            return True

        self._destroy_plan()
        host_desc = self._get_host_desc()
        acc_mode = int(self.runtime_opts.get("accuracy_mode", int(host_desc.accuracy_mode)))
        if acc_mode not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
            raise ValueError(f"Non-lossless accuracy_mode {acc_mode} is forbidden.")

        ensure_precomputed_companions(self, force=True)
        lib, ctx = get_runtime_context(
            disabled_dtypes_mask=int(self.runtime_opts.get("disabled_dtypes_mask", 0)),
            backend_pref=int(self.runtime_opts.get("backend_pref", 0)),
            accuracy_mode=acc_mode,
            device_id=device_id,
            vram_max=self.runtime_opts.get("vram_max"),
            mem_max=self.runtime_opts.get("max_memory") or self.runtime_opts.get("mem_max"),
        )
        aux, aux_refs = build_aux_struct(
            self,
            out_features=self.out_channels,
            in_features=self.patch_features,
            planes_is_cuda=planes_cuda,
            bias_tensor=self.bias,
            weight_block_size=self.weight_block_size,
        )
        min_d, min_h, min_w = self._min_valid_spatial_3d()
        shape_c = self._make_shape_c(batch_size=1, d_in=min_d, h_in=min_h, w_in=min_w)
        plan_mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC if planes_cuda else MEM_FLAG_ALL_HOST

        try:
            plan_ptr = conv_plan_create(
                ctx=ctx,
                desc=host_desc,
                planes_ptr=int(planes.data_ptr()),
                planes_len=int(planes.numel()),
                aux_opt=aux,
                shape=shape_c,
                mem_flags=plan_mem_flags,
                lib=lib,
            )
        except RuntimeError:
            if allow_fallback:
                return False
            raise

        ensure_torch_custom_ops_registered()
        keep_refs: list[Any] = [planes, host_desc, shape_c]
        if self.bias is not None:
            keep_refs.append(self.bias)
        if aux is not None:
            keep_refs.append(aux)
        keep_refs.extend(aux_refs)

        self._plan_ptr = plan_ptr
        self._plan_key = plan_key
        self._plan_keep_refs = keep_refs
        self._cached_lib = lib
        self._cached_ctx = ctx
        self._ctx_ptr_int = int(ctx.value if isinstance(ctx, ctypes.c_void_p) else (ctx or 0))
        self._fast_exec_fn = getattr(lib.lib, "lsi4_conv_plan_exec", None)
        self._fast_planes_ptr = int(planes.data_ptr())
        self._fast_bias_ptr = bias_ptr
        self._fast_dev_idx = device_id
        self._plan_on_gpu = planes_cuda
        self._finalizer = weakref.finalize(self, _raw_free_conv_plan, lib, plan_ptr)
        return True

    def prebuild_gpu_plan(self, device: torch.device | str | None = None) -> bool:
        """
        Precompile and bind this convolution layer's reusable GPU `Lsi4ConvPlan` once on `device`
        prior to `CUDAGraph` capture or `torch.compile` tracing.

        Used by:
          - `integrations/lsi4_hf/modules.py:prebuild_all_lsi4_gpu_plans`
        Calls:
          - `ensure_torch_custom_ops_registered`, `_compile_plan`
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
        if not p_buf.is_contiguous():
            p_buf = p_buf.contiguous()
            self._buffers["lsi4_planes"] = p_buf
        bias_ptr = 0
        if self.bias is not None:
            if not self.bias.is_contiguous():
                self.bias.data = self.bias.data.contiguous()
            bias_ptr = int(self.bias.data_ptr())
        device_id = int(target_dev.index or 0)
        return self._compile_plan(
            device_id=device_id,
            planes=p_buf,
            planes_cuda=True,
            bias_ptr=bias_ptr,
            allow_fallback=False,
        )

    def _reshape_output_from_5d(
        self,
        y_5d: torch.Tensor,
        batch_size: int,
        d_out: int,
        h_out: int,
        w_out: int,
    ) -> torch.Tensor:
        """
        View a canonical `5D` `[B, C_out, D_out, H_out, W_out]` output tensor back to `3D`
        (`Conv1d`), `4D` (`Conv2d`), or `5D` (`Conv3d`) with zero copies.

        Used by:
          - `forward` in this class.
        Calls:
          - `torch.Tensor.view`
        """
        if self.spatial_dims == 1:
            return y_5d.view(batch_size, self.out_channels, w_out)
        if self.spatial_dims == 2:
            return y_5d.view(batch_size, self.out_channels, h_out, w_out)
        return y_5d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Execute grouped 1D, 2D, or 3D convolution directly over compressed `lsi4_planes` via
        `liblsi4.so:lsi4_conv_plan_exec` (`0` per-forward device allocations, `0` stream syncs on
        GPU tensors, and `0` dense weight unpacking).

        Used by:
          - PyTorch `nn.Module.__call__` across audio (`Whisper`, `Qwen2Audio`, `Wav2Vec2`),
            vision (`CLIP`, `SigLIP`, `LLaVA`), and video/multimodal (`Qwen2-VL`) models.
        Calls:
          - `F.pad` (strictly when asymmetric `"same"` padding or `padding_mode != "zeros"`),
            `_compute_output_spatial_3d`, `_compile_plan`, `conv_plan_exec`, `exec_conv3d_desc`,
            `current_hip_stream`, `torch_dtype_to_code`
        """
        expected_ndim = self.spatial_dims + 2
        if x.ndim != expected_ndim:
            raise ValueError(
                f"{type(self).__name__}({self.layer_name}): expected {expected_ndim}D input, "
                f"got {x.ndim}D {tuple(x.shape)}"
            )
        if int(x.shape[1]) != self.in_channels:
            raise ValueError(
                f"{type(self).__name__}({self.layer_name}): expected {self.in_channels} input channels "
                f"at dim 1, got {int(x.shape[1])} in {tuple(x.shape)}"
            )

        if self._needs_explicit_f_pad:
            if self.padding_mode == "zeros":
                x = F.pad(x, self._reversed_padding_repeated_twice, mode="constant", value=0.0)
            else:
                x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)

        batch_size = int(x.shape[0])
        if self.spatial_dims == 1:
            d_in, h_in, w_in = 1, 1, int(x.shape[2])
        elif self.spatial_dims == 2:
            d_in, h_in, w_in = 1, int(x.shape[2]), int(x.shape[3])
        else:
            d_in, h_in, w_in = int(x.shape[2]), int(x.shape[3]), int(x.shape[4])

        d_out, h_out, w_out = self._compute_output_spatial_3d(d_in, h_in, w_in)
        if batch_size == 0:
            y_empty = torch.empty(
                (0, self.out_channels, d_out, h_out, w_out),
                dtype=x.dtype,
                device=x.device,
            )
            return self._reshape_output_from_5d(y_empty, 0, d_out, h_out, w_out)

        x_5d = x.contiguous().view(batch_size, self.in_channels, d_in, h_in, w_in)

        if torch.compiler.is_compiling():
            if self._plan_ptr == 0 or self._ctx_ptr_int == 0:
                raise RuntimeError(
                    f"{type(self).__name__}({self.layer_name}): call prebuild_gpu_plan() before torch.compile."
                )
            act_code = TORCH_TO_DTYPE_CODE[x_5d.dtype]
            y_5d = torch.ops.lsi4.exec_conv_plan(
                x_5d,
                self._ctx_ptr_int,
                self._plan_ptr,
                self.out_channels,
                d_out,
                h_out,
                w_out,
                act_code,
                act_code,
            )
            return self._reshape_output_from_5d(y_5d, batch_size, d_out, h_out, w_out)

        # Fast GPU execution path using precompiled Lsi4ConvPlan.
        if self._plan_ptr != 0 and is_rocm_hip_tensor(x_5d):
            p_buf = self._buffers.get("lsi4_planes")
            cur_bias_ptr = (
                0
                if self.bias is None
                else (int(self.bias.data_ptr()) if self.bias.is_contiguous() else -1)
            )
            if (
                p_buf is not None
                and int(p_buf.data_ptr()) == self._fast_planes_ptr
                and cur_bias_ptr == self._fast_bias_ptr
                and (x_5d.device.index or 0) == self._fast_dev_idx
            ):
                act_code = torch_dtype_to_code(x_5d.dtype)
                y_5d = torch.empty(
                    (batch_size, self.out_channels, d_out, h_out, w_out),
                    dtype=x_5d.dtype,
                    device=x_5d.device,
                )
                stream_ptr = current_hip_stream(x_5d.device)
                conv_plan_exec(
                    ctx=self._cached_ctx,
                    plan_ptr=self._plan_ptr,
                    x_ptr=x_5d.data_ptr(),
                    y_ptr=y_5d.data_ptr(),
                    act_dtype=act_code,
                    out_dtype=act_code,
                    batch_size=batch_size,
                    d_in=d_in,
                    h_in=h_in,
                    w_in=w_in,
                    mem_flags=MEM_FLAG_HIP_DATA_HOST_DESC,
                    hip_stream=stream_ptr,
                    exec_fn=self._fast_exec_fn,
                    lib=self._cached_lib,
                    layer_name=self.layer_name,
                )
                return self._reshape_output_from_5d(y_5d, batch_size, d_out, h_out, w_out)

        if self.lsi4_planes is None or self.lsi4_desc is None or self.lsi4_planes.numel() == 0:
            raise RuntimeError(
                f"{type(self).__name__}({self.layer_name}) uninitialized lsi4_planes; dense fallback forbidden."
            )
        if not self.lsi4_planes.is_contiguous():
            self.lsi4_planes = self.lsi4_planes.contiguous()
        planes = self.lsi4_planes

        bias_ptr = 0
        if self.bias is not None:
            if not self.bias.is_contiguous():
                self.bias.data = self.bias.data.contiguous()
            bias_ptr = int(self.bias.data_ptr())

        orig_x_device = x_5d.device
        x_cuda = is_rocm_hip_tensor(x_5d)
        planes_cuda = is_rocm_hip_tensor(planes)
        stage_x_host = orig_x_device.type != "cpu" and not x_cuda
        if planes.device.type != "cpu" and not planes_cuda:
            planes = planes.detach().to("cpu").contiguous()
        x_exec = x_5d.detach().to("cpu").contiguous() if stage_x_host else x_5d
        device_id = (
            int(x_5d.device.index or 0)
            if x_cuda
            else (int(planes.device.index or 0) if planes_cuda else 0)
        )
        exec_mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC if x_cuda else MEM_FLAG_ALL_HOST
        stream_ptr = current_hip_stream(x_5d.device) if x_cuda else (
            current_hip_stream(planes.device) if planes_cuda else 0
        )

        act_code = torch_dtype_to_code(x_exec.dtype)
        y_5d = torch.empty(
            (batch_size, self.out_channels, d_out, h_out, w_out),
            dtype=x_exec.dtype,
            device="cpu" if stage_x_host else orig_x_device,
        )

        compiled = self._compile_plan(
            device_id=device_id,
            planes=planes,
            planes_cuda=planes_cuda,
            bias_ptr=bias_ptr,
            allow_fallback=(not x_cuda and not planes_cuda),
        )
        if compiled and self._plan_ptr != 0:
            conv_plan_exec(
                ctx=self._cached_ctx,
                plan_ptr=self._plan_ptr,
                x_ptr=x_exec.data_ptr(),
                y_ptr=y_5d.data_ptr(),
                act_dtype=act_code,
                out_dtype=act_code,
                batch_size=batch_size,
                d_in=d_in,
                h_in=h_in,
                w_in=w_in,
                mem_flags=exec_mem_flags,
                hip_stream=stream_ptr,
                exec_fn=self._fast_exec_fn,
                lib=self._cached_lib,
                layer_name=self.layer_name,
            )
            y_out = y_5d.to(orig_x_device) if stage_x_host else y_5d
            return self._reshape_output_from_5d(y_out, batch_size, d_out, h_out, w_out)

        # Descriptor execution path for pure-host CPU contexts without an active GPU plan binder.
        host_desc = self._get_host_desc()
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
            aux, aux_refs = build_aux_struct(
                self,
                out_features=self.out_channels,
                in_features=self.patch_features,
                planes_is_cuda=planes_cuda,
                bias_tensor=self.bias,
                weight_block_size=self.weight_block_size,
            )
            self._fallback_lib = lib
            self._fallback_ctx = ctx
            self._cached_aux = aux
            self._cached_aux_refs = aux_refs
            self._fallback_aux_key = fallback_key

        shape_c = self._make_shape_c(batch_size=batch_size, d_in=d_in, h_in=h_in, w_in=w_in)
        exec_conv3d_desc(
            ctx=self._fallback_ctx,
            desc=host_desc,
            planes_ptr=int(planes.data_ptr()),
            planes_len=int(planes.numel()),
            aux_opt=self._cached_aux,
            shape=shape_c,
            x_ptr=int(x_exec.data_ptr()),
            y_ptr=int(y_5d.data_ptr()),
            act_dtype=act_code,
            out_dtype=act_code,
            mem_flags=exec_mem_flags,
            hip_stream=stream_ptr,
            lib=self._fallback_lib,
            layer_name=self.layer_name,
        )
        y_out = y_5d.to(orig_x_device) if stage_x_host else y_5d
        return self._reshape_output_from_5d(y_out, batch_size, d_out, h_out, w_out)

    def _destroy_plan(self) -> None:
        """
        Release any cached native `Lsi4ConvPlan` handle via its `weakref.finalize` callback (or
        `conv_plan_destroy`) and reset all cached pointers and auxiliary references.

        Used by:
          - `set_lsi4_payload`, `_apply`, `_compile_plan`, `close`, and `__del__`.
        Calls:
          - `weakref.finalize.__call__`, `conv_plan_destroy`
        """
        self._fallback_aux_key = None
        self._fallback_lib = None
        self._fallback_ctx = None
        self._cached_aux = None
        self._cached_aux_refs = []

        fin = getattr(self, "_finalizer", None)
        self._finalizer = None
        ptr = getattr(self, "_plan_ptr", 0)
        lib = getattr(self, "_cached_lib", None)
        self._plan_ptr = 0
        self._ctx_ptr_int = 0
        self._plan_key = None
        self._plan_keep_refs = []
        self._cached_lib = None
        self._cached_ctx = None
        self._fast_exec_fn = None
        self._fast_planes_ptr = 0
        self._fast_bias_ptr = 0
        self._fast_dev_idx = -1
        self._plan_on_gpu = False

        if fin is not None:
            try:
                fin()
            except Exception:
                pass
        elif ptr:
            conv_plan_destroy(ptr, lib=lib)

    def close(self) -> None:
        """
        Explicitly release native `Lsi4ConvPlan` resources owned by this module.

        Used by:
          - Model teardown callers and unit tests.
        Calls:
          - `self._destroy_plan`
        """
        self._destroy_plan()

    def __del__(self) -> None:
        """
        Ensure native `Lsi4ConvPlan` handles are freed upon garbage collection.

        Used by:
          - Python garbage collector upon module finalization.
        Calls:
          - `self._destroy_plan`
        """
        try:
            self._destroy_plan()
        except Exception:
            pass

    def extra_repr(self) -> str:
        """
        Format diagnostic module configuration matching `torch.nn.Conv{1d,2d,3d}.extra_repr`.

        Used by:
          - `torch.nn.Module.__repr__`
        Calls:
          - String formatting (`0` external calls).
        """
        parts = [
            f"{self.in_channels}",
            f"{self.out_channels}",
            f"kernel_size={self.kernel_size}",
            f"stride={self.stride}",
        ]
        if self.padding != (0,) * self.spatial_dims:
            parts.append(f"padding={self.padding!r}")
        if self.dilation != (1,) * self.spatial_dims:
            parts.append(f"dilation={self.dilation}")
        if self.groups != 1:
            parts.append(f"groups={self.groups}")
        parts.append(f"bias={self.bias is not None}")
        if self.padding_mode != "zeros":
            parts.append(f"padding_mode={self.padding_mode!r}")
        return ", ".join(parts)


# --- Stage 3: Thin `1D` / `2D` / `3D` Subclasses, `BitLock*` Aliases & Conversion Factory ---


class Lsi4Conv1d(_Lsi4ConvNdBase):
    """
    Compressed `uint8` zero-decompression `1D` convolution layer (`3D` `[B, C_in, L]` -> `[B, C_out, L_out]`).

    Used by:
      - `build_lsi4_conv_from_torch_conv` and `Lsi4HfQuantizer._process_model_before_weight_loading`
      - Re-exported as `lsi4_hf.Lsi4Conv1d` and `bitlock.BitLockConv1d`
    Calls:
      - Inherits all execution and plan-lifecycle methods from `_Lsi4ConvNdBase`.
    """

    spatial_dims = 1


class Lsi4Conv2d(_Lsi4ConvNdBase):
    """
    Compressed `uint8` zero-decompression `2D` convolution layer (`4D` `[B, C_in, H, W]` -> `[B, C_out, H_out, W_out]`).

    Used by:
      - `build_lsi4_conv_from_torch_conv` and `Lsi4HfQuantizer._process_model_before_weight_loading`
      - Re-exported as `lsi4_hf.Lsi4Conv2d` and `bitlock.BitLockConv2d`
    Calls:
      - Inherits all execution and plan-lifecycle methods from `_Lsi4ConvNdBase`.
    """

    spatial_dims = 2


class Lsi4Conv3d(_Lsi4ConvNdBase):
    """
    Compressed `uint8` zero-decompression `3D` convolution layer (`5D` `[B, C_in, D, H, W]` -> `[B, C_out, D_out, H_out, W_out]`).

    Used by:
      - `build_lsi4_conv_from_torch_conv` and `Lsi4HfQuantizer._process_model_before_weight_loading`
      - Re-exported as `lsi4_hf.Lsi4Conv3d` and `bitlock.BitLockConv3d`
    Calls:
      - Inherits all execution and plan-lifecycle methods from `_Lsi4ConvNdBase`.
    """

    spatial_dims = 3


BitLockConv1d = Lsi4Conv1d
BitLockConv2d = Lsi4Conv2d
BitLockConv3d = Lsi4Conv3d

_TORCH_CONV_TO_LSI4: dict[type[nn.Module], type[_Lsi4ConvNdBase]] = {
    nn.Conv1d: Lsi4Conv1d,
    nn.Conv2d: Lsi4Conv2d,
    nn.Conv3d: Lsi4Conv3d,
}


def build_lsi4_conv_from_torch_conv(
    module: nn.Conv1d | nn.Conv2d | nn.Conv3d,
    has_bias: bool,
    bias_dtype: torch.dtype,
    planes_byte_len: int = 0,
    runtime_opts: dict[str, Any] | None = None,
    weight_block_size: tuple[int, int] | list[int] | None = None,
    layer_name: str = "",
) -> _Lsi4ConvNdBase:
    """
    Construct the matching `Lsi4Conv1d`, `Lsi4Conv2d`, or `Lsi4Conv3d` replacement module from an
    existing `nn.Conv1d`, `nn.Conv2d`, or `nn.Conv3d` instance with zero duplicated attribute mapping.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `Lsi4Conv1d`, `Lsi4Conv2d`, `Lsi4Conv3d`
    """
    conv_cls: type[_Lsi4ConvNdBase] | None = None
    for torch_cls, cand_cls in _TORCH_CONV_TO_LSI4.items():
        if isinstance(module, torch_cls):
            conv_cls = cand_cls
            break
    if conv_cls is None:
        raise TypeError(f"Expected nn.Conv1d/Conv2d/Conv3d, got {type(module).__name__}")

    orig_w = getattr(module, "weight", None)
    comp_dt = (
        orig_w.dtype
        if (isinstance(orig_w, torch.Tensor) and orig_w.is_floating_point())
        else bias_dtype
    )
    return conv_cls(
        in_channels=module.in_channels,
        out_channels=module.out_channels,
        kernel_size=module.kernel_size,
        stride=module.stride,
        padding=module.padding,
        dilation=module.dilation,
        groups=module.groups,
        bias=has_bias,
        padding_mode=module.padding_mode,
        planes_byte_len=planes_byte_len,
        runtime_opts=runtime_opts,
        weight_block_size=weight_block_size,
        layer_name=layer_name,
        bias_dtype=bias_dtype,
        compute_dtype=comp_dt,
    )


__all__ = [
    "BitLockConv1d",
    "BitLockConv2d",
    "BitLockConv3d",
    "Lsi4Conv1d",
    "Lsi4Conv2d",
    "Lsi4Conv3d",
    "_Lsi4ConvNdBase",
    "build_lsi4_conv_from_torch_conv",
]
