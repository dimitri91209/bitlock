# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Low-level `ctypes` foreign-function-interface bindings matching Rust `engine/src/` and C
`include/lsi4_runtime.h` bit-for-bit (`64`-byte `TensorRuntimeDesc`, `32`-byte `Lsi4RuntimeOpts`,
`96`-byte `Lsi4AuxTensors`, `40`-byte `Lsi4MoeProjInputC`, `120`-byte `Lsi4MoeExpertTripletC`,
`80`-byte `Lsi4Conv3dShapeC`, and `56`-byte `Lsi4RuntimeTelemetry`).

Chronological execution order in this module:
  1. Binary format magic words, structure byte-size constants, lossless accuracy-mode codes,
     data-type codes, disable-mask bit flags, tensor role codes, memory-residency flags,
     scale-layout kinds, convolution padding modes, and descriptor flag bits (evaluated at import time).
  2. Fixed-size C-application-binary-interface `ctypes.Structure` definitions and compile-time
     byte-size / field-offset assertions (`TensorRuntimeDesc`, `Lsi4RuntimeOpts`, `Lsi4AuxTensors`,
     `Lsi4MoeProjInputC`, `Lsi4MoeExpertTripletC`, `Lsi4Conv3dShapeC`, `Lsi4RuntimeTelemetry`).
  3. PyTorch `torch.dtype` <-> integer data-type code bijections (`torch_dtype_to_code`,
     `code_to_torch_dtype`).
  4. Shared-library path discovery (`_find_liblsi4_path`), `ctypes.CDLL` symbol binding (`_LibLsi4`,
     `get_lib`), disabled-data-type mask parsing (`parse_disabled_dtypes_str`), and process-cached
     runtime context creation / teardown (`get_runtime_context`, `_cleanup_contexts`).
  5. Per-tensor descriptor decoding (`desc_from_tensor`), active graphics-processor stream lookup
     (`current_hip_stream`), shared Linear / `ExactFunnel` C-ABI plan & descriptor helpers
     (`query_v3_plane_b_split`, `linear_plan_create`, `linear_plan_exec`, `linear_plan_destroy`,
     `linear_desc_exec`), Mixture-of-Experts C-ABI plan/execution wrappers, grouped 1D/2D/3D
     convolution C-ABI plan/execution wrappers (`conv_plan_create`, `conv_plan_exec`,
     `conv_plan_destroy`, `exec_conv3d_desc`), and telemetry counter queries
     (`reset_telemetry`, `get_telemetry`).

Used by:
  - `integrations/lsi4_hf/companion_tensors.py` (`build_aux_struct`, `resolve_exec_placement`)
  - `integrations/lsi4_hf/linear.py` (`Lsi4Linear`)
  - `integrations/lsi4_hf/embedding.py` (`Lsi4Embedding`)
  - `integrations/lsi4_hf/conv.py` (`Lsi4Conv1d`, `Lsi4Conv2d`, `Lsi4Conv3d`)
  - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeExperts`, `BitLockMoeExperts`)
  - `integrations/lsi4_hf/checkpoint_loader.py` (`SAFETENSORS_DTYPE_ELEM_BYTES`, `SAFETENSORS_DTYPE_TO_LSI4_CODE`)
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer`, `Lsi4Deserialize`, `Lsi4Dequantize`)
  - `integrations/lsi4_vllm/{linear_method.py, moe_method.py, test_vllm_plugin.py}`
  - `scripts/{run_checkpoint.py, verify_model_equivalence.py, verify_external_checkpoint.py, update_verified_results.py}`
Calls:
  - `liblsi4.so` / `libbitlock.so` exported C functions via `ctypes.CDLL`
  - `integrations/lsi4_hf/options.py` (`BACKEND_ENV_KEYS`, `DISABLE_DTYPES_ENV_KEYS`,
    `backend_pref_code`, `first_env_value`, `parse_size_bytes`, `resolve_runtime_memory_budgets`)
"""

from __future__ import annotations

import atexit
import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - allows pure-stdlib callers to import constants without PyTorch
    torch = None  # type: ignore[assignment]

from .options import (
    BACKEND_ENV_KEYS,
    DISABLE_DTYPES_ENV_KEYS,
    backend_pref_code,
    first_env_value,
    parse_size_bytes,
    resolve_runtime_memory_budgets,
)

# --- Stage 1: Binary Format Magic Constants & Canonical C-ABI Enumerants ---

# Little-endian 32-bit ASCII magic headers ("LSI3" for 64-byte descriptors, "L3MC" for multi-chunk planes).
LSI4_DESC_MAGIC_V3 = 0x3349534C
LSI4_MC_PLANES_MAGIC_V3 = 0x434D334C

# Exact C-ABI structure byte-size constants matching `include/lsi4_runtime.h`.
LSI4_RUNTIME_OPTS_SIZE = 32
LSI4_AUX_TENSORS_SIZE = 96
LSI4_DESC_SIZE = 64
LSI4_MOE_PROJ_INPUT_SIZE = 40
LSI4_MOE_EXPERT_TRIPLET_SIZE = 120
LSI4_CONV3D_SHAPE_SIZE = 80

# Spatial boundary padding mode (`Lsi4ConvPaddingMode` in `include/lsi4_runtime.h`).
CONV_PAD_ZERO = 0

# Lossless accuracy-mode codes (`Lsi4AccuracyMode`: strictly 0 or 1, zero lossy mode codes).
ACCURACY_STRICT_BITWISE = 0
ACCURACY_OUTPUT_REFERRED = 1

# Canonical integer `dtype_code` constants matching `include/lsi4_runtime.h` bit-for-bit.
DTYPE_AUTO = 0
DTYPE_F8_E5M2 = 1
DTYPE_F8_E4M3 = 2
DTYPE_BF16 = 3
DTYPE_F16 = 4
DTYPE_F32 = 5
DTYPE_F64 = 6
DTYPE_I8 = 7
DTYPE_U8 = 8
DTYPE_I4_PACKED = 9
DTYPE_NVFP4 = 10
DTYPE_U4_PACKED = 11
DTYPE_NF4_PACKED = 12
DTYPE_I32 = 13
DTYPE_I64 = 14
DTYPE_U16 = 15
DTYPE_I16 = 16
DTYPE_U32 = 17
DTYPE_U64 = 18
DTYPE_BOOL = 19
DTYPE_OTHER = 20
DTYPE_UE4M3 = 21
DTYPE_E8M0 = 22

# Bitmask flags disabling individual output quantization formats (`Lsi4TensorRuntimeDesc.disabled_dtypes_mask`).
DISABLE_BIT_FP4 = 1 << 0
DISABLE_BIT_SPARSE_INT4 = 1 << 1
DISABLE_BIT_DENSE_INT4 = 1 << 2
DISABLE_BIT_INT4 = DISABLE_BIT_SPARSE_INT4 | DISABLE_BIT_DENSE_INT4
DISABLE_BIT_FP8 = 1 << 3
DISABLE_BIT_INT8 = 1 << 4
DISABLE_BIT_BF16 = 1 << 5
DISABLE_BIT_FP16 = 1 << 6
DISABLE_BIT_FP32 = 1 << 7
DISABLE_BIT_F64 = 1 << 8

# Structural tensor role codes (`Lsi4TensorRuntimeDesc.role`) classifying layers during quantization and runtime dispatch.
ROLE_GENERIC_ND = 0
ROLE_LINEAR_WEIGHT_2D = 1
ROLE_MOE_EXPERT_3D = 2
ROLE_EMBED_OR_TIED_LM_HEAD = 3
ROLE_MOE_ROUTER_GATE = 4
ROLE_NORM_SCALE_BIAS_1D = 5
ROLE_CONV1D_WEIGHT = 6
ROLE_GDN_RECURRENT_STATE = 7
ROLE_COMPANION_SCALE_OR_ZERO = 8

# Pointer-residency flags (`mem_flags`) passed to `lsi4_exec_*` entrypoints.
MEM_FLAG_ALL_HOST = 0
MEM_FLAG_HIP_DATA_HOST_DESC = 1
MEM_FLAG_AUTO = 2
MEM_FLAG_ALL_HIP_DEVICE = 3
MEM_FLAG_MOE_TORCH_STAGE_RNE = 0x100

# High-bit `sibling_tag` flag opting `OlmoeForCausalLM` linear/router plans into RDNA 4 cyclic `StaggerU` + pre-WMMA CSR patch.
SIBLING_TAG_TORCH_STAGE_RNE = 1 << 31
SIBLING_TAG_VALUE_MASK = 0x7FFFFFFF

# Companion-tensor pointer-residency flags (`Lsi4AuxTensors.aux_mem_flags`).
AUX_MEM_INHERIT = 0
AUX_MEM_HOST = 1
AUX_MEM_HIP_DEVICE = 2

# Companion weight-scale layout kinds (`Lsi4AuxTensors.scale_kind`).
SCALE_KIND_NONE = 0
SCALE_KIND_SCALAR = 1
SCALE_KIND_PER_ROW = 2
SCALE_KIND_PER_BLK16 = 3
SCALE_KIND_BLOCK2D_INV = 4
SCALE_KIND_GROUP_WISE = 5
SCALE_KIND_PER_COL = 6

# Per-tensor feature and companion-presence bit flags (`Lsi4TensorRuntimeDesc.flags`).
DESC_FLAG_STRICT = 1 << 0
DESC_FLAG_HAS_SCALE = 1 << 1
DESC_FLAG_HAS_SCALE2 = 1 << 2
DESC_FLAG_HAS_QZEROS = 1 << 3
DESC_FLAG_HAS_W_SUM = 1 << 4
DESC_FLAG_HAS_SIGN_MASK = 1 << 5
DESC_FLAG_HAS_SIMHASH_FUNNEL = 1 << 6
DESC_FLAG_HAS_POST_SCALE = 1 << 7
DESC_FLAG_TIED_EMBED_LM_HEAD = 1 << 8
DESC_FLAG_HAS_INPUT_SCALE = 1 << 9
DESC_FLAG_HAS_BIAS = 1 << 10
DESC_FLAG_IS_MULTI_CHUNK_PLANES = 1 << 11
DESC_FLAG_IS_PASSTHROUGH = 1 << 12
DESC_FLAG_HAS_WEIGHT_SCALE_INV = 1 << 13
DESC_FLAG_EVEN_ODD_SINGLEBUF = 1 << 14
DESC_FLAG_USE_24BIT_ACT_LOW = 1 << 15

# Pre-swizzled multi-slice 4-bit integer and 8-bit integer plane encoding tags.
ENC_MULTI_SLICE_INT4 = 31
ENC_SWIZZLED_INT8 = 32

# `V3PlaneEntry.plane_flags` bit flags matching `engine/src/common/gpu_abi_layout.rs` bit-for-bit.
PLANE_FLAG_H64 = 1 << 0
PLANE_FLAG_PLANE_B = 1 << 1
PLANE_FLAG_SIDEBAND = 1 << 2
PLANE_FLAG_SWIZZLED_EVEN_ODD = 1 << 3
PLANE_FLAG_INDEXED_BLOCKS = 1 << 4
PLANE_FLAG_NATIVE_REMAINDER = 1 << 5
PLANE_FLAG_CSR_PATCH = 1 << 6

# Sideband `V3PlaneEntry.tier_id` codes matching `engine/src/common/gpu_abi_layout.rs` bit-for-bit.
PLANE_TIER_BLOCK_TAGS = 0x80
PLANE_TIER_SCALE = 0x82
PLANE_TIER_ZERO_POINT = 0x83
PLANE_TIER_G_IDX = 0x84
PLANE_TIER_W_SUM = 0x85
PLANE_TIER_SIGN_MASK = 0x86
PLANE_TIER_SIMHASH = 0x87
PLANE_TIER_ROW_ENVELOPE = 0x88
PLANE_TIER_RESIDUAL_B = 0x89
PLANE_TIER_BIAS = 0x8A
PLANE_ID_GPU_EXEC_META = 0x8B

# Exact 16-entry signed 4-bit `E2M1` lookup table (`0..15` -> exact float value) for `NVFP4`.
E2M1_LUT: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


# --- Stage 2: Fixed-Layout C-ABI Structures & Compile-Time Offset Checks ---


class TensorRuntimeDesc(ctypes.Structure):
    """
    Exact `64`-byte C-compatible tensor runtime descriptor matching `Lsi4TensorRuntimeDesc`
    in `include/lsi4_runtime.h` and Rust `#[repr(C)]` layout bit-for-bit.

    Stores static tensor dimensions (`m_rows`, `k_cols`, `num_experts`), original data type,
    active tier mask, 64-element Walsh-Hadamard SplitMix64 sign seed (`sign_seed_u64`),
    pre-resolved tensor/post/input/downstream scales, and total byte length of `lsi4_planes`.

    Used by:
      - `desc_from_tensor` in this module
      - `integrations/lsi4_hf/{linear.py, embedding.py, quantizer.py}`
      - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
      - `scripts/verify_model_equivalence.py`
    """

    _fields_ = [
        ("magic_ver", ctypes.c_uint32),             # byte offset +0
        ("role", ctypes.c_uint8),                   # byte offset +4
        ("native_dtype", ctypes.c_uint8),           # byte offset +5
        ("transform_kind", ctypes.c_uint8),         # byte offset +6
        ("encoding_variant", ctypes.c_uint8),       # byte offset +7
        ("accuracy_mode", ctypes.c_uint8),          # byte offset +8
        ("residency_hint", ctypes.c_uint8),         # byte offset +9
        ("flags", ctypes.c_uint16),                 # byte offset +10
        ("tier_mask", ctypes.c_uint8),              # byte offset +12
        ("basis_flags", ctypes.c_uint8),            # byte offset +13
        ("dispersion_mod_b", ctypes.c_uint16),      # byte offset +14
        ("m_rows", ctypes.c_uint32),                # byte offset +16
        ("k_cols", ctypes.c_uint32),                # byte offset +20
        ("num_experts", ctypes.c_uint32),           # byte offset +24
        ("disabled_dtypes_mask", ctypes.c_uint32),  # byte offset +28
        ("sign_seed_u64", ctypes.c_uint64),         # byte offset +32
        ("tensor_scale_secondary", ctypes.c_float), # byte offset +40
        ("post_scale_f32", ctypes.c_float),         # byte offset +44
        ("input_scale_f32", ctypes.c_float),        # byte offset +48
        ("downstream_alpha_f32", ctypes.c_float),   # byte offset +52
        ("planes_byte_len", ctypes.c_uint64),       # byte offset +56
    ]


class Lsi4RuntimeOpts(ctypes.Structure):
    """
    Exact `32`-byte C-compatible runtime context options structure matching `Lsi4RuntimeOpts`
    in `include/lsi4_runtime.h`.

    Used by:
      - `get_runtime_context` and `_LibLsi4._bind` in this module.
    """

    _fields_ = [
        ("size_bytes", ctypes.c_uint32),            # byte offset +0 (must equal 32)
        ("disabled_dtypes_mask", ctypes.c_uint32),  # byte offset +4
        ("backend_pref", ctypes.c_uint8),           # byte offset +8 (0=Auto, 1=CPU, 2=HIP, 3=Vulkan)
        ("honor_env", ctypes.c_uint8),              # byte offset +9
        ("accuracy_mode", ctypes.c_uint8),          # byte offset +10 (0=strict bitwise lossless, 1=compact value-exact lossless)
        ("flags", ctypes.c_uint8),                  # byte offset +11 (bit 0=allow_vram_resident, bit 1=prefer_swmmac)
        ("device_id", ctypes.c_int32),              # byte offset +12
        ("vram_max_bytes", ctypes.c_uint64),        # byte offset +16
        ("mem_max_bytes", ctypes.c_uint64),         # byte offset +24
    ]


class Lsi4AuxTensors(ctypes.Structure):
    """
    Exact `96`-byte C-compatible companion-tensor pointer table matching `Lsi4AuxTensors`
    in `include/lsi4_runtime.h`.

    Binds optional per-tensor companion scales (`weight_scale_ptr`, `weight_scale_2_ptr`,
    `input_scale_ptr`, `k_scale_ptr`, `v_scale_ptr`), zero-points (`qzeros_ptr`), group-index
    permutation vectors (`g_idx_ptr`), and additive bias vectors (`bias_ptr`) without copying.

    Used by:
      - `integrations/lsi4_hf/companion_tensors.py` (`build_aux_struct`, `build_aux_struct_from_mapping`)
      - `integrations/lsi4_hf/{linear.py, embedding.py, quantizer.py}`
      - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
    """

    _fields_ = [
        ("size_bytes", ctypes.c_uint32),            # byte offset +0 (must equal 96)
        ("scale_dtype", ctypes.c_uint8),            # byte offset +4
        ("scale_kind", ctypes.c_uint8),             # byte offset +5
        ("bias_dtype", ctypes.c_uint8),             # byte offset +6
        ("zero_dtype", ctypes.c_uint8),             # byte offset +7
        ("group_size", ctypes.c_uint32),            # byte offset +8
        ("scale_rows", ctypes.c_uint32),            # byte offset +12
        ("scale_cols", ctypes.c_uint32),            # byte offset +16
        ("aux_mem_flags", ctypes.c_uint32),         # byte offset +20
        ("weight_scale_ptr", ctypes.c_uint64),      # byte offset +24
        ("weight_scale_2_ptr", ctypes.c_uint64),    # byte offset +32
        ("qzeros_ptr", ctypes.c_uint64),            # byte offset +40
        ("g_idx_ptr", ctypes.c_uint64),             # byte offset +48
        ("input_scale_ptr", ctypes.c_uint64),       # byte offset +56
        ("bias_ptr", ctypes.c_uint64),              # byte offset +64
        ("k_scale_ptr", ctypes.c_uint64),           # byte offset +72
        ("v_scale_ptr", ctypes.c_uint64),           # byte offset +80
        ("scale_inv_block_n", ctypes.c_uint16),     # byte offset +88
        ("scale_inv_block_k", ctypes.c_uint16),     # byte offset +90
        ("reserved", ctypes.c_uint32),              # byte offset +92
    ]


class Lsi4MoeProjInputC(ctypes.Structure):
    """
    Exact `40`-byte C-compatible Mixture-of-Experts projection input descriptor matching
    `Lsi4MoeProjInputC` in `include/lsi4_runtime.h` and Rust `#[repr(C)]` layout bit-for-bit.

    Binds one Mixture-of-Experts weight matrix (either stacked 3D `[num_experts, m_rows, k_cols]`
    or single-expert 2D `[m_rows, k_cols]`) together with its encoded `.lsi4_planes` or passthrough
    weight slice, optional `96`-byte `Lsi4AuxTensors` companion bundle, and pointer residency flags.

    Used by:
      - `Lsi4MoeExpertTripletC`, `_LibLsi4._setup_signatures`, and `moe_experts_plan_create_stacked`
      - `integrations/lsi4_hf/moe_experts.py` (`build_moe_proj_input_from_buffers`, `build_moe_proj_input`)
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod._compile_plan`)
    """

    _fields_ = [
        ("desc", ctypes.POINTER(TensorRuntimeDesc)),  # byte offset +0
        ("planes_ptr", ctypes.c_void_p),              # byte offset +8
        ("planes_len", ctypes.c_uint64),              # byte offset +16
        ("aux_opt", ctypes.POINTER(Lsi4AuxTensors)),  # byte offset +24
        ("mem_flags", ctypes.c_uint32),               # byte offset +32
        ("reserved", ctypes.c_uint32),                # byte offset +36
    ]


class Lsi4MoeExpertTripletC(ctypes.Structure):
    """
    Exact `120`-byte C-compatible SwiGLU Mixture-of-Experts `(gate, up, down)` expert descriptor
    matching `Lsi4MoeExpertTripletC` in `include/lsi4_runtime.h` bit-for-bit.

    Used by:
      - `_LibLsi4._setup_signatures`, `exec_moe_experts`, and `moe_experts_plan_create_per_expert`
      - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeExperts.prebuild_plan`)
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod._compile_plan`)
    """

    _fields_ = [
        ("gate", Lsi4MoeProjInputC),  # byte offset +0  (40 bytes)
        ("up", Lsi4MoeProjInputC),    # byte offset +40 (40 bytes)
        ("down", Lsi4MoeProjInputC),  # byte offset +80 (40 bytes)
    ]


class Lsi4Conv3dShapeC(ctypes.Structure):
    """
    Exact `80`-byte (`20 x uint32_t`) C-compatible spatial convolution geometry descriptor matching
    `Lsi4Conv3dShapeC` in `include/lsi4_runtime.h` and Rust `#[repr(C)]` layout bit-for-bit.

    Unifies grouped `Conv1d` (`d_in=h_in=k_d=k_h=stride_d=stride_h=dil_d=dil_h=1`, `pad_d=pad_h=0`),
    grouped `Conv2d` (`d_in=k_d=stride_d=dil_d=1`, `pad_d=0`), and grouped `Conv3d` without runtime
    weight repacking.

    Used by:
      - `_LibLsi4._setup_signatures`, `conv_plan_create`, and `exec_conv3d_desc` in this module
      - `integrations/lsi4_hf/conv.py` (`_Lsi4ConvNdBase`, `Lsi4Conv1d`, `Lsi4Conv2d`, `Lsi4Conv3d`)
    """

    _fields_ = [
        ("batch_size", ctypes.c_uint32),    # byte offset +0
        ("in_channels", ctypes.c_uint32),   # byte offset +4
        ("out_channels", ctypes.c_uint32),  # byte offset +8
        ("groups", ctypes.c_uint32),        # byte offset +12
        ("d_in", ctypes.c_uint32),          # byte offset +16
        ("h_in", ctypes.c_uint32),          # byte offset +20
        ("w_in", ctypes.c_uint32),          # byte offset +24
        ("k_d", ctypes.c_uint32),           # byte offset +28
        ("k_h", ctypes.c_uint32),           # byte offset +32
        ("k_w", ctypes.c_uint32),           # byte offset +36
        ("stride_d", ctypes.c_uint32),      # byte offset +40
        ("stride_h", ctypes.c_uint32),      # byte offset +44
        ("stride_w", ctypes.c_uint32),      # byte offset +48
        ("pad_d", ctypes.c_uint32),         # byte offset +52
        ("pad_h", ctypes.c_uint32),         # byte offset +56
        ("pad_w", ctypes.c_uint32),         # byte offset +60
        ("dil_d", ctypes.c_uint32),         # byte offset +64
        ("dil_h", ctypes.c_uint32),         # byte offset +68
        ("dil_w", ctypes.c_uint32),         # byte offset +72
        ("padding_mode", ctypes.c_uint32),  # byte offset +76
    ]


class Lsi4RuntimeTelemetry(ctypes.Structure):
    """
    Exact `56`-byte C-compatible kernel-dispatch telemetry counter structure matching
    `Lsi4RuntimeTelemetry` in `include/lsi4_runtime.h`.

    Used by:
      - `get_telemetry` in this module
      - `scripts/{verify_model_equivalence.py, verify_external_checkpoint.py}`
    """

    _fields_ = [
        ("matrix_core_launches", ctypes.c_uint64),
        ("h64_act_quant_launches", ctypes.c_uint64),
        ("act_cache_hits", ctypes.c_uint64),
        ("embed_gpu_launches", ctypes.c_uint64),
        ("hipblaslt_float_launches", ctypes.c_uint64),
        ("scratch_unpack_launches", ctypes.c_uint64),
        ("stream_sync_calls", ctypes.c_uint64),
    ]


class Lsi4ModelRunnerInfo(ctypes.Structure):
    """
    Exact `64`-byte C-compatible full-model runner metadata structure matching
    `Lsi4ModelRunnerInfo` in `include/lsi4_runtime.h`.

    Used by:
      - `integrations/lsi4_hf/engine_runner.py` (`BitLockEngineRunner`)
      - `_LibLsi4._setup_signatures` in this module.
    """

    _fields_ = [
        ("active_backend", ctypes.c_uint32),
        ("arch_code", ctypes.c_uint32),
        ("is_bitlock_checkpoint", ctypes.c_uint32),
        ("act_dtype", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("bitlock_plan_count", ctypes.c_uint32),
        ("native_raw_op_count", ctypes.c_uint32),
        ("weight_vram_bytes", ctypes.c_uint64),
        ("checkpoint_disk_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
    ]


# Verify exact C-ABI structure byte sizes and field offsets at import time.
assert ctypes.sizeof(TensorRuntimeDesc) == 64
assert ctypes.sizeof(Lsi4RuntimeOpts) == 32
assert ctypes.sizeof(Lsi4AuxTensors) == 96
assert ctypes.sizeof(Lsi4MoeProjInputC) == 40
assert ctypes.alignment(Lsi4MoeProjInputC) == 8
assert ctypes.sizeof(Lsi4MoeExpertTripletC) == 120
assert ctypes.alignment(Lsi4MoeExpertTripletC) == 8
assert ctypes.sizeof(Lsi4Conv3dShapeC) == LSI4_CONV3D_SHAPE_SIZE == 80
assert ctypes.alignment(Lsi4Conv3dShapeC) == 4
assert ctypes.sizeof(Lsi4RuntimeTelemetry) == 56
assert ctypes.sizeof(Lsi4ModelRunnerInfo) == 64
assert TensorRuntimeDesc.magic_ver.offset == 0
assert TensorRuntimeDesc.role.offset == 4
assert TensorRuntimeDesc.native_dtype.offset == 5
assert TensorRuntimeDesc.flags.offset == 10
assert TensorRuntimeDesc.m_rows.offset == 16
assert TensorRuntimeDesc.k_cols.offset == 20
assert TensorRuntimeDesc.num_experts.offset == 24
assert TensorRuntimeDesc.disabled_dtypes_mask.offset == 28
assert TensorRuntimeDesc.sign_seed_u64.offset == 32
assert TensorRuntimeDesc.tensor_scale_secondary.offset == 40
assert TensorRuntimeDesc.planes_byte_len.offset == 56
assert Lsi4MoeProjInputC.desc.offset == 0
assert Lsi4MoeProjInputC.planes_ptr.offset == 8
assert Lsi4MoeProjInputC.planes_len.offset == 16
assert Lsi4MoeProjInputC.aux_opt.offset == 24
assert Lsi4MoeProjInputC.mem_flags.offset == 32
assert Lsi4MoeProjInputC.reserved.offset == 36
assert Lsi4MoeExpertTripletC.gate.offset == 0
assert Lsi4MoeExpertTripletC.up.offset == 40
assert Lsi4MoeExpertTripletC.down.offset == 80
assert Lsi4Conv3dShapeC.batch_size.offset == 0
assert Lsi4Conv3dShapeC.in_channels.offset == 4
assert Lsi4Conv3dShapeC.out_channels.offset == 8
assert Lsi4Conv3dShapeC.groups.offset == 12
assert Lsi4Conv3dShapeC.d_in.offset == 16
assert Lsi4Conv3dShapeC.h_in.offset == 20
assert Lsi4Conv3dShapeC.w_in.offset == 24
assert Lsi4Conv3dShapeC.k_d.offset == 28
assert Lsi4Conv3dShapeC.k_h.offset == 32
assert Lsi4Conv3dShapeC.k_w.offset == 36
assert Lsi4Conv3dShapeC.stride_d.offset == 40
assert Lsi4Conv3dShapeC.stride_h.offset == 44
assert Lsi4Conv3dShapeC.stride_w.offset == 48
assert Lsi4Conv3dShapeC.pad_d.offset == 52
assert Lsi4Conv3dShapeC.pad_h.offset == 56
assert Lsi4Conv3dShapeC.pad_w.offset == 60
assert Lsi4Conv3dShapeC.dil_d.offset == 64
assert Lsi4Conv3dShapeC.dil_h.offset == 68
assert Lsi4Conv3dShapeC.dil_w.offset == 72
assert Lsi4Conv3dShapeC.padding_mode.offset == 76


# --- Stage 3: PyTorch Data-Type <-> C-ABI Integer Code Bijections ---

if torch is not None:
    TORCH_TO_DTYPE_CODE: dict[torch.dtype, int] = {
        torch.float8_e5m2: DTYPE_F8_E5M2,
        torch.float8_e4m3fn: DTYPE_F8_E4M3,
        torch.bfloat16: DTYPE_BF16,
        torch.float16: DTYPE_F16,
        torch.float32: DTYPE_F32,
        torch.float64: DTYPE_F64,
        torch.int8: DTYPE_I8,
        torch.uint8: DTYPE_U8,
        torch.int32: DTYPE_I32,
        torch.int64: DTYPE_I64,
        torch.int16: DTYPE_I16,
        torch.bool: DTYPE_BOOL,
    }

    DTYPE_CODE_TO_TORCH: dict[int, torch.dtype] = {
        DTYPE_F8_E5M2: torch.float8_e5m2,
        DTYPE_F8_E4M3: torch.float8_e4m3fn,
        DTYPE_BF16: torch.bfloat16,
        DTYPE_F16: torch.float16,
        DTYPE_F32: torch.float32,
        DTYPE_F64: torch.float64,
        DTYPE_I8: torch.int8,
        DTYPE_U8: torch.uint8,
        DTYPE_I32: torch.int32,
        DTYPE_I64: torch.int64,
        DTYPE_I16: torch.int16,
        DTYPE_BOOL: torch.bool,
    }
else:  # pragma: no cover
    TORCH_TO_DTYPE_CODE = {}
    DTYPE_CODE_TO_TORCH = {}


def torch_dtype_to_code(dt: "torch.dtype") -> int:
    """
    Map a PyTorch `torch.dtype` to its canonical `DTYPE_*` integer code for C-ABI calls.

    Used by:
      - `integrations/lsi4_hf/{companion_tensors.py, linear.py, embedding.py, quantizer.py}`
      - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
    Calls:
      - Dictionary lookup on `TORCH_TO_DTYPE_CODE`.
    """
    if dt not in TORCH_TO_DTYPE_CODE:
        raise TypeError(f"Unsupported torch dtype for lsi4 C-ABI: {dt}")
    return TORCH_TO_DTYPE_CODE[dt]


def code_to_torch_dtype(code: int) -> "torch.dtype":
    """
    Map a canonical `DTYPE_*` integer code back to its native PyTorch `torch.dtype`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4Dequantize.convert`, `Lsi4HfQuantizer._process_model_before_weight_loading`)
    Calls:
      - Dictionary lookup on `DTYPE_CODE_TO_TORCH`.
    """
    if code not in DTYPE_CODE_TO_TORCH:
        raise ValueError(f"Unknown or non-native torch dtype_code {code}")
    return DTYPE_CODE_TO_TORCH[code]


# --- Stage 4: Shared Library Discovery, FFI Symbol Binding & Context Lifecycle ---


def _platform_shared_lib_names() -> tuple[str, ...]:
    """Return candidate BitLock/LSI4 shared library filenames for the active OS."""
    if sys.platform == "win32":
        return ("bitlock.dll", "lsi4.dll")
    if sys.platform == "darwin":
        return ("libbitlock.dylib", "liblsi4.dylib")
    return ("libbitlock.so", "liblsi4.so")


def _find_liblsi4_path() -> str:
    """
    Locate the compiled BitLock/LSI4 shared library (`libbitlock`/`liblsi4` `.so`/`.dylib`/`.dll`)
    from explicit environment overrides (`BITLOCK_LIB_PATH`, `LSI4_LIB_PATH`, `LIBLSI4_PATH`),
    package-local directories, or the newest build artifact under `engine/{target/release, bin, target/debug}/`.

    Used by:
      - `get_lib` in this module.
    Calls:
      - `os.environ.get`, `Path.is_file`, `Path.stat`.
    """
    env_p = (
        os.environ.get("BITLOCK_LIB_PATH")
        or os.environ.get("LSI4_LIB_PATH")
        or os.environ.get("LIBLSI4_PATH")
    )
    if env_p and Path(env_p).is_file():
        return env_p
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    lib_names = _platform_shared_lib_names()
    search_dirs = (
        pkg_dir,
        repo_root / "engine" / "target" / "release",
        repo_root / "engine" / "bin",
        repo_root / "engine" / "target" / "debug",
    )
    cands = [
        d / name
        for d in search_dirs
        for name in lib_names
        if (d / name).is_file()
    ]
    if cands:
        newest = max(cands, key=lambda p: p.stat().st_mtime_ns)
        return str(newest)
    names_fmt = "/".join(lib_names)
    raise FileNotFoundError(
        f"{names_fmt} not found (checked BITLOCK_LIB_PATH/LSI4_LIB_PATH/LIBLSI4_PATH, "
        f"package dir, and engine/{{target/release,bin,target/debug}}). "
        "Build with `cargo build --release` inside engine/."
    )


class _LibLsi4:
    """
    Loaded `ctypes.CDLL` handle for `liblsi4.so` with typed `argtypes` and `restype` signatures
    matching every exported symbol in `include/lsi4_runtime.h`.

    Used by:
      - `get_lib`, `parse_disabled_dtypes_str`, `get_runtime_context`, `reset_telemetry`, and
        `get_telemetry` in this module
      - `integrations/lsi4_hf/{linear.py, embedding.py, quantizer.py}`
      - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
    Calls:
      - `ctypes.CDLL` and `lsi4_*` C-ABI symbols inside `liblsi4.so`.
    """

    def __init__(self, path: str) -> None:
        """
        Load `liblsi4.so` from `path` via `ctypes.CDLL` and bind all C-ABI function signatures.

        Used by:
          - `get_lib` in this module.
        Calls:
          - `ctypes.CDLL`, `self._setup_signatures`.
        """
        self.path = path
        self.lib = ctypes.CDLL(path)
        self._setup_signatures()

    def _setup_signatures(self) -> None:
        """
        Bind exact `ctypes` parameter and return types for every exported `lsi4_*` symbol in
        `include/lsi4_runtime.h`, including `c_void_p` opaque handles for precompiled linear,
        Exact-Funnel language-model output-head, and token-embedding execution plans.

        Used by:
          - `_LibLsi4.__init__` (and `_bind` alias).
        Calls:
          - `ctypes.POINTER` attribute assignment on `self.lib.lsi4_*` symbols.
        """
        c = self.lib
        c_void_p = ctypes.c_void_p
        c_u8 = ctypes.c_uint8
        c_u32 = ctypes.c_uint32
        c_u64 = ctypes.c_uint64
        c_i32 = ctypes.c_int32
        c_size_t = ctypes.c_size_t
        c_char_p = ctypes.c_char_p

        c.lsi4_last_error.argtypes = []
        c.lsi4_last_error.restype = c_char_p

        c.lsi4_parse_disabled_dtypes.argtypes = [c_char_p]
        c.lsi4_parse_disabled_dtypes.restype = c_u32

        c.lsi4_effective_disabled_dtypes.argtypes = [c_u32, c_u8]
        c.lsi4_effective_disabled_dtypes.restype = c_u32

        c.lsi4_runtime_opts_default.argtypes = [ctypes.POINTER(Lsi4RuntimeOpts)]
        c.lsi4_runtime_opts_default.restype = None

        c.lsi4_aux_tensors_default.argtypes = [ctypes.POINTER(Lsi4AuxTensors)]
        c.lsi4_aux_tensors_default.restype = None

        c.lsi4_runtime_create.argtypes = [ctypes.POINTER(Lsi4RuntimeOpts), ctypes.POINTER(c_void_p)]
        c.lsi4_runtime_create.restype = c_i32

        c.lsi4_runtime_destroy.argtypes = [c_void_p]
        c.lsi4_runtime_destroy.restype = None

        c.lsi4_runtime_active_backend.argtypes = [c_void_p]
        c.lsi4_runtime_active_backend.restype = c_u32

        c.lsi4_exec_linear_desc.argtypes = [
            c_void_p,                           # ctx
            ctypes.POINTER(TensorRuntimeDesc),  # desc
            c_void_p,                           # planes_ptr
            c_size_t,                           # planes_len
            ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
            c_void_p,                           # x_ptr
            c_void_p,                           # y_ptr
            c_u8,                               # act_dtype
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_u32,                              # mem_flags
            c_void_p,                           # hip_stream
        ]
        c.lsi4_exec_linear_desc.restype = c_i32

        c.lsi4_exec_lm_head_funnel_desc.argtypes = [
            c_void_p,
            ctypes.POINTER(TensorRuntimeDesc),
            c_void_p,
            c_size_t,
            ctypes.POINTER(Lsi4AuxTensors),
            c_void_p,
            c_void_p,
            c_u8,
            c_u8,
            c_u32,
            c_u32,
            c_void_p,
            ctypes.POINTER(c_u64),              # out_n_surv_opt
        ]
        c.lsi4_exec_lm_head_funnel_desc.restype = c_i32

        c.lsi4_exec_embed_desc.argtypes = [
            c_void_p,                           # ctx
            ctypes.POINTER(TensorRuntimeDesc),  # desc
            c_void_p,                           # planes_ptr
            c_size_t,                           # planes_len
            ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
            c_void_p,                           # token_ids_ptr
            c_u8,                               # id_dtype
            c_void_p,                           # y_ptr
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_u32,                              # mem_flags
            c_void_p,                           # hip_stream
        ]
        c.lsi4_exec_embed_desc.restype = c_i32

        c.lsi4_exec_moe_grouped_desc.argtypes = [
            c_void_p,                           # ctx
            ctypes.POINTER(TensorRuntimeDesc),  # desc
            c_void_p,                           # planes_ptr
            c_size_t,                           # planes_len
            ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
            c_void_p,                           # x_ptr
            c_void_p,                           # topk_ids_i32_ptr
            c_void_p,                           # topk_weights_f32_ptr
            c_void_p,                           # y_ptr
            c_u8,                               # act_dtype
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_u32,                              # top_k
            c_u32,                              # mem_flags
            c_void_p,                           # hip_stream
        ]
        c.lsi4_exec_moe_grouped_desc.restype = c_i32

        c.lsi4_exec_moe_experts.argtypes = [
            c_void_p,                                  # ctx
            ctypes.POINTER(Lsi4MoeExpertTripletC),     # triplets
            c_u32,                                     # num_triplets
            c_void_p,                                  # x_ptr
            c_void_p,                                  # expert_ids_ptr
            c_void_p,                                  # expert_weights_ptr
            c_void_p,                                  # y_ptr
            c_u8,                                      # act_dtype
            c_u8,                                      # out_dtype
            c_u32,                                     # n_tokens
            c_u32,                                     # top_k
            c_u32,                                     # mem_flags
            c_void_p,                                  # hip_stream
        ]
        c.lsi4_exec_moe_experts.restype = c_i32

        c.lsi4_dequant_desc.argtypes = [
            c_void_p,                           # ctx
            ctypes.POINTER(TensorRuntimeDesc),  # desc
            c_void_p,                           # planes_ptr
            c_size_t,                           # planes_len
            ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
            c_void_p,                           # out_ptr
            c_u8,                               # out_dtype
            c_u32,                              # mem_flags
            c_void_p,                           # hip_stream
        ]
        c.lsi4_dequant_desc.restype = c_i32

        if hasattr(c, "lsi4_exec_conv3d_desc"):
            c.lsi4_exec_conv3d_desc.argtypes = [
                c_void_p,                           # ctx
                ctypes.POINTER(TensorRuntimeDesc),  # desc
                c_void_p,                           # planes_ptr
                c_size_t,                           # planes_len
                ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
                ctypes.POINTER(Lsi4Conv3dShapeC),   # shape
                c_void_p,                           # x_ptr
                c_void_p,                           # y_ptr
                c_u8,                               # act_dtype
                c_u8,                               # out_dtype
                c_u32,                              # mem_flags
                c_void_p,                           # hip_stream
            ]
            c.lsi4_exec_conv3d_desc.restype = c_i32

        c.lsi4_model_open.argtypes = [
            c_char_p,                           # path
            ctypes.POINTER(Lsi4RuntimeOpts),    # opts
            ctypes.POINTER(c_void_p),           # out_model
        ]
        c.lsi4_model_open.restype = c_i32

        c.lsi4_model_close.argtypes = [c_void_p]
        c.lsi4_model_close.restype = None

        c.lsi4_model_prebuild_moe_plans.argtypes = [
            c_void_p,                           # model
            ctypes.POINTER(c_u32),              # out_num_plans_opt
        ]
        c.lsi4_model_prebuild_moe_plans.restype = c_i32

        c.lsi4_model_exec_moe_layer.argtypes = [
            c_void_p,                           # model
            c_char_p,                           # layer_prefix
            c_void_p,                           # x_ptr
            c_void_p,                           # expert_ids_ptr
            c_void_p,                           # expert_weights_ptr
            c_void_p,                           # y_ptr
            c_u8,                               # act_dtype
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_u32,                              # top_k
            c_u32,                              # mem_flags
            c_void_p,                           # hip_stream
        ]
        c.lsi4_model_exec_moe_layer.restype = c_i32

        c.lsi4_linear_plan_create.argtypes = [
            c_void_p,                           # ctx
            ctypes.POINTER(TensorRuntimeDesc),  # desc
            c_void_p,                           # planes_ptr
            c_size_t,                           # planes_len
            ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
            c_u32,                              # mem_flags
            c_u32,                              # sibling_tag
        ]
        c.lsi4_linear_plan_create.restype = c_void_p

        if hasattr(c, "lsi4_query_v3_plane_b_split"):
            c.lsi4_query_v3_plane_b_split.argtypes = [
                c_void_p,                           # ctx
                ctypes.POINTER(TensorRuntimeDesc),  # desc
                c_void_p,                           # planes_ptr
                c_size_t,                           # planes_len
                ctypes.POINTER(c_u64),              # out_plane_b_base_off
                ctypes.POINTER(c_u64),              # out_plane_b_byte_len
            ]
            c.lsi4_query_v3_plane_b_split.restype = c_i32

        if hasattr(c, "lsi4_linear_plan_create_with_plane_b"):
            c.lsi4_linear_plan_create_with_plane_b.argtypes = [
                c_void_p,                           # ctx
                ctypes.POINTER(TensorRuntimeDesc),  # desc
                c_void_p,                           # planes_ptr
                c_size_t,                           # planes_len
                ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
                c_void_p,                           # plane_b_tail_ptr
                c_size_t,                           # plane_b_tail_len
                c_size_t,                           # plane_b_base_off
                c_u32,                              # mem_flags
                c_u32,                              # sibling_tag
            ]
            c.lsi4_linear_plan_create_with_plane_b.restype = c_void_p

        c.lsi4_linear_plan_destroy.argtypes = [c_void_p]
        c.lsi4_linear_plan_destroy.restype = None

        c.lsi4_exec_linear_plan.argtypes = [
            c_void_p,                           # ctx
            c_void_p,                           # plan
            c_void_p,                           # x_ptr
            c_void_p,                           # y_ptr
            c_u8,                               # act_dtype
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_void_p,                           # hip_stream
        ]
        c.lsi4_exec_linear_plan.restype = c_i32

        c.lsi4_exec_lm_head_funnel_plan.argtypes = [
            c_void_p,                           # ctx
            c_void_p,                           # plan
            c_void_p,                           # x_ptr
            c_void_p,                           # y_ptr
            c_u8,                               # act_dtype
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_void_p,                           # hip_stream
            ctypes.POINTER(c_u64),              # out_n_surv_opt
        ]
        c.lsi4_exec_lm_head_funnel_plan.restype = c_i32

        c.lsi4_embed_plan_create.argtypes = [
            c_void_p,                           # ctx
            ctypes.POINTER(TensorRuntimeDesc),  # desc
            c_void_p,                           # planes_ptr
            c_size_t,                           # planes_len
            ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
            c_u32,                              # mem_flags
        ]
        c.lsi4_embed_plan_create.restype = c_void_p

        c.lsi4_embed_plan_destroy.argtypes = [c_void_p]
        c.lsi4_embed_plan_destroy.restype = None

        c.lsi4_exec_embed_plan.argtypes = [
            c_void_p,                           # ctx
            c_void_p,                           # plan
            c_void_p,                           # token_ids_ptr
            c_u8,                               # id_dtype
            c_void_p,                           # y_ptr
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_u32,                              # exec_mem_flags
            c_void_p,                           # hip_stream
        ]
        c.lsi4_exec_embed_plan.restype = c_i32

        c.lsi4_moe_grouped_plan_create.argtypes = [
            c_void_p,                           # ctx
            ctypes.POINTER(TensorRuntimeDesc),  # desc
            c_void_p,                           # planes_ptr
            c_size_t,                           # planes_len
            ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
            c_u32,                              # mem_flags
        ]
        c.lsi4_moe_grouped_plan_create.restype = c_void_p

        c.lsi4_moe_grouped_plan_exec.argtypes = [
            c_void_p,                           # ctx
            c_void_p,                           # plan
            c_void_p,                           # x_ptr
            c_void_p,                           # expert_ids_ptr
            c_void_p,                           # expert_weights_ptr
            c_void_p,                           # y_ptr
            c_u8,                               # act_dtype
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_u32,                              # top_k
            c_u32,                              # mem_flags
            c_void_p,                           # hip_stream
        ]
        c.lsi4_moe_grouped_plan_exec.restype = c_i32

        c.lsi4_moe_grouped_plan_free.argtypes = [c_void_p]
        c.lsi4_moe_grouped_plan_free.restype = None

        c.lsi4_moe_experts_plan_create_stacked.argtypes = [
            c_void_p,                           # ctx
            ctypes.POINTER(Lsi4MoeProjInputC),  # gate
            ctypes.POINTER(Lsi4MoeProjInputC),  # up
            ctypes.POINTER(Lsi4MoeProjInputC),  # down
        ]
        c.lsi4_moe_experts_plan_create_stacked.restype = c_void_p

        c.lsi4_moe_experts_plan_create_per_expert.argtypes = [
            c_void_p,                                  # ctx
            ctypes.POINTER(Lsi4MoeExpertTripletC),     # experts
            c_u32,                                     # num_experts
        ]
        c.lsi4_moe_experts_plan_create_per_expert.restype = c_void_p

        c.lsi4_moe_experts_plan_exec.argtypes = [
            c_void_p,                           # ctx
            c_void_p,                           # plan
            c_void_p,                           # x_ptr
            c_void_p,                           # expert_ids_ptr
            c_void_p,                           # expert_weights_ptr
            c_void_p,                           # y_ptr
            c_u8,                               # act_dtype
            c_u8,                               # out_dtype
            c_u32,                              # n_tokens
            c_u32,                              # top_k
            c_u32,                              # mem_flags
            c_void_p,                           # hip_stream
        ]
        c.lsi4_moe_experts_plan_exec.restype = c_i32

        c.lsi4_moe_experts_plan_free.argtypes = [c_void_p]
        c.lsi4_moe_experts_plan_free.restype = None

        if hasattr(c, "lsi4_conv_plan_create"):
            c.lsi4_conv_plan_create.argtypes = [
                c_void_p,                           # ctx
                ctypes.POINTER(TensorRuntimeDesc),  # desc
                c_void_p,                           # planes_ptr
                c_size_t,                           # planes_len
                ctypes.POINTER(Lsi4AuxTensors),     # aux_opt
                ctypes.POINTER(Lsi4Conv3dShapeC),   # shape
                c_u32,                              # mem_flags
            ]
            c.lsi4_conv_plan_create.restype = c_void_p

        if hasattr(c, "lsi4_conv_plan_exec"):
            c.lsi4_conv_plan_exec.argtypes = [
                c_void_p,                           # ctx
                c_void_p,                           # plan
                c_void_p,                           # x_ptr
                c_void_p,                           # y_ptr
                c_u8,                               # act_dtype
                c_u8,                               # out_dtype
                c_u32,                              # batch_size
                c_u32,                              # d_in
                c_u32,                              # h_in
                c_u32,                              # w_in
                c_u32,                              # mem_flags
                c_void_p,                           # hip_stream
            ]
            c.lsi4_conv_plan_exec.restype = c_i32

        if hasattr(c, "lsi4_conv_plan_free"):
            c.lsi4_conv_plan_free.argtypes = [c_void_p]
            c.lsi4_conv_plan_free.restype = None

        c.lsi4_runtime_reset_telemetry.argtypes = [c_void_p]
        c.lsi4_runtime_reset_telemetry.restype = c_i32

        c.lsi4_runtime_get_telemetry.argtypes = [c_void_p, ctypes.POINTER(Lsi4RuntimeTelemetry)]
        c.lsi4_runtime_get_telemetry.restype = c_i32

        if hasattr(c, "lsi4_model_runner_create"):
            c.lsi4_model_runner_create.argtypes = [
                ctypes.c_char_p,
                c_u32,
                c_u32,
                ctypes.c_uint64,
            ]
            c.lsi4_model_runner_create.restype = c_void_p
            c.lsi4_model_runner_destroy.argtypes = [c_void_p]
            c.lsi4_model_runner_destroy.restype = None
            c.lsi4_model_runner_info.argtypes = [c_void_p, ctypes.POINTER(Lsi4ModelRunnerInfo)]
            c.lsi4_model_runner_info.restype = c_i32
            c.lsi4_model_runner_reset_telemetry.argtypes = [c_void_p]
            c.lsi4_model_runner_reset_telemetry.restype = c_i32
            c.lsi4_model_runner_get_telemetry.argtypes = [
                c_void_p,
                ctypes.POINTER(Lsi4RuntimeTelemetry),
            ]
            c.lsi4_model_runner_get_telemetry.restype = c_i32
            c.lsi4_model_runner_generate_greedy.argtypes = [
                c_void_p,
                ctypes.POINTER(c_u32),
                c_u32,
                c_u32,
                c_u32,
                ctypes.POINTER(c_u32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            c.lsi4_model_runner_generate_greedy.restype = c_i32
            c.lsi4_model_runner_benchmark_decode.argtypes = [
                c_void_p,
                ctypes.POINTER(c_u32),
                c_u32,
                c_u32,
                c_u32,
                c_u32,
                c_u32,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            c.lsi4_model_runner_benchmark_decode.restype = c_i32

    # Backward-compatible alias preserved for internal callers referencing `_LibLsi4._bind`.
    _bind = _setup_signatures

    def last_error(self) -> str:
        """
        Return the latest thread-local UTF-8 error message recorded by `liblsi4.so`.

        Used by:
          - `get_runtime_context` and `moe_*` / `model_*` wrappers in this module
          - `integrations/lsi4_hf/{linear.py, embedding.py, moe_experts.py, quantizer.py}`
          - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
        Calls:
          - `liblsi4.so:lsi4_last_error`, `bytes.decode`.
        """
        raw = self.lib.lsi4_last_error()
        return raw.decode("utf-8", errors="replace") if raw else "unknown liblsi4 error"


_LIB_LOCK = threading.Lock()
_LIB_INSTANCE: _LibLsi4 | None = None
_CTX_CACHE: dict[tuple[int, int, int, int, int, int], ctypes.c_void_p] = {}


def get_lib() -> _LibLsi4:
    """
    Thread-safely load and return the singleton `_LibLsi4` handle for `liblsi4.so`.

    Used by:
      - `parse_disabled_dtypes_str`, `get_runtime_context`, `reset_telemetry`, and `get_telemetry`
    Calls:
      - `_find_liblsi4_path`
      - `_LibLsi4.__init__`
    """
    global _LIB_INSTANCE
    with _LIB_LOCK:
        if _LIB_INSTANCE is None:
            _LIB_INSTANCE = _LibLsi4(_find_liblsi4_path())
        return _LIB_INSTANCE


_CUSTOM_OPS_LOCK = threading.Lock()
_CUSTOM_OPS_REGISTERED = False


def ensure_torch_custom_ops_registered() -> bool:
    """
    Idempotently register stream-safe `@torch.library.custom_op` and `@register_fake` wrappers
    (`lsi4::exec_linear_plan`, `lsi4::exec_lm_head_funnel_plan`, `lsi4::exec_embed_plan`) for
    zero-graph-break `torch.compile` dispatch onto PyTorch's active stream.

    Used by:
      - `integrations/lsi4_hf/linear.py` (`Lsi4Linear`)
      - `integrations/lsi4_hf/embedding.py` (`Lsi4Embedding`)
    Calls:
      - `torch.library.custom_op`, `get_lib`, `code_to_torch_dtype`, `torch.cuda.current_stream`
    """
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return True
    import torch

    with _CUSTOM_OPS_LOCK:
        if _CUSTOM_OPS_REGISTERED:
            return True

        @torch.library.custom_op("lsi4::exec_linear_plan", mutates_args=())
        def _op_exec_linear_plan(
            x: torch.Tensor,
            ctx_ptr: int,
            plan_ptr: int,
            out_features: int,
            act_code: int,
            out_code: int,
        ) -> torch.Tensor:
            orig_shape = x.shape
            in_features = int(orig_shape[-1])
            x_c = x if x.is_contiguous() else x.reshape(-1, in_features).contiguous()
            n_tokens = int(x_c.numel()) // max(1, in_features)
            out_dtype = code_to_torch_dtype(int(out_code)) if int(out_code) != int(act_code) else x_c.dtype
            y = torch.empty((*orig_shape[:-1], int(out_features)), dtype=out_dtype, device=x_c.device)
            if n_tokens == 0:
                return y
            stream_ptr = current_hip_stream(x_c.device) if is_rocm_hip_tensor(x_c) else 0
            linear_plan_exec(
                ctypes.c_void_p(int(ctx_ptr)),
                int(plan_ptr),
                x_c.data_ptr(),
                y.data_ptr(),
                int(act_code),
                int(out_code),
                n_tokens,
                stream_ptr,
                False,
            )
            return y

        @_op_exec_linear_plan.register_fake
        def _(
            x: torch.Tensor,
            ctx_ptr: int,
            plan_ptr: int,
            out_features: int,
            act_code: int,
            out_code: int,
        ) -> torch.Tensor:
            out_dtype = code_to_torch_dtype(int(out_code)) if int(out_code) != int(act_code) else x.dtype
            return x.new_empty((*x.shape[:-1], int(out_features)), dtype=out_dtype)

        @torch.library.custom_op("lsi4::exec_lm_head_funnel_plan", mutates_args=())
        def _op_exec_lm_head_funnel_plan(
            x: torch.Tensor,
            ctx_ptr: int,
            plan_ptr: int,
            out_features: int,
            act_code: int,
            out_code: int,
        ) -> torch.Tensor:
            orig_shape = x.shape
            in_features = int(orig_shape[-1])
            x_c = x if x.is_contiguous() else x.reshape(-1, in_features).contiguous()
            n_tokens = int(x_c.numel()) // max(1, in_features)
            out_dtype = code_to_torch_dtype(int(out_code)) if int(out_code) != int(act_code) else x_c.dtype
            y = torch.empty((*orig_shape[:-1], int(out_features)), dtype=out_dtype, device=x_c.device)
            if n_tokens == 0:
                return y
            stream_ptr = current_hip_stream(x_c.device) if is_rocm_hip_tensor(x_c) else 0
            linear_plan_exec(
                ctypes.c_void_p(int(ctx_ptr)),
                int(plan_ptr),
                x_c.data_ptr(),
                y.data_ptr(),
                int(act_code),
                int(out_code),
                n_tokens,
                stream_ptr,
                True,
            )
            return y

        @_op_exec_lm_head_funnel_plan.register_fake
        def _(
            x: torch.Tensor,
            ctx_ptr: int,
            plan_ptr: int,
            out_features: int,
            act_code: int,
            out_code: int,
        ) -> torch.Tensor:
            out_dtype = code_to_torch_dtype(int(out_code)) if int(out_code) != int(act_code) else x.dtype
            return x.new_empty((*x.shape[:-1], int(out_features)), dtype=out_dtype)

        @torch.library.custom_op("lsi4::exec_embed_plan", mutates_args=())
        def _op_exec_embed_plan(
            ids: torch.Tensor,
            ctx_ptr: int,
            plan_ptr: int,
            embedding_dim: int,
            id_code: int,
            out_code: int,
            out_dtype: torch.dtype,
            exec_mem_flags: int,
        ) -> torch.Tensor:
            orig_shape = ids.shape
            ids_flat = ids.reshape(-1)
            if not ids_flat.is_contiguous():
                ids_flat = ids_flat.contiguous()
            n_tokens = int(ids_flat.numel())
            out = torch.empty((*orig_shape, int(embedding_dim)), dtype=out_dtype, device=ids_flat.device)
            if n_tokens == 0:
                return out
            if is_rocm_hip_tensor(ids_flat):
                stream_ptr = current_hip_stream(ids_flat.device)
            elif (
                int(exec_mem_flags) != MEM_FLAG_ALL_HOST
                and getattr(torch.version, "hip", None) is not None
                and torch.cuda.is_available()
            ):
                stream_ptr = int(torch.cuda.current_stream().cuda_stream)
            else:
                stream_ptr = 0
            lib = get_lib()
            rc = lib.lib.lsi4_exec_embed_plan(
                ctypes.c_void_p(int(ctx_ptr)),
                ctypes.c_void_p(int(plan_ptr)),
                ids_flat.data_ptr(),
                int(id_code),
                out.data_ptr(),
                int(out_code),
                n_tokens,
                int(exec_mem_flags),
                stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"lsi4::exec_embed_plan failed (rc={rc}): {lib.last_error()}")
            return out

        @_op_exec_embed_plan.register_fake
        def _(
            ids: torch.Tensor,
            ctx_ptr: int,
            plan_ptr: int,
            embedding_dim: int,
            id_code: int,
            out_code: int,
            out_dtype: torch.dtype,
            exec_mem_flags: int,
        ) -> torch.Tensor:
            return torch.empty((*ids.shape, int(embedding_dim)), dtype=out_dtype, device=ids.device)

        @torch.library.custom_op("lsi4::exec_conv_plan", mutates_args=())
        def _op_exec_conv_plan(
            x_5d: torch.Tensor,
            ctx_ptr: int,
            plan_ptr: int,
            out_channels: int,
            d_out: int,
            h_out: int,
            w_out: int,
            act_code: int,
            out_code: int,
        ) -> torch.Tensor:
            x_c = x_5d if x_5d.is_contiguous() else x_5d.contiguous()
            batch_size = int(x_c.shape[0])
            d_in = int(x_c.shape[2])
            h_in = int(x_c.shape[3])
            w_in = int(x_c.shape[4])
            out_dtype = code_to_torch_dtype(int(out_code)) if int(out_code) != int(act_code) else x_c.dtype
            y_5d = torch.empty(
                (batch_size, int(out_channels), int(d_out), int(h_out), int(w_out)),
                dtype=out_dtype,
                device=x_c.device,
            )
            if batch_size == 0:
                return y_5d
            is_hip = is_rocm_hip_tensor(x_c)
            mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC if is_hip else MEM_FLAG_ALL_HOST
            stream_ptr = current_hip_stream(x_c.device) if is_hip else 0
            conv_plan_exec(
                ctypes.c_void_p(int(ctx_ptr)),
                int(plan_ptr),
                x_c.data_ptr(),
                y_5d.data_ptr(),
                int(act_code),
                int(out_code),
                batch_size,
                d_in,
                h_in,
                w_in,
                mem_flags,
                stream_ptr,
            )
            return y_5d

        @_op_exec_conv_plan.register_fake
        def _(
            x_5d: torch.Tensor,
            ctx_ptr: int,
            plan_ptr: int,
            out_channels: int,
            d_out: int,
            h_out: int,
            w_out: int,
            act_code: int,
            out_code: int,
        ) -> torch.Tensor:
            out_dtype = code_to_torch_dtype(int(out_code)) if int(out_code) != int(act_code) else x_5d.dtype
            return x_5d.new_empty(
                (x_5d.shape[0], int(out_channels), int(d_out), int(h_out), int(w_out)),
                dtype=out_dtype,
            )

        _CUSTOM_OPS_REGISTERED = True
        return True


def parse_disabled_dtypes_str(csv_str: str | list[str] | tuple[str, ...] | None) -> int:
    """
    Parse a comma-separated string or sequence of disabled data-type names into a 32-bit
    `DISABLE_BIT_*` bitmask by calling `lsi4_parse_disabled_dtypes` in `liblsi4.so`.

    Used by:
      - `get_runtime_context` in this module
      - `integrations/lsi4_hf/options.py:resolve_disabled_dtypes_mask`
    Calls:
      - `get_lib`
      - `liblsi4.so:lsi4_parse_disabled_dtypes`
    """
    if not csv_str:
        return 0
    if isinstance(csv_str, (list, tuple)):
        csv_str = ",".join(str(x) for x in csv_str)
    lib = get_lib()
    return int(lib.lib.lsi4_parse_disabled_dtypes(csv_str.encode("utf-8")))


def _cleanup_contexts() -> None:
    """
    Destroy all cached `Lsi4RuntimeCtx` handles via `lsi4_runtime_destroy` and clear `_CTX_CACHE`.
    Registered with `atexit` and also called between verification runs to release device scratch memory.

    Used by:
      - `atexit` interpreter shutdown hook
      - `scripts/{verify_model_equivalence.py, verify_external_checkpoint.py}`
    Calls:
      - `liblsi4.so:lsi4_runtime_destroy`
    """
    if _LIB_INSTANCE is None:
        return
    for ctx in list(_CTX_CACHE.values()):
        if ctx and ctx.value:
            try:
                _LIB_INSTANCE.lib.lsi4_runtime_destroy(ctx)
            except Exception:
                pass
    _CTX_CACHE.clear()


atexit.register(_cleanup_contexts)


def get_runtime_context(
    disabled_dtypes_mask: int = 0,
    backend_pref: int = 0,
    accuracy_mode: int = 1,
    device_id: int = 0,
    vram_max: str | int | None = None,
    mem_max: str | int | None = None,
    max_memory: str | int | None = None,
    honor_env: bool = True,
) -> tuple[_LibLsi4, ctypes.c_void_p]:
    """
    Return `(lib, ctx)` for the requested `(disabled_dtypes_mask, backend_pref, accuracy_mode,
    device_id, vram_bytes, mem_bytes)` tuple, creating and caching one `Lsi4RuntimeCtx` handle
    per unique configuration via `lsi4_runtime_create`.

    Used by:
      - `reset_telemetry` and `get_telemetry` in this module
      - `integrations/lsi4_hf/{linear.py, embedding.py, quantizer.py}`
      - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
    Calls:
      - `get_lib`, `parse_disabled_dtypes_str`
      - `integrations/lsi4_hf/options.py` (`resolve_runtime_memory_budgets`, `first_env_value`, `backend_pref_code`)
      - `liblsi4.so` (`lsi4_runtime_opts_default`, `lsi4_runtime_create`)
    """
    acc_code = int(accuracy_mode)
    if acc_code not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
        raise ValueError(
            f"lsi4 runtime supports only lossless accuracy_mode codes 0..1, got {accuracy_mode!r}"
        )
    lib = get_lib()
    vram_bytes, mem_bytes = resolve_runtime_memory_budgets(
        vram_max=vram_max,
        mem_max=mem_max,
        max_memory=max_memory,
    )
    raw_dis = first_env_value(DISABLE_DTYPES_ENV_KEYS)
    env_mask = parse_disabled_dtypes_str(raw_dis) if honor_env else 0
    eff_mask = int(disabled_dtypes_mask) | env_mask
    if backend_pref == 0:
        backend_pref = backend_pref_code(first_env_value(BACKEND_ENV_KEYS))

    key = (eff_mask, int(backend_pref), acc_code, int(device_id), vram_bytes, mem_bytes)
    with _LIB_LOCK:
        ctx = _CTX_CACHE.get(key)
        if ctx is not None and ctx.value:
            return lib, ctx

        opts = Lsi4RuntimeOpts()
        lib.lib.lsi4_runtime_opts_default(ctypes.byref(opts))
        opts.size_bytes = ctypes.sizeof(Lsi4RuntimeOpts)
        opts.disabled_dtypes_mask = eff_mask
        opts.backend_pref = backend_pref
        opts.honor_env = 1 if honor_env else 0
        opts.accuracy_mode = acc_code
        opts.flags = 0b11
        opts.device_id = device_id
        opts.vram_max_bytes = vram_bytes
        opts.mem_max_bytes = mem_bytes

        out_ctx = ctypes.c_void_p(0)
        rc = lib.lib.lsi4_runtime_create(ctypes.byref(opts), ctypes.byref(out_ctx))
        if rc != 0 or not out_ctx.value:
            raise RuntimeError(f"lsi4_runtime_create failed (rc={rc}): {lib.last_error()}")
        _CTX_CACHE[key] = out_ctx
        return lib, out_ctx


# --- Stage 5: Descriptor Decoding, Active GPU Stream Lookup, MoE Wrappers & Telemetry ---


def desc_from_tensor(t: "torch.Tensor") -> TensorRuntimeDesc:
    """
    Copy a `64`-byte `uint8` PyTorch descriptor tensor into a host `TensorRuntimeDesc` structure
    and verify its `"LSI3"` (`0x3349534C`) format magic word and lossless `accuracy_mode` (`0` or `1`).

    Used by:
      - `integrations/lsi4_hf/{linear.py, embedding.py, quantizer.py}`
      - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
    Calls:
      - `TensorRuntimeDesc.from_buffer_copy`
    """
    t_cpu = t.detach().cpu().contiguous().view(torch.uint8)
    raw = bytes(t_cpu.numpy().tobytes())
    if len(raw) != 64:
        raise ValueError(f"lsi4_desc must be 64 bytes, got {len(raw)}")
    desc = TensorRuntimeDesc.from_buffer_copy(raw)
    if desc.magic_ver != LSI4_DESC_MAGIC_V3:
        raise ValueError(
            f"Invalid TensorRuntimeDesc magic 0x{desc.magic_ver:08x} (expected 0x{LSI4_DESC_MAGIC_V3:08x})"
        )
    if int(desc.accuracy_mode) not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
        raise ValueError(
            f"Invalid non-lossless TensorRuntimeDesc.accuracy_mode {int(desc.accuracy_mode)} (expected 0 or 1)"
        )
    return desc


def is_rocm_hip_tensor(tensor: "torch.Tensor | None") -> bool:
    """
    Return `True` only when `tensor` resides on an AMD ROCm/HIP PyTorch CUDA device
    (`tensor.is_cuda` and `torch.version.hip is not None`).

    Non-ROCm GPU tensors (NVIDIA CUDA, Apple MPS, Intel XPU) cannot be passed directly to
    `liblsi4`'s HIP/HSA DMA-BUF path (`MEM_FLAG_HIP_DATA_HOST_DESC`); callers stage them cleanly
    through host/Vulkan buffers instead of passing foreign device pointers to HSA.

    Used by:
      - `integrations/lsi4_hf/{companion_tensors.py, linear.py, embedding.py, conv.py, moe_experts.py, weight_conversions.py}`
      - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
    Calls:
      - `torch.version.hip`
    """
    if tensor is None or torch is None:
        return False
    return bool(tensor.is_cuda) and getattr(torch.version, "hip", None) is not None


def current_hip_stream(device: "torch.device") -> int:
    """
    Return the raw integer pointer of PyTorch's active GPU stream (`hipStream_t` on ROCm/HIP)
    when `device.type == "cuda"` on a ROCm PyTorch build, or `0` for host/non-ROCm execution.

    Used by:
      - `integrations/lsi4_hf/{companion_tensors.py, quantizer.py, linear.py, embedding.py, conv.py, moe_experts.py}`
    Calls:
      - `torch.cuda.current_stream`
    """
    if (
        torch is not None
        and device.type == "cuda"
        and getattr(torch.version, "hip", None) is not None
    ):
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


def query_v3_plane_b_split(
    ctx: ctypes.c_void_p | int,
    desc: TensorRuntimeDesc,
    planes_u8: "torch.Tensor",
    lib: _LibLsi4 | None = None,
) -> tuple["torch.Tensor", "torch.Tensor | None", int]:
    """
    Query `lsi4_query_v3_plane_b_split` on a host `uint8` payload buffer to split physical-tail
    `ExactFunnel` `Plane-B` (`[b_off..numel)`) into host RAM while keeping `100%` of GPU video-memory
    planes and `PLANE_ID_GPU_EXEC_META` inside `planes_u8[:b_off]` (`0` load-time device-to-host copies).

    Used by:
      - `integrations/lsi4_hf/linear.py` (`Lsi4Linear.set_lsi4_payload`)
      - `integrations/lsi4_vllm/linear_method.py` (`Lsi4VllmLinearMethod`)
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_query_v3_plane_b_split`
    """
    if planes_u8.device.type != "cpu" or planes_u8.numel() == 0:
        return planes_u8, None, 0
    h = lib if lib is not None else get_lib()
    query_fn = getattr(h.lib, "lsi4_query_v3_plane_b_split", None)
    if query_fn is None:
        return planes_u8, None, 0
    b_off_c = ctypes.c_uint64(0)
    b_len_c = ctypes.c_uint64(0)
    rc_q = int(
        query_fn(
            ctx,
            ctypes.byref(desc),
            ctypes.c_void_p(int(planes_u8.data_ptr())),
            int(planes_u8.numel()),
            ctypes.byref(b_off_c),
            ctypes.byref(b_len_c),
        )
    )
    if rc_q == 1 and 0 < int(b_off_c.value) < int(planes_u8.numel()):
        b_off = int(b_off_c.value)
        plane_b_host = planes_u8[b_off:].contiguous()
        planes_head = planes_u8[:b_off].contiguous()
        return planes_head, plane_b_host, b_off
    return planes_u8, None, 0


def linear_plan_create(
    ctx: ctypes.c_void_p | int,
    desc: TensorRuntimeDesc,
    planes_ptr: int,
    planes_len: int,
    aux_opt: Lsi4AuxTensors | None = None,
    mem_flags: int = MEM_FLAG_HIP_DATA_HOST_DESC,
    sibling_tag: int = 0,
    plane_b_host: "torch.Tensor | None" = None,
    plane_b_base_off: int = 0,
    keep_refs: list[Any] | None = None,
    lib: _LibLsi4 | None = None,
) -> int:
    """
    Bind an in-place GPU `Lsi4LinearPlan` handle (`0` when unsupported, falling back to descriptor
    dispatch) via `lsi4_linear_plan_create_with_plane_b` when a split host `Plane-B` tail tensor is
    provided or `lsi4_linear_plan_create` otherwise.

    Used by:
      - `integrations/lsi4_hf/linear.py` (`Lsi4Linear.forward`)
      - `integrations/lsi4_vllm/linear_method.py` (`Lsi4VllmLinearMethod._compile_gpu_plan`)
    Calls:
      - `get_lib`, `liblsi4.so:{lsi4_linear_plan_create_with_plane_b, lsi4_linear_plan_create}`
    """
    h = lib if lib is not None else get_lib()
    aux_ptr = ctypes.byref(aux_opt) if aux_opt is not None else None
    create_pb_fn = getattr(h.lib, "lsi4_linear_plan_create_with_plane_b", None)
    if plane_b_host is not None and create_pb_fn is not None:
        pb_c = plane_b_host if plane_b_host.is_contiguous() else plane_b_host.contiguous()
        if keep_refs is not None:
            keep_refs.append(pb_c)
        eff_base_off = int(plane_b_base_off) if plane_b_base_off > 0 else int(planes_len)
        plan_vp = create_pb_fn(
            ctx,
            ctypes.byref(desc),
            ctypes.c_void_p(int(planes_ptr)),
            int(planes_len),
            aux_ptr,
            ctypes.c_void_p(int(pb_c.data_ptr())),
            int(pb_c.numel()),
            eff_base_off,
            int(mem_flags),
            int(sibling_tag),
        )
    else:
        plan_vp = h.lib.lsi4_linear_plan_create(
            ctx,
            ctypes.byref(desc),
            ctypes.c_void_p(int(planes_ptr)),
            int(planes_len),
            aux_ptr,
            int(mem_flags),
            int(sibling_tag),
        )
    return int(plan_vp) if plan_vp else 0


def linear_plan_exec(
    ctx: ctypes.c_void_p | int,
    plan_ptr: int,
    x_ptr: int,
    y_ptr: int,
    act_dtype: int,
    out_dtype: int,
    n_tokens: int,
    hip_stream: int = 0,
    is_funnel: bool = False,
    exec_fn: Any = None,
    lib: _LibLsi4 | None = None,
    layer_name: str = "",
) -> None:
    """
    Execute a precompiled `Lsi4LinearPlan` (`lsi4_exec_linear_plan` or `lsi4_exec_lm_head_funnel_plan`)
    on `hip_stream` with zero `ctypes` wrapper allocations and zero host synchronizations on the hot path.

    Used by:
      - `ensure_torch_custom_ops_registered` in this module
      - `integrations/lsi4_hf/linear.py` (`Lsi4Linear.forward`)
      - `integrations/lsi4_vllm/linear_method.py` (`Lsi4VllmLinearMethod.apply`)
    Calls:
      - `exec_fn` (or `liblsi4.so:{lsi4_exec_linear_plan, lsi4_exec_lm_head_funnel_plan}`)
    """
    fn = exec_fn
    if fn is None:
        h = lib if lib is not None else get_lib()
        fn = h.lib.lsi4_exec_lm_head_funnel_plan if is_funnel else h.lib.lsi4_exec_linear_plan
    if is_funnel:
        rc = fn(ctx, plan_ptr, x_ptr, y_ptr, act_dtype, out_dtype, n_tokens, hip_stream, None)
    else:
        rc = fn(ctx, plan_ptr, x_ptr, y_ptr, act_dtype, out_dtype, n_tokens, hip_stream)
    if rc != 0:
        h = lib if lib is not None else get_lib()
        loc = f" on {layer_name}" if layer_name else ""
        raise RuntimeError(f"liblsi4 exec_plan failed{loc} (rc={rc}): {h.last_error()}")


def linear_plan_destroy(plan_ptr: int, lib: _LibLsi4 | None = None) -> None:
    """
    Release a native `Lsi4LinearPlan` handle via `lsi4_linear_plan_destroy` (null-safe and cycle-free).

    Used by:
      - `integrations/lsi4_hf/linear.py` (`Lsi4Linear._destroy_plan`)
      - `integrations/lsi4_vllm/linear_method.py` (`_raw_destroy_linear_plan`)
    Calls:
      - `liblsi4.so:lsi4_linear_plan_destroy`
    """
    if plan_ptr:
        h = lib if lib is not None else _LIB_INSTANCE
        if h is not None:
            try:
                h.lib.lsi4_linear_plan_destroy(ctypes.c_void_p(int(plan_ptr)))
            except Exception:
                pass


def linear_desc_exec(
    ctx: ctypes.c_void_p | int,
    desc: TensorRuntimeDesc,
    planes_ptr: int,
    planes_len: int,
    aux_opt: Lsi4AuxTensors | None,
    x_ptr: int,
    y_ptr: int,
    act_dtype: int,
    out_dtype: int,
    n_tokens: int,
    mem_flags: int,
    hip_stream: int = 0,
    is_funnel: bool = False,
    lib: _LibLsi4 | None = None,
    layer_name: str = "",
) -> None:
    """
    Execute a host or hybrid linear / Two-Plane `ExactFunnel` projection directly from its `64`-byte
    `TensorRuntimeDesc` and optional `Lsi4AuxTensors` (`lsi4_exec_linear_desc` / `lsi4_exec_lm_head_funnel_desc`).

    Used by:
      - `integrations/lsi4_hf/linear.py` (`Lsi4Linear.forward`)
      - `integrations/lsi4_vllm/linear_method.py` (`Lsi4VllmLinearMethod.apply`)
    Calls:
      - `get_lib`, `liblsi4.so:{lsi4_exec_linear_desc, lsi4_exec_lm_head_funnel_desc}`
    """
    h = lib if lib is not None else get_lib()
    aux_ptr = ctypes.byref(aux_opt) if aux_opt is not None else None
    if is_funnel:
        rc = h.lib.lsi4_exec_lm_head_funnel_desc(
            ctx,
            ctypes.byref(desc),
            ctypes.c_void_p(int(planes_ptr)),
            int(planes_len),
            aux_ptr,
            ctypes.c_void_p(int(x_ptr)),
            ctypes.c_void_p(int(y_ptr)),
            int(act_dtype),
            int(out_dtype),
            int(n_tokens),
            int(mem_flags),
            ctypes.c_void_p(int(hip_stream)),
            None,
        )
    else:
        rc = h.lib.lsi4_exec_linear_desc(
            ctx,
            ctypes.byref(desc),
            ctypes.c_void_p(int(planes_ptr)),
            int(planes_len),
            aux_ptr,
            ctypes.c_void_p(int(x_ptr)),
            ctypes.c_void_p(int(y_ptr)),
            int(act_dtype),
            int(out_dtype),
            int(n_tokens),
            int(mem_flags),
            ctypes.c_void_p(int(hip_stream)),
        )
    if rc != 0:
        loc = f" on {layer_name}" if layer_name else ""
        raise RuntimeError(f"liblsi4 exec failed{loc} (rc={rc}): {h.last_error()}")


def exec_moe_experts(
    ctx: ctypes.c_void_p | int,
    triplets: ctypes.Array[Lsi4MoeExpertTripletC] | Lsi4MoeExpertTripletC,
    num_triplets: int,
    x_ptr: int,
    expert_ids_ptr: int,
    expert_weights_ptr: int,
    y_ptr: int,
    act_dtype: int,
    out_dtype: int,
    n_tokens: int,
    top_k: int,
    mem_flags: int,
    hip_stream: int = 0,
    lib: _LibLsi4 | None = None,
) -> None:
    """
    Execute a 3-projection SwiGLU Mixture-of-Experts layer via `lsi4_exec_moe_experts` across
    either stacked 3D expert tensors (`num_triplets == 1`) or `num_triplets` per-expert 2D triplets.

    Used by:
      - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeExperts.forward_oneshot`)
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod.apply`)
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_exec_moe_experts`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    trip_ptr = (
        ctypes.cast(triplets, ctypes.POINTER(Lsi4MoeExpertTripletC))
        if isinstance(triplets, ctypes.Array)
        else ctypes.pointer(triplets)
    )
    rc = h.lib.lsi4_exec_moe_experts(
        ctx,
        trip_ptr,
        int(num_triplets),
        ctypes.c_void_p(int(x_ptr)),
        ctypes.c_void_p(int(expert_ids_ptr)),
        ctypes.c_void_p(int(expert_weights_ptr)) if expert_weights_ptr else None,
        ctypes.c_void_p(int(y_ptr)),
        int(act_dtype),
        int(out_dtype),
        int(n_tokens),
        int(top_k),
        int(mem_flags),
        ctypes.c_void_p(int(hip_stream)) if hip_stream else None,
    )
    if rc != 0:
        raise RuntimeError(f"lsi4_exec_moe_experts failed (rc={rc}): {h.last_error()}")


def moe_grouped_plan_create(
    ctx: ctypes.c_void_p | int,
    desc: TensorRuntimeDesc,
    planes_ptr: int,
    planes_len: int,
    aux_opt: Lsi4AuxTensors | None,
    mem_flags: int,
    lib: _LibLsi4 | None = None,
) -> int:
    """
    Precompile and upload a device-resident `Lsi4MoeGroupedPlan` (`128 * num_experts` bytes) for
    a single grouped Mixture-of-Experts projection via `lsi4_moe_grouped_plan_create`.

    Used by:
      - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeGroupedLinear.prebuild_plan`)
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod._compile_plan`)
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_moe_grouped_plan_create`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    aux_ptr = ctypes.byref(aux_opt) if aux_opt is not None else None
    plan_vp = h.lib.lsi4_moe_grouped_plan_create(
        ctx,
        ctypes.byref(desc),
        ctypes.c_void_p(int(planes_ptr)),
        int(planes_len),
        aux_ptr,
        int(mem_flags),
    )
    if not plan_vp:
        raise RuntimeError(f"lsi4_moe_grouped_plan_create failed: {h.last_error()}")
    return int(plan_vp)


def moe_grouped_plan_exec(
    ctx: ctypes.c_void_p | int,
    plan_ptr: int,
    x_ptr: int,
    expert_ids_ptr: int,
    expert_weights_ptr: int,
    y_ptr: int,
    act_dtype: int,
    out_dtype: int,
    n_tokens: int,
    top_k: int,
    mem_flags: int,
    hip_stream: int = 0,
    lib: _LibLsi4 | None = None,
) -> None:
    """
    Execute a precompiled `Lsi4MoeGroupedPlan` via `lsi4_moe_grouped_plan_exec` with zero per-token
    device allocations and zero host stream synchronizations on GPU pointers.

    Used by:
      - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeGroupedLinear.forward`)
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod.apply`)
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_moe_grouped_plan_exec`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    rc = h.lib.lsi4_moe_grouped_plan_exec(
        ctx,
        ctypes.c_void_p(int(plan_ptr)),
        ctypes.c_void_p(int(x_ptr)),
        ctypes.c_void_p(int(expert_ids_ptr)),
        ctypes.c_void_p(int(expert_weights_ptr)) if expert_weights_ptr else None,
        ctypes.c_void_p(int(y_ptr)),
        int(act_dtype),
        int(out_dtype),
        int(n_tokens),
        int(top_k),
        int(mem_flags),
        ctypes.c_void_p(int(hip_stream)) if hip_stream else None,
    )
    if rc != 0:
        raise RuntimeError(f"lsi4_moe_grouped_plan_exec failed (rc={rc}): {h.last_error()}")


def moe_grouped_plan_free(plan_ptr: int, lib: _LibLsi4 | None = None) -> None:
    """
    Release an `Lsi4MoeGroupedPlan` handle via `lsi4_moe_grouped_plan_free` (null-safe).

    Used by:
      - External C-ABI callers and manual `Lsi4MoeGroupedPlan` teardown helpers.
    Calls:
      - `liblsi4.so:lsi4_moe_grouped_plan_free`.
    """
    if plan_ptr:
        h = lib if lib is not None else _LIB_INSTANCE
        if h is not None:
            h.lib.lsi4_moe_grouped_plan_free(ctypes.c_void_p(int(plan_ptr)))


def moe_experts_plan_create_stacked(
    ctx: ctypes.c_void_p | int,
    gate: Lsi4MoeProjInputC,
    up: Lsi4MoeProjInputC,
    down: Lsi4MoeProjInputC,
    lib: _LibLsi4 | None = None,
) -> int:
    """
    Precompile and upload a device-resident 4-launch SwiGLU `Lsi4MoeExpertsPlan` from stacked 3D
    `(gate, up, down)` `Lsi4MoeProjInputC` descriptors via `lsi4_moe_experts_plan_create_stacked`.

    Used by:
      - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeExperts.prebuild_plan`)
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod._compile_plan`)
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_moe_experts_plan_create_stacked`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    plan_vp = h.lib.lsi4_moe_experts_plan_create_stacked(
        ctx,
        ctypes.byref(gate),
        ctypes.byref(up),
        ctypes.byref(down),
    )
    if not plan_vp:
        raise RuntimeError(f"lsi4_moe_experts_plan_create_stacked failed: {h.last_error()}")
    return int(plan_vp)


def moe_experts_plan_create_per_expert(
    ctx: ctypes.c_void_p | int,
    experts: ctypes.Array[Lsi4MoeExpertTripletC] | Lsi4MoeExpertTripletC,
    num_experts: int,
    lib: _LibLsi4 | None = None,
) -> int:
    """
    Precompile and upload a device-resident 4-launch SwiGLU `Lsi4MoeExpertsPlan` from `num_experts`
    per-expert `Lsi4MoeExpertTripletC` descriptors via `lsi4_moe_experts_plan_create_per_expert`.

    Used by:
      - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeExperts.prebuild_plan`)
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod._compile_plan`)
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_moe_experts_plan_create_per_expert`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    exp_ptr = (
        ctypes.cast(experts, ctypes.POINTER(Lsi4MoeExpertTripletC))
        if isinstance(experts, ctypes.Array)
        else ctypes.pointer(experts)
    )
    plan_vp = h.lib.lsi4_moe_experts_plan_create_per_expert(ctx, exp_ptr, int(num_experts))
    if not plan_vp:
        raise RuntimeError(f"lsi4_moe_experts_plan_create_per_expert failed: {h.last_error()}")
    return int(plan_vp)


def moe_experts_plan_exec(
    ctx: ctypes.c_void_p | int,
    plan_ptr: int,
    x_ptr: int,
    expert_ids_ptr: int,
    expert_weights_ptr: int,
    y_ptr: int,
    act_dtype: int,
    out_dtype: int,
    n_tokens: int,
    top_k: int,
    mem_flags: int,
    hip_stream: int = 0,
    lib: _LibLsi4 | None = None,
) -> None:
    """
    Execute a precompiled 4-launch SwiGLU `Lsi4MoeExpertsPlan` via `lsi4_moe_experts_plan_exec`
    with zero per-token device allocations and zero host stream synchronizations on GPU pointers.

    Used by:
      - `integrations/lsi4_hf/moe_experts.py` (`Lsi4MoeExperts.forward`)
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod.apply`)
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_moe_experts_plan_exec`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    rc = h.lib.lsi4_moe_experts_plan_exec(
        ctx,
        ctypes.c_void_p(int(plan_ptr)),
        ctypes.c_void_p(int(x_ptr)),
        ctypes.c_void_p(int(expert_ids_ptr)),
        ctypes.c_void_p(int(expert_weights_ptr)) if expert_weights_ptr else None,
        ctypes.c_void_p(int(y_ptr)),
        int(act_dtype),
        int(out_dtype),
        int(n_tokens),
        int(top_k),
        int(mem_flags),
        ctypes.c_void_p(int(hip_stream)) if hip_stream else None,
    )
    if rc != 0:
        raise RuntimeError(f"lsi4_moe_experts_plan_exec failed (rc={rc}): {h.last_error()}")


def moe_experts_plan_free(plan_ptr: int, lib: _LibLsi4 | None = None) -> None:
    """
    Release an `Lsi4MoeExpertsPlan` handle via `lsi4_moe_experts_plan_free` (null-safe).

    Used by:
      - External C-ABI callers and manual `Lsi4MoeExpertsPlan` teardown helpers.
    Calls:
      - `liblsi4.so:lsi4_moe_experts_plan_free`.
    """
    if plan_ptr:
        h = lib if lib is not None else _LIB_INSTANCE
        if h is not None:
            h.lib.lsi4_moe_experts_plan_free(ctypes.c_void_p(int(plan_ptr)))


def model_prebuild_moe_plans(model_ptr: ctypes.c_void_p | int, lib: _LibLsi4 | None = None) -> int:
    """
    Prebuild and upload device-resident `Lsi4MoeExpertPtrs` tables for all Mixture-of-Experts layers
    inside an opened `Lsi4ModelHandle` via `lsi4_model_prebuild_moe_plans`, returning plan count.

    Used by:
      - `scripts/run_checkpoint.py:prebuild_c_abi_model_moe_plans`
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_model_prebuild_moe_plans`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    out_num = ctypes.c_uint32(0)
    m_vp = model_ptr if isinstance(model_ptr, ctypes.c_void_p) else ctypes.c_void_p(int(model_ptr))
    rc = h.lib.lsi4_model_prebuild_moe_plans(m_vp, ctypes.byref(out_num))
    if rc != 0:
        raise RuntimeError(f"lsi4_model_prebuild_moe_plans failed (rc={rc}): {h.last_error()}")
    return int(out_num.value)


def model_exec_moe_layer(
    model_ptr: ctypes.c_void_p | int,
    layer_prefix: str | bytes,
    x_ptr: int,
    expert_ids_ptr: int,
    expert_weights_ptr: int,
    y_ptr: int,
    act_dtype: int,
    out_dtype: int,
    n_tokens: int,
    top_k: int,
    mem_flags: int,
    hip_stream: int = 0,
    lib: _LibLsi4 | None = None,
) -> None:
    """
    Execute a cached 4-launch SwiGLU Mixture-of-Experts layer identified by `layer_prefix` on an
    `Lsi4ModelHandle` via `lsi4_model_exec_moe_layer`.

    Used by:
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
      - External callers driving `Lsi4ModelHandle` Mixture-of-Experts layers directly.
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_model_exec_moe_layer`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    m_vp = model_ptr if isinstance(model_ptr, ctypes.c_void_p) else ctypes.c_void_p(int(model_ptr))
    pfx_bytes = layer_prefix.encode("utf-8") if isinstance(layer_prefix, str) else layer_prefix
    rc = h.lib.lsi4_model_exec_moe_layer(
        m_vp,
        pfx_bytes,
        ctypes.c_void_p(int(x_ptr)),
        ctypes.c_void_p(int(expert_ids_ptr)),
        ctypes.c_void_p(int(expert_weights_ptr)) if expert_weights_ptr else None,
        ctypes.c_void_p(int(y_ptr)),
        int(act_dtype),
        int(out_dtype),
        int(n_tokens),
        int(top_k),
        int(mem_flags),
        ctypes.c_void_p(int(hip_stream)) if hip_stream else None,
    )
    if rc != 0:
        raise RuntimeError(f"lsi4_model_exec_moe_layer({pfx_bytes!r}) failed (rc={rc}): {h.last_error()}")


def conv_plan_create(
    ctx: ctypes.c_void_p | int,
    desc: TensorRuntimeDesc,
    planes_ptr: int,
    planes_len: int,
    aux_opt: Lsi4AuxTensors | None,
    shape: Lsi4Conv3dShapeC,
    mem_flags: int = MEM_FLAG_HIP_DATA_HOST_DESC,
    lib: _LibLsi4 | None = None,
) -> int:
    """
    Precompile and bind a reusable zero-allocation grouped 1D/2D/3D `Lsi4ConvPlan` handle once at
    load time via `lsi4_conv_plan_create` from flattened row-major weight planes
    `[out_channels, (in_channels // groups) * k_d * k_h * k_w]` (`0` runtime weight repacking).

    Used by:
      - `integrations/lsi4_hf/conv.py` (`_Lsi4ConvNdBase._compile_plan`, `prebuild_gpu_plan`)
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_conv_plan_create`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    create_fn = getattr(h.lib, "lsi4_conv_plan_create", None)
    if create_fn is None:
        raise RuntimeError("liblsi4.so is missing lsi4_conv_plan_create; rebuild engine/ with cargo build --release.")
    aux_ptr = ctypes.byref(aux_opt) if aux_opt is not None else None
    plan_vp = create_fn(
        ctx,
        ctypes.byref(desc),
        ctypes.c_void_p(int(planes_ptr)),
        int(planes_len),
        aux_ptr,
        ctypes.byref(shape),
        int(mem_flags),
    )
    if not plan_vp:
        raise RuntimeError(f"lsi4_conv_plan_create failed: {h.last_error()}")
    return int(plan_vp)


def conv_plan_exec(
    ctx: ctypes.c_void_p | int,
    plan_ptr: int,
    x_ptr: int,
    y_ptr: int,
    act_dtype: int,
    out_dtype: int,
    batch_size: int,
    d_in: int,
    h_in: int,
    w_in: int,
    mem_flags: int = MEM_FLAG_HIP_DATA_HOST_DESC,
    hip_stream: int = 0,
    exec_fn: Any = None,
    lib: _LibLsi4 | None = None,
    layer_name: str = "",
) -> None:
    """
    Execute a precompiled `Lsi4ConvPlan` across dynamic `(batch_size, d_in, h_in, w_in)` dimensions
    on `hip_stream` via `lsi4_conv_plan_exec` (`im2col` + zero-unpack Matrix-Core GEMM + coalesced
    `NHWC -> NCHW` transpose, `0` per-forward device allocations and `0` host stream syncs on GPU).

    Used by:
      - `ensure_torch_custom_ops_registered` in this module
      - `integrations/lsi4_hf/conv.py` (`_Lsi4ConvNdBase.forward`)
    Calls:
      - `exec_fn` (or `liblsi4.so:lsi4_conv_plan_exec`), `_LibLsi4.last_error`.
    """
    fn = exec_fn
    if fn is None:
        h = lib if lib is not None else get_lib()
        fn = getattr(h.lib, "lsi4_conv_plan_exec", None)
        if fn is None:
            raise RuntimeError("liblsi4.so is missing lsi4_conv_plan_exec; rebuild engine/ with cargo build --release.")
    rc = fn(
        ctx,
        ctypes.c_void_p(int(plan_ptr)),
        ctypes.c_void_p(int(x_ptr)),
        ctypes.c_void_p(int(y_ptr)),
        int(act_dtype),
        int(out_dtype),
        int(batch_size),
        int(d_in),
        int(h_in),
        int(w_in),
        int(mem_flags),
        ctypes.c_void_p(int(hip_stream)) if hip_stream else None,
    )
    if rc != 0:
        h = lib if lib is not None else get_lib()
        loc = f" on {layer_name}" if layer_name else ""
        raise RuntimeError(f"lsi4_conv_plan_exec failed{loc} (rc={rc}): {h.last_error()}")


def conv_plan_destroy(plan_ptr: int, lib: _LibLsi4 | None = None) -> None:
    """
    Release a native `Lsi4ConvPlan` handle via `lsi4_conv_plan_free` (null-safe and cycle-free).

    Used by:
      - `integrations/lsi4_hf/conv.py` (`_raw_free_conv_plan`, `_Lsi4ConvNdBase._destroy_plan`)
    Calls:
      - `liblsi4.so:lsi4_conv_plan_free`.
    """
    if plan_ptr:
        h = lib if lib is not None else _LIB_INSTANCE
        if h is not None:
            free_fn = getattr(h.lib, "lsi4_conv_plan_free", None)
            if free_fn is not None:
                try:
                    free_fn(ctypes.c_void_p(int(plan_ptr)))
                except Exception:
                    pass


def exec_conv3d_desc(
    ctx: ctypes.c_void_p | int,
    desc: TensorRuntimeDesc,
    planes_ptr: int,
    planes_len: int,
    aux_opt: Lsi4AuxTensors | None,
    shape: Lsi4Conv3dShapeC,
    x_ptr: int,
    y_ptr: int,
    act_dtype: int,
    out_dtype: int,
    mem_flags: int = MEM_FLAG_HIP_DATA_HOST_DESC,
    hip_stream: int = 0,
    lib: _LibLsi4 | None = None,
    layer_name: str = "",
) -> None:
    """
    Execute a grouped 1D/2D/3D convolution directly from its `64`-byte `TensorRuntimeDesc`,
    optional `96`-byte `Lsi4AuxTensors`, and `80`-byte `Lsi4Conv3dShapeC` via `lsi4_exec_conv3d_desc`.

    Used by:
      - `integrations/lsi4_hf/conv.py` (`_Lsi4ConvNdBase.forward` fallback) and external C-ABI callers.
    Calls:
      - `get_lib`, `liblsi4.so:lsi4_exec_conv3d_desc`, `_LibLsi4.last_error`.
    """
    h = lib if lib is not None else get_lib()
    exec_fn = getattr(h.lib, "lsi4_exec_conv3d_desc", None)
    if exec_fn is None:
        raise RuntimeError("liblsi4.so is missing lsi4_exec_conv3d_desc; rebuild engine/ with cargo build --release.")
    aux_ptr = ctypes.byref(aux_opt) if aux_opt is not None else None
    rc = exec_fn(
        ctx,
        ctypes.byref(desc),
        ctypes.c_void_p(int(planes_ptr)),
        int(planes_len),
        aux_ptr,
        ctypes.byref(shape),
        ctypes.c_void_p(int(x_ptr)),
        ctypes.c_void_p(int(y_ptr)),
        int(act_dtype),
        int(out_dtype),
        int(mem_flags),
        ctypes.c_void_p(int(hip_stream)) if hip_stream else None,
    )
    if rc != 0:
        loc = f" on {layer_name}" if layer_name else ""
        raise RuntimeError(f"lsi4_exec_conv3d_desc failed{loc} (rc={rc}): {h.last_error()}")


def reset_telemetry(ctx: ctypes.c_void_p | None = None) -> None:
    """
    Zero all kernel-launch and stream-synchronization telemetry counters on `ctx` (or across all
    active cached runtime contexts when `ctx` is `None`).

    Used by:
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
      - `scripts/{verify_model_equivalence.py, verify_external_checkpoint.py}`
    Calls:
      - `get_lib`, `get_runtime_context`
      - `liblsi4.so:lsi4_runtime_reset_telemetry`
    """
    lib = get_lib()
    if ctx is not None and ctx.value:
        lib.lib.lsi4_runtime_reset_telemetry(ctx)
        return
    with _LIB_LOCK:
        ctxs = [c for c in _CTX_CACHE.values() if c is not None and c.value]
    if not ctxs:
        _, default_ctx = get_runtime_context()
        lib.lib.lsi4_runtime_reset_telemetry(default_ctx)
        return
    for c in ctxs:
        lib.lib.lsi4_runtime_reset_telemetry(c)


def get_telemetry(ctx: ctypes.c_void_p | None = None) -> Lsi4RuntimeTelemetry:
    """
    Read and sum kernel-launch and stream-synchronization telemetry counters from `ctx` (or across
    all active cached runtime contexts when `ctx` is `None`).

    Used by:
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
      - `scripts/{verify_model_equivalence.py, verify_external_checkpoint.py}`
    Calls:
      - `get_lib`, `get_runtime_context`
      - `liblsi4.so:lsi4_runtime_get_telemetry`
    """
    lib = get_lib()
    total = Lsi4RuntimeTelemetry()
    if ctx is not None and ctx.value:
        rc = lib.lib.lsi4_runtime_get_telemetry(ctx, ctypes.byref(total))
        if rc != 0:
            raise RuntimeError(f"lsi4_runtime_get_telemetry failed (rc={rc}): {lib.last_error()}")
        return total
    with _LIB_LOCK:
        ctxs = [c for c in _CTX_CACHE.values() if c is not None and c.value]
    if not ctxs:
        _, default_ctx = get_runtime_context()
        ctxs = [default_ctx]
    for c in ctxs:
        sub = Lsi4RuntimeTelemetry()
        rc = lib.lib.lsi4_runtime_get_telemetry(c, ctypes.byref(sub))
        if rc != 0:
            raise RuntimeError(f"lsi4_runtime_get_telemetry failed (rc={rc}): {lib.last_error()}")
        total.matrix_core_launches += sub.matrix_core_launches
        total.h64_act_quant_launches += sub.h64_act_quant_launches
        total.act_cache_hits += sub.act_cache_hits
        total.embed_gpu_launches += sub.embed_gpu_launches
        total.hipblaslt_float_launches += sub.hipblaslt_float_launches
        total.scratch_unpack_launches += sub.scratch_unpack_launches
        total.stream_sync_calls += sub.stream_sync_calls
    return total


def get_active_backend_codes(ctx: ctypes.c_void_p | None = None) -> set[int]:
    """
    Return the set of active `lsi4_runtime_active_backend` integer codes (`1 = CPU`, `2 = HIP`,
    `3 = Vulkan`) across `ctx` or all cached runtime contexts when `ctx` is `None`.

    Used by:
      - `scripts/{verify_model_equivalence.py, verify_external_checkpoint.py, verify_multimodal_and_moe_universality.py}`
    Calls:
      - `get_lib`, `get_runtime_context`
      - `liblsi4.so:lsi4_runtime_active_backend`
    """
    lib = get_lib()
    if ctx is not None and ctx.value:
        return {int(lib.lib.lsi4_runtime_active_backend(ctx))}
    with _LIB_LOCK:
        ctxs = [c for c in _CTX_CACHE.values() if c is not None and c.value]
    if not ctxs:
        _, default_ctx = get_runtime_context()
        ctxs = [default_ctx]
    return {int(lib.lib.lsi4_runtime_active_backend(c)) for c in ctxs}


__all__ = [
    "ACCURACY_OUTPUT_REFERRED",
    "ACCURACY_STRICT_BITWISE",
    "AUX_MEM_HIP_DEVICE",
    "AUX_MEM_HOST",
    "AUX_MEM_INHERIT",
    "CONV_PAD_ZERO",
    "DESC_FLAG_EVEN_ODD_SINGLEBUF",
    "DESC_FLAG_HAS_BIAS",
    "DESC_FLAG_HAS_INPUT_SCALE",
    "DESC_FLAG_HAS_POST_SCALE",
    "DESC_FLAG_HAS_QZEROS",
    "DESC_FLAG_HAS_SCALE",
    "DESC_FLAG_HAS_SCALE2",
    "DESC_FLAG_HAS_SIGN_MASK",
    "DESC_FLAG_HAS_SIMHASH_FUNNEL",
    "DESC_FLAG_HAS_WEIGHT_SCALE_INV",
    "DESC_FLAG_HAS_W_SUM",
    "DESC_FLAG_IS_MULTI_CHUNK_PLANES",
    "DESC_FLAG_IS_PASSTHROUGH",
    "DESC_FLAG_STRICT",
    "DESC_FLAG_TIED_EMBED_LM_HEAD",
    "DESC_FLAG_USE_24BIT_ACT_LOW",
    "DISABLE_BIT_BF16",
    "DISABLE_BIT_DENSE_INT4",
    "DISABLE_BIT_F64",
    "DISABLE_BIT_FP16",
    "DISABLE_BIT_FP32",
    "DISABLE_BIT_FP4",
    "DISABLE_BIT_FP8",
    "DISABLE_BIT_INT4",
    "DISABLE_BIT_INT8",
    "DISABLE_BIT_SPARSE_INT4",
    "DTYPE_AUTO",
    "DTYPE_BF16",
    "DTYPE_BOOL",
    "DTYPE_CODE_TO_TORCH",
    "DTYPE_E8M0",
    "DTYPE_F16",
    "DTYPE_F32",
    "DTYPE_F64",
    "DTYPE_F8_E4M3",
    "DTYPE_F8_E5M2",
    "DTYPE_I16",
    "DTYPE_I32",
    "DTYPE_I4_PACKED",
    "DTYPE_I64",
    "DTYPE_I8",
    "DTYPE_NF4_PACKED",
    "DTYPE_NVFP4",
    "DTYPE_OTHER",
    "DTYPE_U16",
    "DTYPE_U32",
    "DTYPE_U4_PACKED",
    "DTYPE_U64",
    "DTYPE_U8",
    "DTYPE_UE4M3",
    "E2M1_LUT",
    "ENC_MULTI_SLICE_INT4",
    "ENC_SWIZZLED_INT8",
    "LSI4_AUX_TENSORS_SIZE",
    "LSI4_CONV3D_SHAPE_SIZE",
    "LSI4_DESC_MAGIC_V3",
    "LSI4_DESC_SIZE",
    "LSI4_MC_PLANES_MAGIC_V3",
    "LSI4_MOE_EXPERT_TRIPLET_SIZE",
    "LSI4_MOE_PROJ_INPUT_SIZE",
    "LSI4_RUNTIME_OPTS_SIZE",
    "Lsi4AuxTensors",
    "Lsi4Conv3dShapeC",
    "Lsi4ModelRunnerInfo",
    "Lsi4MoeExpertTripletC",
    "Lsi4MoeProjInputC",
    "Lsi4RuntimeOpts",
    "Lsi4RuntimeTelemetry",
    "MEM_FLAG_ALL_HIP_DEVICE",
    "MEM_FLAG_ALL_HOST",
    "MEM_FLAG_AUTO",
    "MEM_FLAG_HIP_DATA_HOST_DESC",
    "PLANE_FLAG_CSR_PATCH",
    "PLANE_FLAG_H64",
    "PLANE_FLAG_INDEXED_BLOCKS",
    "PLANE_FLAG_NATIVE_REMAINDER",
    "PLANE_FLAG_PLANE_B",
    "PLANE_FLAG_SIDEBAND",
    "PLANE_FLAG_SWIZZLED_EVEN_ODD",
    "PLANE_ID_GPU_EXEC_META",
    "PLANE_TIER_BIAS",
    "PLANE_TIER_BLOCK_TAGS",
    "PLANE_TIER_G_IDX",
    "PLANE_TIER_RESIDUAL_B",
    "PLANE_TIER_ROW_ENVELOPE",
    "PLANE_TIER_SCALE",
    "PLANE_TIER_SIGN_MASK",
    "PLANE_TIER_SIMHASH",
    "PLANE_TIER_W_SUM",
    "PLANE_TIER_ZERO_POINT",
    "ROLE_COMPANION_SCALE_OR_ZERO",
    "ROLE_CONV1D_WEIGHT",
    "ROLE_EMBED_OR_TIED_LM_HEAD",
    "ROLE_GDN_RECURRENT_STATE",
    "ROLE_GENERIC_ND",
    "ROLE_LINEAR_WEIGHT_2D",
    "ROLE_MOE_EXPERT_3D",
    "ROLE_MOE_ROUTER_GATE",
    "ROLE_NORM_SCALE_BIAS_1D",
    "SCALE_KIND_BLOCK2D_INV",
    "SCALE_KIND_GROUP_WISE",
    "SCALE_KIND_NONE",
    "SCALE_KIND_PER_BLK16",
    "SCALE_KIND_PER_COL",
    "SCALE_KIND_PER_ROW",
    "SCALE_KIND_SCALAR",
    "TORCH_TO_DTYPE_CODE",
    "TensorRuntimeDesc",
    "_cleanup_contexts",
    "code_to_torch_dtype",
    "conv_plan_create",
    "conv_plan_destroy",
    "conv_plan_exec",
    "current_hip_stream",
    "desc_from_tensor",
    "ensure_torch_custom_ops_registered",
    "exec_conv3d_desc",
    "exec_moe_experts",
    "get_active_backend_codes",
    "get_lib",
    "get_runtime_context",
    "get_telemetry",
    "is_rocm_hip_tensor",
    "linear_desc_exec",
    "linear_plan_create",
    "linear_plan_destroy",
    "linear_plan_exec",
    "model_exec_moe_layer",
    "model_prebuild_moe_plans",
    "moe_experts_plan_create_per_expert",
    "moe_experts_plan_create_stacked",
    "moe_experts_plan_exec",
    "moe_experts_plan_free",
    "moe_grouped_plan_create",
    "moe_grouped_plan_exec",
    "moe_grouped_plan_free",
    "parse_disabled_dtypes_str",
    "parse_size_bytes",
    "query_v3_plane_b_split",
    "reset_telemetry",
    "torch_dtype_to_code",
]
