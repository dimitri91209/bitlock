// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Shared C / C++ / GPU / Python binary descriptor layouts, plane headers, and Matrix-Core plan word offsets.
//!
//! Defines the canonical `#[repr(C)]` binary structures (`TensorRuntimeDesc` `64 B`, `Lsi4RuntimeOpts` `32 B`,
//! `Lsi4AuxTensors` `96 B`, `V3PayloadHeader` `8 B`, `V3PlaneEntry` `16 B`, `SwizzledTilePlaneHeader` `32 B`),
//! subformat and plane flags, and named `u32` word indices for GPU execution descriptors (`MC_WORD_*`,
//! `MC_BUCKET_WORD_*`, `PLAN_DESC_WORD_*`) verified at compile time via `size_of`, `align_of`, and `offset_of!`.
//!
//! Used by: Codec serializers, container packagers, runtime execution plans, C-ABI exports, and ABI parity tests.
//! Calls: `crate::common::binary_io::{pad8, read_u32_le}`, `crate::common::dtypes::DtypeCode`, `bytemuck`, and `std::mem`.

use crate::common::binary_io::{pad8, read_u32_le};
use crate::common::dtypes::DtypeCode;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

/// Little-endian magic tag `"LSI3"` (`0x3349_534C`) stored at byte `+0` of `TensorRuntimeDesc`.
pub const LSI4_DESC_MAGIC_V3: u32 = 0x3349_534C;
/// Little-endian magic tag `"L3MC"` (`0x434D_334C`) prefixing multi-chunk `.lsi4_planes` directories.
pub const LSI4_MULTI_CHUNK_MAGIC: u32 = 0x434D_334C;
/// Little-endian magic tag `"V3LT"` (`0x544C_3356`) stored at byte `+0` of `SwizzledTilePlaneHeader`.
pub const V3_TILE_PLANE_MAGIC: u32 = 0x544C_3356;
/// Little-endian magic tag `"L4GM"` (`0x4D47_344C`) stored at byte `+0` of `Lsi4GpuExecMeta`.
pub const LSI4_GPU_EXEC_META_MAGIC: u32 = 0x4D47_344C;
/// Wire version (`1`) stored in `Lsi4GpuExecMeta::version_u16`.
pub const LSI4_GPU_EXEC_META_VERSION: u16 = 1;
/// Exact byte size (`256`) of the `Lsi4GpuExecMeta` header.
pub const LSI4_GPU_EXEC_META_HEADER_BYTES: usize = 256;
/// Required byte alignment (`256`) of `PLANE_ID_GPU_EXEC_META` inside `<prefix>.lsi4_planes`.
pub const LSI4_GPU_EXEC_META_ALIGN_BYTES: usize = 256;
/// Lanes (`32`) per Wave32 4-byte dyadic integer inline outlier strip.
pub const LSI4_DYADIC_OUTLIER_STRIP_LANES: usize = 32;
/// Byte size (`128`) of one `32`-lane `4`-byte dyadic integer inline outlier strip.
pub const LSI4_DYADIC_OUTLIER_STRIP_BYTES: usize = 128;
/// Canonical 6-entry 4-bit 2-of-4 lane-pair selector lookup table (`0x00ED_9C84`) matching AMD `v_swmmac`.
pub const CANONICAL_2OF4_LUT: u32 = 0x00ED_9C84;
/// Codec identifier (`5`) for the v0.3 multi-plane `CODEC_BITLOCK_V3` payload format.
pub const CODEC_BITLOCK_V3: u8 = 5;

/// Automatic backend preference (`0`): prefer HIP -> Vulkan -> CPU AVX-512.
pub const LSI4_BACKEND_AUTO: u8 = 0;
/// Force CPU backend execution (`1`).
pub const LSI4_BACKEND_CPU: u8 = 1;
/// Force AMD ROCm/HIP GPU backend execution (`2`).
pub const LSI4_BACKEND_HIP: u8 = 2;
/// Force Vulkan/WGSL GPU backend execution (`3`).
pub const LSI4_BACKEND_VULKAN: u8 = 3;

/// Memory-space flag (`0`): all input/output/plane/descriptor pointers reside in CPU host memory.
pub const LSI4_MEM_ALL_HOST: u32 = 0;
/// Memory-space flag (`1`): tensor planes, companions, `x`, and `y` are HIP device pointers; `desc` is on host.
pub const LSI4_MEM_HIP_DATA_HOST_DESC: u32 = 1;
/// Memory-space flag (`2`): probe each pointer's residency via driver attributes.
pub const LSI4_MEM_AUTO: u32 = 2;
/// Memory-space flag (`3`): all pointers including `desc` reside in HIP device memory.
pub const LSI4_MEM_ALL_HIP_DEVICE: u32 = 3;
/// Auxiliary `mem_flags` bit (`0x100`): match PyTorch per-stage BF16/FP16 RNE across MoE gate/up/SiLU/combine.
pub const LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE: u32 = 0x100;

/// Companion scale layout (`0`): no companion scale tensor.
pub const LSI4_SCALE_NONE: u8 = 0;
/// Companion scale layout (`1`): single scalar scale per tensor.
pub const LSI4_SCALE_SCALAR: u8 = 1;
/// Companion scale layout (`2`): one scale per output row (`[M]` or `[M, 1]`).
pub const LSI4_SCALE_PER_ROW: u8 = 2;
/// Companion scale layout (`3`): one micro-scale per 16-element reduction block (`[M, K / 16]`).
pub const LSI4_SCALE_PER_BLK16: u8 = 3;
/// Companion scale layout (`4`): 2D block inverse scale (`[scale_rows, scale_cols]`, e.g., `FP8` `128x128`).
pub const LSI4_SCALE_BLOCK2D_INV: u8 = 4;
/// Companion scale layout (`5`): group-wise `GPTQ` / `AWQ` scales (`group_size` in `{16, 32, 64, 128}`).
pub const LSI4_SCALE_GROUP_WISE: u8 = 5;
/// Companion scale layout (`6`): per-input-column scale (`[1, K]`).
pub const LSI4_SCALE_PER_COL: u8 = 6;

/// Auxiliary pointer memory-space override (`0`): inherit from call `mem_flags`.
pub const LSI4_AUX_MEM_INHERIT: u32 = 0;
/// Auxiliary pointer memory-space override (`1`): companion pointers are in CPU host memory.
pub const LSI4_AUX_MEM_HOST: u32 = 1;
/// Auxiliary pointer memory-space override (`2`): companion pointers are in HIP device memory.
pub const LSI4_AUX_MEM_HIP_DEVICE: u32 = 2;

/// `TensorRuntimeDesc.flags` bit 0: strict `0.0-ULP` bitwise mode recorded at quantization time.
pub const DESC_FLAG_STRICT: u16 = 1 << 0;
/// `TensorRuntimeDesc.flags` bit 1: tensor has a primary companion `.weight_scale` / `.scales`.
pub const DESC_FLAG_HAS_SCALE: u16 = 1 << 1;
/// `TensorRuntimeDesc.flags` bit 2: tensor has a secondary global `.weight_scale_2` / `1 / weight_global_scale`.
pub const DESC_FLAG_HAS_SCALE2: u16 = 1 << 2;
/// `TensorRuntimeDesc.flags` bit 3: tensor has asymmetric `.qzeros` zero-points.
pub const DESC_FLAG_HAS_QZEROS: u16 = 1 << 3;
/// `TensorRuntimeDesc.flags` bit 4: payload embeds precomputed static row/block weight sums (`w_sum`).
pub const DESC_FLAG_HAS_W_SUM: u16 = 1 << 4;
/// `TensorRuntimeDesc.flags` bit 5: payload embeds an explicit `H_64` Rademacher sign-mask sideband.
pub const DESC_FLAG_HAS_SIGN_MASK: u16 = 1 << 5;
/// `TensorRuntimeDesc.flags` bit 6: payload embeds `ExactFunnel` SimHash/envelope Plane-B gating sidebands.
pub const DESC_FLAG_HAS_SIMHASH_FUNNEL: u16 = 1 << 6;
/// `TensorRuntimeDesc.flags` bit 7: `post_scale_f32` must be applied after dot-product reduction.
pub const DESC_FLAG_HAS_POST_SCALE: u16 = 1 << 7;
/// `TensorRuntimeDesc.flags` bit 8: tensor is a tied input-embedding and output-vocabulary `lm_head` matrix.
pub const DESC_FLAG_TIED_EMBED_LM_HEAD: u16 = 1 << 8;
/// `TensorRuntimeDesc.flags` bit 9: tensor has a static `.input_scale` activation divisor.
pub const DESC_FLAG_HAS_INPUT_SCALE: u16 = 1 << 9;
/// `TensorRuntimeDesc.flags` bit 10: tensor has an additive output `.bias` vector.
pub const DESC_FLAG_HAS_BIAS: u16 = 1 << 10;
/// `TensorRuntimeDesc.flags` bit 11: `.lsi4_planes` uses the `L3MC` multi-chunk directory framing.
pub const DESC_FLAG_IS_MULTI_CHUNK_PLANES: u16 = 1 << 11;
/// `TensorRuntimeDesc.flags` bit 12: tensor is stored as unquantized native passthrough bytes.
pub const DESC_FLAG_IS_PASSTHROUGH: u16 = 1 << 12;
/// `TensorRuntimeDesc.flags` bit 13: tensor uses a 2D block `.weight_scale_inv` companion.
pub const DESC_FLAG_HAS_WEIGHT_SCALE_INV: u16 = 1 << 13;
/// `TensorRuntimeDesc.flags` bit 14: swizzled tiles use single-buffer even/odd transpose symmetry.
pub const DESC_FLAG_EVEN_ODD_SINGLEBUF: u16 = 1 << 14;
/// `TensorRuntimeDesc.flags` bit 15: low activation slice uses 24-bit precision.
pub const DESC_FLAG_USE_24BIT_ACT_LOW: u16 = 1 << 15;

/// Sideband `V3PlaneEntry.tier_id` (`0x80`): per-block tier tag directory.
pub const PLANE_TIER_BLOCK_TAGS: u8 = 0x80;
/// Sideband `V3PlaneEntry.tier_id` (`0x82`): embedded block/row scale plane.
pub const PLANE_TIER_SCALE: u8 = 0x82;
/// Sideband `V3PlaneEntry.tier_id` (`0x83`): embedded zero-point plane.
pub const PLANE_TIER_ZERO_POINT: u8 = 0x83;
/// Sideband `V3PlaneEntry.tier_id` (`0x84`): embedded `GPTQ` column permutation `g_idx` plane.
pub const PLANE_TIER_G_IDX: u8 = 0x84;
/// Sideband `V3PlaneEntry.tier_id` (`0x85`): precomputed static weight-sum (`w_sum`) plane.
pub const PLANE_TIER_W_SUM: u8 = 0x85;
/// Sideband `V3PlaneEntry.tier_id` (`0x86`): explicit Rademacher sign-mask plane.
pub const PLANE_TIER_SIGN_MASK: u8 = 0x86;
/// Sideband `V3PlaneEntry.tier_id` (`0x87`): `ExactFunnel` SimHash sketch plane.
pub const PLANE_TIER_SIMHASH: u8 = 0x87;
/// Sideband `V3PlaneEntry.tier_id` (`0x88`): `ExactFunnel` Cauchy-Schwarz row error-envelope plane.
pub const PLANE_TIER_ROW_ENVELOPE: u8 = 0x88;
/// Sideband `V3PlaneEntry.tier_id` (`0x89`): `ExactFunnel` host-pinned residual Plane-B.
pub const PLANE_TIER_RESIDUAL_B: u8 = 0x89;
/// Sideband `V3PlaneEntry.tier_id` (`0x8A`): embedded linear bias plane.
pub const PLANE_TIER_BIAS: u8 = 0x8A;
/// Sideband `V3PlaneEntry.tier_id` (`0x8B`): `256`-byte-aligned offline GPU execution metadata plane (`Lsi4GpuExecMeta`).
pub const PLANE_ID_GPU_EXEC_META: u8 = 0x8B;

/// `V3PlaneEntry.plane_flags` bit 0: plane weights are stored in the `H_64`-rotated integer domain.
pub const PLANE_FLAG_H64: u8 = 1 << 0;
/// `V3PlaneEntry.plane_flags` bit 1: plane belongs to host-pinned `ExactFunnel` Plane-B.
pub const PLANE_FLAG_PLANE_B: u8 = 1 << 1;
/// `V3PlaneEntry.plane_flags` bit 2: plane is metadata/sideband rather than primary weight tiles.
pub const PLANE_FLAG_SIDEBAND: u8 = 1 << 2;
/// `V3PlaneEntry.plane_flags` bit 3: plane starts with a `32`-byte `SwizzledTilePlaneHeader` (`[16x64]` Wave32 SoA tiles).
pub const PLANE_FLAG_SWIZZLED_EVEN_ODD: u8 = 1 << 3;
/// `V3PlaneEntry.plane_flags` bit 4: plane prefixes active block payloads with an explicit `u32` block-index list.
pub const PLANE_FLAG_INDEXED_BLOCKS: u8 = 1 << 4;
/// `V3PlaneEntry.plane_flags` bit 5: plane stores unquantized native-dtype remainder blocks.
pub const PLANE_FLAG_NATIVE_REMAINDER: u8 = 1 << 5;
/// `V3PlaneEntry.plane_flags` bit 6: plane stores sparse outlier `(block_col, value)` Compressed Sparse Row patches.
pub const PLANE_FLAG_CSR_PATCH: u8 = 1 << 6;
/// Plane-A columns were deterministically sorted offline by `(g_idx[col], col)` for group-aligned `GPTQ` execution.
pub const PLANE_FLAG_GIDX_CANON_SORTED: u8 = 1 << 7;

/// `V3PlaneEntry.encoding` codes (`0..=32`) locked across codec, packager, and CPU/HIP/Vulkan runtimes.
pub const ENC_RAW_LINEAR: u8 = 0;
pub const ENC_MIXED_S4_U4: u8 = 1;
pub const ENC_BALANCED_DUAL_S4: u8 = 2;
pub const ENC_UNSIGNED_MID_RISER: u8 = 3;
pub const ENC_ASYM_AFFINE_INT4: u8 = 4;
pub const ENC_E2M1_PAIR_SPLIT: u8 = 5;
pub const ENC_NF4_LUT_Q16: u8 = 6;
pub const ENC_FP8_POS_COMPACT_5B: u8 = 7;
pub const ENC_FP8_POS_COMPACT_6B: u8 = 8;
pub const ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ: u8 = 9;
pub const ENC_SPARSE_2OF4: u8 = 10;
pub const ENC_BLOCK_CSR_PATCH: u8 = 11;
pub const ENC_BLOCK_TAGS: u8 = 12;
pub const ENC_BLOCK_SCALES: u8 = 13;
pub const ENC_STATIC_W_SUM: u8 = 14;
pub const ENC_SIGN_MASK: u8 = 15;
pub const ENC_SIMHASH_20B: u8 = 16;
pub const ENC_ROW_ENVELOPE: u8 = 17;
pub const ENC_SPLIT3_BF16: u8 = 18;
pub const ENC_COMPACT_DELTA_INT8: u8 = 19;
pub const ENC_FINE_SLICE_2OF4: u8 = 20;
pub const ENC_DIRECT_NVFP4: u8 = 21;
pub const ENC_PACKED_INT4: u8 = 22;
pub const ENC_PASSTHROUGH: u8 = 23;
pub const ENC_H64_SLICE1_INT4: u8 = 24;
pub const ENC_INT8_SCALED: u8 = 25;
pub const ENC_FP8_CAST: u8 = 26;
pub const ENC_BF16_CAST: u8 = 27;
pub const ENC_F16_CAST: u8 = 28;
pub const ENC_F32_CAST: u8 = 29;
pub const ENC_LEGACY_CASCADE_V2_COMPAT: u8 = 30;
pub const ENC_MULTI_SLICE_INT4: u8 = 31;
pub const ENC_SWIZZLED_INT8: u8 = 32;
pub const ENC_GPU_EXEC_META: u8 = 36;

/// Magic word (`"LPB7"`) identifying a compact row-indexed `ENC_SPLIT3_BF16` `Plane-B` residual
/// container paired with an in-place `[16 x 64]` Wave32-swizzled `INT8` (`subfmt 7`, `TILE_SCALE_EXP8_16`) `Plane-A`.
pub const LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC: u32 = 0x3742_504C;
/// Exact byte length (`16`) of `Lsi4FunnelPlaneBHeader` (`include/lsi4_gpu_abi.h::LSI4_FUNNEL_PLANE_B_HEADER_BYTES`).
pub const LSI4_FUNNEL_PLANE_B_HEADER_BYTES: usize = 16;
/// Wave32 threads per RDNA 4 `N = 1` `ExactFunnel` Pass-2 and Pass-3 workgroup (`256`).
pub const LSI4_FUNNEL_PASS2_N1_WG_THREADS: u32 = 256;
pub const FUNNEL_PASS2_N1_WG_THREADS: u32 = LSI4_FUNNEL_PASS2_N1_WG_THREADS;
/// Vocabulary rows scanned per workgroup pass in `N = 1` `ExactFunnel` Pass-2 (`1024`).
pub const LSI4_FUNNEL_PASS2_N1_ROWS_PER_WG: u32 = 1024;
pub const FUNNEL_PASS2_N1_ROWS_PER_WG: u32 = LSI4_FUNNEL_PASS2_N1_ROWS_PER_WG;
/// Maximum `grid.x` workgroups (`64`) for `N = 1` `ExactFunnel` Pass-2 (`G = clamp(ceil(M / 1024), 1, 64)`).
pub const LSI4_FUNNEL_PASS2_N1_MAX_WGS: u32 = 64;
pub const FUNNEL_PASS2_N1_MAX_WGS: u32 = LSI4_FUNNEL_PASS2_N1_MAX_WGS;
/// Maximum `grid.y` persistent survivor-row workgroups (`512`) for `N = 1` `ExactFunnel` Pass-3.
pub const LSI4_FUNNEL_PASS3_N1_MAX_GRID_Y: u32 = 512;
pub const FUNNEL_PASS3_N1_MAX_GRID_Y: u32 = LSI4_FUNNEL_PASS3_N1_MAX_GRID_Y;
/// `ExactFunnel` Pass-3 `call_flags` bit 1 (`2`): replay `Plane-B` residual bits.
pub const LSI4_FUNNEL_CALL_INCLUDE_PLANE_B: u32 = 1 << 1;
pub const FUNNEL_CALL_INCLUDE_PLANE_B: u32 = LSI4_FUNNEL_CALL_INCLUDE_PLANE_B;
/// `ExactFunnel` Pass-3 `call_flags` bit 2 (`4`): filter `surv_indices` to `[row_offset, row_offset + M)`.
pub const LSI4_FUNNEL_CALL_FILTER_ROW_RANGE: u32 = 1 << 2;
pub const FUNNEL_CALL_FILTER_ROW_RANGE: u32 = LSI4_FUNNEL_CALL_FILTER_ROW_RANGE;

/// `Lsi4IntPostScale::flags_u16` bit 0: scale is exact `0.0`.
pub const LSI4_POST_SCALE_FLAG_ZERO: u16 = 1 << 0;
/// `Lsi4IntPostScale::flags_u16` bit 1: scale sign is negative.
pub const LSI4_POST_SCALE_FLAG_NEGATIVE: u16 = 1 << 1;
/// `Lsi4IntPostScale::flags_u16` bit 2: scale magnitude is an exact power of two (`sig24_u32 == 1 << 23`).
pub const LSI4_POST_SCALE_FLAG_POW2: u16 = 1 << 2;
/// Runtime post-scale `flags_u16` bit 8: combined product overflowed to `+-Inf`.
pub const LSI4_POST_SCALE_RT_FLAG_INF: u32 = 1 << 8;
/// Runtime post-scale `flags_u16` bit 9: combined product evaluated to `NaN` (`0 * Inf` or `NaN` input).
pub const LSI4_POST_SCALE_RT_FLAG_NAN: u32 = 1 << 9;

/// `Lsi4GpuExecMeta::meta_flags_u32` bitmask flags matching `include/lsi4_gpu_abi.h::Lsi4GpuExecMetaConstants`.
pub const LSI4_EXEC_META_FLAG_HAS_MC_BUCKETS: u32 = 1 << 0;
pub const LSI4_EXEC_META_FLAG_HAS_TILE_DIR: u32 = 1 << 1;
pub const LSI4_EXEC_META_FLAG_HAS_BLK_DIR_A: u32 = 1 << 2;
pub const LSI4_EXEC_META_FLAG_HAS_BLK_DIR_B: u32 = 1 << 3;
pub const LSI4_EXEC_META_FLAG_HAS_SIGN_MASK: u32 = 1 << 4;
pub const LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP: u32 = 1 << 5;
pub const LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS: u32 = 1 << 6;
pub const LSI4_EXEC_META_FLAG_HAS_EMAX_EXP8: u32 = 1 << 7;
pub const LSI4_EXEC_META_FLAG_HAS_ROW_POST_SCALE: u32 = 1 << 8;
pub const LSI4_EXEC_META_FLAG_HAS_CANON_COMP: u32 = 1 << 9;
pub const LSI4_EXEC_META_FLAG_ZERO_F64_GPU_CSR: u32 = 1 << 10;
pub const LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS: u32 = 1 << 11;

/// `Lsi4GpuExecMeta::mc_call_flags_u32` precomputed Matrix-Core activation requirement bits.
pub const LSI4_EXEC_META_MC_NEEDS_NAT: u32 = 1 << 0;
pub const LSI4_EXEC_META_MC_NEEDS_H64: u32 = 1 << 1;
pub const LSI4_EXEC_META_MC_NEEDS_X_H64_F32: u32 = 1 << 2;
pub const LSI4_EXEC_META_MC_ALL_SWIZZLED: u32 = 1 << 3;
pub const LSI4_EXEC_META_MC_ROW_ERR_NONZERO: u32 = 1 << 4;
pub const LSI4_EXEC_META_MC_ANY_ZERO_TILE: u32 = 1 << 5;

/// Bitfield positions inside each 32-bit lane word of `Lsi4DyadicOutlierStrip32::lanes[32]`
/// matching `include/lsi4_gpu_abi.h` (`LSI4_OUTLIER_WORD_*`).
pub const LSI4_OUTLIER_WORD_ACTIVE_BIT: u32 = 1 << 31;
pub const LSI4_OUTLIER_WORD_SIGN_SHIFT: u32 = 30;
pub const LSI4_OUTLIER_WORD_ROW_SHIFT: u32 = 26;
pub const LSI4_OUTLIER_WORD_ROW_MASK: u32 = 0xF;
pub const LSI4_OUTLIER_WORD_COL_SHIFT: u32 = 20;
pub const LSI4_OUTLIER_WORD_COL_MASK: u32 = 0x3F;
pub const LSI4_OUTLIER_WORD_EXP8_SHIFT: u32 = 12;
pub const LSI4_OUTLIER_WORD_EXP8_MASK: u32 = 0xFF;
pub const LSI4_OUTLIER_WORD_MANT12_MASK: u32 = 0xFFF;

/// Block-64 directory metadata bitfields and fallback sentinel matching `include/lsi4_gpu_abi.h::Lsi4GpuBlockEncoding`.
pub const BLK_META_ENC_MASK: u32 = 0x3F;
pub const BLK_META_DTYPE_SHIFT: u32 = 6;
pub const BLK_META_DTYPE_MASK: u32 = 0x1F;
pub const BLK_META_H64_BIT: u32 = 1 << 11;
pub const BLK_META_ZERO_SENTINEL: u32 = 63;
pub const TILE_DIR_FALLBACK_BLOCK64: u32 = 0xFF00;

/// GPU companion scale layout codes stored in `comp_cfg0` (`include/lsi4_gpu_abi.h::Lsi4GpuCompanionScaleMode`).
pub const COMP_SCALE_NONE: u32 = 0;
pub const COMP_SCALE_PER_ROW: u32 = 2;
pub const COMP_SCALE_PER_BLK16: u32 = 3;
pub const COMP_SCALE_PER_BLK16_ALT4: u32 = 4;
pub const COMP_SCALE_PER_BLK16_ALT5: u32 = 5;
pub const COMP_SCALE_BLOCK2D_INV: u32 = 8;
pub const COMP_SCALE_GROUP_ROWMAJ: u32 = 9;
pub const COMP_SCALE_GROUP_KMAJ: u32 = 10;

/// Activation tile stride and `transform_kind` bitmasks matching `include/lsi4_gpu_abi.h`.
pub const CDNA_ACT_TILE_STRIDE_WORDS: usize = 64;
pub const ACT_QUANT_K16_SINGLE_BIT: u32 = 256;
pub const ACT_QUANT_BFP24_PROMOTE_BITS: u32 = 3u32 << 13;
pub const ACT_QUANT_K16_ANCHOR_BIT: u32 = ACT_QUANT_K16_SINGLE_BIT | ACT_QUANT_BFP24_PROMOTE_BITS;

/// Pre-swizzled `[16x64]` Wave32 Structure-of-Arrays tile subformat codes (`1..=17`, `20..=32`)
/// matching `include/lsi4_gpu_abi.h::Lsi4GpuTileSubformat`.
pub const TILE_SUBFMT_SPARSE_INT4_2OF4: u8 = 1;
pub const TILE_SUBFMT_DENSE_INT4_WMMA: u8 = 2;
pub const TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE: u8 = 3;
pub const TILE_SUBFMT_SPARSE_FINE_INT4: u8 = 4;
pub const TILE_SUBFMT_SPARSE_INT8_2OF4: u8 = 5;
pub const TILE_SUBFMT_DUAL_S4U4_INT8: u8 = 6;
pub const TILE_SUBFMT_DENSE_INT8: u8 = 7;
pub const TILE_SUBFMT_NVFP4_E2M1_INT8: u8 = 8;
pub const TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4: u8 = 9;
pub const TILE_SUBFMT_HYBRID_12B_INT8_DENSE4: u8 = 10;
pub const TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8: u8 = 11;
pub const TILE_SUBFMT_DUAL_16B_INT8: u8 = 12;
pub const TILE_SUBFMT_SPLIT3_24B_INT8: u8 = 13;
pub const TILE_SUBFMT_ASYM_AFFINE_INT4: u8 = 14;
pub const TILE_SUBFMT_SPLIT4_28B_INT8_INT4: u8 = 15;
pub const TILE_SUBFMT_DYADIC_EXPDELTA_INT8: u8 = 16;
pub const TILE_SUBFMT_SPLIT4_32B_INT8: u8 = 17;
/// Direct-load 8-octave 16-bit brain-float (`BF16`) / 5-octave 16-bit IEEE float (`F16`) tile
/// (`1,936` bytes/tile = `1,792` weight-slice bytes + `128` 2-of-4 selector bytes + `16` exponent bytes;
/// signed 8-bit high slice + dense unsigned 4-bit middle slice + 2-of-4 sparse unsigned 4-bit fine slice,
/// zero runtime bit-unpacking instructions).
pub const TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4: u8 = 20;
/// Byte-aligned `1,552`-byte 15-octave 16-bit brain-float (`BF16`) memory-saver tile
/// (`1,536` weight-slice bytes = `1,024`-byte packed sign+mantissa byte + `512`-byte 4-bit
/// exponent-delta shift nibble, plus `16` per-row raw biased exponent bytes).
pub const TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4: u8 = 21;
/// `BF16` `8`-octave `11`-bit/weight (`1,424 B/tile` = `1,024` `sign_mant8` + `256` `delta_exp_lo2` +
/// `128` `delta_exp_hi1` + `16` `EXP8_16`), unpacked branchlessly into `2x iu8` WMMA limbs at `2^(e_top - 141)`.
pub const TILE_SUBFMT_BF16_8OCT_11BIT: u8 = 22;
/// `FP16` `8`-octave `14`-bit/weight (`1,808 B/tile` = `1,024` `sign_mant_hi8` + `512` `nib4` +
/// `256` `delta_exp_hi2` + `16` `EXP8_16`), unpacked branchlessly into `2x iu8 + iu4` WMMA at `2^(e_top - 32)`.
pub const TILE_SUBFMT_FP16_8OCT_14BIT: u8 = 23;
/// `FP32` `8`-octave `27`-bit/weight (`3,472 B/tile` = `3,072` `(sign_mant_hi8, mant_mid8, mant_lo8)` +
/// `256` `delta_exp_lo2` + `128` `delta_exp_hi1` + `16` `EXP8_16`), unpacked in `i32` into `4x iu8` WMMA at `2^(e_top - 157)`.
pub const TILE_SUBFMT_FP32_8OCT_27BIT: u8 = 24;
/// `FP8 E4M3` `8`-octave `7`-bit/weight (`912 B/tile` = `512` `sign_mant4` + `256` `delta_exp_lo2` +
/// `128` `delta_exp_hi1` + `16` `EXP8_16`), unpacked branchlessly into `iu8 + iu4` WMMA at `2^(e_top - 17)`.
pub const TILE_SUBFMT_FP8_8OCT_7BIT: u8 = 25;
/// Separated-mantissa `BF16` `15`-octave `8+4`-bit/weight (`1,552 B/tile` = `1,024 B` `Plane-A`
/// `weight_slice_count=4` `[shift4 (512 B) | (sign, mant[6:4]) (512 B)]` + `512 B` `Plane-B` `aux_stride_64=8`
/// `mant[3:0]` + `16 B` `EXP8_16`; `0` extra bytes vs. `subfmt 21`, `100%` bit-exact).
pub const TILE_SUBFMT_BF16_SPLIT15_6P6: u8 = 26;
/// Separated-mantissa `BF16` `8`-octave `6+5`-bit/weight (`1,424 B/tile` = `768 B` `Plane-A`
/// `weight_slice_count=3` `((sign, delta_exp3), mant[6:5])` + `640 B` `Plane-B` `aux_stride_64=10` `mant[4:0]` +
/// `16 B` `EXP8_16`; `0` extra bytes vs. `subfmt 22`, `0` CSR outliers, `100%` bit-exact).
pub const TILE_SUBFMT_BF16_SPLIT8_6P5: u8 = 27;
/// Compact outcome-exact post-lift tapered `10`-bit `BF16` (`1,296 B/tile` = `1,024 B` `c9_lo8`
/// `weight_slice_count=4` + `256 B` `[sign32, hi32]` `aux_stride_64=4` + `16 B` `EXP8_16`; `-36.72%`).
pub const TILE_SUBFMT_BF16_TAPERED10: u8 = 28;
/// Compact outcome-exact post-lift tapered `9`-bit `BF16` (`1,168 B/tile` = `1,024 B` `c8`
/// `weight_slice_count=4` + `128 B` `sign32` `aux_stride_64=2` + `16 B` `EXP8_16`; `-42.97%`).
pub const TILE_SUBFMT_BF16_TAPERED9: u8 = 29;
/// Separated-mantissa shifted `2`-bit octave + tiered `Plane-B` exact `BF16` (`~1,413 B/tile` =
/// `1,280 B` `weight_slice_count=5` `[sign_mant_hi4 (512 B) | c2 (256 B) | mant_lo4 (512 B)]` + variable `4 B`-aligned
/// `aux_region` (`aux_stride_64=0`: `u32 tile_aux_word_off[tile_count + 1]` + octad headers +
/// `s1(2b)` + `s2(2b)` + `s3(8b)`, `8 B`-padded before `scale_offset`) + `16 B` `EXP8_16`; `100%`
/// `2^16` bit-exact `0.0`-ULP `BF16`).
pub const TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT: u8 = 30;
// 31 retired (legacy subfmt 31 removed; superseded by BF16_TWO_PLANE_4BIT = 32)
/// Universal Vulkan `1.3+` pure-integer `BF16` two-plane 4-bit (`subfmt 32`, Lean `4.35.0`
/// `bf16TwoPlaneOperationalTile4Bit_1424b_bijection_exact`): `1,424 B/tile` (`356 × u32`: `eTop[4]` +
/// byte-aligned `plane_a_u8[256]` + bit-planar `mant_lo3[3 × 32]`) + `64K`-chunked flat `Row-CSR` (`0 OpTypeFloat`,
/// `100%` `2^16` bit-exact).
pub const TILE_SUBFMT_BF16_TWO_PLANE_4BIT: u8 = 32;
/// Exact `u32` word count (`356`) per `BF16` two-plane 4-bit `[16 x 64]` operational tile (`4 + 256 + 96`).
pub const BF16_TWO_PLANE_4BIT_TILE_WORDS: usize = 356;
/// Exact byte size (`1,424 B`) per `BF16` two-plane 4-bit `[16 x 64]` operational tile (`356 × 4`).
pub const BF16_TWO_PLANE_4BIT_TILE_BYTES: usize = 1424;
/// Exact byte size (`144 B`) per `64`-column `BF16` activation slice emitted by `bf16_two_plane_act_slice.comp`.
pub const BF16_TWO_PLANE_ACT_SLICE_BLK64_BYTES: usize = 144;
/// Exact byte size (`16 B`) per Stage-2 dirty-sticky record emitted to `acc_dirty_buf` / `draft_dirty_buf`.
pub const BF16_TWO_PLANE_DIRTY_RECORD_BYTES: usize = 16;

/// Per-tile scale table format codes (`0..=5`) stored in `SwizzledTilePlaneHeader.scale_fmt`,
/// matching `include/lsi4_gpu_abi.h::Lsi4GpuTileScaleFormat`.
pub const TILE_SCALE_NONE: u8 = 0;
pub const TILE_SCALE_BF16_16: u8 = 1;
pub const TILE_SCALE_F32_16: u8 = 2;
pub const TILE_SCALE_BF16_PAIR_16: u8 = 3;
pub const TILE_SCALE_F32_AFFINE_16: u8 = 4;
/// 16 bytes per `[16x64]` tile storing one raw IEEE-754 biased exponent byte `e_top[r]: u8` per row
/// (`0` encodes an exact all-zero row scale `0.0`, guarding `e_max == 0`).
pub const TILE_SCALE_EXP8_16: u8 = 5;

/// Named `u32` word indices inside the 32-word GPU Matrix-Core plan header (`mc_words[0..32]`),
/// matching `include/lsi4_gpu_abi.h` so Rust plan builders and AMD RDNA 4 / CDNA C++ kernels never drift.
pub const MC_PLAN_HEADER_WORDS: usize = 32;
pub const MC_WORD_TILE_DIR_LO: usize = 0;
pub const MC_WORD_TILE_DIR_HI: usize = 1;
pub const MC_WORD_SCALE_DEV_LO: usize = 2;
pub const MC_WORD_SCALE_DEV_HI: usize = 3;
pub const MC_WORD_QZEROS_DEV_LO: usize = 4;
pub const MC_WORD_QZEROS_DEV_HI: usize = 5;
pub const MC_WORD_G_IDX_DEV_LO: usize = 6;
pub const MC_WORD_G_IDX_DEV_HI: usize = 7;
pub const MC_WORD_NAT_CSR_ROW_OFF_LO: usize = 8;
pub const MC_WORD_NAT_CSR_ROW_OFF_HI: usize = 9;
pub const MC_WORD_NAT_CSR_COL_IDX_LO: usize = 10;
pub const MC_WORD_NAT_CSR_COL_IDX_HI: usize = 11;
pub const MC_WORD_NAT_CSR_VALS_LO: usize = 12;
pub const MC_WORD_NAT_CSR_VALS_HI: usize = 13;
pub const MC_WORD_H64_CSR_ROW_OFF_LO: usize = 14;
pub const MC_WORD_H64_CSR_ROW_OFF_HI: usize = 15;
pub const MC_WORD_H64_CSR_COL_IDX_LO: usize = 16;
pub const MC_WORD_H64_CSR_COL_IDX_HI: usize = 17;
pub const MC_WORD_H64_CSR_VALS_LO: usize = 18;
pub const MC_WORD_H64_CSR_VALS_HI: usize = 19;
pub const MC_WORD_MASTER_LUT_LO: usize = 20;
pub const MC_WORD_MASTER_LUT_HI: usize = 21;
pub const MC_WORD_PLANES_BYTE_LEN: usize = 22;
pub const MC_WORD_COMPANION_DTYPE_CFG: usize = 23;
pub const MC_WORD_GROUP_SIZE_PACKED: usize = 24;
pub const MC_WORD_SCALE_COLS: usize = 25;
pub const MC_WORD_STATIC_FLAGS: usize = 26;
pub const MC_WORD_NUM_BUCKETS: usize = 27;
pub const MC_WORD_NATIVE_DTYPE: usize = 28;
pub const MC_WORD_ACT_PRECISION_CFG: usize = 29;

/// Named `u32` word offsets within each 8-word swizzled-plane bucket record appended at `mc_words[32 + 8 * b]`.
pub const MC_BUCKET_STRIDE_WORDS: usize = 8;
pub const MC_BUCKET_WORD_PLANE_OFFSET: usize = 0;
pub const MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET: usize = 1;
pub const MC_BUCKET_WORD_SCALE_OFFSET: usize = 2;
pub const MC_BUCKET_WORD_AUX_OFFSET: usize = 3;
pub const MC_BUCKET_WORD_SUBFMT_CFG: usize = 4;
pub const MC_BUCKET_WORD_ELEM_H64_CFG: usize = 5;
pub const MC_BUCKET_WORD_TILE_COUNT: usize = 6;
pub const MC_BUCKET_WORD_RESERVED: usize = 7;

/// Bit flags packed into `mc_words[MC_WORD_STATIC_FLAGS]`.
pub const MC_STATIC_FLAG_HAS_COMPANION: u32 = 1 << 0;
pub const MC_STATIC_FLAG_HAS_NAT_CSR: u32 = 1 << 1;
pub const MC_STATIC_FLAG_HAS_H64_CSR: u32 = 1 << 2;
pub const MC_STATIC_FLAG_RAW_MODE: u32 = 1 << 3;
pub const MC_STATIC_FLAG_GPTQ_K_MAJOR: u32 = 1 << 4;
pub const MC_STATIC_FLAG_COMP_K16: u32 = 1 << 5;
pub const MC_STATIC_FLAG_G_IDX_PER_G16: u32 = 1 << 6;
pub const MC_STATIC_FLAG_NONTEMPORAL_WEIGHTS: u32 = 1 << 7;

/// Canonical 16-KB static Infinity-Cache -> LDS Master LUT offsets matching `include/lsi4_gpu_abi.h`.
pub const LSI4_LUT_OFF_BF16_DELTA_EXP4_U32: usize = 0;
pub const LSI4_LUT_OFF_FP16_HI_U32: usize = 8192;
pub const LSI4_LUT_OFF_FP16_LO_U32: usize = 14336;
pub const LSI4_LUT_OFF_FP8_RAW_I32: usize = 14720;
pub const LSI4_LUT_OFF_FP8_DELTA_EXP3_I32: usize = 15744;
pub const LSI4_LUT_OFF_NVFP4_E2M1_I32: usize = 16256;
pub const LSI4_MASTER_LUT_TOTAL_BYTES: usize = 16384;
/// Flag bit packed into MoE `inter_dtype` / `out_dtype` to match upstream PyTorch stagewise RNE.
pub const LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE: u32 = 1 << 8;
/// Flag bit packed into MoE `inter_dtype` when `TORCH_STAGE_RNE` executes at `n_tokens == 1` (`MT128` cyclic `StaggerU`).
pub const LSI4_MOE_DTYPE_FLAG_TORCH_N1: u32 = 1 << 10;
/// Flag bit packed into MoE `down_flags` enabling `TORCH_STAGE_RNE` cyclic `StaggerU` and pre-`WMMA` `BF16` `CSR` patching.
pub const LSI4_MOE_DOWN_TORCH_STAGE_RNE: u32 = 1 << 6;
/// Flag bit packed into MoE `down_flags` selecting `MT128` cyclic `StaggerU` when `n_tokens == 1`.
pub const LSI4_MOE_DOWN_TORCH_N1: u32 = 1 << 7;
/// Matrix-Core `call_flags` bits `0..31` shared across `include/lsi4_gpu_abi.h`, HIP launchers, and runtime executors.
pub const MC_CALL_ACCUMULATE: u32 = 1 << 0;
pub const MC_CALL_WRITE_ROWMAJOR_TYPED: u32 = 1 << 1;
pub const MC_CALL_INLINE_CSR: u32 = 1 << 2;
pub const MC_CALL_COMPACT_MODE: u32 = 1 << 3;
pub const MC_CALL_WRITE_SPLITK_PART: u32 = 1 << 4;
pub const MC_CALL_SPLITK_U128: u32 = 1 << 5;
pub const MC_CALL_NONTEMPORAL_WEIGHTS: u32 = 1 << 6;
pub const LSI4_MC_CALL_TORCH_STAGE_RNE: u32 = 1 << 7;
pub const MC_CALL_TORCH_STAGE_RNE: u32 = LSI4_MC_CALL_TORCH_STAGE_RNE;
pub const MC_CALL_FAM_DIRECT: u32 = 1 << 8;
pub const MC_CALL_FAM_SPARSE: u32 = 1 << 9;
pub const MC_CALL_FAM_SPARSE_INT8: u32 = 1 << 10;
pub const MC_CALL_FAM_DYADIC: u32 = 1 << 11;
pub const MC_CALL_FAM_DIRECT_FP32: u32 = 1 << 12;
pub const MC_CALL_FAM_DYADIC_FP32: u32 = 1 << 13;
pub const MC_CALL_FAM_SUB64_COMP: u32 = 1 << 14;
pub const MC_CALL_FAM_SUB64_CSP: u32 = 1 << 15;
pub const MC_CALL_FAM_MASK: u32 = 0xFF00;
pub const MC_CALL_SPLITK_SHIFT: u32 = 16;
/// Read `Plane-A` only (`0` `aux_region` loads) on separated-mantissa `BF16` (`subfmt 26`/`27`) for fast self-speculative draft steps.
pub const LSI4_MC_CALL_PLANE_A_DRAFT: u32 = 1 << 30;
pub const MC_CALL_PLANE_A_DRAFT: u32 = LSI4_MC_CALL_PLANE_A_DRAFT;
pub const MC_CALL_FLAG_RAW_MODE: u32 = 1 << 31;
/// High-bit `sibling_tag` flag (`1 << 31`) opting `OlmoeForCausalLM` linear/router plans into `LSI4_MC_CALL_TORCH_STAGE_RNE`.
pub const LSI4_SIBLING_TAG_TORCH_STAGE_RNE: u32 = 1 << 31;
/// Low-31-bit mask extracting `(group_id << 4) | slot_idx` from `sibling_tag`.
pub const LSI4_SIBLING_TAG_VALUE_MASK: u32 = 0x7FFF_FFFF;

/// Grouped MoE kernel launch flags, bias-dtype shifts, and fast-inference family indices (`include/lsi4_gpu_abi.h`).
pub const MOE_BUCKET_SKIP_NATIVE_HIPBLASLT: u32 = 1 << 0;
pub const MOE_BUCKET_SLICE_INPUT_ACTS: u32 = 1 << 1;
pub const MOE_DOWN_ACT_INDEXED_BY_TOKEN: u32 = 1 << 0;
pub const MOE_DOWN_ACCUMULATE_PARTIAL: u32 = 1 << 1;
pub const MOE_DOWN_PROJ_SEL_SHIFT: u32 = 2;
pub const MOE_SWIGLU_SAVE_INTER_F32: u32 = 1 << 2;
pub const MOE_EXP_GATE_BIAS_DTYPE_SHIFT: u32 = 8;
pub const MOE_EXP_UP_BIAS_DTYPE_SHIFT: u32 = 16;
pub const MOE_EXP_DOWN_BIAS_DTYPE_SHIFT: u32 = 24;
pub const MOE_FAM_IDX_BF16_FAST: usize = 9;
pub const MOE_FAM_IDX_FP16_FAST: usize = 10;

/// Build the canonical 16,384-byte static lookup table uploaded once per `HipBackend` for RDNA 4
/// Infinity-Cache -> LDS fused decode kernels.
///
/// Exactness: Every entry is derived by exact integer bit shifts matching `subfmt` 8/16/19/21/22/23/25
/// and raw `FP8 E4M3` / `NVFP4 E2M1` definitions with `0` floating-point approximations.
///
/// Used by: `HipBackend::new` (`engine/src/backends/hip/mod.rs`) and `gpu_abi_layout::tests`.
/// Calls: Standard Rust integer bit operations only.
pub fn build_master_lut_16kb() -> Vec<u8> {
    let mut out = vec![0u8; LSI4_MASTER_LUT_TOTAL_BYTES];
    let mut write_u32 = |byte_off: usize, val: u32| {
        out[byte_off..byte_off + 4].copy_from_slice(&val.to_le_bytes());
    };

    // 1. BF16 subfmt 16/21/22 unsigned magnitude table: (sh4 << 7) | mant7 -> (128 | mant7) << (15 - sh4).
    for sh4 in 1u32..16u32 {
        let lsh = 15u32 - sh4;
        for mant7 in 0u32..128u32 {
            let idx = ((sh4 << 7) | mant7) as usize;
            write_u32(LSI4_LUT_OFF_BF16_DELTA_EXP4_U32 + idx * 4, (128u32 | mant7) << lsh);
        }
    }

    // 2. FP16 subfmt 19/23 high-7b & low-3b magnitude tables: sh in [0..11].
    for sh in 0u32..12u32 {
        for mant_hi7 in 0u32..128u32 {
            let idx = ((sh << 7) | mant_hi7) as usize;
            write_u32(
                LSI4_LUT_OFF_FP16_HI_U32 + idx * 4,
                (128u32 | mant_hi7) << (3u32 + sh),
            );
        }
        for mant_lo3 in 0u32..8u32 {
            let idx = ((sh << 3) | mant_lo3) as usize;
            write_u32(LSI4_LUT_OFF_FP16_LO_U32 + idx * 4, mant_lo3 << sh);
        }
    }

    // 3. Raw FP8 E4M3 byte [0..255] -> signed dyadic integer z * 2^-9 (0 on +-0.0 or 0x7F/0xFF NaN).
    for bval in 0u32..256u32 {
        let mag7 = bval & 0x7Fu32;
        let z: i32 = if mag7 == 0 || mag7 == 0x7F {
            0
        } else {
            let exp = mag7 >> 3;
            let mant = mag7 & 7;
            let nz = u32::from(exp != 0);
            let u = ((mant | (nz << 3)) << (exp - nz)) as i32;
            if (bval & 0x80) != 0 { -u } else { u }
        };
        write_u32(LSI4_LUT_OFF_FP8_RAW_I32 + (bval as usize) * 4, z as u32);
    }

    // 4. Subfmt 25 FP8 E4M3 de3 table: (de3 << 4) | sm4 -> signed dyadic integer (sentinel 0 when sm4==0 && de3==7).
    for de3 in 0u32..8u32 {
        for sm4 in 0u32..16u32 {
            let idx = ((de3 << 4) | sm4) as usize;
            let z: i32 = if sm4 == 0 && de3 == 7 {
                0
            } else {
                let sgn = (sm4 >> 3) & 1;
                let mant3 = sm4 & 7;
                let mag = ((8u32 | mant3) << (7u32 - de3)) as i32;
                if sgn != 0 { -mag } else { mag }
            };
            write_u32(LSI4_LUT_OFF_FP8_DELTA_EXP3_I32 + idx * 4, z as u32);
        }
    }

    // 5. NVFP4 E2M1 nibble [0..15] -> signed 2 * E2M1 integer LUT.
    const E2M1_TWICE: [i32; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    for (nib, &val) in E2M1_TWICE.iter().enumerate() {
        write_u32(LSI4_LUT_OFF_NVFP4_E2M1_I32 + nib * 4, val as u32);
    }

    out
}

/// Outer `V3HipPlan` `static_flags` bits and named `u32` word offsets within `plan_desc[0..38]`
/// (`include/lsi4_gpu_abi.h::Lsi4GpuV3PlanDescWords`).
pub const V3_STATIC_FLAG_HAS_PLANE_B: u32 = 1 << 0;
pub const V3_STATIC_FLAG_HAS_COMPANION: u32 = 1 << 1;
pub const V3_STATIC_FLAG_ANY_H64: u32 = 1 << 3;

pub const V3_DESC_BLK_DIR_A_PTR_LO: usize = 0;
pub const V3_DESC_BLK_DIR_A_PTR_HI: usize = 1;
pub const V3_DESC_BLK_DIR_B_PTR_LO: usize = 2;
pub const V3_DESC_BLK_DIR_B_PTR_HI: usize = 3;
pub const V3_DESC_SIGN_MASK_PTR_LO: usize = 4;
pub const V3_DESC_SIGN_MASK_PTR_HI: usize = 5;
pub const V3_DESC_SCALE_PTR_LO: usize = 6;
pub const V3_DESC_SCALE_PTR_HI: usize = 7;
pub const V3_DESC_QZEROS_PTR_LO: usize = 8;
pub const V3_DESC_QZEROS_PTR_HI: usize = 9;
pub const V3_DESC_G_IDX_PTR_LO: usize = 10;
pub const V3_DESC_G_IDX_PTR_HI: usize = 11;
pub const V3_DESC_PLANES_BYTE_LEN: usize = 12;
pub const V3_DESC_UNI_A_OFF: usize = 13;
pub const V3_DESC_UNI_A_META: usize = 14;
pub const V3_DESC_UNI_A_STRIDE: usize = 15;
pub const V3_DESC_UNI_B_OFF: usize = 16;
pub const V3_DESC_UNI_B_META: usize = 17;
pub const V3_DESC_UNI_B_STRIDE: usize = 18;
pub const V3_DESC_COMPANION_DTYPE_CFG: usize = 19;
pub const V3_DESC_GROUP_SIZE_PACKED: usize = 20;
pub const V3_DESC_SCALE_COLS: usize = 21;
pub const V3_DESC_STATIC_FLAGS: usize = 22;
pub const V3_DESC_CSR_FLAG: usize = 23;
pub const V3_DESC_CSR_ROW_OFF_PTR_LO: usize = 24;
pub const V3_DESC_CSR_ROW_OFF_PTR_HI: usize = 25;
pub const V3_DESC_CSR_COL_IDX_PTR_LO: usize = 26;
pub const V3_DESC_CSR_COL_IDX_PTR_HI: usize = 27;
pub const V3_DESC_CSR_VALS_PTR_LO: usize = 28;
pub const V3_DESC_CSR_VALS_PTR_HI: usize = 29;
pub const V3_DESC_MC_PLAN_PTR_LO: usize = 30;
pub const V3_DESC_MC_PLAN_PTR_HI: usize = 31;
pub const V3_DESC_SIGN_SEED_LO: usize = 32;
pub const V3_DESC_SIGN_SEED_HI: usize = 33;
pub const V3_DESC_PLANE_B_PTR_LO: usize = 34;
pub const V3_DESC_PLANE_B_PTR_HI: usize = 35;
pub const V3_DESC_PLANE_B_BYTE_LEN: usize = 36;
pub const V3_DESC_PLANE_B_BASE_OFF: usize = 37;
/// Named `u32` word count (`38`) for the outer `V3HipPlan` device descriptor array (`plan_desc[0..38]`).
pub const V3_HIP_PLAN_DESC_WORDS: usize = 38;

const _: () = {
    assert!(V3_DESC_PLANE_B_BASE_OFF + 1 == V3_HIP_PLAN_DESC_WORDS);
};

/// Functional role of a checkpoint tensor, persisted in `TensorRuntimeDesc.role` (`include/lsi4_runtime.h::Lsi4TensorRole`).
///
/// Used by: `TensorRuntimeDesc`, sign-seed derivation, and mandatory-passthrough classifiers.
/// Calls: None.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorRole {
    /// Generic multidimensional tensor (`0`).
    GenericNd = 0,
    /// Two-dimensional linear projection weight matrix `[M, K]` (`1`).
    LinearWeight2D = 1,
    /// Three-dimensional Mixture-of-Experts stacked expert weight tensor `[E, M, K]` (`2`).
    MoeExpert3D = 2,
    /// Token embedding lookup table or vocabulary output projection `lm_head` (`3`).
    EmbedOrTiedLmHead = 3,
    /// Mixture-of-Experts 2D router gate projection `[num_experts, hidden_size]` (`4`, lossless integer Matrix-Core).
    MoeRouterGate = 4,
    /// One-dimensional normalization scale or bias vector (`5`, mandatory exact passthrough).
    NormScaleBias1D = 5,
    /// One-dimensional convolution kernel (`6`, mandatory exact passthrough).
    Conv1dWeight = 6,
    /// Gated Delta Network recurrent state parameter (`7`, mandatory exact passthrough).
    GdnRecurrentState = 7,
    /// Companion scale, zero-point, or group-index tensor (`8`, mandatory exact passthrough).
    CompanionScaleOrZero = 8,
}

impl TensorRole {
    /// Convert a raw byte (`0..=8`) into `TensorRole`.
    /// Used by: Descriptor deserializers and validators.
    /// Calls: None.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::GenericNd),
            1 => Some(Self::LinearWeight2D),
            2 => Some(Self::MoeExpert3D),
            3 => Some(Self::EmbedOrTiedLmHead),
            4 => Some(Self::MoeRouterGate),
            5 => Some(Self::NormScaleBias1D),
            6 => Some(Self::Conv1dWeight),
            7 => Some(Self::GdnRecurrentState),
            8 => Some(Self::CompanionScaleOrZero),
            _ => None,
        }
    }

    /// Return `true` when this tensor role is a `1D` vector, recurrent parameter, or companion
    /// scale/zero-point tensor that must remain in native passthrough layout rather than 2D/3D Matrix-Core tiles.
    ///
    /// Note: `2D` Mixture-of-Experts router gates (`MoeRouterGate`) and eligible `Conv1d`/`Conv2d`/`Conv3d`
    /// weights (`Conv1dWeight`) are NOT in this set; they are quantized losslessly (`0.0`-ULP) into
    /// `[16 x 64]` integer Matrix-Core tiles whenever faster/smaller than native.
    ///
    /// Used by: `forces_exact_natural` and checkpoint quantization planners.
    /// Calls: None.
    #[inline]
    pub const fn is_mandatory_exact_keep(self) -> bool {
        matches!(
            self,
            Self::NormScaleBias1D | Self::GdnRecurrentState | Self::CompanionScaleOrZero
        )
    }

    /// Alias for `is_mandatory_exact_keep` used by cascade preconditioning selectors.
    /// Used by: Codec cascade selectors.
    /// Calls: `is_mandatory_exact_keep`.
    #[inline]
    pub const fn forces_exact_natural(self) -> bool {
        self.is_mandatory_exact_keep()
    }

    /// Return `true` for 2D/3D/Conv projection roles executed on hardware 32-bit integer Matrix Cores (`LinearWeight2D`,
    /// `MoeExpert3D`, `MoeRouterGate`, `Conv1dWeight`, and `GenericNd` matrices).
    ///
    /// Used by: `crate::codec::cascade_selector` (`[16 x 64]` boundary zero-padding) and `crate::packaging`.
    /// Calls: None.
    #[inline]
    pub const fn is_matrix_core_2d3d(self) -> bool {
        matches!(
            self,
            Self::LinearWeight2D
                | Self::MoeExpert3D
                | Self::MoeRouterGate
                | Self::Conv1dWeight
                | Self::GenericNd
        )
    }

    /// Return `true` for 2D/3D/Conv matrix roles eligible for lossless orthogonal `H_64` rotation when `K >= 64`.
    /// Used by: Checkpoint quantization planners.
    /// Calls: None.
    #[inline]
    pub const fn prefers_h64_rotation(self) -> bool {
        matches!(
            self,
            Self::LinearWeight2D
                | Self::MoeExpert3D
                | Self::EmbedOrTiedLmHead
                | Self::Conv1dWeight
        )
    }

    /// Return `true` when raw byte discriminant `r` denotes a projection tensor role (`LinearWeight2D`,
    /// `MoeExpert3D`, `MoeRouterGate`, or `Conv1dWeight`) executed via 32-bit integer Matrix Cores rather
    /// than two-plane `ExactFunnel` vocabulary pruning.
    ///
    /// Used by: `crate::runtime::{plan_binder, linear_executor, conv_executor}`.
    /// Calls: None.
    #[inline]
    pub const fn is_projection_u8(r: u8) -> bool {
        matches!(
            r,
            x if x == Self::LinearWeight2D as u8
                || x == Self::MoeExpert3D as u8
                || x == Self::MoeRouterGate as u8
                || x == Self::Conv1dWeight as u8
        )
    }
}

/// Orthogonal preconditioning transform identifier (`TensorRuntimeDesc.transform_kind`).
///
/// Used by: `TensorRuntimeDesc` encoders, runtime preconditioning dispatchers, and codec tests.
/// Calls: None (enum discriminant).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransformKind {
    None = 0,
    Wht64Dyadic = 1,
    Kronecker16C4xC4 = 2,
    LittlewoodPlusWht64 = 3,
}

/// Primary encoding variant recorded in `TensorRuntimeDesc.encoding_variant`.
///
/// Used by: `TensorRuntimeDesc` encoders, container inspectors, and codec parity tests.
/// Calls: None (enum discriminant).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EncodingVariant {
    AutoMixed = 0,
    MixedS4U4 = 1,
    BalancedDualS4 = 2,
    UnsignedMidRiser = 3,
    AsymAffineInt4 = 4,
    E2M1PairSplit = 5,
    Nf4LutQ16 = 6,
    Fp8Compact = 7,
    BitAlignedOctave2of4Clz = 8,
    AffineU8Zp = 9,
    DirectNvfp4 = 10,
    FineSlice2of4 = 11,
    Passthrough = 12,
}

/// Lossless quantization accuracy mode recorded in `TensorRuntimeDesc.accuracy_mode` and `Lsi4RuntimeOpts.accuracy_mode`
/// (`include/lsi4_runtime.h::Lsi4AccuracyMode`).
///
/// Both `StrictBitwise` (`0`) and `OutputReferred` (`1`) guarantee `0.0`-ULP value-exact lossless
/// weight representation across `BF16`, `FP16`, `FP32`, `FP8`, `NVFP4`, `INT8`, `INT4`, `GPTQ`, and `AWQ`
/// checkpoints; `StrictBitwise` additionally preserves IEEE-754 `-0.0` sign bits verbatim.
///
/// Used by: `crate::cli::{args, yaml_config}`, `crate::codec`, `crate::packaging`, `crate::runtime`, and parity tests.
/// Calls: `from_u8`, `parse_str`, `as_str`, `is_lossless`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccuracyMode {
    /// Bitwise-exact zero-tolerance lossless encoding preserving IEEE-754 `-0.0` sign bits (`0`).
    StrictBitwise = 0,
    /// Value-exact `0.0`-ULP lossless encoding canonicalizing `-0.0` to `+0.0` (`1`).
    OutputReferred = 1,
}

impl AccuracyMode {
    /// Convert a persisted byte code (`0..=1`) into lossless `AccuracyMode`.
    ///
    /// Used by: `crate::packaging::{safetensors_io, lsi4_container, checkpoint_packager}` and descriptor decoders.
    /// Calls: None.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::StrictBitwise),
            1 => Some(Self::OutputReferred),
            _ => None,
        }
    }

    /// Parse a CLI `--accuracy-mode` or `bitlock.yaml` `mode:` string into lossless `AccuracyMode`.
    ///
    /// Accepts lossless names (`"strict"`, `"lossless"`, `"strict_bitwise"`, `"bitwise_strict"`, `"0"`,
    /// `"compact"`, `"output_referred"`, `"1"`, plus legacy `"bh7"` input alias) and rejects any lossy or unknown mode string.
    ///
    /// Used by: `crate::cli::args::CommonFlags::{apply_yaml, try_consume}` and `crate::cli::yaml_config`.
    /// Calls: `str::trim`, `str::to_ascii_lowercase`.
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" | "lossless" | "strict_bitwise" | "strict-bitwise" | "bitwise_strict"
            | "bitwise-strict" | "0" => Ok(Self::StrictBitwise),
            "compact" | "bh7" | "output_referred" | "output-referred" | "output_referred_bh7"
            | "output-referred-bh7" | "1" => Ok(Self::OutputReferred),
            other => Err(format!(
                "unknown or unsupported accuracy mode '{}' (only lossless modes strict|compact|output_referred are supported)",
                other
            )),
        }
    }

    /// Return the canonical persisted metadata string (`"strict"` or `"output_referred"`) for `config.json` and `model.lsi4.index.json`.
    ///
    /// Used by: `crate::packaging::checkpoint_packager` and JSON telemetry emitters.
    /// Calls: None.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictBitwise => "strict",
            Self::OutputReferred => "output_referred",
        }
    }

    /// Return `true` (`100%` value-exact `0.0`-ULP lossless guarantee across all supported modes).
    ///
    /// Used by: `crate::codec` cascade selectors and `crate::packaging` metadata writers (`"lossless"` field).
    /// Calls: None.
    #[inline]
    pub const fn is_lossless(self) -> bool {
        true
    }
}

/// Input/activation-dtype-matched runtime integer Matrix-Core precision tier (`include/lsi4_gpu_abi.h::Lsi4GpuRuntimePrecisionTier`).
///
/// Selects the minimal exact activation slicing and sticky integer accumulation width from `(weight_dtype, activation_dtype)`
/// so `W8A8`, `BF16`, `FP16`, `W4A16` (`NVFP4 + BF16`, `GPTQ`/`AWQ + BF16/FP16`), and `FP32` layers prevent token or
/// near-tie flips without wasteful `128`/`256`-bit integer overkill (`0` `256`-bit math across all dtypes).
///
/// Used by: `crate::codec::cascade_selector`, `crate::packaging::{safetensors_io, checkpoint_packager}`,
/// `crate::runtime::plan_binder`, and parity tests.
/// Calls: `select`, `as_str`, `uses_bfp24`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuntimeIntPrecisionTier {
    /// `W8A8` (`INT8`/`UINT8`/`FP8` weights + `INT8`/`UINT8`/`FP8` activations): direct `i8` slicing + `i32`/`i64` accumulation (`0`).
    W8A8Int32Int64 = 0,
    /// `BF16`, `FP16`, `W4A16 NVFP4 + BF16/FP16`, `GPTQ`/`AWQ + BF16/FP16`: `16`-bit `BFP16` (`2`-limb) activation slicing + `64`-bit `(acc_i64, exp_i32)` sticky integer accumulator (`1`).
    Bfp16StickyInt64 = 1,
    /// `FP32` (and `FP64`) weights: `24`-bit `BFP24` (`3`-limb) activation slicing + `64`/`128`-bit (`2 x u64`) sticky integer superaccumulator (`2`, `0` `256`-bit math).
    Bfp24StickyInt128 = 2,
}

impl RuntimeIntPrecisionTier {
    /// Select the exact `RuntimeIntPrecisionTier` for a `(weight_dtype, activation_dtype)` C-ABI dtype code pair.
    ///
    /// Mathematical exactness:
    /// - `FP32` / `FP64` weights carry `24`+ mantissa bits and select `Bfp24StickyInt128` (`24`-bit `BFP24` + `64`/`128`-bit sticky accumulator).
    /// - `INT8`/`UINT8`/`FP8` weights paired with `<= 8`-bit (`INT8`/`UINT8`/`FP8`) activations (`W8A8`) select `W8A8Int32Int64`.
    /// - `BF16`, `FP16`, `W4A16 NVFP4 + BF16/FP16` MoE, and `GPTQ`/`AWQ` (`INT4`/`UINT4`) + `BF16/FP16` select `Bfp16StickyInt64`
    ///   (`16`-bit `BFP16` `2`-limb activation slicing + `64`-bit sticky `i64` accumulator, unless activations are explicitly `FP32` on `FP32` weights).
    ///
    /// Used by: `crate::codec::cascade_selector::encode_bitlock_v3`, `crate::packaging::{safetensors_io, checkpoint_packager}`,
    /// and `crate::runtime::plan_binder`.
    /// Calls: `DtypeCode::from_u8`.
    #[inline]
    pub const fn select(weight_dtype: u8, activation_dtype: u8) -> Self {
        let w_is_f32_f64 = matches!(
            DtypeCode::from_u8(weight_dtype),
            Some(DtypeCode::F32 | DtypeCode::F64)
        );
        if w_is_f32_f64 {
            return Self::Bfp24StickyInt128;
        }
        let w_is_8b = matches!(
            DtypeCode::from_u8(weight_dtype),
            Some(DtypeCode::I8 | DtypeCode::U8 | DtypeCode::F8E4M3 | DtypeCode::F8E5M2)
        );
        let a_is_8b = matches!(
            DtypeCode::from_u8(activation_dtype),
            Some(DtypeCode::I8 | DtypeCode::U8 | DtypeCode::F8E4M3 | DtypeCode::F8E5M2)
        );
        if w_is_8b && a_is_8b {
            return Self::W8A8Int32Int64;
        }
        Self::Bfp16StickyInt64
    }

    /// Return `true` when `24`-bit `BFP24` low activation slices (`DESC_FLAG_USE_24BIT_ACT_LOW`) are required.
    ///
    /// Used by: `crate::codec::cascade_selector` and `crate::packaging::checkpoint_packager`.
    /// Calls: None.
    #[inline]
    pub const fn uses_bfp24(self) -> bool {
        matches!(self, Self::Bfp24StickyInt128)
    }

    /// Return the canonical persisted JSON identifier string for `config.json` and `model.lsi4.index.json`.
    ///
    /// Used by: `crate::packaging::checkpoint_packager`.
    /// Calls: None.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::W8A8Int32Int64 => "w8a8_i32_i64",
            Self::Bfp16StickyInt64 => "bfp16_sticky_i64",
            Self::Bfp24StickyInt128 => "bfp24_sticky_i128",
        }
    }
}

/// Memory residency placement hint recorded in `TensorRuntimeDesc.residency_hint`.
///
/// Used by: `TensorRuntimeDesc` builders and hybrid GPU/host checkpoint loaders.
/// Calls: None (enum discriminant).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResidencyHint {
    Auto = 0,
    VramHotPlaneA = 1,
    HostPinnedPlaneB = 2,
    CpuColdMoe = 3,
    Passthrough = 4,
}

/// Coordinate basis indicator recorded in `TensorRuntimeDesc.basis_flags`.
///
/// Used by: `TensorRuntimeDesc` encoders and online Walsh-Hadamard activation transform dispatchers.
/// Calls: None (enum discriminant).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BasisFlags {
    Natural = 0,
    H64 = 1,
    Mixed = 2,
}

/// Exact `64`-byte `#[repr(C)]` persisted runtime tensor descriptor (`<prefix>.lsi4_desc`).
///
/// Matches `Lsi4TensorRuntimeDesc` in `include/lsi4_runtime.h` and Python `ctypes` bindings at every byte offset.
///
/// Used by: `.safetensors` / `.lsi4` packagers, runtime execution entrypoints, and ABI layout tests.
/// Calls: `to_bytes`, `from_bytes`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct TensorRuntimeDesc {
    pub magic_ver: u32,            // +0:  0x3349_534C ("LSI3")
    pub role: u8,                  // +4:  TensorRole
    pub native_dtype: u8,          // +5:  DtypeCode
    pub transform_kind: u8,        // +6:  TransformKind
    pub encoding_variant: u8,      // +7:  EncodingVariant
    pub accuracy_mode: u8,         // +8:  AccuracyMode
    pub residency_hint: u8,        // +9:  ResidencyHint
    pub flags: u16,                // +10: DESC_FLAG_*
    pub tier_mask: u8,             // +12: bit t => T{t} present
    pub basis_flags: u8,           // +13: BasisFlags
    pub dispersion_mod_b: u16,     // +14: cyclic dispersion modulus B
    pub m_rows: u32,               // +16: output rows (N_out)
    pub k_cols: u32,               // +20: reduction columns (K_in)
    pub num_experts: u32,          // +24: 1 for 2D, E for 3D [E, M, K]
    pub disabled_dtypes_mask: u32, // +28: DisabledDtypesMask
    pub sign_seed_u64: u64,        // +32: deterministic H_64 Rademacher sign seed
    pub tensor_scale_secondary: f32, // +40: global secondary tensor scale
    pub post_scale_f32: f32,       // +44: post-dot s_down
    pub input_scale_f32: f32,      // +48: static input_scale
    pub downstream_alpha_f32: f32, // +52: downstream layer sensitivity gain alpha
    pub planes_byte_len: u64,      // +56: byte length of <prefix>.lsi4_planes
}

const _: () = {
    assert!(size_of::<TensorRuntimeDesc>() == 64);
    assert!(align_of::<TensorRuntimeDesc>() == 8);
    assert!(offset_of!(TensorRuntimeDesc, magic_ver) == 0);
    assert!(offset_of!(TensorRuntimeDesc, role) == 4);
    assert!(offset_of!(TensorRuntimeDesc, native_dtype) == 5);
    assert!(offset_of!(TensorRuntimeDesc, transform_kind) == 6);
    assert!(offset_of!(TensorRuntimeDesc, encoding_variant) == 7);
    assert!(offset_of!(TensorRuntimeDesc, accuracy_mode) == 8);
    assert!(offset_of!(TensorRuntimeDesc, residency_hint) == 9);
    assert!(offset_of!(TensorRuntimeDesc, flags) == 10);
    assert!(offset_of!(TensorRuntimeDesc, tier_mask) == 12);
    assert!(offset_of!(TensorRuntimeDesc, basis_flags) == 13);
    assert!(offset_of!(TensorRuntimeDesc, dispersion_mod_b) == 14);
    assert!(offset_of!(TensorRuntimeDesc, m_rows) == 16);
    assert!(offset_of!(TensorRuntimeDesc, k_cols) == 20);
    assert!(offset_of!(TensorRuntimeDesc, num_experts) == 24);
    assert!(offset_of!(TensorRuntimeDesc, disabled_dtypes_mask) == 28);
    assert!(offset_of!(TensorRuntimeDesc, sign_seed_u64) == 32);
    assert!(offset_of!(TensorRuntimeDesc, tensor_scale_secondary) == 40);
    assert!(offset_of!(TensorRuntimeDesc, post_scale_f32) == 44);
    assert!(offset_of!(TensorRuntimeDesc, input_scale_f32) == 48);
    assert!(offset_of!(TensorRuntimeDesc, downstream_alpha_f32) == 52);
    assert!(offset_of!(TensorRuntimeDesc, planes_byte_len) == 56);
};

impl Default for TensorRuntimeDesc {
    /// Construct a valid `64`-byte `TensorRuntimeDesc` initialized with `"LSI3"` magic and unit scales (`1.0`).
    /// Used by: Codec test builders and default descriptor initializers.
    /// Calls: None.
    fn default() -> Self {
        Self {
            magic_ver: LSI4_DESC_MAGIC_V3,
            role: TensorRole::GenericNd as u8,
            native_dtype: DtypeCode::F32 as u8,
            transform_kind: TransformKind::None as u8,
            encoding_variant: EncodingVariant::Passthrough as u8,
            accuracy_mode: AccuracyMode::OutputReferred as u8,
            residency_hint: ResidencyHint::Auto as u8,
            flags: 0,
            tier_mask: 0,
            basis_flags: BasisFlags::Natural as u8,
            dispersion_mod_b: 0,
            m_rows: 0,
            k_cols: 0,
            num_experts: 1,
            disabled_dtypes_mask: 0,
            sign_seed_u64: 0,
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            input_scale_f32: 1.0,
            downstream_alpha_f32: 1.0,
            planes_byte_len: 0,
        }
    }
}

impl TensorRuntimeDesc {
    /// Serialize `self` into an explicit little-endian `64`-byte array independent of host endianness.
    ///
    /// Used by: `.safetensors` `<prefix>.lsi4_desc` writers and `.lsi4` v0.3 container headers.
    /// Calls: `to_le_bytes`.
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&self.magic_ver.to_le_bytes());
        out[4] = self.role;
        out[5] = self.native_dtype;
        out[6] = self.transform_kind;
        out[7] = self.encoding_variant;
        out[8] = self.accuracy_mode;
        out[9] = self.residency_hint;
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12] = self.tier_mask;
        out[13] = self.basis_flags;
        out[14..16].copy_from_slice(&self.dispersion_mod_b.to_le_bytes());
        out[16..20].copy_from_slice(&self.m_rows.to_le_bytes());
        out[20..24].copy_from_slice(&self.k_cols.to_le_bytes());
        out[24..28].copy_from_slice(&self.num_experts.to_le_bytes());
        out[28..32].copy_from_slice(&self.disabled_dtypes_mask.to_le_bytes());
        out[32..40].copy_from_slice(&self.sign_seed_u64.to_le_bytes());
        out[40..44].copy_from_slice(&self.tensor_scale_secondary.to_le_bytes());
        out[44..48].copy_from_slice(&self.post_scale_f32.to_le_bytes());
        out[48..52].copy_from_slice(&self.input_scale_f32.to_le_bytes());
        out[52..56].copy_from_slice(&self.downstream_alpha_f32.to_le_bytes());
        out[56..64].copy_from_slice(&self.planes_byte_len.to_le_bytes());
        out
    }

    /// Parse and magic-validate a `64`-byte little-endian array into `TensorRuntimeDesc`.
    ///
    /// Used by: `.safetensors` `<prefix>.lsi4_desc` readers and `.lsi4` v0.3 container decoders.
    /// Calls: `from_le_bytes`.
    pub fn from_bytes(b: &[u8; 64]) -> Result<Self, String> {
        let magic_ver = u32::from_le_bytes(b[0..4].try_into().unwrap());
        if magic_ver != LSI4_DESC_MAGIC_V3 {
            return Err(format!("invalid TensorRuntimeDesc magic 0x{:08x}", magic_ver));
        }
        Ok(Self {
            magic_ver,
            role: b[4],
            native_dtype: b[5],
            transform_kind: b[6],
            encoding_variant: b[7],
            accuracy_mode: b[8],
            residency_hint: b[9],
            flags: u16::from_le_bytes(b[10..12].try_into().unwrap()),
            tier_mask: b[12],
            basis_flags: b[13],
            dispersion_mod_b: u16::from_le_bytes(b[14..16].try_into().unwrap()),
            m_rows: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            k_cols: u32::from_le_bytes(b[20..24].try_into().unwrap()),
            num_experts: u32::from_le_bytes(b[24..28].try_into().unwrap()),
            disabled_dtypes_mask: u32::from_le_bytes(b[28..32].try_into().unwrap()),
            sign_seed_u64: u64::from_le_bytes(b[32..40].try_into().unwrap()),
            tensor_scale_secondary: f32::from_le_bytes(b[40..44].try_into().unwrap()),
            post_scale_f32: f32::from_le_bytes(b[44..48].try_into().unwrap()),
            input_scale_f32: f32::from_le_bytes(b[48..52].try_into().unwrap()),
            downstream_alpha_f32: f32::from_le_bytes(b[52..56].try_into().unwrap()),
            planes_byte_len: u64::from_le_bytes(b[56..64].try_into().unwrap()),
        })
    }
}

/// Exact `32`-byte `#[repr(C)]` runtime initialization options matching `include/lsi4_runtime.h::Lsi4RuntimeOpts`.
///
/// Used by: `lsi4_runtime_create`, `lsi4_model_open`, and integration tests.
/// Calls: `Lsi4RuntimeOpts::default`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Lsi4RuntimeOpts {
    pub size_bytes: u32,           // +0:  must equal 32
    pub disabled_dtypes_mask: u32, // +4:  DisabledDtypesMask
    pub backend_pref: u8,          // +8:  LSI4_BACKEND_*
    pub honor_env: u8,             // +9:  nonzero => OR LSI4_DISABLE_DTYPES
    pub accuracy_mode: u8,         // +10: AccuracyMode
    pub flags: u8,                 // +11: bit0=allow_vram_resident, bit1=prefer_swmmac
    pub device_id: i32,            // +12: GPU device index
    pub vram_max_bytes: u64,       // +16: 0 => auto (~85% free GPU VRAM)
    pub mem_max_bytes: u64,        // +24: 0 => auto (~45% MemAvailable / cgroup)
}

const _: () = {
    assert!(size_of::<Lsi4RuntimeOpts>() == 32);
    assert!(offset_of!(Lsi4RuntimeOpts, disabled_dtypes_mask) == 4);
    assert!(offset_of!(Lsi4RuntimeOpts, backend_pref) == 8);
    assert!(offset_of!(Lsi4RuntimeOpts, device_id) == 12);
    assert!(offset_of!(Lsi4RuntimeOpts, vram_max_bytes) == 16);
    assert!(offset_of!(Lsi4RuntimeOpts, mem_max_bytes) == 24);
};

impl Default for Lsi4RuntimeOpts {
    /// Construct default `32`-byte `Lsi4RuntimeOpts` (`size_bytes = 32`, `LSI4_BACKEND_AUTO`, `honor_env = 1`, `flags = 3`).
    /// Used by: C-ABI `lsi4_runtime_opts_default` and Rust runtime callers.
    /// Calls: `size_of`.
    fn default() -> Self {
        Self {
            size_bytes: size_of::<Self>() as u32,
            disabled_dtypes_mask: 0,
            backend_pref: LSI4_BACKEND_AUTO,
            honor_env: 1,
            accuracy_mode: 1,
            flags: 3,
            device_id: 0,
            vram_max_bytes: 0,
            mem_max_bytes: 0,
        }
    }
}

/// Exact `96`-byte `#[repr(C)]` optional companion tensor pointer bundle matching `include/lsi4_runtime.h::Lsi4AuxTensors`.
///
/// Used by: Zero-copy C-ABI execution calls (`lsi4_exec_linear_desc`, `lsi4_linear_plan_create`, etc.).
/// Calls: `Lsi4AuxTensors::default`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Lsi4AuxTensors {
    pub size_bytes: u32,                 // +0:  must equal 96
    pub scale_dtype: u8,                 // +4:  Lsi4DtypeCode
    pub scale_kind: u8,                  // +5:  LSI4_SCALE_*
    pub bias_dtype: u8,                  // +6:  Lsi4DtypeCode
    pub zero_dtype: u8,                  // +7:  Lsi4DtypeCode
    pub group_size: u32,                 // +8:  quantization group size
    pub scale_rows: u32,                 // +12: 2D block scale rows or 1D length
    pub scale_cols: u32,                 // +16: 2D block scale columns
    pub aux_mem_flags: u32,              // +20: LSI4_AUX_MEM_*
    pub weight_scale_ptr: *const c_void, // +24
    pub weight_scale_2_ptr: *const c_void, // +32
    pub qzeros_ptr: *const c_void,       // +40
    pub g_idx_ptr: *const c_void,        // +48
    pub input_scale_ptr: *const c_void,  // +56
    pub bias_ptr: *const c_void,         // +64
    pub k_scale_ptr: *const c_void,      // +72
    pub v_scale_ptr: *const c_void,      // +80
    pub scale_inv_block_n: u16,          // +88
    pub scale_inv_block_k: u16,          // +90
    pub reserved: u32,                   // +92
}

const _: () = {
    assert!(size_of::<Lsi4AuxTensors>() == 96);
    assert!(offset_of!(Lsi4AuxTensors, scale_dtype) == 4);
    assert!(offset_of!(Lsi4AuxTensors, group_size) == 8);
    assert!(offset_of!(Lsi4AuxTensors, aux_mem_flags) == 20);
    assert!(offset_of!(Lsi4AuxTensors, weight_scale_ptr) == 24);
    assert!(offset_of!(Lsi4AuxTensors, weight_scale_2_ptr) == 32);
    assert!(offset_of!(Lsi4AuxTensors, qzeros_ptr) == 40);
    assert!(offset_of!(Lsi4AuxTensors, g_idx_ptr) == 48);
    assert!(offset_of!(Lsi4AuxTensors, input_scale_ptr) == 56);
    assert!(offset_of!(Lsi4AuxTensors, bias_ptr) == 64);
    assert!(offset_of!(Lsi4AuxTensors, k_scale_ptr) == 72);
    assert!(offset_of!(Lsi4AuxTensors, v_scale_ptr) == 80);
    assert!(offset_of!(Lsi4AuxTensors, scale_inv_block_n) == 88);
    assert!(offset_of!(Lsi4AuxTensors, reserved) == 92);
};

impl Default for Lsi4AuxTensors {
    /// Construct a `96`-byte null-initialized `Lsi4AuxTensors` (`size_bytes = 96`).
    /// Used by: C-ABI `lsi4_aux_tensors_default` and test harnesses.
    /// Calls: `size_of`, `std::ptr::null`.
    fn default() -> Self {
        Self {
            size_bytes: size_of::<Self>() as u32,
            scale_dtype: 0,
            scale_kind: 0,
            bias_dtype: 0,
            zero_dtype: 0,
            group_size: 0,
            scale_rows: 0,
            scale_cols: 0,
            aux_mem_flags: 0,
            weight_scale_ptr: std::ptr::null(),
            weight_scale_2_ptr: std::ptr::null(),
            qzeros_ptr: std::ptr::null(),
            g_idx_ptr: std::ptr::null(),
            input_scale_ptr: std::ptr::null(),
            bias_ptr: std::ptr::null(),
            k_scale_ptr: std::ptr::null(),
            v_scale_ptr: std::ptr::null(),
            scale_inv_block_n: 0,
            scale_inv_block_k: 0,
            reserved: 0,
        }
    }
}

/// `8`-byte header at byte `+0` of every single-chunk `CODEC_BITLOCK_V3` planes buffer.
///
/// Used by: `parse_v3_payload_directory` and single-plane wrappers.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct V3PayloadHeader {
    pub num_planes: u32,
    pub block_size: u16,
    pub tag_fmt: u16,
}

const _: () = assert!(size_of::<V3PayloadHeader>() == 8);

/// `16`-byte directory entry inside a `CODEC_BITLOCK_V3` planes buffer (`offset = 8 + 16 * plane_index`).
///
/// Used by: `parse_v3_payload_directory`, `v3_plane_slice`, and runtime plan builders.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct V3PlaneEntry {
    pub tier_id: u8,
    pub plane_flags: u8,
    pub elem_dtype: u8,
    pub encoding: u8,
    pub offset_u32: u32,
    pub byte_len_u32: u32,
    pub elem_count: u32,
}

const _: () = {
    assert!(size_of::<V3PlaneEntry>() == 16);
    assert!(align_of::<V3PlaneEntry>() == 4);
};

/// `32`-byte Structure-of-Arrays Wave32 tile plane header (`PLANE_FLAG_SWIZZLED_EVEN_ODD`).
///
/// Every weight slice occupies `256` bytes (`32 lanes * 8 bytes`) at a `256`-byte aligned offset.
///
/// Used by: `parse_swizzled_tile_plane_header`, swizzled tile encoders/decoders, and GPU plan builders.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct SwizzledTilePlaneHeader {
    pub magic: u32,               // +0:  V3_TILE_PLANE_MAGIC ("V3LT")
    pub subfmt: u8,               // +4:  TILE_SUBFMT_*
    pub scale_fmt: u8,            // +5:  TILE_SCALE_*
    pub weight_slice_count: u8,   // +6:  256B weight slices per [16x64] tile
    pub aux_stride_64: u8,        // +7:  aux bytes per tile in 64B units
    pub tile_count: u32,          // +8:  active tiles in this plane
    pub blocks_per_row: u32,      // +12: k_cols / 64
    pub weight_slice_offset: u32, // +16: 256B-aligned offset to weight_slice_region
    pub scale_offset: u32,        // +20: 8B-aligned offset to scale_region
    pub aux_offset: u32,          // +24: 64B-aligned offset to aux_region
    pub idx_offset: u32,          // +28: offset to tile_ids: u32[tile_count] (0 if dense)
}

const _: () = assert!(size_of::<SwizzledTilePlaneHeader>() == 32);

/// Return the per-tile scale byte stride (`0`, `16`, `32`, `64`, or `128` bytes) for `SwizzledTilePlaneHeader.scale_fmt`.
///
/// Used by: Swizzled tile packers, decoders, and load-time GPU compatibility transcoders.
/// Calls: None.
#[inline]
pub const fn tile_scale_stride_bytes(scale_fmt: u8) -> usize {
    match scale_fmt {
        TILE_SCALE_NONE => 0,
        TILE_SCALE_BF16_16 => 32,
        TILE_SCALE_F32_16 => 64,
        TILE_SCALE_BF16_PAIR_16 => 64,
        TILE_SCALE_F32_AFFINE_16 => 128,
        TILE_SCALE_EXP8_16 => 16,
        _ => 0,
    }
}

/// Parse and validate the `8`-byte `V3PayloadHeader` and `num_planes` `V3PlaneEntry` items of `payload`
/// as a zero-copy slice, enforcing valid block sizes (`16` or `64`), zero-plane invariants, and
/// in-bounds byte ranges on every plane entry.
///
/// Used by: `codec::descriptor_types::parse_v3_payload_directory`, `DisabledDtypesMask::validate_v3_payload`,
/// `is_raw_passthrough_payload_bytes`, and runtime plan builders and executors.
/// Calls: `bytemuck::pod_read_unaligned`, `bytemuck::try_cast_slice`.
pub fn parse_v3_payload_directory_slice(
    payload: &[u8],
) -> Result<(V3PayloadHeader, &[V3PlaneEntry]), String> {
    if payload.len() < size_of::<V3PayloadHeader>() {
        return Err("truncated V3 payload header (< 8 bytes)".to_string());
    }
    let hdr: V3PayloadHeader = bytemuck::pod_read_unaligned(&payload[..8]);
    let n = hdr.num_planes as usize;
    if !matches!(hdr.block_size, 16 | 64) {
        return Err(format!("invalid V3 block_size {}", hdr.block_size));
    }
    if n == 0 {
        if payload.len() != 8 || hdr.tag_fmt != 0 {
            return Err(format!(
                "invalid zero-plane V3 header (len={}, tag_fmt={})",
                payload.len(),
                hdr.tag_fmt
            ));
        }
        return Ok((hdr, &[]));
    }
    let dir_end = 8usize
        .checked_add(
            n.checked_mul(size_of::<V3PlaneEntry>())
                .ok_or("V3 plane count overflow")?,
        )
        .ok_or("V3 directory offset overflow")?;
    if dir_end > payload.len() {
        return Err(format!(
            "truncated V3 plane directory: need {} bytes for {} planes, got {}",
            dir_end,
            n,
            payload.len()
        ));
    }
    let entries: &[V3PlaneEntry] = bytemuck::try_cast_slice(&payload[8..dir_end])
        .map_err(|_| "unaligned V3 plane directory".to_string())?;
    for (i, e) in entries.iter().enumerate() {
        let end = (e.offset_u32 as usize)
            .checked_add(e.byte_len_u32 as usize)
            .ok_or("V3PlaneEntry offset overflow")?;
        if end > payload.len() {
            return Err(format!(
                "V3PlaneEntry[{}] out of bounds: {}..{} > {}",
                i,
                e.offset_u32,
                end,
                payload.len()
            ));
        }
    }
    Ok((hdr, entries))
}

/// Binary-search (or direct-index when unindexed) the body byte slice of logical block `blk_id`
/// inside V3 plane slice `plane_slice`.
#[inline]
pub fn lookup_v3_block_body_in_plane<'a>(
    e: &V3PlaneEntry,
    plane_slice: &'a [u8],
    blk_id: usize,
    total_blks: usize,
) -> Result<Option<&'a [u8]>, String> {
    if blk_id >= total_blks {
        return Ok(None);
    }
    if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0 {
        let stride = plane_slice.len() / total_blks.max(1);
        if (blk_id + 1) * stride > plane_slice.len() {
            return Err("truncated unindexed V3 plane".to_string());
        }
        return Ok(Some(&plane_slice[blk_id * stride..(blk_id + 1) * stride]));
    }
    let (count, fixed_stride, idx_slice, bodies, offsets_opt) = unpack_indexed_tier_plane(plane_slice)?;
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let id = read_u32_le(idx_slice, mid) as usize;
        if id == blk_id {
            let body = if fixed_stride > 0 {
                &bodies[mid * fixed_stride..(mid + 1) * fixed_stride]
            } else {
                let offs = offsets_opt.unwrap();
                let s = read_u32_le(offs, mid) as usize;
                let en = read_u32_le(offs, mid + 1) as usize;
                &bodies[s..en]
            };
            return Ok(Some(body));
        } else if id < blk_id {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(None)
}

/// Binary-search (or direct-index when `hdr.idx_offset == 0`) the physical tile slot index of logical
/// `[16x64]` tile `tile_id` inside a swizzled tile plane (`SwizzledTilePlaneHeader`).
#[inline]
pub fn lookup_swizzled_tile_in_plane(
    hdr: &SwizzledTilePlaneHeader,
    plane_slice: &[u8],
    tile_id: usize,
) -> Result<Option<usize>, String> {
    let cnt = hdr.tile_count as usize;
    if hdr.idx_offset == 0 {
        return Ok(if tile_id < cnt { Some(tile_id) } else { None });
    }
    let idx_byte_offset = hdr.idx_offset as usize;
    if idx_byte_offset + cnt * 4 > plane_slice.len() {
        return Err("truncated V3 swizzled tile index table".to_string());
    }
    let idx_s = &plane_slice[idx_byte_offset..idx_byte_offset + cnt * 4];
    let mut lo = 0usize;
    let mut hi = cnt;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let id = read_u32_le(idx_s, mid) as usize;
        if id == tile_id {
            return Ok(Some(mid));
        } else if id < tile_id {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(None)
}

/// Wrap a single legacy or passthrough chunk body into a `24 + body.len()`-byte `V3` single-plane payload.
#[inline]
pub fn wrap_single_plane_v3(
    tier_id: u8,
    plane_flags: u8,
    elem_dtype: u8,
    encoding: u8,
    elem_count: u32,
    body: &[u8],
) -> Vec<u8> {
    let hdr = V3PayloadHeader {
        num_planes: 1,
        block_size: 16,
        tag_fmt: 0,
    };
    let entry = V3PlaneEntry {
        tier_id,
        plane_flags,
        elem_dtype,
        encoding,
        offset_u32: 24,
        byte_len_u32: body.len() as u32,
        elem_count,
    };
    let mut out = Vec::with_capacity(24 + body.len());
    out.extend_from_slice(bytemuck::bytes_of(&hdr));
    out.extend_from_slice(bytemuck::bytes_of(&entry));
    out.extend_from_slice(body);
    out
}

/// Assemble multiple `(orig_rows, chunk_v3_bytes)` parts into an 8-byte-aligned `L3MC`
/// (`LSI4_MULTI_CHUNK_MAGIC`) multi-chunk directory buffer.
pub fn pack_multi_chunk_v3(parts: Vec<(u32, Vec<u8>)>) -> Vec<u8> {
    let n = parts.len();
    let dir_bytes = 8 + n * 16;
    let total_payloads: usize = parts.iter().map(|(_, p)| p.len().div_ceil(8) * 8).sum();
    let mut out = Vec::with_capacity(dir_bytes + total_payloads);
    out.extend_from_slice(&LSI4_MULTI_CHUNK_MAGIC.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.resize(dir_bytes, 0u8);
    for (idx, (orig_rows, chunk_bytes)) in parts.into_iter().enumerate() {
        while out.len() % 8 != 0 {
            out.push(0);
        }
        let off = out.len() as u64;
        let len = chunk_bytes.len() as u32;
        out.extend_from_slice(&chunk_bytes);
        let d_off = 8 + idx * 16;
        out[d_off..d_off + 8].copy_from_slice(&off.to_le_bytes());
        out[d_off + 8..d_off + 12].copy_from_slice(&len.to_le_bytes());
        out[d_off + 12..d_off + 16].copy_from_slice(&orig_rows.to_le_bytes());
    }
    out
}

/// Parse an indexed V3 plane (`PLANE_FLAG_INDEXED_BLOCKS`) into `(count, fixed_stride, idx_slice, bodies, offsets_opt)`.
///
/// Mathematical exactness: Both the `u32[count]` block-index array and optional `u32[count + 1]`
/// variable-offset table are padded to 8-byte boundaries (`pad8`) matching codec serialization.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector, gpu_execution_metadata}`,
/// `crate::backends::cpu::swizzled_tile_cpu`, and `crate::runtime::{plan_binder, linear_executor}`.
/// Calls: `pad8`, `u32::from_le_bytes`.
#[allow(clippy::type_complexity)]
pub fn unpack_indexed_tier_plane<'a>(
    data: &'a [u8],
) -> Result<(usize, usize, &'a [u8], &'a [u8], Option<&'a [u8]>), String> {
    if data.len() < 8 {
        return Err("truncated V3 indexed plane".to_string());
    }
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let fixed_stride = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let idx_bytes_end = 8 + count * 4;
    let idx_padded_end = idx_bytes_end + pad8(idx_bytes_end);
    if data.len() < idx_padded_end {
        return Err("truncated V3 indexed block ids".to_string());
    }
    let idx_slice = &data[8..idx_bytes_end];
    if fixed_stride > 0 {
        let need = idx_padded_end + count * fixed_stride;
        if need > data.len() {
            return Err("truncated fixed-stride V3 indexed bodies".to_string());
        }
        Ok((
            count,
            fixed_stride,
            idx_slice,
            &data[idx_padded_end..need],
            None,
        ))
    } else {
        let off_bytes = (count + 1) * 4;
        let off_padded_end = idx_padded_end + off_bytes + pad8(off_bytes);
        if data.len() < off_padded_end {
            return Err("truncated V3 variable offsets".to_string());
        }
        let offs_slice = &data[idx_padded_end..idx_padded_end + off_bytes];
        Ok((count, 0, idx_slice, &data[off_padded_end..], Some(offs_slice)))
    }
}

/// Parse an `L3MC` multi-chunk planes directory (`LSI4_MULTI_CHUNK_MAGIC`) into `(rel_offset, byte_len, chunk_rows)` tuples.
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu` and `crate::runtime` multi-chunk executors.
/// Calls: `read_u32_le`, `u64::from_le_bytes`, `u32::from_le_bytes`.
pub fn parse_multi_chunk_dir(planes: &[u8]) -> Result<Vec<(usize, usize, usize)>, String> {
    if planes.len() < 8 {
        return Err("truncated multi-chunk planes header".to_string());
    }
    let magic = read_u32_le(planes, 0);
    if magic != LSI4_MULTI_CHUNK_MAGIC {
        return Err(format!("invalid MULTI_CHUNK_MAGIC 0x{:08x}", magic));
    }
    let num_chunks = read_u32_le(planes, 1) as usize;
    let mut out = Vec::with_capacity(num_chunks);
    for i in 0..num_chunks {
        let o = 8 + i * 16;
        if o + 16 > planes.len() {
            return Err("truncated multi-chunk directory".to_string());
        }
        let off = u64::from_le_bytes(planes[o..o + 8].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(planes[o + 8..o + 12].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(planes[o + 12..o + 16].try_into().unwrap()) as usize;
        out.push((off, len, rows));
    }
    Ok(out)
}

/// Return `true` when `planes` is a raw unframed native weight buffer of `expected_raw` bytes rather
/// than a `CODEC_BITLOCK_V3` plane directory.
///
/// Used by: `crate::runtime::plan_binder::Lsi4Runtime::is_raw_passthrough_bytes` and
/// `crate::backends::cpu::swizzled_tile_cpu::is_raw_passthrough_payload`.
/// Calls: `parse_v3_payload_directory_slice`.
#[inline]
pub fn is_raw_passthrough_payload_bytes(
    desc: &TensorRuntimeDesc,
    planes: &[u8],
    expected_raw: usize,
) -> bool {
    if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 || planes.len() != expected_raw {
        return false;
    }
    if (desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0 {
        return true;
    }
    match parse_v3_payload_directory_slice(planes) {
        Err(_) => true,
        Ok((hdr, _)) => {
            if hdr.num_planes == 0 {
                (desc.tier_mask & 1) == 0 || expected_raw > 8
            } else {
                !matches!(hdr.block_size, 16 | 64)
            }
        }
    }
}

/// Borrow the validated byte slice `[entry.offset_u32 .. entry.offset_u32 + entry.byte_len_u32]` inside `payload`.
///
/// Used by: Codec decoders and runtime plan builders.
/// Calls: `usize::checked_add`.
#[inline]
pub fn v3_plane_slice<'a>(payload: &'a [u8], entry: &V3PlaneEntry) -> Result<&'a [u8], String> {
    let start = entry.offset_u32 as usize;
    let end = start
        .checked_add(entry.byte_len_u32 as usize)
        .ok_or("V3 plane slice overflow")?;
    if end > payload.len() {
        return Err(format!(
            "V3 plane slice [{}..{}] out of bounds (len={})",
            start,
            end,
            payload.len()
        ));
    }
    Ok(&payload[start..end])
}

/// Parse and magic-check a `32`-byte `SwizzledTilePlaneHeader` at the start of `plane_slice`.
///
/// Used by: Swizzled tile decoders and GPU Matrix-Core plan builders.
/// Calls: `bytemuck::from_bytes`.
pub fn parse_swizzled_tile_plane_header(plane_slice: &[u8]) -> Result<SwizzledTilePlaneHeader, String> {
    if plane_slice.len() < size_of::<SwizzledTilePlaneHeader>() {
        return Err("truncated V3 swizzled tile plane header".to_string());
    }
    let hdr: SwizzledTilePlaneHeader = *bytemuck::from_bytes(&plane_slice[..32]);
    if hdr.magic != V3_TILE_PLANE_MAGIC {
        return Err(format!("bad V3 swizzled tile plane magic 0x{:08x}", hdr.magic));
    }
    Ok(hdr)
}

/// Optional `12`-byte logical `(m_rows, k_cols)` marker (`"LDIM"` = `0x4D49_444C`) stored at bytes `[32..44]`
/// inside the `224`-byte alignment padding `[32..256]` immediately following `SwizzledTilePlaneHeader`
/// (`weight_slice_offset >= 256`), disambiguating unaligned `[16 x 64]`-zero-padded shapes (such as `[64, 48]` vs `[48, 64]`)
/// with zero extra payload bytes and zero change to `sizeof(SwizzledTilePlaneHeader) == 32`.
pub const SWIZZLED_PLANE_LDIM_MAGIC: u32 = 0x4D49_444C;

/// Record logical `(m_rows, k_cols)` at bytes `[32..44]` of a `256`-byte-padded swizzled plane buffer `plane_bytes`.
///
/// Used by: `crate::codec::swizzled_matrix_tiles::encode_v3_swizzled_wave32_grid` and
/// `crate::runtime::plan_binder::transcode_v3_payload_bf16_compat`.
/// Calls: `u32::to_le_bytes`.
#[inline]
pub fn write_swizzled_plane_logical_dims(plane_bytes: &mut [u8], m_rows: u32, k_cols: u32) {
    if plane_bytes.len() >= 44 {
        plane_bytes[32..36].copy_from_slice(&SWIZZLED_PLANE_LDIM_MAGIC.to_le_bytes());
        plane_bytes[36..40].copy_from_slice(&m_rows.to_le_bytes());
        plane_bytes[40..44].copy_from_slice(&k_cols.to_le_bytes());
    }
}

/// Read logical `(m_rows, k_cols)` from bytes `[32..44]` of a swizzled plane slice `plane_slice` when `"LDIM"` is present.
///
/// Used by: `crate::codec::swizzled_matrix_tiles::decode_swizzled_tile_plane_blocks`,
/// `crate::codec::cascade_selector::decode_bitlock_v3_inner`, and `crate::runtime::plan_binder`.
/// Calls: `u32::from_le_bytes`.
#[inline]
pub fn read_swizzled_plane_logical_dims(plane_slice: &[u8], weight_slice_offset: u32) -> Option<(usize, usize)> {
    if weight_slice_offset >= 44 && plane_slice.len() >= 44 {
        let m_tag = u32::from_le_bytes([plane_slice[32], plane_slice[33], plane_slice[34], plane_slice[35]]);
        if m_tag == SWIZZLED_PLANE_LDIM_MAGIC {
            let mr = u32::from_le_bytes([plane_slice[36], plane_slice[37], plane_slice[38], plane_slice[39]]) as usize;
            let kc = u32::from_le_bytes([plane_slice[40], plane_slice[41], plane_slice[42], plane_slice[43]]) as usize;
            if mr > 0 && kc > 0 {
                return Some((mr, kc));
            }
        }
    }
    None
}

/// Exact `8`-byte integer post-scale record matching `include/lsi4_gpu_abi.h::Lsi4IntPostScale`
/// and Lean `sticky_i64_dtype_matched_rne_exact`:
/// `|scale| == (sig24_u32 / 2^24) * 2^exp2_i16` with `0 <= sig24_u32 < 2^24`,
/// so `stickyShr(24, acc * sig24_u32)` scales the `62`-bit sticky integer window with `0` double rounding.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Lsi4IntPostScale {
    /// Normalized `24`-bit unsigned significand in `[0, 2^24 - 1]` (`0` when `scale == 0.0`).
    pub sig24_u32: u32,
    /// Unbiased binary exponent such that `|scale| == (sig24_u32 as f64 / 16_777_216.0) * 2^(exp2_i16)`.
    pub exp2_i16: i16,
    /// Bitwise OR of `LSI4_POST_SCALE_FLAG_*` (`ZERO`, `NEGATIVE`, `POW2`).
    pub flags_u16: u16,
}

const _: () = {
    assert!(size_of::<Lsi4IntPostScale>() == 8);
    assert!(align_of::<Lsi4IntPostScale>() == 4);
    assert!(offset_of!(Lsi4IntPostScale, sig24_u32) == 0);
    assert!(offset_of!(Lsi4IntPostScale, exp2_i16) == 4);
    assert!(offset_of!(Lsi4IntPostScale, flags_u16) == 6);
};

/// `8`-byte per-tile index record mapping a `[16 x 64]` tile to its `32`-lane `4`-byte dyadic integer outlier strip.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Lsi4OutlierTileEntry {
    /// Linear tile index `tm * tiles_k + tk`.
    pub tile_linear_idx_u32: u32,
    /// Base index into the `Lsi4DyadicOutlierStrip32` table.
    pub strip_idx_u16: u16,
    /// Number of active dyadic lanes in this strip (`1..=32`).
    pub lane_count_u16: u16,
}

const _: () = {
    assert!(size_of::<Lsi4OutlierTileEntry>() == 8);
    assert!(align_of::<Lsi4OutlierTileEntry>() == 4);
    assert!(offset_of!(Lsi4OutlierTileEntry, tile_linear_idx_u32) == 0);
    assert!(offset_of!(Lsi4OutlierTileEntry, strip_idx_u16) == 4);
    assert!(offset_of!(Lsi4OutlierTileEntry, lane_count_u16) == 6);
};

/// `128`-byte (`32` lanes * `4` bytes) Wave32 dyadic integer inline outlier strip (`0` `F64` GPU CSR metadata).
///
/// Each active `u32` lane word (`bit 31 == 1`; `0x0000_0000` == inactive) encodes an exact dyadic integer:
/// - `bit 31`      : `active` (`1` = valid entry, `0` = empty lane)
/// - `bit 30`      : `sign` (`0` = `+`, `1` = `-`)
/// - `bits [29:26]`: `row_in_tile` (`0..15`)
/// - `bits [25:20]`: `col_in_tile` (`0..63`)
/// - `bits [19:12]`: `exp_biased_u8` (`0..=254`; exact value `= (-1)^sign * mant12 * 2^(exp_biased_u8 - 138)`)
/// - `bits [11:0]` : `mant12_u16` (`12`-bit unsigned integer significand)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct Lsi4DyadicOutlierStrip32 {
    /// One `4`-byte dyadic integer outlier word per Wave32 lane.
    pub lanes: [u32; 32],
}

impl Default for Lsi4DyadicOutlierStrip32 {
    /// Construct an empty `32`-lane dyadic outlier strip (`0x0000_0000` inactive sentinel in all lanes).
    /// Used by: `crate::codec::swizzled_matrix_tiles` and `crate::codec::gpu_execution_metadata`.
    /// Calls: None.
    #[inline]
    fn default() -> Self {
        Self { lanes: [0u32; 32] }
    }
}

const _: () = {
    assert!(size_of::<Lsi4DyadicOutlierStrip32>() == 128);
    assert!(align_of::<Lsi4DyadicOutlierStrip32>() == 4);
    assert!(offset_of!(Lsi4DyadicOutlierStrip32, lanes) == 0);
};

/// `256`-byte offline GPU execution metadata header stored at the start of `PLANE_ID_GPU_EXEC_META` (`0x8B`),
/// matching `include/lsi4_gpu_abi.h::Lsi4GpuExecMeta` byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Lsi4GpuExecMeta {
    pub magic_u32: u32,
    pub version_u16: u16,
    pub header_bytes_u16: u16,
    pub meta_flags_u32: u32,
    pub total_meta_bytes_u32: u32,
    pub m_rows_u32: u32,
    pub k_cols_u32: u32,
    pub tiles_m_u32: u32,
    pub tiles_k_u32: u32,
    pub native_dtype_u8: u8,
    pub act_dtype_u8: u8,
    pub precision_tier_u8: u8,
    pub transform_kind_u8: u8,
    pub crc32c_u32: u32,
    pub sign_seed_u64: u64,
    pub tensor_post_scale: Lsi4IntPostScale,
    pub tensor_scale_secondary_f32: f32,
    pub downstream_alpha_f32: f32,
    pub mc_buckets_off_u32: u32,
    pub mc_num_buckets_u32: u32,
    pub mc_call_flags_u32: u32,
    pub tile_dir_off_u32: u32,
    pub tile_dir_count_u32: u32,
    pub blk_dir_a_off_u32: u32,
    pub blk_dir_b_off_u32: u32,
    pub blk_dir_count_u32: u32,
    pub sign_mask_off_u32: u32,
    pub sign_mask_bytes_u32: u32,
    pub row_err_off_u32: u32,
    pub row_err_count_u32: u32,
    pub outlier_dir_off_u32: u32,
    pub outlier_dir_count_u32: u32,
    pub outlier_strips_off_u32: u32,
    pub outlier_strips_count_u32: u32,
    pub emax_exp8_off_u32: u32,
    pub emax_exp8_bytes_u32: u32,
    pub row_post_scales_off_u32: u32,
    pub row_post_scales_count_u32: u32,
    pub canon_qzeros_p1_off_u32: u32,
    pub canon_qzeros_p1_bytes_u32: u32,
    pub canon_group_size_u32: u32,
    pub plane_a_entries_mask_u32: u32,
    pub plane_b_entries_mask_u32: u32,
    pub reserved_u32_0: u32,
    pub reserved_u64: [u64; 11],
}

impl Default for Lsi4GpuExecMeta {
    /// Construct a valid zeroed `256`-byte `Lsi4GpuExecMeta` header initialized with magic `"L4GM"`,
    /// wire version `1`, header byte size `256`, and unit `tensor_scale_secondary_f32` / `downstream_alpha_f32`.
    /// Used by: `crate::codec::gpu_execution_metadata::try_attach_gpu_exec_meta_to_payload`.
    /// Calls: `bytemuck::Zeroable::zeroed`.
    #[inline]
    fn default() -> Self {
        let mut s = Self::zeroed();
        s.magic_u32 = LSI4_GPU_EXEC_META_MAGIC;
        s.version_u16 = LSI4_GPU_EXEC_META_VERSION;
        s.header_bytes_u16 = LSI4_GPU_EXEC_META_HEADER_BYTES as u16;
        s.tensor_scale_secondary_f32 = 1.0;
        s.downstream_alpha_f32 = 1.0;
        s
    }
}

const _: () = {
    assert!(size_of::<Lsi4GpuExecMeta>() == 256);
    assert!(align_of::<Lsi4GpuExecMeta>() == 8);
    assert!(offset_of!(Lsi4GpuExecMeta, magic_u32) == 0);
    assert!(offset_of!(Lsi4GpuExecMeta, version_u16) == 4);
    assert!(offset_of!(Lsi4GpuExecMeta, header_bytes_u16) == 6);
    assert!(offset_of!(Lsi4GpuExecMeta, meta_flags_u32) == 8);
    assert!(offset_of!(Lsi4GpuExecMeta, total_meta_bytes_u32) == 12);
    assert!(offset_of!(Lsi4GpuExecMeta, m_rows_u32) == 16);
    assert!(offset_of!(Lsi4GpuExecMeta, k_cols_u32) == 20);
    assert!(offset_of!(Lsi4GpuExecMeta, tiles_m_u32) == 24);
    assert!(offset_of!(Lsi4GpuExecMeta, tiles_k_u32) == 28);
    assert!(offset_of!(Lsi4GpuExecMeta, native_dtype_u8) == 32);
    assert!(offset_of!(Lsi4GpuExecMeta, act_dtype_u8) == 33);
    assert!(offset_of!(Lsi4GpuExecMeta, precision_tier_u8) == 34);
    assert!(offset_of!(Lsi4GpuExecMeta, transform_kind_u8) == 35);
    assert!(offset_of!(Lsi4GpuExecMeta, crc32c_u32) == 36);
    assert!(offset_of!(Lsi4GpuExecMeta, sign_seed_u64) == 40);
    assert!(offset_of!(Lsi4GpuExecMeta, tensor_post_scale) == 48);
    assert!(offset_of!(Lsi4GpuExecMeta, tensor_scale_secondary_f32) == 56);
    assert!(offset_of!(Lsi4GpuExecMeta, downstream_alpha_f32) == 60);
    assert!(offset_of!(Lsi4GpuExecMeta, mc_buckets_off_u32) == 64);
    assert!(offset_of!(Lsi4GpuExecMeta, mc_num_buckets_u32) == 68);
    assert!(offset_of!(Lsi4GpuExecMeta, mc_call_flags_u32) == 72);
    assert!(offset_of!(Lsi4GpuExecMeta, tile_dir_off_u32) == 76);
    assert!(offset_of!(Lsi4GpuExecMeta, tile_dir_count_u32) == 80);
    assert!(offset_of!(Lsi4GpuExecMeta, blk_dir_a_off_u32) == 84);
    assert!(offset_of!(Lsi4GpuExecMeta, blk_dir_b_off_u32) == 88);
    assert!(offset_of!(Lsi4GpuExecMeta, blk_dir_count_u32) == 92);
    assert!(offset_of!(Lsi4GpuExecMeta, sign_mask_off_u32) == 96);
    assert!(offset_of!(Lsi4GpuExecMeta, sign_mask_bytes_u32) == 100);
    assert!(offset_of!(Lsi4GpuExecMeta, row_err_off_u32) == 104);
    assert!(offset_of!(Lsi4GpuExecMeta, row_err_count_u32) == 108);
    assert!(offset_of!(Lsi4GpuExecMeta, outlier_dir_off_u32) == 112);
    assert!(offset_of!(Lsi4GpuExecMeta, outlier_dir_count_u32) == 116);
    assert!(offset_of!(Lsi4GpuExecMeta, outlier_strips_off_u32) == 120);
    assert!(offset_of!(Lsi4GpuExecMeta, outlier_strips_count_u32) == 124);
    assert!(offset_of!(Lsi4GpuExecMeta, emax_exp8_off_u32) == 128);
    assert!(offset_of!(Lsi4GpuExecMeta, emax_exp8_bytes_u32) == 132);
    assert!(offset_of!(Lsi4GpuExecMeta, row_post_scales_off_u32) == 136);
    assert!(offset_of!(Lsi4GpuExecMeta, row_post_scales_count_u32) == 140);
    assert!(offset_of!(Lsi4GpuExecMeta, canon_qzeros_p1_off_u32) == 144);
    assert!(offset_of!(Lsi4GpuExecMeta, canon_qzeros_p1_bytes_u32) == 148);
    assert!(offset_of!(Lsi4GpuExecMeta, canon_group_size_u32) == 152);
    assert!(offset_of!(Lsi4GpuExecMeta, plane_a_entries_mask_u32) == 156);
    assert!(offset_of!(Lsi4GpuExecMeta, plane_b_entries_mask_u32) == 160);
    assert!(offset_of!(Lsi4GpuExecMeta, reserved_u32_0) == 164);
    assert!(offset_of!(Lsi4GpuExecMeta, reserved_u64) == 168);
};

// ============================================================================
// Device-Resident Mixture-of-Experts (`MoE`) Expert Table & GPU Tile Worklist
// ============================================================================

/// `Lsi4MoeExpertPtrs::expert_flags_u32`: expert descriptor entry is populated.
pub const LSI4_MOE_EXPERT_FLAG_ACTIVE: u32 = 1 << 0;
/// `Lsi4MoeExpertPtrs::expert_flags_u32`: full `gate + up + SwiGLU + down` expert (`0` for single-matrix grouped MoE).
pub const LSI4_MOE_EXPERT_FLAG_HAS_UP_SWIGLU: u32 = 1 << 1;
/// `Lsi4MoeExpertPtrs::expert_flags_u32`: native float passthrough expert routed through `hipBLASLt`.
pub const LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT: u32 = 1 << 2;
/// `Lsi4MoeExpertPtrs::expert_flags_u32`: `gate` uses raw quantized or companion Matrix-Core path.
pub const LSI4_MOE_EXPERT_FLAG_GATE_RAW_COMP: u32 = 1 << 3;
/// `Lsi4MoeExpertPtrs::expert_flags_u32`: `up` uses raw quantized or companion Matrix-Core path.
pub const LSI4_MOE_EXPERT_FLAG_UP_RAW_COMP: u32 = 1 << 4;
/// `Lsi4MoeExpertPtrs::expert_flags_u32`: `down` uses raw quantized or companion Matrix-Core path.
pub const LSI4_MOE_EXPERT_FLAG_DOWN_RAW_COMP: u32 = 1 << 5;
/// `Lsi4MoeExpertPtrs::expert_flags_u32`: `down` consumes natural intermediate `Rdna4ActTile` records.
pub const LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_NAT: u32 = 1 << 6;
/// `Lsi4MoeExpertPtrs::expert_flags_u32`: `down` consumes `H_64`/`K_16` rotated intermediate `Rdna4ActTile` records.
pub const LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_H64: u32 = 1 << 7;
/// `lsi4_rdna4_moe_grouped_down_{bf16,fp16}_mc` `down_flags` bit `4`: fold `down_proj` natural CSR outliers inline.
pub const LSI4_MOE_FAST_INLINE_NAT_CSR: u32 = 1 << 4;
pub const MOE_FAST_INLINE_NAT_CSR: u32 = LSI4_MOE_FAST_INLINE_NAT_CSR;

/// `40`-byte device-resident single-projection descriptor inside `Lsi4MoeExpertPtrs`,
/// matching `include/lsi4_gpu_abi.h::Lsi4MoeProjDesc` byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Lsi4MoeProjDesc {
    /// Device pointer to `V3` payload or raw weight buffer (`+0`).
    pub planes_ptr_u64: u64,
    /// Device pointer to `mc_plan_u32` header + bucket table (`+8`).
    pub mc_plan_ptr_u64: u64,
    /// Device pointer to per-expert bias vector (`+16`, `0` when absent).
    pub bias_ptr_u64: u64,
    /// Exact `(sig24_u32, exp2_i16, flags_u16)` combined tensor post-scale (`+24`).
    pub post_scale: Lsi4IntPostScale,
    /// Starting row offset inside `planes_ptr_u64` (`eid * m_rows` or `0`, `+32`).
    pub row_offset_u32: u32,
    /// Total rows `M_total` encoded inside `planes_ptr_u64` (`+36`).
    pub m_total_rows_u32: u32,
}

const _: () = {
    assert!(size_of::<Lsi4MoeProjDesc>() == 40);
    assert!(align_of::<Lsi4MoeProjDesc>() == 8);
    assert!(offset_of!(Lsi4MoeProjDesc, planes_ptr_u64) == 0);
    assert!(offset_of!(Lsi4MoeProjDesc, mc_plan_ptr_u64) == 8);
    assert!(offset_of!(Lsi4MoeProjDesc, bias_ptr_u64) == 16);
    assert!(offset_of!(Lsi4MoeProjDesc, post_scale) == 24);
    assert!(offset_of!(Lsi4MoeProjDesc, row_offset_u32) == 32);
    assert!(offset_of!(Lsi4MoeProjDesc, m_total_rows_u32) == 36);
};

/// `128`-byte (`1` GPU cache-line) device-resident per-expert pointer record pre-built once at
/// load / plan-bind time for zero-sync `4`-launch grouped GPU Mixture-of-Experts execution,
/// matching `include/lsi4_gpu_abi.h::Lsi4MoeExpertPtrs` byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Lsi4MoeExpertPtrs {
    /// Gate projection descriptor (`+0..+40`, zeroed for single-matrix grouped MoE).
    pub gate: Lsi4MoeProjDesc,
    /// Up projection descriptor (`+40..+80`, zeroed for single-matrix grouped MoE).
    pub up: Lsi4MoeProjDesc,
    /// Down (or single-matrix grouped) projection descriptor (`+80..+120`).
    pub down: Lsi4MoeProjDesc,
    /// Canonical expert index in `[0, num_experts)` (`+120`).
    pub expert_index_u32: u32,
    /// Bitwise OR of `LSI4_MOE_EXPERT_FLAG_*` (`+124`).
    pub expert_flags_u32: u32,
}

const _: () = {
    assert!(size_of::<Lsi4MoeExpertPtrs>() == 128);
    assert!(align_of::<Lsi4MoeExpertPtrs>() == 8);
    assert!(offset_of!(Lsi4MoeExpertPtrs, gate) == 0);
    assert!(offset_of!(Lsi4MoeExpertPtrs, up) == 40);
    assert!(offset_of!(Lsi4MoeExpertPtrs, down) == 80);
    assert!(offset_of!(Lsi4MoeExpertPtrs, expert_index_u32) == 120);
    assert!(offset_of!(Lsi4MoeExpertPtrs, expert_flags_u32) == 124);
};

/// `16`-byte GPU-bucketed active expert tile work-item emitted deterministically by Launch 1
/// (`lsi4_rdna4_moe_bucket_and_slice_act`) and consumed by Launch 2 and Launch 3 via `blockIdx.z`,
/// matching `include/lsi4_gpu_abi.h::Lsi4MoeTileWorkItem` byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Lsi4MoeTileWorkItem {
    /// Active expert index in `[0, num_experts)` (`+0`).
    pub expert_id_u32: u32,
    /// Base offset in `d_sorted_routes[0..total_active_routes)` (`+4`).
    pub route_start_u32: u32,
    /// Active routed tokens in this `16`-token tile (`1..=16`, `+8`).
    pub route_count_u32: u32,
    /// Reserved zero alignment word (`+12`).
    pub tile_flags_u32: u32,
}

const _: () = {
    assert!(size_of::<Lsi4MoeTileWorkItem>() == 16);
    assert!(align_of::<Lsi4MoeTileWorkItem>() == 4);
    assert!(offset_of!(Lsi4MoeTileWorkItem, expert_id_u32) == 0);
    assert!(offset_of!(Lsi4MoeTileWorkItem, route_start_u32) == 4);
    assert!(offset_of!(Lsi4MoeTileWorkItem, route_count_u32) == 8);
    assert!(offset_of!(Lsi4MoeTileWorkItem, tile_flags_u32) == 12);
};

/// `16`-byte compact row-indexed `LPB7` residual `Plane-B` header matching
/// `include/lsi4_gpu_abi.h::Lsi4FunnelPlaneBHeader` byte-for-byte.
///
/// Followed in-place by `u32` `row_offs[m_rows_u32 + 1]` byte offsets relative to `LPB7[0]`,
/// `4`-byte-aligned `u8` `blk_len_m1[m_rows_u32 * blocks_per_row_u32]` (`bit_bytes - 1` in `7..=255`),
/// and contiguous per-row byte-aligned residual bitstreams across `BF16`, `FP16`, and `FP32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Lsi4FunnelPlaneBHeader {
    /// Little-endian ASCII `"LPB7"` magic (`0x3742_504C`, `+0`).
    pub magic_u32: u32,
    /// Logical vocabulary rows encoded in this `Plane-B` slice (`+4`).
    pub m_rows_u32: u32,
    /// Number of `64`-column blocks per row (`ceil(K / 64)`, `+8`).
    pub blocks_per_row_u32: u32,
    /// Reserved zero alignment word (`+12`).
    pub reserved_u32: u32,
}

const _: () = {
    assert!(size_of::<Lsi4FunnelPlaneBHeader>() == LSI4_FUNNEL_PLANE_B_HEADER_BYTES);
    assert!(align_of::<Lsi4FunnelPlaneBHeader>() == 4);
    assert!(offset_of!(Lsi4FunnelPlaneBHeader, magic_u32) == 0);
    assert!(offset_of!(Lsi4FunnelPlaneBHeader, m_rows_u32) == 4);
    assert!(offset_of!(Lsi4FunnelPlaneBHeader, blocks_per_row_u32) == 8);
    assert!(offset_of!(Lsi4FunnelPlaneBHeader, reserved_u32) == 12);
};

// ============================================================================
// Section 12: RDNA 4 Zero-Unpack Convolution `im2col` & `NHWC -> NCHW` ABI
// ============================================================================

/// Exact `u32` word count (`36`) of `Lsi4Conv3dParams` (`include/lsi4_gpu_abi.h::LSI4_CONV3D_PARAMS_WORDS`).
pub const LSI4_CONV3D_PARAMS_WORDS: usize = 36;
/// Exact byte length (`144`) of `Lsi4Conv3dParams` (`include/lsi4_gpu_abi.h::LSI4_CONV3D_PARAMS_BYTES`).
pub const LSI4_CONV3D_PARAMS_BYTES: usize = 144;
/// Exact `u32` word count (`4`) of `Lsi4ConvTransposeParams` (`include/lsi4_gpu_abi.h::LSI4_CONV_TRANSPOSE_WORDS`).
pub const LSI4_CONV_TRANSPOSE_WORDS: usize = 4;
/// Exact byte length (`16`) of `Lsi4ConvTransposeParams` (`include/lsi4_gpu_abi.h::LSI4_CONV_TRANSPOSE_BYTES`).
pub const LSI4_CONV_TRANSPOSE_BYTES: usize = 16;
/// Innermost `K_patch` columns gathered per Wave32 workgroup in `lsi4_rdna4_conv3d_im2col_{b16,b32}` (`32`).
pub const LSI4_CONV_IM2COL_TILE_K: u32 = 32;
/// Spatial output rows (`B * S_out`) gathered per `256`-thread workgroup in `lsi4_rdna4_conv3d_im2col_{b16,b32}` (`8`).
pub const LSI4_CONV_IM2COL_ROWS_PER_WG: u32 = 8;
/// Square `[32][33]` LDS tile dimension in `lsi4_rdna4_conv_nhwc_to_nchw_{b16,b32}` (`32`).
pub const LSI4_CONV_TRANSPOSE_TILE_DIM: u32 = 32;
/// `Lsi4Conv3dParams::flags` default (`0`): general `Conv1d` / `Conv2d` / `Conv3d` gather.
pub const LSI4_CONV_FLAG_NONE: u32 = 0;
/// `Lsi4Conv3dParams::flags` bit 0 (`1`): non-overlapping `stride == kernel_size`, `padding == 0`, `dilation == 1` patch embedding.
pub const LSI4_CONV_FLAG_PATCH_EMBED: u32 = 1 << 0;
/// Exact byte length (`80`) of `Lsi4Conv3dShapeC` (`include/lsi4_runtime.h::LSI4_CONV3D_SHAPE_SIZE`).
pub const LSI4_CONV3D_SHAPE_SIZE: u32 = 80;
/// Standard zero-padding mode (`padding_mode = "zeros"`) in `Lsi4Conv3dShapeC::padding_mode` (`0`).
pub const LSI4_CONV_PAD_ZERO: u32 = 0;

/// Compute the exact 32-bit unsigned reciprocal multiplier `min(floor(2^32 / d), 2^32 - 1)` matching
/// `proofs/LosslessSparseInt4/Rdna4ConvIm2colEquivalence.lean::divmodRecipCoeff` and
/// `gpu_amd/rdna4/conv/conv_im2col_and_transpose.hpp::conv_divmod_u32`.
///
/// Used by: `crate::runtime::conv_executor` and convolution ABI unit tests.
/// Calls: None.
#[inline]
pub const fn compute_recip_u32(d: u32) -> u32 {
    if d <= 1 {
        u32::MAX
    } else {
        ((1u64 << 32) / (d as u64)) as u32
    }
}

/// Exact `144`-byte (`36 x u32`) `#[repr(C)]` kernel argument struct passed by value to
/// `lsi4_rdna4_conv3d_im2col_b16` and `lsi4_rdna4_conv3d_im2col_b32` (`include/lsi4_gpu_abi.h::Lsi4Conv3dParams`).
///
/// Used by: `crate::backends::hip::kernel_launchers::HipBackend::launch_rdna4_conv3d_im2col` and
/// `crate::runtime::conv_executor`.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Lsi4Conv3dParams {
    pub batch_size: u32,             // +0
    pub groups: u32,                 // +4
    pub in_channels_per_group: u32,  // +8
    pub out_channels_per_group: u32, // +12
    pub spatial_out_elems: u32,      // +16
    pub k_patch: u32,                // +20
    pub d_in: u32,                   // +24
    pub h_in: u32,                   // +28
    pub w_in: u32,                   // +32
    pub in_dhw: u32,                 // +36
    pub in_hw: u32,                  // +40
    pub d_out: u32,                  // +44
    pub h_out: u32,                  // +48
    pub w_out: u32,                  // +52
    pub out_hw: u32,                 // +56
    pub k_d: u32,                    // +60
    pub k_h: u32,                    // +64
    pub k_w: u32,                    // +68
    pub k_dhw: u32,                  // +72
    pub k_hw: u32,                   // +76
    pub stride_d: u32,               // +80
    pub stride_h: u32,               // +84
    pub stride_w: u32,               // +88
    pub pad_d: u32,                  // +92
    pub pad_h: u32,                  // +96
    pub pad_w: u32,                  // +100
    pub dil_d: u32,                  // +104
    pub dil_h: u32,                  // +108
    pub dil_w: u32,                  // +112
    pub recip_s_out: u32,            // +116
    pub recip_out_hw: u32,           // +120
    pub recip_w_out: u32,            // +124
    pub recip_k_dhw: u32,            // +128
    pub recip_k_hw: u32,             // +132
    pub recip_k_w: u32,              // +136
    pub flags: u32,                  // +140
}

const _: () = {
    assert!(size_of::<Lsi4Conv3dParams>() == LSI4_CONV3D_PARAMS_BYTES);
    assert!(align_of::<Lsi4Conv3dParams>() == 4);
    assert!(offset_of!(Lsi4Conv3dParams, batch_size) == 0);
    assert!(offset_of!(Lsi4Conv3dParams, groups) == 4);
    assert!(offset_of!(Lsi4Conv3dParams, in_channels_per_group) == 8);
    assert!(offset_of!(Lsi4Conv3dParams, out_channels_per_group) == 12);
    assert!(offset_of!(Lsi4Conv3dParams, spatial_out_elems) == 16);
    assert!(offset_of!(Lsi4Conv3dParams, k_patch) == 20);
    assert!(offset_of!(Lsi4Conv3dParams, d_in) == 24);
    assert!(offset_of!(Lsi4Conv3dParams, h_in) == 28);
    assert!(offset_of!(Lsi4Conv3dParams, w_in) == 32);
    assert!(offset_of!(Lsi4Conv3dParams, in_dhw) == 36);
    assert!(offset_of!(Lsi4Conv3dParams, in_hw) == 40);
    assert!(offset_of!(Lsi4Conv3dParams, d_out) == 44);
    assert!(offset_of!(Lsi4Conv3dParams, h_out) == 48);
    assert!(offset_of!(Lsi4Conv3dParams, w_out) == 52);
    assert!(offset_of!(Lsi4Conv3dParams, out_hw) == 56);
    assert!(offset_of!(Lsi4Conv3dParams, k_d) == 60);
    assert!(offset_of!(Lsi4Conv3dParams, k_h) == 64);
    assert!(offset_of!(Lsi4Conv3dParams, k_w) == 68);
    assert!(offset_of!(Lsi4Conv3dParams, k_dhw) == 72);
    assert!(offset_of!(Lsi4Conv3dParams, k_hw) == 76);
    assert!(offset_of!(Lsi4Conv3dParams, stride_d) == 80);
    assert!(offset_of!(Lsi4Conv3dParams, stride_h) == 84);
    assert!(offset_of!(Lsi4Conv3dParams, stride_w) == 88);
    assert!(offset_of!(Lsi4Conv3dParams, pad_d) == 92);
    assert!(offset_of!(Lsi4Conv3dParams, pad_h) == 96);
    assert!(offset_of!(Lsi4Conv3dParams, pad_w) == 100);
    assert!(offset_of!(Lsi4Conv3dParams, dil_d) == 104);
    assert!(offset_of!(Lsi4Conv3dParams, dil_h) == 108);
    assert!(offset_of!(Lsi4Conv3dParams, dil_w) == 112);
    assert!(offset_of!(Lsi4Conv3dParams, recip_s_out) == 116);
    assert!(offset_of!(Lsi4Conv3dParams, recip_out_hw) == 120);
    assert!(offset_of!(Lsi4Conv3dParams, recip_w_out) == 124);
    assert!(offset_of!(Lsi4Conv3dParams, recip_k_dhw) == 128);
    assert!(offset_of!(Lsi4Conv3dParams, recip_k_hw) == 132);
    assert!(offset_of!(Lsi4Conv3dParams, recip_k_w) == 136);
    assert!(offset_of!(Lsi4Conv3dParams, flags) == 140);
};

/// Exact `16`-byte (`4 x u32`) `#[repr(C)]` kernel argument struct passed by value to
/// `lsi4_rdna4_conv_nhwc_to_nchw_b16` and `lsi4_rdna4_conv_nhwc_to_nchw_b32`
/// (`include/lsi4_gpu_abi.h::Lsi4ConvTransposeParams`).
///
/// Used by: `crate::backends::hip::kernel_launchers::HipBackend::launch_rdna4_conv_nhwc_to_nchw` and
/// `crate::runtime::conv_executor`.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Lsi4ConvTransposeParams {
    pub out_channels_per_group: u32, // +0
    pub groups: u32,                 // +4
    pub spatial_out_elems: u32,      // +8
    pub batch_size: u32,             // +12
}

const _: () = {
    assert!(size_of::<Lsi4ConvTransposeParams>() == LSI4_CONV_TRANSPOSE_BYTES);
    assert!(align_of::<Lsi4ConvTransposeParams>() == 4);
    assert!(offset_of!(Lsi4ConvTransposeParams, out_channels_per_group) == 0);
    assert!(offset_of!(Lsi4ConvTransposeParams, groups) == 4);
    assert!(offset_of!(Lsi4ConvTransposeParams, spatial_out_elems) == 8);
    assert!(offset_of!(Lsi4ConvTransposeParams, batch_size) == 12);
};

/// Exact `80`-byte (`20 x u32`) `#[repr(C)]` C-ABI 1D/2D/3D spatial convolution geometry descriptor
/// matching `include/lsi4_runtime.h::Lsi4Conv3dShapeC` (`LSI4_CONV3D_SHAPE_SIZE == 80`).
///
/// Used by: `crate::runtime::{conv_executor, c_abi_exports}` and C/Python convolution callers.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Lsi4Conv3dShapeC {
    pub batch_size: u32,   // +0
    pub in_channels: u32,  // +4
    pub out_channels: u32, // +8
    pub groups: u32,       // +12
    pub d_in: u32,         // +16
    pub h_in: u32,         // +20
    pub w_in: u32,         // +24
    pub k_d: u32,          // +28
    pub k_h: u32,          // +32
    pub k_w: u32,          // +36
    pub stride_d: u32,     // +40
    pub stride_h: u32,     // +44
    pub stride_w: u32,     // +48
    pub pad_d: u32,        // +52
    pub pad_h: u32,        // +56
    pub pad_w: u32,        // +60
    pub dil_d: u32,        // +64
    pub dil_h: u32,        // +68
    pub dil_w: u32,        // +72
    pub padding_mode: u32, // +76
}

const _: () = {
    assert!(size_of::<Lsi4Conv3dShapeC>() == LSI4_CONV3D_SHAPE_SIZE as usize);
    assert!(align_of::<Lsi4Conv3dShapeC>() == 4);
    assert!(offset_of!(Lsi4Conv3dShapeC, batch_size) == 0);
    assert!(offset_of!(Lsi4Conv3dShapeC, in_channels) == 4);
    assert!(offset_of!(Lsi4Conv3dShapeC, out_channels) == 8);
    assert!(offset_of!(Lsi4Conv3dShapeC, groups) == 12);
    assert!(offset_of!(Lsi4Conv3dShapeC, d_in) == 16);
    assert!(offset_of!(Lsi4Conv3dShapeC, h_in) == 20);
    assert!(offset_of!(Lsi4Conv3dShapeC, w_in) == 24);
    assert!(offset_of!(Lsi4Conv3dShapeC, k_d) == 28);
    assert!(offset_of!(Lsi4Conv3dShapeC, k_h) == 32);
    assert!(offset_of!(Lsi4Conv3dShapeC, k_w) == 36);
    assert!(offset_of!(Lsi4Conv3dShapeC, stride_d) == 40);
    assert!(offset_of!(Lsi4Conv3dShapeC, stride_h) == 44);
    assert!(offset_of!(Lsi4Conv3dShapeC, stride_w) == 48);
    assert!(offset_of!(Lsi4Conv3dShapeC, pad_d) == 52);
    assert!(offset_of!(Lsi4Conv3dShapeC, pad_h) == 56);
    assert!(offset_of!(Lsi4Conv3dShapeC, pad_w) == 60);
    assert!(offset_of!(Lsi4Conv3dShapeC, dil_d) == 64);
    assert!(offset_of!(Lsi4Conv3dShapeC, dil_h) == 68);
    assert!(offset_of!(Lsi4Conv3dShapeC, dil_w) == 72);
    assert!(offset_of!(Lsi4Conv3dShapeC, padding_mode) == 76);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_abi_descriptor_roundtrip_and_word_indices() {
        let mut d = TensorRuntimeDesc::default();
        d.m_rows = 4096;
        d.k_cols = 4096;
        d.sign_seed_u64 = 0xCAFE_BABE_1234_5678;
        let raw = d.to_bytes();
        assert_eq!(TensorRuntimeDesc::from_bytes(&raw).unwrap(), d);
        assert_eq!(MC_PLAN_HEADER_WORDS, 32);
        assert_eq!(MC_BUCKET_STRIDE_WORDS, 8);
        assert_eq!(MC_WORD_MASTER_LUT_LO, 20);
        assert_eq!(MC_WORD_MASTER_LUT_HI, 21);
        let lut = build_master_lut_16kb();
        assert_eq!(lut.len(), LSI4_MASTER_LUT_TOTAL_BYTES);
    }

    #[test]
    fn test_gpu_exec_meta_256b_layout_and_c_abi_offset_parity() {
        assert_eq!(size_of::<Lsi4GpuExecMeta>(), 256);
        assert_eq!(size_of::<Lsi4IntPostScale>(), 8);
        assert_eq!(size_of::<Lsi4OutlierTileEntry>(), 8);
        assert_eq!(size_of::<Lsi4DyadicOutlierStrip32>(), 128);
        let m = Lsi4GpuExecMeta::default();
        assert_eq!(m.magic_u32, LSI4_GPU_EXEC_META_MAGIC);
        assert_eq!(m.version_u16, LSI4_GPU_EXEC_META_VERSION);
        assert_eq!(m.header_bytes_u16, 256);
        let bytes = bytemuck::bytes_of(&m);
        assert_eq!(bytes.len(), 256);
        assert_eq!(&bytes[0..4], b"L4GM");
    }

    #[test]
    fn test_moe_expert_ptrs_128b_layout_and_c_abi_offset_parity() {
        assert_eq!(size_of::<Lsi4MoeProjDesc>(), 40);
        assert_eq!(align_of::<Lsi4MoeProjDesc>(), 8);
        assert_eq!(offset_of!(Lsi4MoeProjDesc, planes_ptr_u64), 0);
        assert_eq!(offset_of!(Lsi4MoeProjDesc, mc_plan_ptr_u64), 8);
        assert_eq!(offset_of!(Lsi4MoeProjDesc, bias_ptr_u64), 16);
        assert_eq!(offset_of!(Lsi4MoeProjDesc, post_scale), 24);
        assert_eq!(offset_of!(Lsi4MoeProjDesc, row_offset_u32), 32);
        assert_eq!(offset_of!(Lsi4MoeProjDesc, m_total_rows_u32), 36);

        assert_eq!(size_of::<Lsi4MoeExpertPtrs>(), 128);
        assert_eq!(align_of::<Lsi4MoeExpertPtrs>(), 8);
        assert_eq!(offset_of!(Lsi4MoeExpertPtrs, gate), 0);
        assert_eq!(offset_of!(Lsi4MoeExpertPtrs, up), 40);
        assert_eq!(offset_of!(Lsi4MoeExpertPtrs, down), 80);
        assert_eq!(offset_of!(Lsi4MoeExpertPtrs, expert_index_u32), 120);
        assert_eq!(offset_of!(Lsi4MoeExpertPtrs, expert_flags_u32), 124);

        assert_eq!(size_of::<Lsi4MoeTileWorkItem>(), 16);
        assert_eq!(align_of::<Lsi4MoeTileWorkItem>(), 4);
        assert_eq!(offset_of!(Lsi4MoeTileWorkItem, expert_id_u32), 0);
        assert_eq!(offset_of!(Lsi4MoeTileWorkItem, route_start_u32), 4);
        assert_eq!(offset_of!(Lsi4MoeTileWorkItem, route_count_u32), 8);
        assert_eq!(offset_of!(Lsi4MoeTileWorkItem, tile_flags_u32), 12);
    }

    #[test]
    fn test_funnel_plane_b_header_16b_layout_and_section_9c_constants() {
        assert_eq!(LSI4_FUNNEL_PLANE_B_HEADER_BYTES, 16);
        assert_eq!(LSI4_FUNNEL_PASS2_N1_WG_THREADS, 256);
        assert_eq!(LSI4_FUNNEL_PASS2_N1_ROWS_PER_WG, 1024);
        assert_eq!(LSI4_FUNNEL_PASS2_N1_MAX_WGS, 64);
        assert_eq!(LSI4_FUNNEL_PASS3_N1_MAX_GRID_Y, 512);
        assert_eq!(LSI4_FUNNEL_CALL_INCLUDE_PLANE_B, 2);
        assert_eq!(LSI4_FUNNEL_CALL_FILTER_ROW_RANGE, 4);

        let hdr = Lsi4FunnelPlaneBHeader {
            magic_u32: LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC,
            m_rows_u32: 128_256,
            blocks_per_row_u32: 64,
            reserved_u32: 0,
        };
        assert_eq!(size_of::<Lsi4FunnelPlaneBHeader>(), 16);
        assert_eq!(align_of::<Lsi4FunnelPlaneBHeader>(), 4);
        assert_eq!(&bytemuck::bytes_of(&hdr)[0..4], b"LPB7");
        assert_eq!(offset_of!(Lsi4FunnelPlaneBHeader, magic_u32), 0);
        assert_eq!(offset_of!(Lsi4FunnelPlaneBHeader, m_rows_u32), 4);
        assert_eq!(offset_of!(Lsi4FunnelPlaneBHeader, blocks_per_row_u32), 8);
        assert_eq!(offset_of!(Lsi4FunnelPlaneBHeader, reserved_u32), 12);
    }

    #[test]
    fn test_conv3d_abi_144b_16b_80b_layouts_and_recip_u32() {
        assert!(!TensorRole::Conv1dWeight.is_mandatory_exact_keep());
        assert!(TensorRole::Conv1dWeight.is_matrix_core_2d3d());
        assert!(TensorRole::Conv1dWeight.prefers_h64_rotation());
        assert!(TensorRole::is_projection_u8(TensorRole::LinearWeight2D as u8));
        assert!(TensorRole::is_projection_u8(TensorRole::MoeExpert3D as u8));
        assert!(TensorRole::is_projection_u8(TensorRole::MoeRouterGate as u8));
        assert!(TensorRole::is_projection_u8(TensorRole::Conv1dWeight as u8));
        assert!(!TensorRole::is_projection_u8(TensorRole::EmbedOrTiedLmHead as u8));
        assert!(!TensorRole::is_projection_u8(TensorRole::GenericNd as u8));

        assert_eq!(size_of::<Lsi4Conv3dParams>(), 144);
        assert_eq!(align_of::<Lsi4Conv3dParams>(), 4);
        assert_eq!(offset_of!(Lsi4Conv3dParams, batch_size), 0);
        assert_eq!(offset_of!(Lsi4Conv3dParams, recip_s_out), 116);
        assert_eq!(offset_of!(Lsi4Conv3dParams, recip_k_w), 136);
        assert_eq!(offset_of!(Lsi4Conv3dParams, flags), 140);

        assert_eq!(size_of::<Lsi4ConvTransposeParams>(), 16);
        assert_eq!(align_of::<Lsi4ConvTransposeParams>(), 4);
        assert_eq!(offset_of!(Lsi4ConvTransposeParams, out_channels_per_group), 0);
        assert_eq!(offset_of!(Lsi4ConvTransposeParams, groups), 4);
        assert_eq!(offset_of!(Lsi4ConvTransposeParams, spatial_out_elems), 8);
        assert_eq!(offset_of!(Lsi4ConvTransposeParams, batch_size), 12);

        assert_eq!(size_of::<Lsi4Conv3dShapeC>(), 80);
        assert_eq!(align_of::<Lsi4Conv3dShapeC>(), 4);
        assert_eq!(offset_of!(Lsi4Conv3dShapeC, batch_size), 0);
        assert_eq!(offset_of!(Lsi4Conv3dShapeC, groups), 12);
        assert_eq!(offset_of!(Lsi4Conv3dShapeC, k_d), 28);
        assert_eq!(offset_of!(Lsi4Conv3dShapeC, stride_d), 40);
        assert_eq!(offset_of!(Lsi4Conv3dShapeC, pad_d), 52);
        assert_eq!(offset_of!(Lsi4Conv3dShapeC, dil_d), 64);
        assert_eq!(offset_of!(Lsi4Conv3dShapeC, padding_mode), 76);

        assert_eq!(compute_recip_u32(0), u32::MAX);
        assert_eq!(compute_recip_u32(1), u32::MAX);
        for d in [1u32, 2, 3, 7, 14, 196, 1024, 65535, u32::MAX] {
            let r = compute_recip_u32(d);
            for n in [0u32, 1, 2, 13, 14, 15, 195, 196, 197, 999_999, u32::MAX] {
                let (q, rem) = if d <= 1 {
                    (if d == 0 { 0 } else { n }, 0)
                } else {
                    let mut q0 = (((n as u64) * (r as u64)) >> 32) as u32;
                    let mut rem0 = n.wrapping_sub(q0.wrapping_mul(d));
                    if rem0 >= d {
                        rem0 -= d;
                        q0 += 1;
                    }
                    (q0, rem0)
                };
                if d > 0 {
                    assert_eq!(q, n / d);
                    assert_eq!(rem, n % d);
                }
            }
        }
    }

    #[test]
    fn test_bf16_two_plane_subfmt32_abi_constants() {
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::dtypes::LSI4_DTYPE_I8;

        assert_eq!(TILE_SUBFMT_BF16_TWO_PLANE_4BIT, 32);
        assert_eq!(BF16_TWO_PLANE_4BIT_TILE_WORDS, 356);
        assert_eq!(BF16_TWO_PLANE_4BIT_TILE_BYTES, 1424);
        assert_eq!(BF16_TWO_PLANE_4BIT_TILE_WORDS * 4, BF16_TWO_PLANE_4BIT_TILE_BYTES);
        assert_eq!(BF16_TWO_PLANE_ACT_SLICE_BLK64_BYTES, 144);
        assert_eq!(BF16_TWO_PLANE_DIRTY_RECORD_BYTES, 16);

        assert!(DisabledDtypesMask::NONE.allows_swizzled_subfmt(TILE_SUBFMT_BF16_TWO_PLANE_4BIT, LSI4_DTYPE_I8));
        assert!(!DisabledDtypesMask::NONE
            .with_flag(DisabledDtypesMask::INT8)
            .allows_swizzled_subfmt(TILE_SUBFMT_BF16_TWO_PLANE_4BIT, LSI4_DTYPE_I8));
        assert!(DisabledDtypesMask::NONE
            .with_flag(DisabledDtypesMask::BF16)
            .allows_swizzled_subfmt(TILE_SUBFMT_BF16_TWO_PLANE_4BIT, LSI4_DTYPE_I8));
        assert!(DisabledDtypesMask::NONE
            .with_flag(DisabledDtypesMask::INT4)
            .allows_swizzled_subfmt(TILE_SUBFMT_BF16_TWO_PLANE_4BIT, LSI4_DTYPE_I8));
    }
}
