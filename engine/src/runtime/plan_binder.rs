// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Multi-backend `Lsi4Runtime` context, telemetry counters, bounded host/device residency caches,
//! and one-time GPU execution-plan binders (`V3HipPlan`, `RawMcHipPlan`, `Lsi4LinearPlan`).
//!
//! Executes at runtime creation and model/layer load time: initializes CPU capability flags and
//! AMD Heterogeneous-Compute Interface for Portability (`HIP`) or Vulkan backends, resolves companion
//! bundles, uploads device-resident weight/directory/Compressed Sparse Row (`CSR`)/envelope tables
//! within bounded Video Random-Access Memory (`VRAM`) budgets, and binds zero-parse `Lsi4LinearPlan`
//! handles using canonical word offsets matching `include/lsi4_gpu_abi.h`.
//!
//! Used by: `crate::runtime::linear_executor`, `crate::runtime::embedding_executor`,
//! `crate::runtime::funnel_executor`, `crate::runtime::moe_executor`, `crate::runtime::model_handle`,
//! `crate::runtime::c_abi_exports`, and re-exported by `crate::runtime`.
//! Calls: `crate::common::{binary_io, disable_flags, dtypes, float_formats, gpu_abi_layout, size_parser}`,
//! `crate::codec`, `crate::backends::{cpu, hip, vulkan}`, and `crate::runtime::pointer_and_aux`.

use crate::backends::cpu::{decode_scale_f64, CpuCaps};
use crate::backends::hip::driver_ffi::HipApi;
use crate::backends::hip::{
    HipBackend, HipBuffer, HipMappedHostBuffer, ResidentWeightGuard, MC_CALL_FAM_DIRECT,
    MC_CALL_FAM_DIRECT_FP32, MC_CALL_FAM_DYADIC, MC_CALL_FAM_DYADIC_FP32, MC_CALL_FAM_SPARSE,
    MC_CALL_FAM_SPARSE_INT8, MC_CALL_FAM_SUB64_COMP, MC_CALL_FAM_SUB64_CSP, MC_CALL_FLAG_RAW_MODE,
};
use crate::backends::vulkan::loader::VkBuffer;
use crate::backends::vulkan::{
    VulkanBackend, VulkanCapturedHostNode, VulkanCommandGraphRing, VulkanComputePipeline,
    VulkanDeviceBuffer, VulkanForeignBufferCache, VulkanImportedDmabuf, VulkanMappedHostBuffer,
};
use crate::codec::descriptor_types::QuantTierV3;
use crate::codec::dyadic_bijections::mixed_s4u4_combine;
use crate::codec::exact_funnel_planes::is_supported_funnel_plane_a_subfmt;
use crate::codec::gpu_execution_metadata::{build_v3_block64_dir_words, pack_v3_block64_meta_word};
use crate::codec::swizzled_matrix_tiles::{
    encode_matrix_bf16_two_plane_4bit, pack_weight_slice_dyadic_crumbs, pack_weight_slice_dyadic_sign_aux,
    pack_weight_slice_wmma_int4_dense_tile, unpack_weight_slice_swmmac_int4_even_odd_dense_row_i8,
    unpack_weight_slice_swmmac_int4_2of4_row_i8, unpack_weight_slice_swmmac_int8_2of4_row_i8,
};
use crate::codec::{
    assemble_v3_payload, csr_patch_record_count, decode_csr_patch_record_f64, decode_bitlock_v3,
    is_split3_plane_b, pack_f32_16_scales, pack_weight_slice_nvfp4_wmma_int8_tile,
    pack_weight_slice_wmma_int8_dense_tile, parse_gpu_exec_meta_from_payload, parse_gpu_exec_meta_slice,
    octave8_delta_exp3_decode_dyadic_int, bf16_sign_mant8_shift4_decode_dyadic_int, visit_dyadic_outliers_in_meta,
    PlaneBuild,
};
use crate::common::binary_io::{read_f32_le, read_u32_le};
use crate::common::disable_flags::{effective_disabled_dtypes_mask, DisabledDtypesMask};
use crate::common::dtypes::{
    dtype_byte_len, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I32, LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_I8,
    LSI4_DTYPE_NF4, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U32, LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_U8,
};
use crate::common::float_formats::sign_extend_i4;
pub(super) use crate::common::gpu_abi_layout::{
    ACT_QUANT_BFP24_PROMOTE_BITS, ACT_QUANT_K16_ANCHOR_BIT, ACT_QUANT_K16_SINGLE_BIT,
    CDNA_ACT_TILE_STRIDE_WORDS, MC_CALL_ACCUMULATE, MC_CALL_COMPACT_MODE, MC_CALL_INLINE_CSR,
    MC_CALL_SPLITK_SHIFT, MC_CALL_WRITE_ROWMAJOR_TYPED,
};
use crate::common::gpu_abi_layout::{
    is_raw_passthrough_payload_bytes, parse_swizzled_tile_plane_header,
    parse_v3_payload_directory_slice, read_swizzled_plane_logical_dims, tile_scale_stride_bytes,
    v3_plane_slice, write_swizzled_plane_logical_dims, BF16_TWO_PLANE_4BIT_TILE_BYTES, Lsi4AuxTensors,
    Lsi4GpuExecMeta, Lsi4RuntimeOpts, RuntimeIntPrecisionTier, SwizzledTilePlaneHeader, TensorRole,
    TensorRuntimeDesc, V3PayloadHeader, V3PlaneEntry, BLK_META_DTYPE_MASK, BLK_META_DTYPE_SHIFT,
    BLK_META_ENC_MASK, BLK_META_H64_BIT, BLK_META_ZERO_SENTINEL, DESC_FLAG_HAS_QZEROS,
    DESC_FLAG_HAS_SCALE, DESC_FLAG_HAS_SIMHASH_FUNNEL, DESC_FLAG_HAS_WEIGHT_SCALE_INV,
    DESC_FLAG_IS_MULTI_CHUNK_PLANES, DESC_FLAG_IS_PASSTHROUGH, DESC_FLAG_STRICT,
    DESC_FLAG_TIED_EMBED_LM_HEAD, DESC_FLAG_USE_24BIT_ACT_LOW, ENC_ASYM_AFFINE_INT4, ENC_BALANCED_DUAL_S4,
    ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ, ENC_BF16_CAST, ENC_BLOCK_CSR_PATCH, ENC_COMPACT_DELTA_INT8, ENC_E2M1_PAIR_SPLIT, ENC_F16_CAST,
    ENC_F32_CAST, ENC_FINE_SLICE_2OF4, ENC_FP8_CAST, ENC_FP8_POS_COMPACT_5B,
    ENC_FP8_POS_COMPACT_6B, ENC_H64_SLICE1_INT4, ENC_INT8_SCALED, ENC_MIXED_S4_U4, ENC_NF4_LUT_Q16,
    ENC_PASSTHROUGH, ENC_SIGN_MASK, ENC_SPARSE_2OF4, ENC_SPLIT3_BF16, ENC_SWIZZLED_INT8,
    ENC_LEGACY_CASCADE_V2_COMPAT, ENC_UNSIGNED_MID_RISER,
    LSI4_BACKEND_AUTO, LSI4_BACKEND_CPU, LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN,
    LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS, LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
    LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP, LSI4_EXEC_META_MC_ALL_SWIZZLED, LSI4_EXEC_META_MC_ANY_ZERO_TILE, LSI4_EXEC_META_MC_NEEDS_H64,
    LSI4_EXEC_META_MC_NEEDS_NAT, LSI4_EXEC_META_MC_NEEDS_X_H64_F32,
    LSI4_EXEC_META_MC_ROW_ERR_NONZERO, LSI4_GPU_EXEC_META_HEADER_BYTES, LSI4_GPU_EXEC_META_MAGIC,
    LSI4_GPU_EXEC_META_VERSION, LSI4_MC_CALL_PLANE_A_DRAFT, LSI4_MC_CALL_TORCH_STAGE_RNE,
    LSI4_MEM_AUTO,
    LSI4_MULTI_CHUNK_MAGIC, LSI4_SCALE_BLOCK2D_INV, LSI4_SCALE_GROUP_WISE, LSI4_SCALE_PER_BLK16,
    LSI4_SCALE_PER_COL, LSI4_SCALE_PER_ROW, LSI4_SCALE_SCALAR, LSI4_SIBLING_TAG_TORCH_STAGE_RNE,
    LSI4_SIBLING_TAG_VALUE_MASK, MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_AUX_OFFSET,
    MC_BUCKET_WORD_ELEM_H64_CFG, MC_BUCKET_WORD_PLANE_OFFSET, MC_BUCKET_WORD_SCALE_OFFSET,
    MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT, MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET,
    MC_PLAN_HEADER_WORDS, MC_STATIC_FLAG_COMP_K16, MC_STATIC_FLAG_GPTQ_K_MAJOR,
    MC_STATIC_FLAG_G_IDX_PER_G16, MC_STATIC_FLAG_HAS_COMPANION, MC_STATIC_FLAG_HAS_H64_CSR,
    MC_STATIC_FLAG_HAS_NAT_CSR, MC_STATIC_FLAG_RAW_MODE, MC_WORD_ACT_PRECISION_CFG,
    MC_WORD_COMPANION_DTYPE_CFG, MC_WORD_GROUP_SIZE_PACKED, MC_WORD_G_IDX_DEV_HI, MC_WORD_G_IDX_DEV_LO,
    MC_WORD_H64_CSR_COL_IDX_HI, MC_WORD_H64_CSR_COL_IDX_LO, MC_WORD_H64_CSR_ROW_OFF_HI,
    MC_WORD_H64_CSR_ROW_OFF_LO, MC_WORD_H64_CSR_VALS_HI, MC_WORD_H64_CSR_VALS_LO,
    MC_WORD_MASTER_LUT_HI, MC_WORD_MASTER_LUT_LO, MC_WORD_NATIVE_DTYPE, MC_WORD_NAT_CSR_COL_IDX_HI,
    MC_WORD_NAT_CSR_COL_IDX_LO, MC_WORD_NAT_CSR_ROW_OFF_HI, MC_WORD_NAT_CSR_ROW_OFF_LO,
    MC_WORD_NAT_CSR_VALS_HI, MC_WORD_NAT_CSR_VALS_LO, MC_WORD_NUM_BUCKETS,
    MC_WORD_PLANES_BYTE_LEN, MC_WORD_QZEROS_DEV_HI, MC_WORD_QZEROS_DEV_LO, MC_WORD_SCALE_COLS,
    MC_WORD_SCALE_DEV_HI, MC_WORD_SCALE_DEV_LO, MC_WORD_STATIC_FLAGS, MC_WORD_TILE_DIR_HI,
    MC_WORD_TILE_DIR_LO, PLANE_FLAG_CSR_PATCH, PLANE_FLAG_GIDX_CANON_SORTED, PLANE_FLAG_H64,
    PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_ID_GPU_EXEC_META,
    PLANE_TIER_BIAS, PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_SIGN_MASK, TILE_DIR_FALLBACK_BLOCK64,
    TILE_SCALE_BF16_16, TILE_SCALE_BF16_PAIR_16, TILE_SCALE_EXP8_16, TILE_SCALE_F32_16,
    TILE_SCALE_F32_AFFINE_16, TILE_SCALE_NONE, TILE_SUBFMT_BF16_SPLIT15_6P6,
    TILE_SUBFMT_BF16_SPLIT8_6P5, TILE_SUBFMT_BF16_TAPERED10, TILE_SUBFMT_BF16_TAPERED9,
    TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT, TILE_SUBFMT_BF16_TWO_PLANE_4BIT,
    TILE_SUBFMT_BF16_8OCT_11BIT,
    TILE_SUBFMT_FP16_8OCT_14BIT, TILE_SUBFMT_FP32_8OCT_27BIT, TILE_SUBFMT_FP8_8OCT_7BIT,
    TILE_SUBFMT_SPARSE_INT4_2OF4, TILE_SUBFMT_ASYM_AFFINE_INT4, TILE_SUBFMT_NVFP4_E2M1_INT8,
    TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE, TILE_SUBFMT_DENSE_INT4_WMMA,
    TILE_SUBFMT_SPARSE_FINE_INT4, TILE_SUBFMT_DUAL_S4U4_INT8,
    TILE_SUBFMT_SPARSE_INT8_2OF4, TILE_SUBFMT_DENSE_INT8,
    TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4, TILE_SUBFMT_DUAL_16B_INT8,
    TILE_SUBFMT_DYADIC_EXPDELTA_INT8, TILE_SUBFMT_HYBRID_12B_INT8_DENSE4,
    TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4, TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8,
    TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4, TILE_SUBFMT_SPLIT3_24B_INT8,
    TILE_SUBFMT_SPLIT4_28B_INT8_INT4, TILE_SUBFMT_SPLIT4_32B_INT8, V3_DESC_BLK_DIR_A_PTR_HI,
    V3_DESC_BLK_DIR_A_PTR_LO, V3_DESC_BLK_DIR_B_PTR_HI, V3_DESC_BLK_DIR_B_PTR_LO,
    V3_DESC_COMPANION_DTYPE_CFG, V3_DESC_CSR_COL_IDX_PTR_HI, V3_DESC_CSR_COL_IDX_PTR_LO, V3_DESC_CSR_FLAG,
    V3_DESC_CSR_ROW_OFF_PTR_HI, V3_DESC_CSR_ROW_OFF_PTR_LO, V3_DESC_CSR_VALS_PTR_HI,
    V3_DESC_CSR_VALS_PTR_LO, V3_DESC_GROUP_SIZE_PACKED, V3_DESC_G_IDX_PTR_HI, V3_DESC_G_IDX_PTR_LO,
    V3_DESC_MC_PLAN_PTR_HI, V3_DESC_MC_PLAN_PTR_LO, V3_DESC_PLANES_BYTE_LEN,
    V3_DESC_PLANE_B_BASE_OFF, V3_DESC_PLANE_B_BYTE_LEN, V3_DESC_PLANE_B_PTR_HI,
    V3_DESC_PLANE_B_PTR_LO, V3_DESC_QZEROS_PTR_HI, V3_DESC_QZEROS_PTR_LO, V3_DESC_SCALE_COLS,
    V3_DESC_SCALE_PTR_HI, V3_DESC_SCALE_PTR_LO, V3_DESC_SIGN_MASK_PTR_HI, V3_DESC_SIGN_MASK_PTR_LO,
    V3_DESC_SIGN_SEED_HI, V3_DESC_SIGN_SEED_LO, V3_DESC_STATIC_FLAGS, V3_DESC_UNI_A_META,
    V3_DESC_UNI_A_OFF, V3_DESC_UNI_A_STRIDE, V3_DESC_UNI_B_META, V3_DESC_UNI_B_OFF,
    V3_DESC_UNI_B_STRIDE, V3_HIP_PLAN_DESC_WORDS, V3_STATIC_FLAG_ANY_H64,
    V3_STATIC_FLAG_HAS_COMPANION, V3_STATIC_FLAG_HAS_PLANE_B, V3_TILE_PLANE_MAGIC,
};
use crate::common::size_parser::detect_mem_max_bytes;
use crate::runtime::pointer_and_aux::{
    classify_aux_ptr_safe_with_vk, classify_ptr_safe_with_vk, detect_vram_max_bytes,
    effective_v3_sign_seed, ensure_process_rlimit_nofile_once, offset_ptr_loc,
    parse_multi_chunk_dir, read_ptr_to_host, read_ptr_to_host_with_vk, slice_aux_for_row_chunk,
    swizzled_subfmt_allowed_under_mask, tier_entry_allowed_under_mask, unpack_indexed_plane_local,
    AuxCompanionHost, CachedBytes, PtrLocation, ResolvedAux, COMP_SCALE_BLOCK2D_INV,
    COMP_SCALE_GROUP_KMAJ, COMP_SCALE_GROUP_ROWMAJ, COMP_SCALE_NONE, COMP_SCALE_PER_BLK16,
    COMP_SCALE_PER_BLK16_ALT4, COMP_SCALE_PER_BLK16_ALT5, COMP_SCALE_PER_ROW,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::{Arc, Mutex};

// ============================================================================
// GPU Activation-View, Tile-Stride, Plan-Descriptor & Call-Flag Constants
// (Mirroring include/lsi4_gpu_abi.h Bit-for-Bit)
// ============================================================================

/// Activation slicer view mask (`0`): omit activation tile view generation.
///
/// Used by: `Lsi4Runtime::exec_mc_single_on_hip` and `Lsi4Runtime::create_linear_plan`.
/// Calls: None (constant).
pub(super) const ACT_VIEW_NONE: u8 = 0;

/// Activation slicer view mask (`1`): emit 8-bit integer (`iu8`) sliced activation limbs (`LSI4_GPU_ACT_VIEW_IU8`).
///
/// Used by: `subfmt_act_views_rdna4`, `raw_mode_act_views_rdna4`, and Matrix-Core plan builders.
/// Calls: None (constant).
pub(super) const ACT_VIEW_IU8: u8 = 1;

/// Activation slicer view mask (`2`): emit 4-bit integer (`iu4`) sliced activation limbs (`LSI4_GPU_ACT_VIEW_IU4`).
///
/// Used by: `subfmt_act_views_rdna4` and `raw_mode_act_views_rdna4`.
/// Calls: None (constant).
pub(super) const ACT_VIEW_IU4: u8 = 2;

/// Activation slicer view mask (`3`): emit both 8-bit (`iu8`) and 4-bit (`iu4`) sliced activation limbs (`LSI4_GPU_ACT_VIEW_BOTH`).
///
/// Used by: `subfmt_act_views_rdna4` and `Lsi4Runtime::exec_mc_single_on_hip`.
/// Calls: None (constant).
pub(super) const ACT_VIEW_BOTH: u8 = 3;

/// Number of `u32` words (`112`, `448` bytes) per AMD RDNA 4 Wave32 sliced activation tile record
/// (`include/lsi4_gpu_abi.h::LSI4_GPU_RDNA4_ACT_TILE_STRIDE`).
///
/// Used by: `Lsi4Runtime::exec_mc_single_on_hip`, `Lsi4Runtime::try_exec_matrix_core_hip`, and
/// `Lsi4Runtime::exec_linear_plan`.
/// Calls: None (constant).
pub(super) const RDNA4_ACT_TILE_STRIDE_WORDS: usize = 112;

const _: () = {
    assert!(V3_DESC_PLANE_B_BASE_OFF + 1 == V3_HIP_PLAN_DESC_WORDS);
};

/// Instinct CDNA `.hsaco` compatibility flag (`true` as of `Phase 3C.4`: both `gfx942`/`gfx950`
/// Wave64 and `gfx1201`/`gfx1200` Wave32 `.hsaco` modules natively execute `subfmt 20`, `subfmt 21`,
/// `TILE_SCALE_EXP8_16`, and `[16 x 64]` zero-padded boundary tiles in-place).
pub(crate) const HSACO_SUPPORTS_SUBFMT_20_21_CDNA: bool = true;

/// Return `true` when `hip`'s loaded `.hsaco` natively executes `subfmt 20`, `subfmt 21`,
/// `TILE_SCALE_EXP8_16`, and `[16 x 64]` zero-padded boundary tiles without load-time transcoding.
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan_inner` and `Lsi4Runtime::try_bind_v3_hip_plan_from_exec_meta`.
/// Calls: `HipBackend::is_rdna4`.
#[inline]
pub(crate) fn hsaco_supports_subfmt_20_21(hip: &HipBackend) -> bool {
    hip.is_rdna4() || HSACO_SUPPORTS_SUBFMT_20_21_CDNA
}

/// RDNA 4 `.hsaco` support flag for `Preliminary #1` (`subfmt 22..=25`) and `HAS_FLAT_OUTLIERS`
/// (`false` during `Phase 5.1/5.2`, flipped `true` in `Phase 5.3` once `gfx1201` `.hsaco` is rebuilt).
pub(crate) const HSACO_SUPPORTS_OCTAVE8_RDNA4: bool = true;

/// Return `true` when `hip`'s loaded `.hsaco` natively executes `Preliminary #1` (`subfmt 22..=25`)
/// and flat dyadic outlier words without load-time compat transcoding.
#[inline]
pub(crate) fn hsaco_supports_octave8_22_25(hip: &HipBackend) -> bool {
    hip.is_rdna4() && HSACO_SUPPORTS_OCTAVE8_RDNA4
}

/// Return `true` when locked RDNA 4 / CDNA `MC_CALL_FAM_SUB64_{COMP,CSP}` kernels natively execute
/// `(subfmt, elem_dtype)` under sub-64/grouped/block2d companion scaling (`sub64_comp == true`).
///
/// Used by: `transcode_v3_payload_bf16_compat`, `Lsi4Runtime::try_get_or_build_v3_hip_plan_inner`,
/// and `Lsi4Runtime::try_bind_v3_hip_plan_from_exec_meta`.
/// Calls: None.
#[inline]
fn hip_supports_sub64_comp_bucket(subfmt: u8, elem_dtype: u8, comp_k16: bool) -> bool {
    match subfmt {
        0 => true,
        TILE_SUBFMT_SPARSE_INT4_2OF4 => elem_dtype == LSI4_DTYPE_NVFP4 && comp_k16,
        TILE_SUBFMT_DENSE_INT4_WMMA
        | TILE_SUBFMT_DENSE_INT8
        | TILE_SUBFMT_NVFP4_E2M1_INT8
        | TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4
        | TILE_SUBFMT_HYBRID_12B_INT8_DENSE4
        | TILE_SUBFMT_DUAL_16B_INT8
        | TILE_SUBFMT_SPLIT3_24B_INT8
        | TILE_SUBFMT_SPLIT4_28B_INT8_INT4
        | TILE_SUBFMT_SPLIT4_32B_INT8
        | TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
        | TILE_SUBFMT_FP8_8OCT_7BIT => true,
        _ => false,
    }
}

/// Return `true` when `subfmt` (`0..=15`, `17`, `20`, `25`) is unpacked directly by the shared
/// Vulkan integer tile helper `gpu_vulkan/common/swizzled_tile_unpack.glsl` (`gemv_prequant_vdot`,
/// `gemm_direct_int_coop`, `moe_int_coop`, `moe_int_dot`).
///
/// Used by: `Lsi4Runtime::parse_vulkan_v3_proj_meta` (`Core Rule 2`).
/// Calls: None.
#[inline]
pub(crate) const fn is_vulkan_swiz_int_unpack_subfmt(subfmt: u8) -> bool {
    matches!(subfmt, 0..=15 | 17 | 20 | 25)
}

/// Return `true` when `subfmt` (`1..=7`) is supported as a swizzled `Plane-B` `ExactFunnel` `Plane-A`
/// tile format by `gpu_vulkan/funnel/{funnel_pass1_dot_coop,funnel_pass3_exact}.comp`.
///
/// Used by: `Lsi4Runtime::{query_v3_plane_b_split, try_build_vulkan_funnel_plan_split}` (`Core Rule 2`).
/// Calls: `is_supported_funnel_plane_a_subfmt`.
#[inline]
pub(crate) const fn is_vulkan_funnel_plane_a_subfmt(subfmt: u8) -> bool {
    is_supported_funnel_plane_a_subfmt(subfmt) || subfmt == TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE
}

/// Vulkan-extended `mc_plan` header word indices (`0..=16`, unused on Vulkan pointer-free descriptors),
/// matching `gpu_vulkan/common/swizzled_tile_unpack.glsl::LSI4_VK_MC_WORD_*` bit-for-bit.
const VK_MC_WORD_BLK_DIR_A_OFF: usize = 0;
const VK_MC_WORD_UNI_A_OFF: usize = 1;
const VK_MC_WORD_UNI_A_META: usize = 2;
const VK_MC_WORD_UNI_A_STRIDE: usize = 3;
const VK_MC_WORD_BLK_DIR_B_OFF: usize = 4;
const VK_MC_WORD_UNI_B_OFF: usize = 5;
const VK_MC_WORD_UNI_B_META: usize = 6;
const VK_MC_WORD_UNI_B_STRIDE: usize = 7;
const VK_MC_WORD_PLANE_B_BASE: usize = 8;
const VK_MC_WORD_PLANE_B_LEN: usize = 9;
const VK_MC_WORD_SIGN_SEED_LO: usize = 10;
const VK_MC_WORD_SIGN_SEED_HI: usize = 11;
const VK_MC_WORD_SIGN_MASK_OFF: usize = 12;
const VK_MC_WORD_H64_CSR_ROW_OFF: usize = 14;
const VK_MC_WORD_H64_CSR_COL_IDX_OFF: usize = 15;
const VK_MC_WORD_H64_CSR_VALS_OFF: usize = 16;

/// Vulkan-extended `MC_WORD_STATIC_FLAGS` bits `[20:16]`, matching
/// `gpu_vulkan/common/swizzled_tile_unpack.glsl::LSI4_VK_MC_FLAG_*`.
const VK_MC_FLAG_HAS_BLK64_A: u32 = 1u32 << 16;
const VK_MC_FLAG_HAS_PLANE_B: u32 = 1u32 << 17;
const VK_MC_FLAG_HAS_SIGN_MASK: u32 = 1u32 << 18;
const VK_MC_FLAG_ANY_H64: u32 = 1u32 << 19;
const VK_MC_FLAG_PLANE_B_SPLIT: u32 = 1u32 << 20;
const VK_MC_FLAG_GIDX_HAS_PERM_K: u32 = 1u32 << 21;

/// Sort `0..k` deterministically by `(g_idx[col], col)` and return `(g16, order)` when every
/// `16`-column block of the sorted order shares a uniform group index.
///
/// Used by: `try_get_or_build_v3_hip_plan_impl`, `try_bind_v3_hip_plan_from_exec_meta`, and
/// `parse_vulkan_v3_proj_meta_ex` (`Core Rule 2`).
fn derive_canon_gidx_g16_and_perm(gb: &[u8], k: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    if k < 16 || (k % 16) != 0 || gb.len() < k * 4 {
        return None;
    }
    let mut order: Vec<u32> = (0..(k as u32)).collect();
    order.sort_by_key(|&c| (read_u32_le(gb, c as usize), c));
    let mut g16 = Vec::with_capacity(k / 16);
    for b16 in 0..(k / 16) {
        let g0 = read_u32_le(gb, order[b16 * 16] as usize);
        if (1..16).any(|j| read_u32_le(gb, order[b16 * 16 + j] as usize) != g0) {
            return None;
        }
        g16.push(g0);
    }
    Some((g16, order))
}

/// Return `true` when `enc` is one of the 20 `block_size == 64` `Plane-A` encodings decoded
/// natively in-place on GPU by `gpu_vulkan/common/block64_plane_unpack.glsl`.
///
/// Used by: `Lsi4Runtime::parse_vulkan_v3_proj_meta_ex` (`Core Rule 2`).
/// Calls: None.
#[inline]
const fn is_vulkan_block64_a_enc(enc: u8) -> bool {
    matches!(
        enc,
        ENC_MIXED_S4_U4
            | ENC_BALANCED_DUAL_S4
            | ENC_UNSIGNED_MID_RISER
            | ENC_ASYM_AFFINE_INT4
            | ENC_E2M1_PAIR_SPLIT
            | ENC_NF4_LUT_Q16
            | ENC_FP8_POS_COMPACT_5B
            | ENC_FP8_POS_COMPACT_6B
            | ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ
            | ENC_SPARSE_2OF4
            | ENC_SPLIT3_BF16
            | ENC_COMPACT_DELTA_INT8
            | ENC_FINE_SLICE_2OF4
            | ENC_PASSTHROUGH
            | ENC_H64_SLICE1_INT4
            | ENC_INT8_SCALED
            | ENC_FP8_CAST
            | ENC_BF16_CAST
            | ENC_F16_CAST
            | ENC_F32_CAST
    )
}

/// Build either a uniform `(uni_off, uni_meta, uni_stride)` descriptor (`0` bytes read from VRAM)
/// or a `[offset_u32, meta_u32]` (`2 * total_b64` words) `block64` directory table while reading
/// strictly compact `[count, fixed_stride, idx_ids, optional_offsets]` index prefixes (`0` bulk
/// block body D2H downloads on `PtrLocation::HipDevice`).
///
/// Used by: `Lsi4Runtime::parse_vulkan_v3_proj_meta_ex` (`Core Rule 1` & `Core Rule 2`).
/// Calls: `pack_v3_block64_meta_word`, `read_u32_le`.
fn build_vulkan_v3_block64_dir_zero_d2h(
    plane_entries: &[V3PlaneEntry],
    total_b64: usize,
    exec_meta_dir_words: Option<Vec<u32>>,
    read_slice: &dyn Fn(usize, usize) -> Result<Vec<u8>, String>,
) -> Result<(Option<Vec<u32>>, u32, u32, u32), String> {
    if plane_entries.is_empty() {
        return Ok((None, 0, BLK_META_ZERO_SENTINEL, 0));
    }
    if plane_entries.len() == 1 && (plane_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
    {
        let e = plane_entries[0];
        let stride = e.byte_len_u32 / (total_b64.max(1) as u32);
        return Ok((None, e.offset_u32, pack_v3_block64_meta_word(&e), stride));
    }
    if let Some(dir) = exec_meta_dir_words {
        if dir.len() == total_b64 * 2 {
            return Ok((Some(dir), 0, BLK_META_ZERO_SENTINEL, 0));
        }
    }
    let mut dir = vec![0u32; total_b64 * 2];
    for b in 0..total_b64 {
        dir[b * 2 + 1] = BLK_META_ZERO_SENTINEL;
    }
    for &fe in plane_entries {
        let bmeta = pack_v3_block64_meta_word(&fe);
        if (fe.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0 {
            let stride = fe.byte_len_u32 / (total_b64.max(1) as u32);
            for blk_id in 0..total_b64 {
                dir[blk_id * 2] = fe.offset_u32 + (blk_id as u32) * stride;
                dir[blk_id * 2 + 1] = bmeta;
            }
        } else {
            let plen = fe.byte_len_u32 as usize;
            if plen < 8 {
                return Err("truncated V3 indexed plane header".to_string());
            }
            let base_off = fe.offset_u32 as usize;
            let hdr8 = read_slice(base_off, 8)?;
            let count = read_u32_le(&hdr8, 0) as usize;
            let fixed_stride = read_u32_le(&hdr8, 1) as usize;
            let idx_bytes_end = 8usize
                .checked_add(count.checked_mul(4).ok_or("indexed count overflow")?)
                .ok_or("indexed header overflow")?;
            let idx_padded_end = (idx_bytes_end + 7) & !7;
            if idx_padded_end > plen {
                return Err("truncated V3 indexed block ids".to_string());
            }
            if fixed_stride > 0 {
                let bodies_need = idx_padded_end
                    .checked_add(
                        count
                            .checked_mul(fixed_stride)
                            .ok_or("fixed_stride overflow")?,
                    )
                    .ok_or("fixed_stride body overflow")?;
                if bodies_need > plen {
                    return Err("truncated fixed-stride V3 indexed bodies".to_string());
                }
                let prefix = read_slice(base_off, idx_padded_end)?;
                let bodies_base = fe.offset_u32 + (idx_padded_end as u32);
                for i in 0..count {
                    let blk_id = read_u32_le(&prefix[8..], i) as usize;
                    if blk_id < total_b64 {
                        dir[blk_id * 2] = bodies_base + (i * fixed_stride) as u32;
                        dir[blk_id * 2 + 1] = bmeta;
                    }
                }
            } else {
                let off_bytes = (count + 1)
                    .checked_mul(4)
                    .ok_or("variable offsets overflow")?;
                let off_padded_end = (idx_padded_end
                    .checked_add(off_bytes)
                    .ok_or("variable header overflow")?
                    + 7)
                    & !7;
                if off_padded_end > plen {
                    return Err("truncated V3 variable offsets".to_string());
                }
                let prefix = read_slice(base_off, off_padded_end)?;
                let bodies_base = fe.offset_u32 + (off_padded_end as u32);
                let offs_slice = &prefix[idx_padded_end..idx_padded_end + off_bytes];
                for i in 0..count {
                    let blk_id = read_u32_le(&prefix[8..], i) as usize;
                    let rel = read_u32_le(offs_slice, i);
                    if blk_id < total_b64 {
                        dir[blk_id * 2] = bodies_base + rel;
                        dir[blk_id * 2 + 1] = bmeta;
                    }
                }
            }
        }
    }
    Ok((Some(dir), 0, BLK_META_ZERO_SENTINEL, 0))
}

/// Construct the exact IEEE-754 binary32 (`f32`) bit pattern for `0.0` (`e_top == 0`) or `2^(e_top - exp_bias)`
/// (`-149 <= e_top - exp_bias <= 127`) using pure integer shifts (`0` floating-point instructions).
///
/// Mathematical exactness: Every normal (`-126..=127`) and subnormal (`-149..=-127`) binary32 power of two
/// has an exact single-bit representation (`((unbiased + 127) << 23)` or `1u32 << (unbiased + 149)`),
/// covering the full `BF16` (`e_top in 1..=254`, `exp_bias in {141, 148}` -> `-147..=113`) and `F16`
/// (`e_top in 1..=30`, `exp_bias = 29` -> `-28..=1`) ranges without rounding.
///
/// Used by: `transcode_v3_payload_bf16_compat`.
/// Calls: None.
#[inline]
fn exp8_16_to_f32_bits_exact(e_top: u8, exp_bias: i32) -> u32 {
    if e_top == 0 {
        return 0u32;
    }
    let unbiased = (e_top as i32) - exp_bias;
    if (-126..=127).contains(&unbiased) {
        ((unbiased + 127) as u32) << 23
    } else if (-149..=-127).contains(&unbiased) {
        1u32 << ((unbiased + 149) as u32)
    } else {
        0u32
    }
}

/// Pure-integer load-time compatibility transcoder converting `subfmt 20` (`TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4`),
/// `subfmt 21` (`TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4`), and `TILE_SCALE_EXP8_16` swizzled planes into
/// `subfmt 12` (`TILE_SUBFMT_DUAL_16B_INT8`) / `subfmt 16` (`TILE_SUBFMT_DYADIC_EXPDELTA_INT8`, `weight_slice_count = 6`)
/// / `subfmt 13` (`TILE_SUBFMT_SPLIT3_24B_INT8`, `weight_slice_count = 12`) with `TILE_SCALE_F32_16` scales while
/// `!HSACO_SUPPORTS_SUBFMT_20_21`.
///
/// Mathematical exactness:
/// - `subfmt 20 -> subfmt 12`: `va[0..1024]` (`q_hi8`) copies verbatim, while `u_mid4` (`va[1024..1536]`)
///   and 2-of-4 `u_lo4` (`va[1536..1792]` + `aux[0..128]`) merge via `(u_mid4 << 4) | u_lo4` into
///   `lo8` (`weight_slice_12[1024..2048]`), preserving `Q_16 = (q_hi8 << 8) | lo8` bit-for-bit.
/// - `subfmt 21 -> subfmt 16` (`weight_slice_count = 6`) when every active row has normal `f32` scale (`e_top >= 22`)
///   and normal `BF16` shifts (`sh_nib <= e_top`), reconstructing `code12 = (sign << 11) | (exp_delta_plus1 << 7) | mant`
///   bit-for-bit; otherwise (`1 <= e_top <= 21` or IEEE-754 `BF16` subnormals `sh_nib == e_top + 1`),
///   transcodes in pure integer arithmetic via `bf16_sign_mant8_shift4_decode_dyadic_int` into `3 x iu8` (`subfmt 13`).
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan_inner`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `parse_swizzled_tile_plane_header`,
/// `pack_weight_slice_wmma_int8_dense_tile`, `exp8_16_to_f32_bits_exact`, `bf16_sign_mant8_shift4_decode_dyadic_int`,
/// and `build_v3_payload_from_planes`.
/// Repack separated-mantissa two-plane `BF16` buckets (`subfmt 26` -> `subfmt 21`, `1,552 B/tile`;
/// `subfmt 27` -> `subfmt 22`, `1,424 B/tile`) **in place** inside `planes` (`0` payload byte-length
/// change, `0` extra VRAM on `PtrLocation::HipDevice` in-place upload) so write-locked RDNA 4 HIP
/// kernels execute native `VOP3P` `subfmt 21`/`22` directly.
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan_impl`.
/// Calls: `parse_v3_payload_directory_slice`, `parse_swizzled_tile_plane_header`,
/// `pack_weight_slice_wmma_int8_dense_tile`, `pack_weight_slice_dyadic_nibbles`, `pack_weight_slice_dyadic_crumbs`,
/// `pack_weight_slice_dyadic_sign_aux`, `crate::common::checksum::crc32c`.
/// Fast read-only probe checking whether a V3 payload contains any separated-mantissa `BF16`
/// bucket (`subfmt 26` or `27`) requiring in-place repack for write-locked RDNA 4 HIP kernels.
fn payload_has_bf16_split_subfmt(planes: &[u8]) -> bool {
    let Ok((_, ents)) = parse_v3_payload_directory_slice(planes) else {
        return false;
    };
    for e in ents {
        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
            || (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
            || (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
            || e.tier_id == 0
            || e.tier_id >= 0x80
        {
            continue;
        }
        let s = e.offset_u32 as usize;
        let end = s.saturating_add(e.byte_len_u32 as usize);
        if end > planes.len() {
            continue;
        }
        if let Ok(shdr) = parse_swizzled_tile_plane_header(&planes[s..end]) {
            if matches!(
                shdr.subfmt,
                TILE_SUBFMT_BF16_SPLIT15_6P6 | TILE_SUBFMT_BF16_SPLIT8_6P5
            ) {
                return true;
            }
        }
    }
    false
}

fn repack_bf16_split_payload_to_21_22_in_place(planes: &mut [u8]) -> Result<bool, String> {
    let entries: Vec<V3PlaneEntry> = {
        let Ok((_, ents)) = parse_v3_payload_directory_slice(planes) else {
            return Ok(false);
        };
        ents.to_vec()
    };
    let mut updates: Vec<(usize, u32, u32)> = Vec::new();
    let mut swiz_bkt_idx = 0usize;
    for e in &entries {
        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
            || (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
            || (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
            || e.tier_id == 0
            || e.tier_id >= 0x80
        {
            continue;
        }
        if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0 {
            continue;
        }
        let bkt_i = swiz_bkt_idx;
        swiz_bkt_idx += 1;
        let off = e.offset_u32 as usize;
        let len = e.byte_len_u32 as usize;
        if off.saturating_add(len) > planes.len() || len < 32 {
            continue;
        }
        let shdr = parse_swizzled_tile_plane_header(&planes[off..off + len])?;
        if shdr.scale_fmt != TILE_SCALE_EXP8_16 {
            continue;
        }
        let tcount = shdr.tile_count as usize;
        let weight_slice_off = shdr.weight_slice_offset as usize;
        let aux_off = shdr.aux_offset as usize;
        let sc_off = shdr.scale_offset as usize;
        if shdr.subfmt == TILE_SUBFMT_BF16_SPLIT15_6P6 {
            if shdr.weight_slice_count != 4
                || shdr.aux_stride_64 != 8
                || aux_off != weight_slice_off + tcount * 1024
                || sc_off != aux_off + tcount * 512
                || sc_off > len
            {
                return Err("invalid subfmt 26 layout in HIP in-place repack".to_string());
            }
            let pslice = &mut planes[off..off + len];
            let mut new_va = Vec::with_capacity(tcount * 1536);
            for t in 0..tcount {
                let weight_slice_src = &pslice[weight_slice_off + t * 1024..weight_slice_off + (t + 1) * 1024];
                let aux_src = &pslice[aux_off + t * 512..aux_off + (t + 1) * 512];
                let mut sm_byte = [[0u8; 64]; 16];
                for g in 0..4usize {
                    let g_pair = g >> 1;
                    let sub = g & 1;
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane = (half << 4) | r;
                            let base_j = g * 16 + half * 8;
                            let noff = g_pair * 256 + lane * 8 + sub * 4;
                            let nw_hi =
                                u32::from_le_bytes(weight_slice_src[512 + noff..512 + noff + 4].try_into().unwrap());
                            let nw_lo =
                                u32::from_le_bytes(aux_src[noff..noff + 4].try_into().unwrap());
                            for jb in 0..8usize {
                                let sm_hi4 = ((nw_hi >> (jb * 4)) & 0xF) as u8;
                                let m_lo4 = ((nw_lo >> (jb * 4)) & 0xF) as u8;
                                sm_byte[r][base_j + jb] = (sm_hi4 << 4) | m_lo4;
                            }
                        }
                    }
                }
                new_va.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&sm_byte));
                // `sh_nib` `512 B` in `weight_slice_src[0..512]` is already in exact `pack_weight_slice_dyadic_nibbles` layout!
                new_va.extend_from_slice(&weight_slice_src[0..512]);
            }
            pslice[weight_slice_off..sc_off].copy_from_slice(&new_va);
            let mut new_hdr = shdr;
            new_hdr.subfmt = TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4;
            new_hdr.weight_slice_count = 6;
            new_hdr.aux_stride_64 = 0;
            new_hdr.aux_offset = sc_off as u32;
            pslice[0..size_of::<SwizzledTilePlaneHeader>()]
                .copy_from_slice(bytemuck::bytes_of(&new_hdr));
            let new_cfg4 = (new_hdr.subfmt as u32)
                | ((new_hdr.scale_fmt as u32) << 8)
                | ((new_hdr.weight_slice_count as u32) << 16)
                | ((new_hdr.aux_stride_64 as u32) << 24);
            updates.push((bkt_i, new_cfg4, new_hdr.aux_offset));
        } else if shdr.subfmt == TILE_SUBFMT_BF16_SPLIT8_6P5 {
            if shdr.weight_slice_count != 3
                || shdr.aux_stride_64 != 10
                || aux_off != weight_slice_off + tcount * 768
                || sc_off != aux_off + tcount * 640
                || sc_off > len
            {
                return Err("invalid subfmt 27 layout in HIP in-place repack".to_string());
            }
            let pslice = &mut planes[off..off + len];
            let mut new_va = Vec::with_capacity(tcount * 1280);
            let mut new_aux = Vec::with_capacity(tcount * 128);
            for t in 0..tcount {
                let weight_slice_src = &pslice[weight_slice_off + t * 768..weight_slice_off + (t + 1) * 768];
                let aux_src = &pslice[aux_off + t * 640..aux_off + (t + 1) * 640];
                let mut sm8 = [[0u8; 64]; 16];
                let mut de_lo2 = [[0u8; 64]; 16];
                let mut de_hi1 = [[0u8; 64]; 16];
                for g in 0..4usize {
                    let g_pair = g >> 1;
                    let sub = g & 1;
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane = (half << 4) | r;
                            let base_j = g * 16 + half * 8;
                            let noff = g_pair * 256 + lane * 8 + sub * 4;
                            let coff = 512 + lane * 8 + g_pair * 4;
                            let nw_sde =
                                u32::from_le_bytes(weight_slice_src[noff..noff + 4].try_into().unwrap());
                            let cw_mh =
                                u32::from_le_bytes(weight_slice_src[coff..coff + 4].try_into().unwrap());
                            let nw_lo =
                                u32::from_le_bytes(aux_src[noff..noff + 4].try_into().unwrap());
                            let b4w = u32::from_le_bytes(
                                aux_src[512 + lane * 4..512 + lane * 4 + 4]
                                    .try_into()
                                    .unwrap(),
                            );
                            for jb in 0..8usize {
                                let sde4 = ((nw_sde >> (jb * 4)) & 0xF) as u8;
                                let sign = (sde4 >> 3) & 1;
                                let de3 = sde4 & 0x7;
                                let m_hi2 = ((cw_mh >> (sub * 16 + jb * 2)) & 0x3) as u8;
                                let m_lo4 = ((nw_lo >> (jb * 4)) & 0xF) as u8;
                                let m_b4 = ((b4w >> (g * 8 + jb)) & 1) as u8;
                                let mant = (m_hi2 << 5) | (m_b4 << 4) | m_lo4;
                                let j = base_j + jb;
                                sm8[r][j] = (sign << 7) | mant;
                                de_lo2[r][j] = de3 & 0x3;
                                de_hi1[r][j] = (de3 >> 2) & 0x1;
                            }
                        }
                    }
                }
                new_va.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&sm8));
                new_va.extend_from_slice(&pack_weight_slice_dyadic_crumbs(&de_lo2));
                new_aux.extend_from_slice(&pack_weight_slice_dyadic_sign_aux(&de_hi1));
            }
            let new_aux_off = weight_slice_off + tcount * 1280;
            pslice[weight_slice_off..new_aux_off].copy_from_slice(&new_va);
            pslice[new_aux_off..sc_off].copy_from_slice(&new_aux);
            let mut new_hdr = shdr;
            new_hdr.subfmt = TILE_SUBFMT_BF16_8OCT_11BIT;
            new_hdr.weight_slice_count = 5;
            new_hdr.aux_stride_64 = 2;
            new_hdr.aux_offset = new_aux_off as u32;
            pslice[0..size_of::<SwizzledTilePlaneHeader>()]
                .copy_from_slice(bytemuck::bytes_of(&new_hdr));
            let new_cfg4 = (new_hdr.subfmt as u32)
                | ((new_hdr.scale_fmt as u32) << 8)
                | ((new_hdr.weight_slice_count as u32) << 16)
                | ((new_hdr.aux_stride_64 as u32) << 24);
            updates.push((bkt_i, new_cfg4, new_hdr.aux_offset));
        }
    }
    if updates.is_empty() {
        return Ok(false);
    }
    if let Some(meta_ent) = entries.iter().find(|e| e.tier_id == PLANE_ID_GPU_EXEC_META) {
        let m_off = meta_ent.offset_u32 as usize;
        let m_len = meta_ent.byte_len_u32 as usize;
        if m_off.saturating_add(m_len) <= planes.len() && m_len >= 256 {
            let mslice = &mut planes[m_off..m_off + m_len];
            let mut meta: Lsi4GpuExecMeta = bytemuck::pod_read_unaligned(&mslice[..256]);
            let tot = meta.total_meta_bytes_u32 as usize;
            let nb = meta.mc_num_buckets_u32 as usize;
            let boff = meta.mc_buckets_off_u32 as usize;
            if tot >= 256 && tot <= mslice.len() && boff + nb * MC_BUCKET_STRIDE_WORDS * 4 <= tot {
                for &(bkt_i, new_cfg4, new_aux_off) in &updates {
                    if bkt_i < nb {
                        let base = boff + bkt_i * MC_BUCKET_STRIDE_WORDS * 4;
                        let cfg_off = base + MC_BUCKET_WORD_SUBFMT_CFG * 4;
                        let aux_off_pos = base + MC_BUCKET_WORD_AUX_OFFSET * 4;
                        mslice[cfg_off..cfg_off + 4].copy_from_slice(&new_cfg4.to_le_bytes());
                        mslice[aux_off_pos..aux_off_pos + 4]
                            .copy_from_slice(&new_aux_off.to_le_bytes());
                    }
                }
                meta.crc32c_u32 = crate::common::checksum::crc32c(&mslice[256..tot]);
                mslice[..256].copy_from_slice(bytemuck::bytes_of(&meta));
            }
        }
    }
    Ok(true)
}

fn transcode_v3_payload_bf16_compat(
    planes: &[u8],
    native_dtype: u8,
    supports_native_20_21: bool,
    supports_octave8_22_25: bool,
    sub64_comp_hip: bool,
    comp_k16_hip: bool,
) -> Result<Option<Vec<u8>>, String> {
    let is_octave8_subfmt = |sf: u8| {
        matches!(
            sf,
            TILE_SUBFMT_BF16_8OCT_11BIT
                | TILE_SUBFMT_FP16_8OCT_14BIT
                | TILE_SUBFMT_FP32_8OCT_27BIT
                | TILE_SUBFMT_FP8_8OCT_7BIT
        )
    };
    let is_vulkan_split_bf16 = |sf: u8| (26..=32).contains(&sf);
    let is_legacy_20_21 = |sf: u8, scf: u8| {
        !is_vulkan_split_bf16(sf)
            && (sf == TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
                || sf == TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
                || (scf == TILE_SCALE_EXP8_16 && !is_octave8_subfmt(sf)))
    };
    let (hdr, entries) = parse_v3_payload_directory_slice(planes)?;
    let mut any_transcode = false;
    for e in entries {
        if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
            let pslice = v3_plane_slice(planes, e)?;
            let shdr = parse_swizzled_tile_plane_header(pslice)?;
            if is_vulkan_split_bf16(shdr.subfmt)
                || (!supports_native_20_21 && is_legacy_20_21(shdr.subfmt, shdr.scale_fmt))
                || (!supports_octave8_22_25 && is_octave8_subfmt(shdr.subfmt))
                || (sub64_comp_hip
                    && !hip_supports_sub64_comp_bucket(shdr.subfmt, e.elem_dtype, comp_k16_hip))
            {
                any_transcode = true;
                break;
            }
        }
    }
    if !any_transcode {
        return Ok(None);
    }

    let mut out_planes: Vec<PlaneBuild> = Vec::with_capacity(entries.len());
    for e in entries {
        if e.tier_id == PLANE_ID_GPU_EXEC_META {
            continue;
        }
        let pslice = v3_plane_slice(planes, e)?;
        if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0 {
            out_planes.push(PlaneBuild {
                tier_id: e.tier_id,
                plane_flags: e.plane_flags,
                elem_dtype: e.elem_dtype,
                encoding: e.encoding,
                elem_count: e.elem_count,
                data: pslice.to_vec(),
            });
            continue;
        }
        let shdr = parse_swizzled_tile_plane_header(pslice)?;
        let need_vk_split = is_vulkan_split_bf16(shdr.subfmt);
        let need_20_21 = !supports_native_20_21 && is_legacy_20_21(shdr.subfmt, shdr.scale_fmt);
        let need_octave8 = !supports_octave8_22_25 && is_octave8_subfmt(shdr.subfmt);
        let need_sub64 = sub64_comp_hip
            && !hip_supports_sub64_comp_bucket(shdr.subfmt, e.elem_dtype, comp_k16_hip);
        if !need_vk_split && !need_20_21 && !need_octave8 && !need_sub64 {
            out_planes.push(PlaneBuild {
                tier_id: e.tier_id,
                plane_flags: e.plane_flags,
                elem_dtype: e.elem_dtype,
                encoding: e.encoding,
                elem_count: e.elem_count,
                data: pslice.to_vec(),
            });
            continue;
        }

        let tcount = shdr.tile_count as usize;
        let indexed = shdr.idx_offset != 0;
        let idx_bytes: &[u8] = if indexed {
            let ioff = shdr.idx_offset as usize;
            let iend = ioff
                .checked_add(tcount.checked_mul(4).ok_or("swizzled idx overflow")?)
                .ok_or("swizzled idx end overflow")?;
            if iend > pslice.len() {
                return Err("swizzled compat transcode idx out of bounds".to_string());
            }
            &pslice[ioff..iend]
        } else {
            &[]
        };

        if shdr.subfmt == TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4 {
            if shdr.weight_slice_count != 7 || shdr.aux_stride_64 < 2 {
                return Err("invalid subfmt 20 header in compat transcode".to_string());
            }
            let exp_bias = if native_dtype == LSI4_DTYPE_F16 {
                29
            } else {
                141
            };
            let new_weight_slice_count = 8u8;
            let weight_slice_offset = 256usize;
            let weight_slice_len = tcount * (new_weight_slice_count as usize) * 256;
            let aux_offset = weight_slice_offset + weight_slice_len;
            let scale_offset = aux_offset;
            let scale_len = tcount * 64;
            let new_idx_offset = if indexed { scale_offset + scale_len } else { 0 };
            let total_len = if indexed {
                new_idx_offset + tcount * 4
            } else {
                scale_offset + scale_len
            };

            let new_hdr = SwizzledTilePlaneHeader {
                magic: V3_TILE_PLANE_MAGIC,
                subfmt: TILE_SUBFMT_DUAL_16B_INT8,
                scale_fmt: TILE_SCALE_F32_16,
                weight_slice_count: new_weight_slice_count,
                aux_stride_64: 0,
                tile_count: shdr.tile_count,
                blocks_per_row: shdr.blocks_per_row,
                weight_slice_offset: weight_slice_offset as u32,
                scale_offset: scale_offset as u32,
                aux_offset: aux_offset as u32,
                idx_offset: new_idx_offset as u32,
            };
            let mut pdata = Vec::with_capacity(total_len);
            pdata.extend_from_slice(bytemuck::bytes_of(&new_hdr));
            pdata.resize(weight_slice_offset, 0u8);
            if pslice.len() >= 44 && pdata.len() >= 44 {
                pdata[32..44].copy_from_slice(&pslice[32..44]);
            }

            let src_aux_stride = (shdr.aux_stride_64 as usize) * 64;
            let src_sc_stride = if shdr.scale_fmt == TILE_SCALE_EXP8_16 {
                16usize
            } else {
                64usize
            };

            for t in 0..tcount {
                let weight_slices = (shdr.weight_slice_offset as usize) + t * 1792;
                let weight_slice_src = &pslice[weight_slices..weight_slices + 1792];
                let aux_s = (shdr.aux_offset as usize) + t * src_aux_stride;
                let aux_src = &pslice[aux_s..aux_s + src_aux_stride];

                let mut lo8 = [[0u8; 64]; 16];
                for s in 0..2usize {
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane = (half << 4) | r;
                            let base_j = s * 32 + half * 16;
                            for b in 0..8usize {
                                let mb = weight_slice_src[1024 + s * 256 + lane * 8 + b];
                                lo8[r][base_j + 2 * b] = (mb & 0xF) << 4;
                                lo8[r][base_j + 2 * b + 1] = (mb >> 4) << 4;
                            }
                        }
                    }
                }
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let vidx =
                            u32::from_le_bytes(aux_src[lane * 4..lane * 4 + 4].try_into().unwrap());
                        for q in 0..8usize {
                            let gq = half * 8 + q;
                            let qb = gq * 4;
                            let pbyte = weight_slice_src[1536 + lane * 8 + q];
                            let sel4 = ((vidx >> (4 * q)) & 0xF) as usize;
                            let l0 = sel4 & 3;
                            let l1 = (sel4 >> 2) & 3;
                            if l0 != l1 {
                                lo8[r][qb + l0] |= pbyte & 0xF;
                                lo8[r][qb + l1] |= (pbyte >> 4) & 0xF;
                            }
                        }
                    }
                }
                pdata.extend_from_slice(&weight_slice_src[0..1024]);
                pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&lo8));
            }
            for t in 0..tcount {
                let sc_s = (shdr.scale_offset as usize) + t * src_sc_stride;
                let sc_src = &pslice[sc_s..sc_s + src_sc_stride];
                if shdr.scale_fmt == TILE_SCALE_EXP8_16 {
                    for &et in &sc_src[0..16] {
                        let bits = exp8_16_to_f32_bits_exact(et, exp_bias);
                        pdata.extend_from_slice(&bits.to_le_bytes());
                    }
                } else {
                    pdata.extend_from_slice(&sc_src[0..64]);
                }
            }
            if indexed {
                pdata.extend_from_slice(idx_bytes);
            }
            out_planes.push(PlaneBuild {
                tier_id: e.tier_id,
                plane_flags: e.plane_flags,
                elem_dtype: LSI4_DTYPE_I8,
                encoding: ENC_SWIZZLED_INT8,
                elem_count: e.elem_count,
                data: pdata,
            });
        } else if shdr.subfmt == TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4 {
            if shdr.weight_slice_count != 6 {
                return Err("invalid subfmt 21 header in compat transcode".to_string());
            }
            let src_sc_stride = if shdr.scale_fmt == TILE_SCALE_EXP8_16 {
                16usize
            } else {
                64usize
            };
            let mut can_use_dyadic_expdelta_i8 = shdr.scale_fmt == TILE_SCALE_EXP8_16;
            if can_use_dyadic_expdelta_i8 {
                'scan21: for t in 0..tcount {
                    let sc_s = (shdr.scale_offset as usize) + t * src_sc_stride;
                    let sc_src = &pslice[sc_s..sc_s + src_sc_stride];
                    for &et in &sc_src[0..16] {
                        if et != 0 && !(22..=254).contains(&et) {
                            can_use_dyadic_expdelta_i8 = false;
                            break 'scan21;
                        }
                    }
                }
            }

            if can_use_dyadic_expdelta_i8 {
                let weight_slice_offset = 256usize;
                let weight_slice_len = tcount * 1536;
                let aux_offset = weight_slice_offset + weight_slice_len;
                let scale_offset = aux_offset;
                let scale_len = tcount * 64;
                let new_idx_offset = if indexed { scale_offset + scale_len } else { 0 };
                let total_len = if indexed {
                    new_idx_offset + tcount * 4
                } else {
                    scale_offset + scale_len
                };

                let new_hdr = SwizzledTilePlaneHeader {
                    magic: V3_TILE_PLANE_MAGIC,
                    subfmt: TILE_SUBFMT_DYADIC_EXPDELTA_INT8,
                    scale_fmt: TILE_SCALE_F32_16,
                    weight_slice_count: 6,
                    aux_stride_64: 0,
                    tile_count: shdr.tile_count,
                    blocks_per_row: shdr.blocks_per_row,
                    weight_slice_offset: weight_slice_offset as u32,
                    scale_offset: scale_offset as u32,
                    aux_offset: aux_offset as u32,
                    idx_offset: new_idx_offset as u32,
                };
                let mut pdata = Vec::with_capacity(total_len);
                pdata.extend_from_slice(bytemuck::bytes_of(&new_hdr));
                pdata.resize(weight_slice_offset, 0u8);
                if pslice.len() >= 44 && pdata.len() >= 44 {
                    pdata[32..44].copy_from_slice(&pslice[32..44]);
                }

                let mut tile_va = [0u8; 1536];
                for t in 0..tcount {
                    let weight_slices = (shdr.weight_slice_offset as usize) + t * 1536;
                    tile_va.copy_from_slice(&pslice[weight_slices..weight_slices + 1536]);
                    for g in 0..4usize {
                        let g_pair = g >> 1;
                        let sub = g & 1;
                        for half in 0..2usize {
                            for r in 0..16usize {
                                let lane = (half << 4) | r;
                                let o0 = g * 256 + lane * 8;
                                let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                                let nw =
                                    u32::from_le_bytes(tile_va[noff..noff + 4].try_into().unwrap());
                                let mut new_nw = 0u32;
                                for jb in 0..8usize {
                                    let sm = tile_va[o0 + jb];
                                    let sh = ((nw >> (jb * 4)) & 0xF) as u8;
                                    let (b0v, nib) = if sh == 0 {
                                        (0u8, 0u8)
                                    } else {
                                        (
                                            (sm & 0x7F) | ((sh & 1) << 7),
                                            ((sm >> 4) & 0x8) | ((sh >> 1) & 0x7),
                                        )
                                    };
                                    tile_va[o0 + jb] = b0v;
                                    new_nw |= (nib as u32) << (jb * 4);
                                }
                                tile_va[noff..noff + 4].copy_from_slice(&new_nw.to_le_bytes());
                            }
                        }
                    }
                    pdata.extend_from_slice(&tile_va);
                }
                for t in 0..tcount {
                    let sc_s = (shdr.scale_offset as usize) + t * src_sc_stride;
                    let sc_src = &pslice[sc_s..sc_s + src_sc_stride];
                    for &et in &sc_src[0..16] {
                        let bits = exp8_16_to_f32_bits_exact(et, 148);
                        pdata.extend_from_slice(&bits.to_le_bytes());
                    }
                }
                if indexed {
                    pdata.extend_from_slice(idx_bytes);
                }
                out_planes.push(PlaneBuild {
                    tier_id: e.tier_id,
                    plane_flags: e.plane_flags,
                    elem_dtype: LSI4_DTYPE_I8,
                    encoding: ENC_SWIZZLED_INT8,
                    elem_count: e.elem_count,
                    data: pdata,
                });
            } else {
                // Rows with `1 <= e_top <= 21` (including `1 <= e_top <= 14` IEEE-754 `BF16` subnormals)
                // transcode losslessly in pure integer arithmetic to `subfmt 13` (`3 x iu8` `24`-bit `z24`).
                let weight_slice_offset = 256usize;
                let weight_slice_len = tcount * 3072;
                let aux_offset = weight_slice_offset + weight_slice_len;
                let scale_offset = aux_offset;
                let scale_len = tcount * 64;
                let new_idx_offset = if indexed { scale_offset + scale_len } else { 0 };
                let total_len = if indexed {
                    new_idx_offset + tcount * 4
                } else {
                    scale_offset + scale_len
                };

                let new_hdr = SwizzledTilePlaneHeader {
                    magic: V3_TILE_PLANE_MAGIC,
                    subfmt: TILE_SUBFMT_SPLIT3_24B_INT8,
                    scale_fmt: TILE_SCALE_F32_16,
                    weight_slice_count: 12,
                    aux_stride_64: 0,
                    tile_count: shdr.tile_count,
                    blocks_per_row: shdr.blocks_per_row,
                    weight_slice_offset: weight_slice_offset as u32,
                    scale_offset: scale_offset as u32,
                    aux_offset: aux_offset as u32,
                    idx_offset: new_idx_offset as u32,
                };
                let mut pdata = Vec::with_capacity(total_len);
                pdata.extend_from_slice(bytemuck::bytes_of(&new_hdr));
                pdata.resize(weight_slice_offset, 0u8);
                if pslice.len() >= 44 && pdata.len() >= 44 {
                    pdata[32..44].copy_from_slice(&pslice[32..44]);
                }

                for t in 0..tcount {
                    let weight_slices = (shdr.weight_slice_offset as usize) + t * 1536;
                    let weight_slice_src = &pslice[weight_slices..weight_slices + 1536];
                    let sc_s = (shdr.scale_offset as usize) + t * src_sc_stride;
                    let sc_src = &pslice[sc_s..sc_s + src_sc_stride];
                    let mut b2 = [[0u8; 64]; 16];
                    let mut b1 = [[0u8; 64]; 16];
                    let mut b0 = [[0u8; 64]; 16];
                    for g in 0..4usize {
                        let g_pair = g >> 1;
                        let sub = g & 1;
                        for half in 0..2usize {
                            for r in 0..16usize {
                                let et = if shdr.scale_fmt == TILE_SCALE_EXP8_16 {
                                    sc_src[r]
                                } else {
                                    0u8
                                };
                                let lane = (half << 4) | r;
                                let base_j = g * 16 + half * 8;
                                let o0 = g * 256 + lane * 8;
                                let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                                let nw =
                                    u32::from_le_bytes(weight_slice_src[noff..noff + 4].try_into().unwrap());
                                for jb in 0..8usize {
                                    let sm = weight_slice_src[o0 + jb];
                                    let sh = ((nw >> (jb * 4)) & 0xF) as u8;
                                    let z24 = bf16_sign_mant8_shift4_decode_dyadic_int(et, sm, sh);
                                    let j = base_j + jb;
                                    b2[r][j] = ((z24 >> 16) as i8) as u8;
                                    b1[r][j] = ((z24 >> 8) & 0xFF) as u8;
                                    b0[r][j] = (z24 & 0xFF) as u8;
                                }
                            }
                        }
                    }
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b2));
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b1));
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
                }
                for t in 0..tcount {
                    let sc_s = (shdr.scale_offset as usize) + t * src_sc_stride;
                    let sc_src = &pslice[sc_s..sc_s + src_sc_stride];
                    if shdr.scale_fmt == TILE_SCALE_EXP8_16 {
                        for &et in &sc_src[0..16] {
                            let bits = exp8_16_to_f32_bits_exact(et, 148);
                            pdata.extend_from_slice(&bits.to_le_bytes());
                        }
                    } else {
                        pdata.extend_from_slice(&sc_src[0..64]);
                    }
                }
                if indexed {
                    pdata.extend_from_slice(idx_bytes);
                }
                out_planes.push(PlaneBuild {
                    tier_id: e.tier_id,
                    plane_flags: e.plane_flags,
                    elem_dtype: LSI4_DTYPE_I8,
                    encoding: ENC_SWIZZLED_INT8,
                    elem_count: e.elem_count,
                    data: pdata,
                });
            }
        } else if is_octave8_subfmt(shdr.subfmt) {
            let (tgt_subfmt, new_weight_slice_count, p_bits, exp_bias) = match shdr.subfmt {
                TILE_SUBFMT_BF16_8OCT_11BIT => (TILE_SUBFMT_DUAL_16B_INT8, 8u8, 7u32, 141i32),
                TILE_SUBFMT_FP16_8OCT_14BIT => (TILE_SUBFMT_SPLIT3_24B_INT8, 12u8, 10u32, 32i32),
                TILE_SUBFMT_FP32_8OCT_27BIT => (TILE_SUBFMT_SPLIT4_32B_INT8, 16u8, 23u32, 157i32),
                _ => (TILE_SUBFMT_DUAL_16B_INT8, 8u8, 3u32, 17i32),
            };
            let src_weight_slice_bytes = (shdr.weight_slice_count as usize) * 256;
            let src_aux_bytes = (shdr.aux_stride_64 as usize) * 64;
            let weight_slice_end = (shdr.weight_slice_offset as usize).saturating_add(tcount * src_weight_slice_bytes);
            let aux_end = (shdr.aux_offset as usize).saturating_add(tcount * src_aux_bytes);
            let sc_end = (shdr.scale_offset as usize).saturating_add(tcount * 16);
            if weight_slice_end > pslice.len() || aux_end > pslice.len() || sc_end > pslice.len() {
                return Err("octave8 compat transcode slice out of bounds".to_string());
            }
            let weight_slice_offset = 256usize;
            let weight_slice_len = tcount * (new_weight_slice_count as usize) * 256;
            let aux_offset = weight_slice_offset + weight_slice_len;
            let scale_offset = aux_offset;
            let scale_len = tcount * 64;
            let new_idx_offset = if indexed { scale_offset + scale_len } else { 0 };
            let total_len = if indexed {
                new_idx_offset + tcount * 4
            } else {
                scale_offset + scale_len
            };
            let new_hdr = SwizzledTilePlaneHeader {
                magic: V3_TILE_PLANE_MAGIC,
                subfmt: tgt_subfmt,
                scale_fmt: TILE_SCALE_F32_16,
                weight_slice_count: new_weight_slice_count,
                aux_stride_64: 0,
                tile_count: shdr.tile_count,
                blocks_per_row: shdr.blocks_per_row,
                weight_slice_offset: weight_slice_offset as u32,
                scale_offset: scale_offset as u32,
                aux_offset: aux_offset as u32,
                idx_offset: new_idx_offset as u32,
            };
            let mut pdata = Vec::with_capacity(total_len);
            pdata.extend_from_slice(bytemuck::bytes_of(&new_hdr));
            pdata.resize(weight_slice_offset, 0u8);
            if pslice.len() >= 44 && pdata.len() >= 44 {
                pdata[32..44].copy_from_slice(&pslice[32..44]);
            }
            for t in 0..tcount {
                let weight_slice_src = &pslice[shdr.weight_slice_offset as usize + t * src_weight_slice_bytes
                    ..shdr.weight_slice_offset as usize + (t + 1) * src_weight_slice_bytes];
                let aux_src = &pslice[shdr.aux_offset as usize + t * src_aux_bytes
                    ..shdr.aux_offset as usize + (t + 1) * src_aux_bytes];
                let sc_src =
                    &pslice[(shdr.scale_offset as usize) + t * 16..(shdr.scale_offset as usize) + (t + 1) * 16];
                let mut b3 = [[0u8; 64]; 16];
                let mut b2 = [[0u8; 64]; 16];
                let mut b1 = [[0u8; 64]; 16];
                let mut b0 = [[0u8; 64]; 16];
                for g in 0..4usize {
                    let (g_pair, sub) = (g >> 1, g & 1);
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let et = sc_src[r];
                            let lane = (half << 4) | r;
                            let base_j = g * 16 + half * 8;
                            let o0 = g * 256 + lane * 8;
                            for jb in 0..8usize {
                                let (sign, mant, de3) = match shdr.subfmt {
                                    TILE_SUBFMT_BF16_8OCT_11BIT => {
                                        let cw = u32::from_le_bytes(weight_slice_src[1024 + lane * 8 + g_pair * 4..1024 + lane * 8 + g_pair * 4 + 4].try_into().unwrap());
                                        let hi1w = u32::from_le_bytes(aux_src[lane * 4..lane * 4 + 4].try_into().unwrap());
                                        let sm = weight_slice_src[o0 + jb];
                                        (((sm >> 7) & 1) as u32, (sm & 0x7F) as u32, (((hi1w >> (g * 8 + jb)) & 1) << 2) | ((cw >> (sub * 16 + jb * 2)) & 0x3))
                                    }
                                    TILE_SUBFMT_FP16_8OCT_14BIT => {
                                        let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                                        let nw = u32::from_le_bytes(weight_slice_src[noff..noff + 4].try_into().unwrap());
                                        let coff = 1536 + lane * 8 + g_pair * 4;
                                        let cw = u32::from_le_bytes(weight_slice_src[coff..coff + 4].try_into().unwrap());
                                        let sm_hi = weight_slice_src[o0 + jb];
                                        let nib4 = (nw >> (jb * 4)) & 0xF;
                                        let de_hi2 = (cw >> (sub * 16 + jb * 2)) & 0x3;
                                        (((sm_hi >> 7) & 1) as u32, (((sm_hi & 0x7F) as u32) << 3) | (nib4 & 0x7), (de_hi2 << 1) | ((nib4 >> 3) & 1))
                                    }
                                    TILE_SUBFMT_FP32_8OCT_27BIT => {
                                        let coff = 3072 + lane * 8 + g_pair * 4;
                                        let cw = u32::from_le_bytes(weight_slice_src[coff..coff + 4].try_into().unwrap());
                                        let hi1w = u32::from_le_bytes(aux_src[lane * 4..lane * 4 + 4].try_into().unwrap());
                                        let sm_hi = weight_slice_src[o0 + jb];
                                        let mid = weight_slice_src[1024 + o0 + jb] as u32;
                                        let lo = weight_slice_src[2048 + o0 + jb] as u32;
                                        (((sm_hi >> 7) & 1) as u32, (((sm_hi & 0x7F) as u32) << 16) | (mid << 8) | lo, (((hi1w >> (g * 8 + jb)) & 1) << 2) | ((cw >> (sub * 16 + jb * 2)) & 0x3))
                                    }
                                    _ => {
                                        let noff = g_pair * 256 + lane * 8 + sub * 4;
                                        let nw = u32::from_le_bytes(weight_slice_src[noff..noff + 4].try_into().unwrap());
                                        let coff = 512 + lane * 8 + g_pair * 4;
                                        let cw = u32::from_le_bytes(weight_slice_src[coff..coff + 4].try_into().unwrap());
                                        let hi1w = u32::from_le_bytes(aux_src[lane * 4..lane * 4 + 4].try_into().unwrap());
                                        let sm4 = (nw >> (jb * 4)) & 0xF;
                                        ((sm4 >> 3) & 1, sm4 & 0x7, (((hi1w >> (g * 8 + jb)) & 1) << 2) | ((cw >> (sub * 16 + jb * 2)) & 0x3))
                                    }
                                };
                                let mut z = octave8_delta_exp3_decode_dyadic_int(p_bits, et, sign, mant, de3);
                                if shdr.subfmt == TILE_SUBFMT_FP32_8OCT_27BIT && (1..=7).contains(&et) {
                                    z >>= 8 - et;
                                }
                                let j = base_j + jb;
                                b3[r][j] = ((z >> 24) as i8) as u8;
                                b2[r][j] = ((z >> 16) & 0xFF) as u8;
                                b1[r][j] = ((z >> 8) & 0xFF) as u8;
                                b0[r][j] = (z & 0xFF) as u8;
                            }
                        }
                    }
                }
                if new_weight_slice_count == 16 {
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b3));
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b2));
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b1));
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
                } else if new_weight_slice_count == 12 {
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b2));
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b1));
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
                } else {
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b1));
                    pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
                }
            }
            for t in 0..tcount {
                let sc_s = (shdr.scale_offset as usize) + t * 16;
                for &et in &pslice[sc_s..sc_s + 16] {
                    let et_eff = if shdr.subfmt == TILE_SUBFMT_FP32_8OCT_27BIT && (1..=7).contains(&et) {
                        8
                    } else {
                        et
                    };
                    let bits = exp8_16_to_f32_bits_exact(et_eff, exp_bias);
                    pdata.extend_from_slice(&bits.to_le_bytes());
                }
            }
            if indexed {
                pdata.extend_from_slice(idx_bytes);
            }
            out_planes.push(PlaneBuild {
                tier_id: e.tier_id,
                plane_flags: e.plane_flags,
                elem_dtype: LSI4_DTYPE_I8,
                encoding: ENC_SWIZZLED_INT8,
                elem_count: e.elem_count,
                data: pdata,
            });
        } else if need_sub64 {
            let src_weight_slice_bytes = (shdr.weight_slice_count as usize) * 256;
            let src_aux_bytes = (shdr.aux_stride_64 as usize) * 64;
            let src_sc_bytes = tile_scale_stride_bytes(shdr.scale_fmt);
            let weight_slice_end = (shdr.weight_slice_offset as usize).saturating_add(tcount * src_weight_slice_bytes);
            let aux_end = (shdr.aux_offset as usize).saturating_add(tcount * src_aux_bytes);
            let sc_end = (shdr.scale_offset as usize).saturating_add(tcount * src_sc_bytes);
            if weight_slice_end > pslice.len() || aux_end > pslice.len() || sc_end > pslice.len() {
                return Err("sub64_comp compat transcode slice out of bounds".to_string());
            }
            let unpack_even_odd_4 = |weight_slice_512: &[u8]| -> [[i8; 64]; 16] {
                core::array::from_fn(|r| unpack_weight_slice_swmmac_int4_even_odd_dense_row_i8(weight_slice_512, r))
            };
            let unpack_sp4 = |weight_slice_256: &[u8], aux_128: &[u8]| -> [[i8; 64]; 16] {
                core::array::from_fn(|r| unpack_weight_slice_swmmac_int4_2of4_row_i8(weight_slice_256, aux_128, r))
            };
            let unpack_sp8 = |weight_slice_512: &[u8], aux_128: &[u8]| -> [[i8; 64]; 16] {
                core::array::from_fn(|r| unpack_weight_slice_swmmac_int8_2of4_row_i8(weight_slice_512, aux_128, r))
            };

            let mut sub4_needs_16b = false;
            if shdr.subfmt == TILE_SUBFMT_SPARSE_FINE_INT4 {
                'chk4: for t in 0..tcount {
                    let weight_slice_src = &pslice[shdr.weight_slice_offset as usize + t * src_weight_slice_bytes
                        ..shdr.weight_slice_offset as usize + (t + 1) * src_weight_slice_bytes];
                    let aux_src = &pslice[shdr.aux_offset as usize + t * src_aux_bytes
                        ..shdr.aux_offset as usize + (t + 1) * src_aux_bytes];
                    let hi = unpack_even_odd_4(&weight_slice_src[0..512]);
                    let lo = unpack_sp4(&weight_slice_src[512..768], &aux_src[0..128]);
                    for r in 0..16 {
                        for j in 0..64 {
                            if ((hi[r][j] as i32) << 4) + (lo[r][j] as i32) < -128 {
                                sub4_needs_16b = true;
                                break 'chk4;
                            }
                        }
                    }
                }
            }

            let (tgt_subfmt, new_weight_slice_count, tgt_scale_fmt, new_sc_stride, tgt_elem_dt) =
                match shdr.subfmt {
                    TILE_SUBFMT_SPARSE_INT4_2OF4 | TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE => (
                        TILE_SUBFMT_DENSE_INT4_WMMA,
                        2u8,
                        shdr.scale_fmt,
                        src_sc_bytes,
                        e.elem_dtype,
                    ),
                    TILE_SUBFMT_SPARSE_FINE_INT4 => {
                        let (tsf, tvs) = if sub4_needs_16b {
                            (TILE_SUBFMT_DUAL_16B_INT8, 8u8)
                        } else {
                            (TILE_SUBFMT_DENSE_INT8, 4u8)
                        };
                        (tsf, tvs, TILE_SCALE_BF16_16, 32usize, LSI4_DTYPE_I8)
                    }
                    TILE_SUBFMT_SPARSE_INT8_2OF4 | TILE_SUBFMT_DUAL_S4U4_INT8 => (
                        TILE_SUBFMT_DENSE_INT8,
                        4u8,
                        shdr.scale_fmt,
                        src_sc_bytes,
                        LSI4_DTYPE_I8,
                    ),
                    TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8 => (
                        TILE_SUBFMT_DUAL_16B_INT8,
                        8u8,
                        shdr.scale_fmt,
                        src_sc_bytes,
                        LSI4_DTYPE_I8,
                    ),
                    _ => return Ok(None),
                };

            let weight_slice_offset = 256usize;
            let weight_slice_len = tcount * (new_weight_slice_count as usize) * 256;
            let aux_offset = weight_slice_offset + weight_slice_len;
            let scale_offset = aux_offset;
            let scale_len = tcount * new_sc_stride;
            let new_idx_offset = if indexed { scale_offset + scale_len } else { 0 };
            let total_len = if indexed {
                new_idx_offset + tcount * 4
            } else {
                scale_offset + scale_len
            };
            let new_hdr = SwizzledTilePlaneHeader {
                magic: V3_TILE_PLANE_MAGIC,
                subfmt: tgt_subfmt,
                scale_fmt: tgt_scale_fmt,
                weight_slice_count: new_weight_slice_count,
                aux_stride_64: 0,
                tile_count: shdr.tile_count,
                blocks_per_row: shdr.blocks_per_row,
                weight_slice_offset: weight_slice_offset as u32,
                scale_offset: scale_offset as u32,
                aux_offset: aux_offset as u32,
                idx_offset: new_idx_offset as u32,
            };
            let mut pdata = Vec::with_capacity(total_len);
            pdata.extend_from_slice(bytemuck::bytes_of(&new_hdr));
            pdata.resize(weight_slice_offset, 0u8);
            if pslice.len() >= 44 && pdata.len() >= 44 {
                pdata[32..44].copy_from_slice(&pslice[32..44]);
            }
            for t in 0..tcount {
                let weight_slice_src = &pslice[shdr.weight_slice_offset as usize + t * src_weight_slice_bytes
                    ..shdr.weight_slice_offset as usize + (t + 1) * src_weight_slice_bytes];
                let aux_src = &pslice[shdr.aux_offset as usize + t * src_aux_bytes
                    ..shdr.aux_offset as usize + (t + 1) * src_aux_bytes];
                match shdr.subfmt {
                    TILE_SUBFMT_SPARSE_INT4_2OF4 | TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE => {
                        let q4 = if shdr.subfmt == TILE_SUBFMT_SPARSE_INT4_2OF4 {
                            unpack_sp4(&weight_slice_src[0..256], &aux_src[0..128])
                        } else {
                            unpack_even_odd_4(&weight_slice_src[0..512])
                        };
                        let mut nibs = [[0u8; 64]; 16];
                        for r in 0..16 {
                            for j in 0..64 {
                                nibs[r][j] = (q4[r][j] as u8) & 0xF;
                            }
                        }
                        pdata.extend_from_slice(&pack_weight_slice_wmma_int4_dense_tile(&nibs));
                    }
                    TILE_SUBFMT_SPARSE_FINE_INT4 => {
                        let hi = unpack_even_odd_4(&weight_slice_src[0..512]);
                        let lo = unpack_sp4(&weight_slice_src[512..768], &aux_src[0..128]);
                        if sub4_needs_16b {
                            let mut b1 = [[0u8; 64]; 16];
                            let mut b0 = [[0u8; 64]; 16];
                            for r in 0..16 {
                                for j in 0..64 {
                                    let q = ((hi[r][j] as i32) << 4) + (lo[r][j] as i32);
                                    b1[r][j] = ((q >> 8) as i8) as u8;
                                    b0[r][j] = (q & 0xFF) as u8;
                                }
                            }
                            pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b1));
                            pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
                        } else {
                            let mut b0 = [[0u8; 64]; 16];
                            for r in 0..16 {
                                for j in 0..64 {
                                    let q = ((hi[r][j] as i32) << 4) + (lo[r][j] as i32);
                                    b0[r][j] = (q as i8) as u8;
                                }
                            }
                            pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
                        }
                    }
                    TILE_SUBFMT_SPARSE_INT8_2OF4 | TILE_SUBFMT_DUAL_S4U4_INT8 => {
                        let mut b0 = [[0u8; 64]; 16];
                        if shdr.subfmt == TILE_SUBFMT_SPARSE_INT8_2OF4 {
                            let sp = unpack_sp8(&weight_slice_src[0..512], &aux_src[0..128]);
                            for r in 0..16 {
                                for j in 0..64 {
                                    b0[r][j] = sp[r][j] as u8;
                                }
                            }
                        } else {
                            let hi = unpack_even_odd_4(&weight_slice_src[0..512]);
                            let lo = unpack_even_odd_4(&weight_slice_src[512..1024]);
                            for r in 0..16 {
                                for j in 0..64 {
                                    b0[r][j] =
                                        mixed_s4u4_combine(hi[r][j], (lo[r][j] as u8) & 0xF) as u8;
                                }
                            }
                        }
                        pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
                    }
                    TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8 => {
                        let lo = unpack_sp8(&weight_slice_src[1024..1536], &aux_src[0..128]);
                        let mut b1 = [[0u8; 64]; 16];
                        let mut b0 = [[0u8; 64]; 16];
                        for g in 0..4usize {
                            for half in 0..2usize {
                                for r in 0..16usize {
                                    let lane = (half << 4) | r;
                                    let base_j = g * 16 + half * 8;
                                    for jb in 0..8usize {
                                        let j = base_j + jb;
                                        let hi8 = weight_slice_src[g * 256 + lane * 8 + jb] as i8 as i32;
                                        let q16 = (hi8 << 8) + (lo[r][j] as i32);
                                        b1[r][j] = ((q16 >> 8) as i8) as u8;
                                        b0[r][j] = (q16 & 0xFF) as u8;
                                    }
                                }
                            }
                        }
                        pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b1));
                        pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
                    }
                    _ => unreachable!(),
                }
            }
            for t in 0..tcount {
                let sc_s = (shdr.scale_offset as usize) + t * src_sc_bytes;
                if shdr.subfmt == TILE_SUBFMT_SPARSE_FINE_INT4
                    && shdr.scale_fmt == TILE_SCALE_BF16_PAIR_16
                {
                    pdata.extend_from_slice(&pslice[sc_s + 32..sc_s + 64]);
                } else if new_sc_stride > 0 {
                    pdata.extend_from_slice(&pslice[sc_s..sc_s + new_sc_stride]);
                }
            }
            if indexed {
                pdata.extend_from_slice(idx_bytes);
            }
            out_planes.push(PlaneBuild {
                tier_id: e.tier_id,
                plane_flags: e.plane_flags,
                elem_dtype: tgt_elem_dt,
                encoding: if tgt_subfmt == TILE_SUBFMT_DENSE_INT4_WMMA {
                    e.encoding
                } else {
                    ENC_SWIZZLED_INT8
                },
                elem_count: e.elem_count,
                data: pdata,
            });
        } else if shdr.subfmt == TILE_SUBFMT_BF16_TWO_PLANE_4BIT {
            if shdr.weight_slice_count != 4
                || shdr.scale_fmt != TILE_SCALE_EXP8_16
                || shdr.aux_stride_64 != 0
                || shdr.idx_offset != 0
            {
                return Err("invalid subfmt 32 header in compat transcode".to_string());
            }
            let bpr = (shdr.blocks_per_row as usize).max(1);
            if tcount == 0 || tcount % bpr != 0 {
                return Err("invalid subfmt 32 tile grid in compat transcode".to_string());
            }
            let m_pad16 = (tcount / bpr) * 16;
            let (m_logical, k_logical) =
                read_swizzled_plane_logical_dims(pslice, shdr.weight_slice_offset)
                    .unwrap_or((m_pad16, bpr * 64));
            let weight_slice_offset = 256usize;
            let weight_slice_len = tcount * 3072;
            let aux_offset = weight_slice_offset + weight_slice_len;
            let scale_offset = aux_offset;
            let scale_len = tcount * 64;
            let total_len = scale_offset + scale_len;
            let new_hdr = SwizzledTilePlaneHeader {
                magic: V3_TILE_PLANE_MAGIC,
                subfmt: TILE_SUBFMT_SPLIT3_24B_INT8,
                scale_fmt: TILE_SCALE_F32_16,
                weight_slice_count: 12,
                aux_stride_64: 0,
                tile_count: shdr.tile_count,
                blocks_per_row: shdr.blocks_per_row,
                weight_slice_offset: weight_slice_offset as u32,
                scale_offset: scale_offset as u32,
                aux_offset: aux_offset as u32,
                idx_offset: 0,
            };
            let mut pdata = Vec::with_capacity(total_len);
            pdata.extend_from_slice(bytemuck::bytes_of(&new_hdr));
            pdata.resize(weight_slice_offset, 0u8);
            if pslice.len() >= 44 && pdata.len() >= 44 {
                pdata[32..44].copy_from_slice(&pslice[32..44]);
            }
            let mut scale_words = Vec::<u32>::with_capacity(tcount * 16);
            let mut csr_bytes = Vec::<u8>::new();
            let row_offs_base = shdr.aux_offset as usize;
            let row_csr_base = shdr.scale_offset as usize;
            for t in 0..tcount {
                let tb_off = (shdr.weight_slice_offset as usize) + t * BF16_TWO_PLANE_4BIT_TILE_BYTES;
                if tb_off + BF16_TWO_PLANE_4BIT_TILE_BYTES > pslice.len() {
                    return Err("subfmt 32 tile slice out of bounds in compat transcode".to_string());
                }
                let tb = &pslice[tb_off..tb_off + BF16_TWO_PLANE_4BIT_TILE_BYTES];
                let mut tile_u16 = [[0u16; 64]; 16];
                for r in 0..16usize {
                    let et_w = u32::from_le_bytes(tb[(r >> 2) * 4..(r >> 2) * 4 + 4].try_into().unwrap());
                    let et = (et_w >> ((r & 3) << 3)) & 0xFF;
                    let w_lo = r * 2;
                    let w_hi = w_lo + 1;
                    let b0_lo = u32::from_le_bytes(tb[1040 + w_lo * 4..1040 + w_lo * 4 + 4].try_into().unwrap());
                    let b0_hi = u32::from_le_bytes(tb[1040 + w_hi * 4..1040 + w_hi * 4 + 4].try_into().unwrap());
                    let b1_lo = u32::from_le_bytes(tb[1168 + w_lo * 4..1168 + w_lo * 4 + 4].try_into().unwrap());
                    let b1_hi = u32::from_le_bytes(tb[1168 + w_hi * 4..1168 + w_hi * 4 + 4].try_into().unwrap());
                    let b2_lo = u32::from_le_bytes(tb[1296 + w_lo * 4..1296 + w_lo * 4 + 4].try_into().unwrap());
                    let b2_hi = u32::from_le_bytes(tb[1296 + w_hi * 4..1296 + w_hi * 4 + 4].try_into().unwrap());
                    for c in 0..64usize {
                        let k_idx = (r << 6) | c;
                        let pa8_w = u32::from_le_bytes(
                            tb[16 + (k_idx >> 2) * 4..16 + (k_idx >> 2) * 4 + 4].try_into().unwrap(),
                        );
                        let pa8 = (pa8_w >> ((k_idx & 3) << 3)) & 0xFF;
                        let (b0, b1, b2, sh) = if c < 32 {
                            (b0_lo, b1_lo, b2_lo, c as u32)
                        } else {
                            (b0_hi, b1_hi, b2_hi, (c - 32) as u32)
                        };
                        let m_lo3 = ((b0 >> sh) & 1) | (((b1 >> sh) & 1) << 1) | (((b2 >> sh) & 1) << 2);
                        let sde4 = (pa8 >> 4) & 0xF;
                        let mant7 = ((pa8 & 0xF) << 3) | m_lo3;
                        tile_u16[r][c] = if et == 0 || (sde4 == 7 && mant7 == 0) {
                            0u16
                        } else {
                            (((pa8 & 0x80) << 8) | ((et.wrapping_sub(sde4 & 7) & 0xFF) << 7) | mant7) as u16
                        };
                    }
                }
                let tile_m = t / bpr;
                let col_base = (t % bpr) * 64;
                let ch = col_base >> 16;
                let target_lo = (col_base & 0xFFFF) as u32;
                let max_off_end = row_offs_base + ((ch + 1) * m_pad16 + 1) * 4;
                if max_off_end > row_csr_base || row_csr_base > pslice.len() {
                    return Err("subfmt 32 row_offs/row_csr bounds invalid in compat transcode".to_string());
                }
                let read_row_off = |idx: usize| -> usize {
                    let bo = row_offs_base + idx * 4;
                    u32::from_le_bytes(pslice[bo..bo + 4].try_into().unwrap()) as usize
                };
                for r in 0..16usize {
                    let g_row = tile_m * 16 + r;
                    let off_idx = ch * m_pad16 + g_row;
                    let csr_beg = read_row_off(off_idx);
                    let csr_end = read_row_off(off_idx + 1);
                    if csr_beg > csr_end || row_csr_base + csr_end * 4 > pslice.len() {
                        return Err("subfmt 32 row_csr range invalid in compat transcode".to_string());
                    }
                    let mut lo = csr_beg;
                    let mut hi = csr_end;
                    while lo < hi {
                        let mid = lo + ((hi - lo) >> 1);
                        let wbo = row_csr_base + mid * 4;
                        let ew = u32::from_le_bytes(pslice[wbo..wbo + 4].try_into().unwrap());
                        if (ew >> 16) < target_lo {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    let target_hi = target_lo + 64;
                    let mut idx = lo;
                    while idx < csr_end {
                        let wbo = row_csr_base + idx * 4;
                        let ew = u32::from_le_bytes(pslice[wbo..wbo + 4].try_into().unwrap());
                        let c16 = ew >> 16;
                        if c16 >= target_hi {
                            break;
                        }
                        tile_u16[r][(c16 - target_lo) as usize] = (ew & 0xFFFF) as u16;
                        idx += 1;
                    }
                }
                let mut b2 = [[0u8; 64]; 16];
                let mut b1 = [[0u8; 64]; 16];
                let mut b0 = [[0u8; 64]; 16];
                for r in 0..16usize {
                    let g_row = tile_m * 16 + r;
                    let mut max_e = 0u8;
                    for c in 0..64usize {
                        let u = tile_u16[r][c];
                        let e_b = ((u >> 7) & 0xFF) as u8;
                        if (u & 0x7FFF) != 0 && e_b < 0xFF {
                            max_e = max_e.max(e_b.max(1));
                        }
                    }
                    let et = max_e;
                    scale_words.push(exp8_16_to_f32_bits_exact(et, 148));
                    for c in 0..64usize {
                        let u = tile_u16[r][c];
                        let g_col = col_base + c;
                        let mut z24 = 0i32;
                        if u != 0 {
                            let e_b = ((u >> 7) & 0xFF) as i32;
                            let m7 = (u & 0x7F) as i32;
                            if u == 0x8000 || e_b == 0xFF {
                                if g_row < m_logical && g_col < k_logical {
                                    let e_idx = (g_row * k_logical + g_col) as u32;
                                    let f32_bits = (u as u32) << 16;
                                    csr_bytes.extend_from_slice(&e_idx.to_le_bytes());
                                    csr_bytes.extend_from_slice(&f32_bits.to_le_bytes());
                                }
                            } else {
                                let (e_eff, sig8) = if e_b == 0 { (1i32, m7 << 1) } else { (e_b, 128 + m7) };
                                let diff = (et as i32) - e_eff;
                                if (0..=14).contains(&diff) {
                                    let sign = if (u & 0x8000) != 0 { -1i32 } else { 1i32 };
                                    z24 = sign * (sig8 << (14 - diff));
                                } else if g_row < m_logical && g_col < k_logical {
                                    let e_idx = (g_row * k_logical + g_col) as u32;
                                    let f32_bits = (u as u32) << 16;
                                    csr_bytes.extend_from_slice(&e_idx.to_le_bytes());
                                    csr_bytes.extend_from_slice(&f32_bits.to_le_bytes());
                                }
                            }
                        }
                        b2[r][c] = ((z24 >> 16) as i8) as u8;
                        b1[r][c] = ((z24 >> 8) & 0xFF) as u8;
                        b0[r][c] = (z24 & 0xFF) as u8;
                    }
                }
                pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b2));
                pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b1));
                pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&b0));
            }
            for w in scale_words {
                pdata.extend_from_slice(&w.to_le_bytes());
            }
            out_planes.push(PlaneBuild {
                tier_id: e.tier_id,
                plane_flags: e.plane_flags,
                elem_dtype: LSI4_DTYPE_I8,
                encoding: ENC_SWIZZLED_INT8,
                elem_count: e.elem_count,
                data: pdata,
            });
            if !csr_bytes.is_empty() {
                let cnt = (csr_bytes.len() / 8) as u32;
                out_planes.push(PlaneBuild {
                    tier_id: e.tier_id,
                    plane_flags: PLANE_FLAG_CSR_PATCH,
                    elem_dtype: LSI4_DTYPE_F32,
                    encoding: ENC_BLOCK_CSR_PATCH,
                    elem_count: cnt,
                    data: csr_bytes,
                });
            }
        } else {
            let weight_slice_offset = 256usize;
            let weight_slice_len = tcount * (shdr.weight_slice_count as usize) * 256;
            let aux_offset = weight_slice_offset + weight_slice_len;
            let aux_len = tcount * (shdr.aux_stride_64 as usize) * 64;
            let scale_offset = aux_offset + aux_len;
            let scale_len = tcount * 64;
            let new_idx_offset = if indexed { scale_offset + scale_len } else { 0 };
            let total_len = if indexed {
                new_idx_offset + tcount * 4
            } else {
                scale_offset + scale_len
            };
            let exp_bias = if native_dtype == LSI4_DTYPE_F16 {
                29
            } else {
                141
            };
            let new_hdr = SwizzledTilePlaneHeader {
                magic: V3_TILE_PLANE_MAGIC,
                subfmt: shdr.subfmt,
                scale_fmt: TILE_SCALE_F32_16,
                weight_slice_count: shdr.weight_slice_count,
                aux_stride_64: shdr.aux_stride_64,
                tile_count: shdr.tile_count,
                blocks_per_row: shdr.blocks_per_row,
                weight_slice_offset: weight_slice_offset as u32,
                scale_offset: scale_offset as u32,
                aux_offset: aux_offset as u32,
                idx_offset: new_idx_offset as u32,
            };
            let mut pdata = Vec::with_capacity(total_len);
            pdata.extend_from_slice(bytemuck::bytes_of(&new_hdr));
            pdata.resize(weight_slice_offset, 0u8);
            if pslice.len() >= 44 && pdata.len() >= 44 {
                pdata[32..44].copy_from_slice(&pslice[32..44]);
            }
            pdata.extend_from_slice(&pslice[shdr.weight_slice_offset as usize..shdr.weight_slice_offset as usize + weight_slice_len]);
            pdata.extend_from_slice(
                &pslice[shdr.aux_offset as usize..shdr.aux_offset as usize + aux_len],
            );
            for t in 0..tcount {
                let sc_s = (shdr.scale_offset as usize) + t * 16;
                for &et in &pslice[sc_s..sc_s + 16] {
                    let bits = exp8_16_to_f32_bits_exact(et, exp_bias);
                    pdata.extend_from_slice(&bits.to_le_bytes());
                }
            }
            if indexed {
                pdata.extend_from_slice(idx_bytes);
            }
            out_planes.push(PlaneBuild {
                tier_id: e.tier_id,
                plane_flags: e.plane_flags,
                elem_dtype: e.elem_dtype,
                encoding: e.encoding,
                elem_count: e.elem_count,
                data: pdata,
            });
        }
    }
    Ok(Some(assemble_v3_payload(hdr.block_size, hdr.tag_fmt, out_planes)))
}

/// Select the required RDNA 4 integer activation view bitmask (`ACT_VIEW_IU8`, `ACT_VIEW_IU4`, or `ACT_VIEW_BOTH`)
/// for a swizzled tile plane of `subfmt` (`1..=17`).
///
/// Mathematical exactness: Matches the exact hardware instruction operands (`v_wmma_i32_16x16x16_iu8`
/// vs `v_wmma_i32_16x16x32_iu4` / `v_swmmac_i32_16x16x64_iu4`) consumed by each subformat in
/// `gpu_amd/rdna4/` so unused activation nibble/byte limbs are never computed.
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan`.
/// Calls: None.
#[inline]
pub(super) fn subfmt_act_views_rdna4(
    subfmt: u8,
    elem_dtype: u8,
    comp_k16: bool,
    sub64_comp: bool,
) -> u8 {
    if sub64_comp {
        return ACT_VIEW_IU8;
    }
    match subfmt {
        TILE_SUBFMT_SPARSE_INT4_2OF4 => {
            if elem_dtype == LSI4_DTYPE_NVFP4 && comp_k16 {
                ACT_VIEW_IU8
            } else {
                ACT_VIEW_IU4
            }
        }
        TILE_SUBFMT_DENSE_INT4_WMMA
        | TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE
        | TILE_SUBFMT_SPARSE_FINE_INT4
        | TILE_SUBFMT_DUAL_S4U4_INT8
        | TILE_SUBFMT_ASYM_AFFINE_INT4 => ACT_VIEW_IU4,
        TILE_SUBFMT_SPARSE_INT8_2OF4
        | TILE_SUBFMT_DENSE_INT8
        | TILE_SUBFMT_NVFP4_E2M1_INT8
        | TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8
        | TILE_SUBFMT_DUAL_16B_INT8
        | TILE_SUBFMT_SPLIT3_24B_INT8
        | TILE_SUBFMT_DYADIC_EXPDELTA_INT8
        | TILE_SUBFMT_SPLIT4_32B_INT8
        | 18
        | 19
        | TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
        | TILE_SUBFMT_BF16_8OCT_11BIT
        | TILE_SUBFMT_BF16_SPLIT15_6P6
        | TILE_SUBFMT_BF16_SPLIT8_6P5
        | TILE_SUBFMT_BF16_TAPERED10
        | TILE_SUBFMT_BF16_TAPERED9
        | TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT
        | TILE_SUBFMT_BF16_TWO_PLANE_4BIT
        | TILE_SUBFMT_FP32_8OCT_27BIT => ACT_VIEW_IU8,
        TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4
        | TILE_SUBFMT_HYBRID_12B_INT8_DENSE4
        | TILE_SUBFMT_SPLIT4_28B_INT8_INT4
        | TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
        | TILE_SUBFMT_FP16_8OCT_14BIT
        | TILE_SUBFMT_FP8_8OCT_7BIT => ACT_VIEW_BOTH,
        _ => ACT_VIEW_BOTH,
    }
}

/// Select the required RDNA 4 integer activation view bitmask for unswizzled raw passthrough quantized weights.
///
/// Used by: `Lsi4Runtime::try_get_or_build_raw_mc_hip_plan`.
/// Calls: None.
#[inline]
pub(super) fn raw_mode_act_views_rdna4(mc_native_dtype: u8, sub64_comp: bool) -> u8 {
    let _ = (mc_native_dtype, sub64_comp);
    ACT_VIEW_IU8
}

/// Select the eligible single-launch `8`-wave RDNA 4 fused decode Matrix-Core GEMV mode (`0..=5`)
/// for a `V3HipPlan` from its native dtype, bucket `(subfmt, scale_fmt, weight_slice_count)` table, and
/// companion metadata (`None` when multi-pass / H64 / unsupported scale format requires standard GEMM).
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan_inner` and `Lsi4Runtime::try_bind_v3_hip_plan_from_exec_meta`.
/// Calls: `HipBackend::has_rdna4_fused_gemv`.
pub(super) fn compute_v3_rdna4_fused_gemv_mode(
    hip: &HipBackend,
    native_dtype: u8,
    is_strict: bool,
    aux: &ResolvedAux,
    m: usize,
    k: usize,
    can_run_mc_gemm: bool,
    needs_h64: bool,
    has_h64_csr: bool,
    has_nat_csr: bool,
    has_plane_b: bool,
    has_companion: bool,
    buckets_words: &[u32],
) -> Option<u8> {
    if !hip.has_rdna4_fused_gemv() || !can_run_mc_gemm || needs_h64 || has_h64_csr || has_plane_b {
        return None;
    }
    let total_tiles = m.div_ceil(16) * k.div_ceil(64);
    let iter_buckets = || {
        buckets_words
            .chunks_exact(MC_BUCKET_STRIDE_WORDS)
            .map(|bkt| {
                let cfg4 = bkt[MC_BUCKET_WORD_SUBFMT_CFG];
                let subfmt = (cfg4 & 0xFF) as u8;
                let scale_fmt = ((cfg4 >> 8) & 0xFF) as u8;
                let weight_slice_count = ((cfg4 >> 16) & 0xFF) as u8;
                (subfmt, scale_fmt, weight_slice_count)
            })
    };
    match native_dtype {
        LSI4_DTYPE_BF16 => {
            if has_companion {
                return None;
            }
            if !is_strict || !has_nat_csr || total_tiles > 128 {
                let dyadic_fast_ok = iter_buckets().all(|(sf, scf, vas)| {
                    matches!(scf, 0 | 1 | 2 | 5)
                        && (matches!(sf, 0 | 21 | 22) || (sf == 16 && vas == 6))
                });
                if dyadic_fast_ok {
                    return Some(7);
                }
            }
            let ok = iter_buckets().all(|(sf, scf, vas)| {
                matches!(scf, 0 | 1 | 2 | 5)
                    && (matches!(sf, 0 | 1 | 2 | 5 | 7 | 10 | 12 | 13 | 20 | 21 | 22)
                        || (sf == 16 && vas == 6))
            });
            if ok { Some(0) } else { None }
        }
        LSI4_DTYPE_F16 => {
            if has_companion {
                return None;
            }
            if !is_strict {
                let dyadic_fast_ok = iter_buckets().all(|(sf, scf, vas)| {
                    matches!(scf, 0 | 1 | 2 | 5)
                        && (matches!(sf, 0 | 19 | 20 | 23) || (sf == 16 && vas == 7))
                });
                if dyadic_fast_ok {
                    return Some(8);
                }
            }
            let ok = iter_buckets().all(|(sf, scf, vas)| {
                matches!(scf, 0 | 1 | 2 | 5)
                    && (matches!(sf, 0 | 1 | 2 | 5 | 7 | 10 | 12 | 13 | 19 | 20 | 23)
                        || (sf == 16 && vas == 7))
            });
            if ok { Some(1) } else { None }
        }
        LSI4_DTYPE_F32 => {
            if has_companion {
                return None;
            }
            let ok = iter_buckets().all(|(sf, scf, vas)| {
                matches!(scf, 0 | 1 | 2 | 5)
                    && (matches!(sf, 0 | 1 | 2 | 5 | 7 | 12 | 13 | 15 | 17 | 18 | 24)
                        || (sf == 16 && vas == 14))
            });
            if ok { Some(2) } else { None }
        }
        LSI4_DTYPE_F8_E4M3 => {
            if is_strict {
                return None;
            }
            let sc_ok = !has_companion
                || matches!(
                    aux.scale_mode,
                    COMP_SCALE_NONE
                        | COMP_SCALE_BLOCK2D_INV
                        | COMP_SCALE_PER_BLK16
                        | COMP_SCALE_PER_BLK16_ALT4
                        | COMP_SCALE_PER_BLK16_ALT5
                )
                || (aux.scale_mode == COMP_SCALE_PER_ROW && !has_nat_csr && aux.zero_dtype == 0);
            if !sc_ok || !aux.qzeros_ptr.is_null() || !aux.g_idx_ptr.is_null() {
                return None;
            }
            let ok = iter_buckets()
                .all(|(sf, scf, _)| matches!(scf, 0 | 5) && matches!(sf, 0 | 7 | 25));
            if ok { Some(5) } else { None }
        }
        LSI4_DTYPE_I8
        | LSI4_DTYPE_U8
        | LSI4_DTYPE_I4_PACKED
        | LSI4_DTYPE_U4_PACKED
        | LSI4_DTYPE_NVFP4
        | LSI4_DTYPE_I32
        | LSI4_DTYPE_U32 => {
            // For `NVFP4`, natural-domain CSR records exclusively store `-0.0` (`0x8` `E2M1` nibbles)
            // for bit-exact checkpoint round-trip and contribute zero to non-strict dot products
            // (`ExactFunnelAndDirectLayout.lean::signed_zero_dot_outcome_invariance`).
            if is_strict
                || (has_nat_csr && native_dtype != LSI4_DTYPE_NVFP4)
                || aux.scale_mode == COMP_SCALE_BLOCK2D_INV
                || (!aux.g_idx_ptr.is_null() && aux.g_idx_len_bytes < k * 4)
            {
                return None;
            }
            let ok = iter_buckets().all(|(sf, scf, _)| {
                (matches!(scf, 0 | 5) && matches!(sf, 0 | 1 | 2 | 5 | 7 | 8 | 10 | 12))
                    || (sf == 14
                        && scf == 4
                        && matches!(native_dtype, LSI4_DTYPE_I8 | LSI4_DTYPE_U8))
            });
            if ok { Some(4) } else { None }
        }
        _ => None,
    }
}

/// Map a swizzled `(subfmt, weight_slice_count, sub64_comp)` bucket to its unique disjoint RDNA 4 `< 16`-KB
/// Matrix-Core kernel family bit (`MC_CALL_FAM_*`).
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan_inner` and `Lsi4Runtime::try_bind_v3_hip_plan_from_exec_meta`.
/// Calls: None (pure integer match table).
#[inline]
pub(super) fn mc_family_bit_for_bucket(subfmt: u8, weight_slice_count: u8, sub64_comp: bool) -> u32 {
    if sub64_comp {
        match subfmt {
            1 | 9 | 20 => MC_CALL_FAM_SUB64_CSP,
            2 | 7 | 8 | 10 | 12 | 13 | 15 | 17 | 25 => MC_CALL_FAM_SUB64_COMP,
            _ => 0,
        }
    } else {
        match subfmt {
            1 | 2 | 3 | 4 | 6 => MC_CALL_FAM_SPARSE,
            5 | 7 | 8 | 9 | 11 => MC_CALL_FAM_SPARSE_INT8,
            10 | 12 | 14 | 20 => MC_CALL_FAM_DIRECT,
            13 | 15 | 17 => MC_CALL_FAM_DIRECT_FP32,
            16 if weight_slice_count == 14 => MC_CALL_FAM_DYADIC_FP32,
            18 | 24 => MC_CALL_FAM_DYADIC_FP32,
            16 | 19 | 21 | 22 | 23 | 25 => MC_CALL_FAM_DYADIC,
            _ => 0,
        }
    }
}

/// Pack `k16_bit` (`bit 8`), `h64_tkind` (`bits [7:0]`), `nat_views` (`bits [10:9]`), and `h64_views`
/// (`bits [12:11]`) into the `u32` `transform_kind` word expected by `launch_h64_quant_act_tiles`.
///
/// Used by: `Lsi4Runtime::exec_mc_single_on_hip`, `Lsi4Runtime::try_exec_matrix_core_hip`, and
/// `Lsi4Runtime::exec_linear_plan`.
/// Calls: None (pure bitwise packing).
#[inline]
pub(super) fn encode_act_quant_transform_kind(
    k16_bit: u32,
    h64_tkind: u32,
    nat_views: u8,
    h64_views: u8,
) -> u32 {
    (k16_bit & ACT_QUANT_K16_ANCHOR_BIT)
        | (h64_tkind & 0xFFu32)
        | (((nat_views & 3) as u32) << 9)
        | (((h64_views & 3) as u32) << 11)
}

/// Compute a fast `O(1)` 64-bit FNV-1a sample hash over head, midpoint, and tail windows of `bytes`
/// to prevent address-reuse (`ABA`) cache collisions when temporary host buffers reuse heap addresses.
///
/// Mathematical exactness: Hashes the exact byte slice for `<= 8,192`-byte tensors and three 256-byte
/// boundary/interior windows mixed with `bytes.len()` for larger tensors.
///
/// Used by: `GpuWeightKey::from_desc`, `Lsi4Runtime::try_get_or_build_v3_hip_plan`, and
/// `Lsi4Runtime::try_get_or_build_raw_mc_hip_plan`.
/// Calls: `u64::wrapping_mul`.
#[inline]
pub(super) fn fast_sample_hash64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mix = |acc: &mut u64, slice: &[u8]| {
        for &b in slice {
            *acc ^= b as u64;
            *acc = acc.wrapping_mul(0x0100_0000_01b3);
        }
    };
    if bytes.len() <= 8192 {
        mix(&mut h, bytes);
    } else {
        let mid = (bytes.len() / 2).saturating_sub(128);
        let tail = bytes.len() - 256;
        mix(&mut h, &bytes[..256]);
        mix(&mut h, &bytes[mid..mid + 256]);
        mix(&mut h, &bytes[tail..]);
    }
    h
}

/// Compute a deterministic, non-zero `64`-bit `tensor_unique_id` for `ColdStagingSlot` tags from
/// `desc`, `host_bytes` (pointer address + length + boundary/interior sample hash), and `sub_salt`.
///
/// `ABA` exactness: Mixes `fast_sample_hash64(host_bytes)` with `host_bytes.as_ptr()`, shape,
/// `native_dtype`, `flags`, `sign_seed_u64`, and `sub_salt` (chunk index) via SplitMix64 avalanche
/// constants so distinct tensors or overwritten host buffers at an identical virtual address never
/// collide in `HipStreamExecWorkspace::cold_staging_slots`.
///
/// Used by: `linear_executor`, `funnel_executor`, and `embedding_executor`.
/// Calls: `fast_sample_hash64`.
#[inline]
pub(super) fn cold_staging_tensor_uid(
    desc: &TensorRuntimeDesc,
    host_bytes: &[u8],
    sub_salt: u64,
) -> u64 {
    let mut z = fast_sample_hash64(host_bytes)
        ^ (host_bytes.as_ptr() as usize as u64).rotate_left(17)
        ^ ((desc.m_rows as u64) << 32 | (desc.k_cols as u64))
        ^ ((desc.native_dtype as u64) << 48 | (desc.flags as u64) << 32)
        ^ desc.sign_seed_u64.rotate_right(11)
        ^ sub_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)).max(1)
}

/// Lookup key for cached raw passthrough HIP/Vulkan weight buffers in `Lsi4Runtime::gpu_cache`.
///
/// Used by: `Lsi4Runtime::try_get_or_upload_hip_resident` and `Lsi4Runtime::try_get_or_upload_vulkan_resident`.
/// Calls: `fast_sample_hash64`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct GpuWeightKey {
    ptr: usize,
    len: usize,
    native_dtype: u8,
    m_rows: u32,
    k_cols: u32,
    sample_hash: u64,
}

impl GpuWeightKey {
    /// Build an `ABA`-safe `GpuWeightKey` from `desc` and `host_bytes`.
    ///
    /// Used by: `try_get_or_upload_hip_resident` and `try_get_or_upload_vulkan_resident`.
    /// Calls: `fast_sample_hash64`.
    #[inline]
    pub(super) fn from_desc(desc: &TensorRuntimeDesc, host_bytes: &[u8]) -> Self {
        Self {
            ptr: host_bytes.as_ptr() as usize,
            len: host_bytes.len(),
            native_dtype: desc.native_dtype,
            m_rows: desc.m_rows,
            k_cols: desc.k_cols,
            sample_hash: fast_sample_hash64(host_bytes),
        }
    }
}

/// Device-resident raw weight buffer cached for AMD HIP execution.
///
/// Used by: `Lsi4Runtime::gpu_cache` and direct HIP linear executors.
/// Calls: None.
pub(super) struct CachedGpuWeight {
    pub(super) hip_buf: Option<HipBuffer<u8>>,
    pub(super) byte_len: usize,
}

/// Lookup key for cached compiled V3 GPU execution plans in `Lsi4Runtime::v3_hip_cache`.
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan`.
/// Calls: None.
enum ExecMetaBindOutcome {
    Bound(Arc<V3HipPlan>),
    Disallowed,
    CompatTranscodeNeeded,
    UnsupportedFallback,
}

/// Host-mapped physical-tail `Plane-B` binding specification (`[base_off .. base_off + byte_len)`)
/// paired with an in-place GPU VRAM prefix (`planes_u8[..base_off]`).
///
/// Used by: `Lsi4Runtime::try_bind_v3_hip_plan_from_exec_meta` and
/// `Lsi4Runtime::create_linear_plan_with_plane_b`.
/// Calls: None.
struct SplitPlaneBSpec<'a> {
    mapped_buf: HipMappedHostBuffer,
    base_off: usize,
    byte_len: usize,
    host_slice: &'a [u8],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct V3PlanKey {
    planes_ptr: usize,
    planes_len: usize,
    sample_hash: u64,
    m_rows: u32,
    k_cols: u32,
    native_dtype: u8,
    disabled_mask: u32,
    scale_ptr: usize,
    qzeros_ptr: usize,
    g_idx_ptr: usize,
    scale_mode: u32,
    scale_cols: usize,
    block_n: usize,
    block_k: usize,
    caller_uses_resident_on_dev: bool,
}

/// Compiled device-resident V3 HIP execution plan owning block/tile directories, `mc_plan_buf`,
/// `plan_desc_buf` (`34` `u32` words), `CSR` outlier arrays, `ExactFunnel` `row_err_buf`, and embedded bias.
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan`, `Lsi4Runtime::create_linear_plan`,
/// `linear_executor`, `embedding_executor`, and `funnel_executor`.
/// Calls: None.
pub(super) struct V3HipPlan {
    pub(super) resident_planes_buf: Option<Arc<HipBuffer<u8>>>,
    pub(super) _blk_dir_a_buf: Option<HipBuffer<u32>>,
    pub(super) _blk_dir_b_buf: Option<HipBuffer<u32>>,
    pub(super) _tile_dir_buf: Option<HipBuffer<u32>>,
    pub(super) mc_plan_buf: Option<HipBuffer<u32>>,
    pub(super) sign_mask_buf: Option<Arc<HipBuffer<u32>>>,
    pub(super) _scale_buf: Option<HipBuffer<u8>>,
    pub(super) _qzeros_buf: Option<HipBuffer<u8>>,
    pub(super) _g_idx_buf: Option<HipBuffer<u8>>,
    pub(super) perm_k_buf: Option<Arc<HipBuffer<u32>>>,
    pub(super) _mapped_plane_b: Option<HipMappedHostBuffer>,
    pub(super) plan_desc_buf: HipBuffer<u32>,
    pub(super) row_err_buf: Option<HipBuffer<f32>>,
    pub(super) all_zero_err: bool,
    pub(super) has_plane_b: bool,
    pub(super) any_h64: bool,
    pub(super) needs_nat: bool,
    pub(super) needs_h64: bool,
    pub(super) nat_views: u8,
    pub(super) h64_views: u8,
    pub(super) needs_x_h64_f32: bool,
    pub(super) can_run_mc_gemm: bool,
    pub(super) mc_fam_flags: u32,
    pub(super) fused_gemv_mode: Option<u8>,
    pub(super) can_run_funnel_mc: bool,
    pub(super) funnel_plane_a_int8_only: bool,
    pub(super) funnel_uses_int8_plane_a: bool,
    pub(super) funnel_b_is_plane_b: bool,
    pub(super) is_strict: bool,
    pub(super) downstream_alpha_f32: f32,
    pub(super) can_run_embed_gpu: bool,
    pub(super) csr_ro_buf: Option<HipBuffer<u32>>,
    pub(super) csr_ck_buf: Option<HipBuffer<u32>>,
    pub(super) csr_v_buf: Option<HipBuffer<f32>>,
    pub(super) _h64_csr_ro_buf: Option<HipBuffer<u32>>,
    pub(super) _h64_csr_ck_buf: Option<HipBuffer<u32>>,
    pub(super) _h64_csr_v_buf: Option<HipBuffer<f32>>,
    pub(super) emb_bias_buf: Option<HipBuffer<u8>>,
    pub(super) emb_bias_dtype: u8,
    pub(super) vram_bytes: usize,
}

/// Lookup key for cached raw quantized Matrix-Core HIP plans (`NVFP4`, `GPTQ`, `AWQ`, `INT8`, `FP8`).
///
/// Used by: `Lsi4Runtime::try_get_or_build_raw_mc_hip_plan`.
/// Calls: None.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct RawMcPlanKey {
    raw_ptr: usize,
    raw_len: usize,
    sample_hash: u64,
    m_rows: u32,
    k_cols: u32,
    native_dtype: u8,
    disabled_mask: u32,
    scale_ptr: usize,
    qzeros_ptr: usize,
    g_idx_ptr: usize,
    scale_dtype: u8,
    zero_dtype: u8,
    scale_mode: u32,
    group_size: usize,
    scale_cols: usize,
    block_n: usize,
    block_k: usize,
    gptq_k_major: bool,
    gptq_v1_plus_one: bool,
}

/// Compiled device-resident Matrix-Core HIP plan for raw quantized weights (`NVFP4`, `GPTQ`, `AWQ`, `W8A8`, `FP8`).
///
/// Used by: `Lsi4Runtime::try_get_or_build_raw_mc_hip_plan`, `Lsi4Runtime::create_linear_plan`, and
/// `Lsi4Runtime::try_exec_matrix_core_hip`.
/// Calls: None.
pub(super) struct RawMcHipPlan {
    pub(super) resident_w_buf: Option<HipBuffer<u8>>,
    pub(super) perm_k_buf: Option<Arc<HipBuffer<u32>>>,
    pub(super) _sorted_g16_buf: Option<HipBuffer<u32>>,
    pub(super) _scale_buf: Option<HipBuffer<u8>>,
    pub(super) _qzeros_buf: Option<HipBuffer<u8>>,
    pub(super) _g_idx_buf: Option<HipBuffer<u8>>,
    pub(super) _csr_ro_buf: Option<HipBuffer<u32>>,
    pub(super) _csr_ck_buf: Option<HipBuffer<u32>>,
    pub(super) _csr_v_buf: Option<HipBuffer<f32>>,
    pub(super) mc_plan_buf: HipBuffer<u32>,
    pub(super) nat_views: u8,
    pub(super) is_raw_mode: bool,
    pub(super) mc_fam_flags: u32,
    pub(super) fused_gemv_mode: Option<u8>,
    pub(super) vram_bytes: usize,
}

/// Registered activation-slicer view requirement for one slot (`0..16`) of a sibling projection group
/// (for example, shared input `X` across `q_proj`, `k_proj`, and `v_proj`, or `gate_proj` and `up_proj`).
///
/// Used by: `Lsi4Runtime::register_sibling_group_req` and `Lsi4Runtime::exec_mc_single_on_hip`.
/// Calls: None.
#[derive(Clone, Default)]
pub(super) struct SiblingSlotReq {
    pub(super) nat_views: u8,
    pub(super) h64_views: u8,
    pub(super) needs_x_h64_f32: bool,
    pub(super) k16_bit: u32,
    pub(super) h64_tkind: u32,
    pub(super) sign_seed_u64: u64,
    pub(super) sign_mask_buf: Option<Arc<HipBuffer<u32>>>,
}

/// Exact `56`-byte `#[repr(C)]` kernel-launch and synchronization telemetry counters matching
/// `include/lsi4_runtime.h::Lsi4RuntimeTelemetry`.
///
/// ABI exactness: Seven consecutive `u64` fields (`7 * 8 = 56` bytes, 8-byte aligned) verified at
/// compile time via `size_of`, `align_of`, and `offset_of!`.
///
/// Used by: `Lsi4Runtime::get_telemetry`, `lsi4_runtime_get_telemetry`, and telemetry parity tests.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lsi4RuntimeTelemetry {
    pub matrix_core_launches: u64,
    pub h64_act_quant_launches: u64,
    pub act_cache_hits: u64,
    pub embed_gpu_launches: u64,
    pub hipblaslt_float_launches: u64,
    pub scratch_unpack_launches: u64,
    pub stream_sync_calls: u64,
}

const _: () = {
    assert!(size_of::<Lsi4RuntimeTelemetry>() == 56);
    assert!(align_of::<Lsi4RuntimeTelemetry>() == 8);
    assert!(offset_of!(Lsi4RuntimeTelemetry, matrix_core_launches) == 0);
    assert!(offset_of!(Lsi4RuntimeTelemetry, h64_act_quant_launches) == 8);
    assert!(offset_of!(Lsi4RuntimeTelemetry, act_cache_hits) == 16);
    assert!(offset_of!(Lsi4RuntimeTelemetry, embed_gpu_launches) == 24);
    assert!(offset_of!(Lsi4RuntimeTelemetry, hipblaslt_float_launches) == 32);
    assert!(offset_of!(Lsi4RuntimeTelemetry, scratch_unpack_launches) == 40);
    assert!(offset_of!(Lsi4RuntimeTelemetry, stream_sync_calls) == 48);
};

/// Pre-parsed host-side `ExactFunnel` directory, scale-folded Cauchy-Schwarz `row_err_f32` bounds,
/// and owned companion scale/zero-point/group-index tables bound once inside `Lsi4LinearPlan` for
/// host/F64 funnel execution (`0` per-call directory parsing or companion copies).
///
/// Used by: `Lsi4Runtime::create_linear_plan` and `Lsi4Runtime::exec_lm_head_funnel_plan_with_mem`.
/// Calls: `AuxCompanionHost`.
pub(super) struct PreboundHostFunnel {
    pub(super) entries: Vec<V3PlaneEntry>,
    pub(super) row_err_f32: Vec<f32>,
    pub(super) scale: Option<Vec<u8>>,
    pub(super) qzeros: Option<Vec<u8>>,
    pub(super) g_idx: Option<Vec<u32>>,
}

impl PreboundHostFunnel {
    /// Borrow the pre-materialized companion slices as a zero-allocation `AuxCompanionHost` view.
    ///
    /// Used by: `Lsi4Runtime::exec_lm_head_funnel_plan_with_mem`.
    /// Calls: `std::borrow::Cow::Borrowed`.
    #[inline]
    pub(super) fn as_aux_comp<'a>(&'a self, aux: &'a ResolvedAux) -> AuxCompanionHost<'a> {
        AuxCompanionHost {
            aux,
            scale: self.scale.as_deref().map(std::borrow::Cow::Borrowed),
            qzeros: self.qzeros.as_deref().map(std::borrow::Cow::Borrowed),
            g_idx: self.g_idx.as_deref().map(std::borrow::Cow::Borrowed),
        }
    }
}

/// Fast-path dispatch variant bound once inside `Lsi4LinearPlan` at `create_linear_plan` time.
///
/// Retains owning `Arc` / `HipBuffer` handles so raw device pointers (`planes_dev`, `mc_plan_dev`,
/// `bias_dev`) remain valid for the entire lifetime of the `Lsi4LinearPlan`.
///
/// Used by: `Lsi4Runtime::create_linear_plan`, `Lsi4Runtime::exec_linear_plan`, and
/// `Lsi4Runtime::exec_lm_head_funnel_plan`.
/// Calls: None.
/// Return `true` when a strict-mode `BF16` / `FP16` linear projection may enter `Bf16Fast` / `Fp16Fast`.
///
/// Permits `0`-CSR projections at any size, projections above `128` tiles, and `BF16` projections
/// with `total_tiles >= 64` (such as `OLMoE` `[64, 2048]` `128`-tile `mlp.gate`) whose sparse
/// outliers are all exact representable `BF16` values (`(vb & 0xFFFF) == 0 && exp <= 246`), while
/// keeping `< 64`-tile synthetic strict CSR matrices on `StrictBf16Fp16`.
///
/// Used by: `Lsi4Runtime::try_build_vulkan_linear_plan_v3` and `plan_binder` unit tests.
/// Calls: None.
#[inline]
pub(super) fn can_allow_vulkan_bf16_strict_fast(
    d: u8,
    has_csr: bool,
    total_tiles: usize,
    all_csr_bf16_exact: bool,
) -> bool {
    !has_csr || total_tiles > 128 || (d == LSI4_DTYPE_BF16 && total_tiles >= 64 && all_csr_bf16_exact)
}

/// Select the canonical `VulkanLinearFamily` for a parsed Version 0.3 compressed linear projection.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn select_v3_vulkan_linear_family(
    d: u8,
    eff_is_strict: bool,
    allow_bf16_strict_fast: bool,
    has_block64_a: bool,
    has_plane_b: bool,
    any_h64: bool,
    has_h64_csr: bool,
    all_bf16_fast: bool,
    all_fp16_fast: bool,
    all_swiz_int_unpack: bool,
) -> VulkanLinearFamily {
    if matches!(d, LSI4_DTYPE_F32 | LSI4_DTYPE_F64)
        || RuntimeIntPrecisionTier::select(d, d).uses_bfp24()
    {
        VulkanLinearFamily::StrictFp32U128
    } else if has_block64_a || has_plane_b || has_h64_csr {
        VulkanLinearFamily::StrictBf16Fp16
    } else if all_bf16_fast && (!eff_is_strict || allow_bf16_strict_fast) {
        VulkanLinearFamily::Bf16Fast
    } else if all_fp16_fast && (!eff_is_strict || allow_bf16_strict_fast) {
        VulkanLinearFamily::Fp16Fast
    } else if eff_is_strict && (matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16) || any_h64) {
        VulkanLinearFamily::StrictBf16Fp16
    } else if all_swiz_int_unpack {
        VulkanLinearFamily::PrequantInt
    } else {
        VulkanLinearFamily::StrictBf16Fp16
    }
}

/// Dispatch kernel family resolved once at load time for a precompiled Vulkan linear plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VulkanLinearFamily {
    /// Fast swizzled `BF16` (`subfmt 22/21/16`, `0` `u128`).
    Bf16Fast,
    /// Pure-integer `BF16 two-plane (`subfmt 32`)` (`TILE_SUBFMT_BF16_TWO_PLANE_4BIT = 32`, `1,424 B/tile`, `0 OpTypeFloat`).
    Bf16TwoPlane4Bit,
    /// Fast swizzled `FP16` (`subfmt 23/19/20`, `0` `u128`).
    Fp16Fast,
    /// Pre-quantized swizzled integer/FP4/FP8 (`NVFP4`, `GPTQ`, `AWQ`, `W8A8`, `FP8`, `subfmt 1/2/3/5/7/8/14/25`).
    PrequantInt,
    /// Strict bitwise pure-integer `BF16`/`FP16` (`StickyAccI64`, `0` `u128`).
    StrictBf16Fp16,
    /// Isolated `FP32` pure-integer (`StickySuperAccI128`).
    StrictFp32U128,
    /// Native `T7 Passthrough` across all `7` input dtypes.
    RawPassthrough,
}

/// In-place (zero-copy `256 B`-aligned) or once-sliced `VkBuffer` sub-bindings for a uniform
/// `TILE_SUBFMT_BF16_TWO_PLANE_4BIT` (`subfmt 32`) plane (`tiles`, `row_offs`, `row_csr`).
pub(super) struct Bf16TwoPlaneBuffers {
    pub(super) tiles_slice: Option<VulkanDeviceBuffer>,
    pub(super) row_offs_slice: Option<VulkanDeviceBuffer>,
    pub(super) row_csr_slice: Option<VulkanDeviceBuffer>,
    pub(super) tiles_rel: u64,
    pub(super) tiles_len: u64,
    pub(super) row_offs_rel: u64,
    pub(super) row_offs_len: u64,
    pub(super) row_csr_rel: u64,
    pub(super) row_csr_len: u64,
}

impl Bf16TwoPlaneBuffers {
    #[inline]
    pub(super) fn resolve_bindings(
        &self,
        planes_bind: (VkBuffer, u64, u64),
    ) -> ((VkBuffer, u64, u64), (VkBuffer, u64, u64), (VkBuffer, u64, u64)) {
        let b_tiles = self
            .tiles_slice
            .as_ref()
            .map(VulkanBackend::buf_binding)
            .unwrap_or((planes_bind.0, planes_bind.1 + self.tiles_rel, self.tiles_len));
        let b_row_offs = self
            .row_offs_slice
            .as_ref()
            .map(VulkanBackend::buf_binding)
            .unwrap_or((planes_bind.0, planes_bind.1 + self.row_offs_rel, self.row_offs_len));
        let b_row_csr = self
            .row_csr_slice
            .as_ref()
            .map(VulkanBackend::buf_binding)
            .unwrap_or((planes_bind.0, planes_bind.1 + self.row_csr_rel, self.row_csr_len));
        (b_tiles, b_row_offs, b_row_csr)
    }
}

/// Grow-only scratch buffers for casting non-`BF16` activations/outputs around `record_linear_bf16_two_plane_bf16`
/// and `record_funnel_bf16_two_plane_bf16`.
#[derive(Default)]
pub(super) struct Bf16TwoPlaneCastScratch {
    pub(super) x_bf16_buf: Option<(usize, VulkanDeviceBuffer)>,
    pub(super) y_bf16_buf: Option<(usize, VulkanDeviceBuffer)>,
    pub(super) y_out_buf: Option<(usize, VulkanDeviceBuffer)>,
}

impl Bf16TwoPlaneCastScratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_bf16_op_with_casts<F>(
        scratch_lock: &Mutex<Option<Bf16TwoPlaneCastScratch>>,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        x_bind: (VkBuffer, u64, u64),
        y_bind: (VkBuffer, u64, u64),
        bias_bind: Option<(VkBuffer, u64, u64)>,
        bias_dtype: u8,
        m: u32,
        n_tokens: u32,
        k: u32,
        act_dtype: u8,
        out_dtype: u8,
        out_row_stride: u32,
        unit_post_scale: bool,
        total_scale: f32,
        bf16_op: F,
    ) -> Result<(), String>
    where
        F: FnOnce(
            &mut crate::backends::vulkan::VulkanCommandGraph,
            (VkBuffer, u64, u64),
            Option<(VkBuffer, u64, u64)>,
            (VkBuffer, u64, u64),
            u8,
            u32,
        ) -> Result<(), String>,
    {
        if act_dtype == LSI4_DTYPE_BF16 && out_dtype == LSI4_DTYPE_BF16 && unit_post_scale {
            return bf16_op(graph, x_bind, bias_bind, y_bind, bias_dtype, out_row_stride);
        }
        let mut sc_guard = scratch_lock.lock().unwrap();
        let sc = sc_guard.get_or_insert_with(Bf16TwoPlaneCastScratch::default);
        let eff_x = if act_dtype != LSI4_DTYPE_BF16 {
            let x_bf16_bytes = ((n_tokens as usize) * (k as usize) * 2).max(16);
            if sc
                .x_bf16_buf
                .as_ref()
                .is_none_or(|(cap, _)| *cap < x_bf16_bytes)
            {
                sc.x_bf16_buf = Some((
                    x_bf16_bytes,
                    vk.create_rw_uninit_buf("vk_bf16_two_plane_cast_x", x_bf16_bytes)?,
                ));
            }
            let x_bf16 = VulkanBackend::buf_binding(&sc.x_bf16_buf.as_ref().unwrap().1);
            let dtypes_pk = (act_dtype as u32)
                | ((LSI4_DTYPE_F32 as u32) << 8)
                | ((LSI4_DTYPE_BF16 as u32) << 24);
            vk.record_backbone_elem_residual_and_fusion(
                graph,
                x_bind,
                None,
                None,
                x_bf16,
                2,
                n_tokens * k,
                0,
                1,
                0,
                dtypes_pk,
                1,
                0,
                0,
                1.0,
                0.0,
            )?;
            graph.cmd_barrier_compute_rw();
            x_bf16
        } else {
            x_bind
        };

        let eff_stride = if out_row_stride == 0 { m } else { out_row_stride };
        if out_dtype == LSI4_DTYPE_BF16 && unit_post_scale {
            return bf16_op(graph, eff_x, bias_bind, y_bind, bias_dtype, out_row_stride);
        }

        let y_bf16_bytes = ((n_tokens as usize) * (m as usize) * 2).max(16);
        if sc
            .y_bf16_buf
            .as_ref()
            .is_none_or(|(cap, _)| *cap < y_bf16_bytes)
        {
            sc.y_bf16_buf = Some((
                y_bf16_bytes,
                vk.create_rw_uninit_buf("vk_bf16_two_plane_cast_y", y_bf16_bytes)?,
            ));
        }
        let y_bf16 = VulkanBackend::buf_binding(&sc.y_bf16_buf.as_ref().unwrap().1);
        let pass_bias = if unit_post_scale { bias_bind } else { None };
        let pass_bdt = if unit_post_scale { bias_dtype } else { 0 };
        bf16_op(graph, eff_x, pass_bias, y_bf16, pass_bdt, m)?;
        graph.cmd_barrier_compute_rw();

        let (add_bias, add_bdt, beta) = if !unit_post_scale {
            if let Some(bb) = bias_bind.filter(|_| bias_dtype != 0) {
                (Some(bb), bias_dtype, 1.0f32)
            } else {
                (None, LSI4_DTYPE_F32, 0.0f32)
            }
        } else {
            (None, LSI4_DTYPE_F32, 0.0f32)
        };
        let dtypes_pk = (LSI4_DTYPE_BF16 as u32)
            | ((add_bdt as u32) << 8)
            | ((out_dtype as u32) << 24);
        let dim0 = if add_bias.is_some() { n_tokens } else { 0 };
        let dim1 = if add_bias.is_some() { m } else { 1 };
        if eff_stride == m {
            return vk.record_backbone_elem_residual_and_fusion(
                graph,
                y_bf16,
                add_bias,
                None,
                y_bind,
                2,
                n_tokens * m,
                dim0,
                dim1,
                0,
                dtypes_pk,
                1,
                0,
                0,
                total_scale,
                beta,
            );
        }
        let out_eb = dtype_byte_len(out_dtype, 1);
        let out_tmp_bytes = ((n_tokens as usize) * (m as usize) * out_eb).max(16);
        if sc
            .y_out_buf
            .as_ref()
            .is_none_or(|(cap, _)| *cap < out_tmp_bytes)
        {
            sc.y_out_buf = Some((
                out_tmp_bytes,
                vk.create_rw_uninit_buf("vk_bf16_two_plane_cast_out", out_tmp_bytes)?,
            ));
        }
        let y_tmp = VulkanBackend::buf_binding(&sc.y_out_buf.as_ref().unwrap().1);
        vk.record_backbone_elem_residual_and_fusion(
            graph,
            y_bf16,
            add_bias,
            None,
            y_tmp,
            2,
            n_tokens * m,
            dim0,
            dim1,
            0,
            dtypes_pk,
            1,
            0,
            0,
            total_scale,
            beta,
        )?;
        graph.cmd_barrier_compute_to_transfer();
        let row_bytes = (m as u64) * (out_eb as u64);
        let stride_bytes = (eff_stride as u64) * (out_eb as u64);
        let mut regions = Vec::with_capacity(n_tokens as usize);
        for tok in 0..(n_tokens as u64) {
            regions.push(crate::backends::vulkan::loader::VkBufferCopy {
                src_offset: tok * row_bytes,
                dst_offset: y_bind.1 + tok * stride_bytes,
                size: row_bytes,
            });
        }
        graph.cmd_copy_buffer_regions(y_tmp.0, y_bind.0, &regions);
        graph.cmd_barrier_transfer_to_compute();
        Ok(())
    }
}

/// Grow-only scratch buffers for narrowing device-resident `I64` token IDs and casting non-`BF16`
/// outputs around `record_embed_gather_bf16_two_plane_bf16`.
#[derive(Default)]
pub(super) struct Bf16TwoPlaneEmbedScratch {
    pub(super) ids_u32_buf: Option<(usize, VulkanDeviceBuffer)>,
    pub(super) out_bf16_buf: Option<(usize, VulkanDeviceBuffer)>,
}

impl Bf16TwoPlaneEmbedScratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_gather(
        scratch_lock: &Mutex<Option<Bf16TwoPlaneEmbedScratch>>,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        planes_bind: (VkBuffer, u64, u64),
        two_plane_bf16: &Bf16TwoPlaneBuffers,
        bias_bind: Option<(VkBuffer, u64, u64)>,
        bias_dtype: u8,
        b_ids: (VkBuffer, u64, u64),
        id_d: u8,
        b_y: (VkBuffer, u64, u64),
        out_dtype: u8,
        v_rows: u32,
        k: u32,
        n_tokens: u32,
        post_scale: f32,
    ) -> Result<(), String> {
        let (b_tiles, b_row_offs, b_row_csr) = two_plane_bf16.resolve_bindings(planes_bind);
        let mut sc_guard = scratch_lock.lock().unwrap();
        let sc = sc_guard.get_or_insert_with(Bf16TwoPlaneEmbedScratch::default);
        let eff_ids = if id_d == crate::common::dtypes::LSI4_DTYPE_I64 {
            let ids_u32_bytes = ((n_tokens as usize) * 4).max(16);
            if sc
                .ids_u32_buf
                .as_ref()
                .is_none_or(|(cap, _)| *cap < ids_u32_bytes)
            {
                sc.ids_u32_buf = Some((
                    ids_u32_bytes,
                    vk.create_rw_uninit_buf("vk_bf16_two_plane_embed_ids_u32", ids_u32_bytes)?,
                ));
            }
            let b_u32 = VulkanBackend::buf_binding(&sc.ids_u32_buf.as_ref().unwrap().1);
            if n_tokens > 0 {
                graph.cmd_barrier_compute_to_transfer();
                let mut regions = Vec::with_capacity(n_tokens as usize);
                for tok in 0..(n_tokens as u64) {
                    regions.push(crate::backends::vulkan::loader::VkBufferCopy {
                        src_offset: b_ids.1 + tok * 8,
                        dst_offset: tok * 4,
                        size: 4,
                    });
                }
                graph.cmd_copy_buffer_regions(b_ids.0, b_u32.0, &regions);
                graph.cmd_barrier_transfer_to_compute();
            }
            b_u32
        } else {
            b_ids
        };
        let unit_post_scale = post_scale == 1.0f32;
        if out_dtype == LSI4_DTYPE_BF16 && unit_post_scale {
            vk.record_embed_gather_bf16_two_plane_bf16(
                graph, b_tiles, b_row_offs, b_row_csr, eff_ids, b_y, v_rows, k, n_tokens,
            )?;
            if let Some(bb) = bias_bind.filter(|_| bias_dtype != 0) {
                graph.cmd_barrier_compute_rw();
                let dtypes_pk = (LSI4_DTYPE_BF16 as u32)
                    | ((bias_dtype as u32) << 8)
                    | ((LSI4_DTYPE_BF16 as u32) << 24);
                vk.record_backbone_elem_residual_and_fusion(
                    graph,
                    b_y,
                    Some(bb),
                    None,
                    b_y,
                    2,
                    n_tokens * k,
                    n_tokens,
                    k,
                    0,
                    dtypes_pk,
                    1,
                    0,
                    0,
                    1.0,
                    1.0,
                )?;
            }
        } else {
            let out_bf16_bytes = ((n_tokens as usize) * (k as usize) * 2).max(16);
            if sc
                .out_bf16_buf
                .as_ref()
                .is_none_or(|(cap, _)| *cap < out_bf16_bytes)
            {
                sc.out_bf16_buf = Some((
                    out_bf16_bytes,
                    vk.create_rw_uninit_buf("vk_bf16_two_plane_embed_out_bf16", out_bf16_bytes)?,
                ));
            }
            let out_bf16 = VulkanBackend::buf_binding(&sc.out_bf16_buf.as_ref().unwrap().1);
            vk.record_embed_gather_bf16_two_plane_bf16(
                graph, b_tiles, b_row_offs, b_row_csr, eff_ids, out_bf16, v_rows, k, n_tokens,
            )?;
            graph.cmd_barrier_compute_rw();
            if let Some(bb) = bias_bind.filter(|_| bias_dtype != 0) {
                let dtypes_pk = (LSI4_DTYPE_BF16 as u32)
                    | ((bias_dtype as u32) << 8)
                    | ((out_dtype as u32) << 24);
                vk.record_backbone_elem_residual_and_fusion(
                    graph,
                    out_bf16,
                    Some(bb),
                    None,
                    b_y,
                    2,
                    n_tokens * k,
                    n_tokens,
                    k,
                    0,
                    dtypes_pk,
                    1,
                    0,
                    0,
                    post_scale,
                    1.0,
                )?;
            } else {
                let dtypes_pk = (LSI4_DTYPE_BF16 as u32)
                    | ((LSI4_DTYPE_F32 as u32) << 8)
                    | ((out_dtype as u32) << 24);
                vk.record_backbone_elem_residual_and_fusion(
                    graph,
                    out_bf16,
                    None,
                    None,
                    b_y,
                    2,
                    n_tokens * k,
                    0,
                    1,
                    0,
                    dtypes_pk,
                    1,
                    0,
                    0,
                    post_scale,
                    0.0,
                )?;
            }
        }
        Ok(())
    }
}

#[inline]
pub(super) fn is_valid_bf16_two_plane_header(
    e0: &V3PlaneEntry,
    s0: &SwizzledTilePlaneHeader,
    m: usize,
    k: usize,
) -> bool {
    if m == 0 || k == 0 {
        return false;
    }
    let bpr = k.div_ceil(64);
    let tiles_m = m.div_ceil(16);
    let expected_tiles = tiles_m.saturating_mul(bpr);
    let m_pad16 = tiles_m.saturating_mul(16);
    let num_chunks_64k = k.div_ceil(65_536).max(1);
    let min_tiles_bytes = expected_tiles.saturating_mul(BF16_TWO_PLANE_4BIT_TILE_BYTES);
    let min_row_offs_bytes = num_chunks_64k
        .saturating_mul(m_pad16)
        .saturating_add(1)
        .saturating_mul(4);
    s0.subfmt == TILE_SUBFMT_BF16_TWO_PLANE_4BIT
        && s0.scale_fmt == TILE_SCALE_EXP8_16
        && s0.weight_slice_count == 4
        && s0.aux_stride_64 == 0
        && s0.idx_offset == 0
        && (s0.tile_count as usize) == expected_tiles
        && (s0.blocks_per_row as usize) == bpr
        && s0.weight_slice_offset <= s0.aux_offset
        && s0.aux_offset <= s0.scale_offset
        && s0.scale_offset <= e0.byte_len_u32
        && ((s0.aux_offset - s0.weight_slice_offset) as usize) >= min_tiles_bytes
        && ((s0.scale_offset - s0.aux_offset) as usize) >= min_row_offs_bytes
}

/// Bind uniform `TILE_SUBFMT_BF16_TWO_PLANE_4BIT` (`subfmt 32`) `tiles`, `row_offs`, and `row_csr` sub-buffers
/// directly in place inside `planes_buf` / `planes_dmabuf` whenever all offsets satisfy
/// `minStorageBufferOffsetAlignment`; slice once at bind time only if unaligned or undersized.
pub(super) fn bind_bf16_two_plane_buffers(
    vk: &VulkanBackend,
    planes_buf: Option<&VulkanDeviceBuffer>,
    planes_dmabuf: Option<&Arc<VulkanImportedDmabuf>>,
    planes_host_slice: Option<&[u8]>,
    e0: &V3PlaneEntry,
    s0: &SwizzledTilePlaneHeader,
) -> Result<Bf16TwoPlaneBuffers, String> {
    let plane_off = e0.offset_u32 as u64;
    let tiles_rel = plane_off + (s0.weight_slice_offset as u64);
    let tiles_raw_len = (s0.aux_offset - s0.weight_slice_offset) as u64;
    let tiles_len = tiles_raw_len.max(16);
    let row_offs_rel = plane_off + (s0.aux_offset as u64);
    let row_offs_raw_len = (s0.scale_offset - s0.aux_offset) as u64;
    let row_offs_len = row_offs_raw_len.max(16);
    let row_csr_rel = plane_off + (s0.scale_offset as u64);
    let row_csr_raw_len = (e0.byte_len_u32 - s0.scale_offset) as u64;
    let row_csr_len = row_csr_raw_len.max(16);

    let planes_bind = if let Some(b) = planes_buf {
        VulkanBackend::buf_binding(b)
    } else if let Some(d) = planes_dmabuf {
        VulkanBackend::dmabuf_binding(d)
    } else {
        return Err("missing Vulkan planes buffer for subfmt 32".to_string());
    };
    let align = vk.caps().min_storage_buffer_offset_alignment.max(4);
    let in_place_ok = ((planes_bind.1 + tiles_rel) % align) == 0
        && ((planes_bind.1 + row_offs_rel) % align) == 0
        && ((planes_bind.1 + row_csr_rel) % align) == 0
        && tiles_rel.saturating_add(tiles_len) <= planes_bind.2
        && row_offs_rel.saturating_add(row_offs_len) <= planes_bind.2
        && row_csr_rel.saturating_add(row_csr_len) <= planes_bind.2;

    if in_place_ok {
        return Ok(Bf16TwoPlaneBuffers {
            tiles_slice: None,
            row_offs_slice: None,
            row_csr_slice: None,
            tiles_rel,
            tiles_len,
            row_offs_rel,
            row_offs_len,
            row_csr_rel,
            row_csr_len,
        });
    }

    let copy_sub_from_dev = |label: &str, rel: u64, raw_len: u64| -> Result<VulkanDeviceBuffer, String> {
        let alloc_len = (raw_len as usize).max(16);
        let dst = vk.create_rw_zero_buf(label, alloc_len)?;
        if raw_len > 0 {
            let mut g = vk.create_reusable_graph()?;
            g.begin(false)?;
            g.cmd_copy_buffer(planes_bind.0, dst.raw_buffer(), planes_bind.1 + rel, 0, raw_len);
            g.cmd_barrier_transfer_to_compute();
            g.end()?;
            let _ = vk.submit_graph_and_wait(&g)?;
        }
        Ok(dst)
    };
    let slice_region = |label: &str, rel: u64, raw_len: u64| -> Result<VulkanDeviceBuffer, String> {
        if let Some(hs) = planes_host_slice {
            let start = rel as usize;
            let end = start.saturating_add(raw_len as usize);
            if raw_len > 0 && end <= hs.len() {
                return vk.create_ro_bytes_padded(label, &hs[start..end]);
            } else if raw_len == 0 {
                return vk.create_rw_zero_buf(label, 16);
            }
        }
        copy_sub_from_dev(label, rel, raw_len)
    };

    Ok(Bf16TwoPlaneBuffers {
        tiles_slice: Some(slice_region("vk_bf16_two_plane_tiles", tiles_rel, tiles_raw_len)?),
        row_offs_slice: Some(slice_region("vk_bf16_two_plane_row_offs", row_offs_rel, row_offs_raw_len)?),
        row_csr_slice: Some(slice_region("vk_bf16_two_plane_row_csr", row_csr_rel, row_csr_raw_len)?),
        tiles_rel: 0,
        tiles_len,
        row_offs_rel: 0,
        row_offs_len,
        row_csr_rel: 0,
        row_csr_len,
    })
}

/// Precompiled zero-parse Vulkan `1.3+` linear execution handle owning persistent VRAM weight
/// planes, `mc_plan` metadata, optional `tile_dir`/companion/CSR/bias buffers, and a reusable
/// `VulkanCommandGraphRing` (`0` per-token allocations, `0` scratch unpacks, `0` host syncs on GPU buffers).
///
/// Drop order safety: `exec_ring` and `captured_nodes` are declared BEFORE all GPU buffer fields
/// so Rust's declaration-order `Drop` glue waits on all in-flight command buffers and releases
/// captured host nodes before destroying any `VkBuffer` or imported DMA-BUF handle.
/// Drop guard placed as the LAST field of persistent Vulkan plans so `dmabuf_cache.clear()` runs
/// strictly AFTER `exec_ring` waits on all in-flight command buffers, eliminating stale PyTorch
/// CUDA-pointer aliasing across sequential model loads with `0` steady-state decode overhead.
pub(super) struct ClearDmabufCacheOnDrop(pub(super) Arc<VulkanForeignBufferCache>);

impl Drop for ClearDmabufCacheOnDrop {
    fn drop(&mut self) {
        self.0.clear();
    }
}

pub(super) struct VulkanLinearPlan {
    pub(super) exec_ring: Mutex<VulkanCommandGraphRing>,
    pub(super) captured_nodes: Mutex<Vec<Arc<VulkanCapturedHostNode>>>,
    pub(super) family: VulkanLinearFamily,
    pub(super) planes_buf: Option<VulkanDeviceBuffer>,
    pub(super) planes_dmabuf: Option<Arc<VulkanImportedDmabuf>>,
    pub(super) plane_b_host: Option<VulkanMappedHostBuffer>,
    pub(super) plane_b_rel_off: u64,
    pub(super) plane_b_byte_len: u32,
    pub(super) mc_plan_buf: Option<VulkanDeviceBuffer>,
    pub(super) tile_dir_buf: Option<VulkanDeviceBuffer>,
    pub(super) sign_mask_buf: Option<VulkanDeviceBuffer>,
    pub(super) h64_scratch: Mutex<Option<(u32, VulkanDeviceBuffer)>>,
    pub(super) scale_buf: Option<VulkanDeviceBuffer>,
    pub(super) qzeros_buf: Option<VulkanDeviceBuffer>,
    pub(super) g_idx_buf: Option<VulkanDeviceBuffer>,
    pub(super) csr_ro_buf: Option<VulkanDeviceBuffer>,
    pub(super) csr_col_buf: Option<VulkanDeviceBuffer>,
    pub(super) csr_val_buf: Option<VulkanDeviceBuffer>,
    pub(super) bias_buf: Option<VulkanDeviceBuffer>,
    pub(super) bias_dtype: u8,
    pub(super) native_dtype: u8,
    pub(super) tensor_scale_secondary: f32,
    pub(super) post_scale_f32: f32,
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) scale_cfg: u32,
    pub(super) group_size_pk: u32,
    pub(super) scale_cols: u32,
    pub(super) sign_seed_u64: u64,
    pub(super) transform_kind: u32,
    pub(super) any_h64_swiz: bool,
    pub(super) has_h64_csr: bool,
    pub(super) gidx_g16: bool,
    pub(super) use_u128_companion: bool,
    pub(super) eff_is_strict: bool,
    pub(super) torch_stage_rne: bool,
    pub(super) supports_bf16_plane_a_draft: bool,
    pub(super) can_uni_split15_fast: bool,
    pub(super) can_uni_shifted_2bit_fast: bool,
    pub(super) can_uni_int8_funnel_n1: bool,
    pub(super) uni_tapered_subfmt: u8,
    pub(super) fp16_inline_pc: Option<(u32, [u32; 13])>,
    pub(super) tile_packed_csr: bool,
    pub(super) bf16_two_plane: Option<Bf16TwoPlaneBuffers>,
    pub(super) bf16_two_plane_cast_scratch: Mutex<Option<Bf16TwoPlaneCastScratch>>,
    pub(super) bf16_two_plane_embed_scratch: Mutex<Option<Bf16TwoPlaneEmbedScratch>>,
    pub(super) _dmabuf_cache_guard: ClearDmabufCacheOnDrop,
}

impl VulkanLinearPlan {
    #[inline]
    pub(super) fn planes_binding(&self) -> (VkBuffer, u64, u64) {
        if let Some(ref b) = self.planes_buf {
            VulkanBackend::buf_binding(b)
        } else {
            VulkanBackend::dmabuf_binding(self.planes_dmabuf.as_ref().unwrap())
        }
    }

    #[inline]
    pub(super) fn plane_b_binding(&self) -> Option<(VkBuffer, u64, u64)> {
        let pb = self.plane_b_host.as_ref()?;
        let (buf, base_off, total_len) = VulkanBackend::mapped_host_binding(pb);
        let rel = self.plane_b_rel_off;
        let len = total_len.saturating_sub(rel).max(16);
        Some((buf, base_off + rel, len))
    }

    /// Return a `Bf16TwoPlaneBatchLinearItem` when this `VulkanLinearPlan` qualifies for shared-activation
    /// parallel `BF16 two-plane (`subfmt 32`)` dispatch (`Q+K+V` or `gate+up` on either the fused `N <= BF16_TWO_PLANE_FUSED_MAX_N`
    /// path or the fused Tier A `CoopMat` path at `N > BF16_TWO_PLANE_FUSED_MAX_N`).
    pub(super) fn try_bf16_two_plane_batch_item(
        &self,
        vk: &VulkanBackend,
        y_bind: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Option<(u32, crate::backends::vulkan::Bf16TwoPlaneBatchLinearItem)> {
        if !matches!(self.family, VulkanLinearFamily::Bf16TwoPlane4Bit)
            || act_dtype != LSI4_DTYPE_BF16
            || out_dtype != LSI4_DTYPE_BF16
            || self.tensor_scale_secondary != 1.0f32
            || self.post_scale_f32 != 1.0f32
            || self.m == 0
            || self.k == 0
            || n_tokens == 0
            || n_tokens > crate::backends::vulkan::BF16_TWO_PLANE_MAX_N_CHUNK
            || !(vk.bf16_two_plane_use_fused_path(n_tokens) || vk.bf16_two_plane_can_use_coop_path(n_tokens))
        {
            return None;
        }
        let align = vk.caps().min_storage_buffer_offset_alignment.max(4);
        if (y_bind.1 % align) != 0 || (y_bind.2 != u64::MAX && (y_bind.2 % 4) != 0) {
            return None;
        }
        let two_plane_bf16 = self.bf16_two_plane.as_ref()?;
        let planes_bind = self.planes_binding();
        let (b_tiles, b_row_offs, b_row_csr) = two_plane_bf16.resolve_bindings(planes_bind);
        let b_bias = self.bias_buf.as_ref().map(VulkanBackend::buf_binding);
        Some((
            self.k,
            crate::backends::vulkan::Bf16TwoPlaneBatchLinearItem {
                b_tiles,
                b_row_offs,
                b_row_csr,
                b_bias,
                b_out: y_bind,
                m: self.m,
                bias_dtype: self.bias_dtype,
            },
        ))
    }

    /// Record this precompiled `VulkanLinearPlan` directly into an open `VulkanCommandGraph`
    /// (`0` intermediate queue submits, `0` host syncs — shared by `conv_executor` to fuse
    /// `im2col -> linear_plan -> nhwc_to_nchw` into one command buffer).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_dispatch(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        x_bind: (VkBuffer, u64, u64),
        y_bind: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        self.record_dispatch_strided_ex(
            vk, graph, x_bind, y_bind, act_dtype, out_dtype, n_tokens, self.m, false, false,
        )
    }

    /// Record this precompiled `VulkanLinearPlan` into `graph` with explicit `draft_plane_a` and
    /// `is_prefill_gemm` flags (`is_prefill_gemm == true` strictly on non-speculative prompt prefill).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph_ex(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        x_bind: (VkBuffer, u64, u64),
        y_bind: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        draft_plane_a: bool,
        is_prefill_gemm: bool,
    ) -> Result<(), String> {
        self.record_dispatch_strided_ex(
            vk,
            graph,
            x_bind,
            y_bind,
            act_dtype,
            out_dtype,
            n_tokens,
            self.m,
            draft_plane_a,
            is_prefill_gemm,
        )
    }

    /// Record this precompiled `VulkanLinearPlan` into `graph` with explicit `out_row_stride`
    /// (`self.m` for standalone `[N, M]` outputs, or `m_total` for row-chunked `L3MC` slices).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_dispatch_strided_ex(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        x_bind: (VkBuffer, u64, u64),
        y_bind: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        out_row_stride: u32,
        draft_plane_a: bool,
        _is_prefill_gemm: bool,
    ) -> Result<(), String> {
        let (ps_sig32, ps_ef) =
            crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32(
                self.tensor_scale_secondary,
                self.post_scale_f32,
            );
        let dtypes_packed = (act_dtype as u32)
            | ((out_dtype as u32) << 8)
            | ((self.bias_dtype as u32) << 16)
            | ((self.native_dtype as u32) << 24);
        let call_flags = MC_CALL_WRITE_ROWMAJOR_TYPED
            | if self.csr_ro_buf.is_some() || self.has_h64_csr {
                MC_CALL_INLINE_CSR
            } else {
                0
            }
            | if self.torch_stage_rne && !(self.eff_is_strict && n_tokens <= 4) {
                LSI4_MC_CALL_TORCH_STAGE_RNE
            } else {
                0
            }
            | if draft_plane_a && self.supports_bf16_plane_a_draft && n_tokens == 1 {
                LSI4_MC_CALL_PLANE_A_DRAFT
            } else {
                0
            };
        let planes_bind = self.planes_binding();
        let pb_bind = self.plane_b_binding();
        let mc_bind = self.mc_plan_buf.as_ref().map(VulkanBackend::buf_binding);
        let td_bind = self.tile_dir_buf.as_ref().map(VulkanBackend::buf_binding);
        let sc_bind = self.scale_buf.as_ref().map(VulkanBackend::buf_binding);
        let qz_bind = self.qzeros_buf.as_ref().map(VulkanBackend::buf_binding);
        let gi_bind = self.g_idx_buf.as_ref().map(VulkanBackend::buf_binding);
        let csr_ro = self.csr_ro_buf.as_ref().map(VulkanBackend::buf_binding);
        let csr_ck = self.csr_col_buf.as_ref().map(VulkanBackend::buf_binding);
        let csr_v = self.csr_val_buf.as_ref().map(VulkanBackend::buf_binding);
        let b_bind = self.bias_buf.as_ref().map(VulkanBackend::buf_binding);
        let m = self.m;
        let k = self.k;

        match self.family {
            VulkanLinearFamily::Bf16TwoPlane4Bit => {
                let two_plane_bf16 = self
                    .bf16_two_plane
                    .as_ref()
                    .ok_or_else(|| "missing bf16_two_plane buffers for Bf16TwoPlane4Bit".to_string())?;
                let (b_tiles, b_row_offs, b_row_csr) = two_plane_bf16.resolve_bindings(planes_bind);
                let unit_post_scale =
                    self.tensor_scale_secondary == 1.0f32 && self.post_scale_f32 == 1.0f32;
                let total_scale = self.tensor_scale_secondary * self.post_scale_f32;
                Bf16TwoPlaneCastScratch::exec_bf16_op_with_casts(
                    &self.bf16_two_plane_cast_scratch,
                    vk,
                    graph,
                    x_bind,
                    y_bind,
                    b_bind,
                    self.bias_dtype,
                    m,
                    n_tokens,
                    k,
                    act_dtype,
                    out_dtype,
                    out_row_stride,
                    unit_post_scale,
                    total_scale,
                    |g, eff_x, eff_bias, eff_y, eff_bdt, eff_stride| {
                        vk.record_linear_bf16_two_plane_bf16(
                            g,
                            b_tiles,
                            b_row_offs,
                            b_row_csr,
                            eff_x,
                            eff_bias,
                            eff_y,
                            m,
                            n_tokens,
                            k,
                            eff_bdt,
                            eff_stride,
                        )
                    },
                )
            }
            VulkanLinearFamily::Bf16Fast => {
                let mc = mc_bind.ok_or_else(|| "missing mc_plan_buf for Bf16Fast".to_string())?;
                if self.uni_tapered_subfmt != 0
                    && act_dtype == LSI4_DTYPE_BF16
                    && n_tokens == 1
                {
                    vk.record_gemv_bf16_tapered_n1(
                        graph,
                        planes_bind,
                        mc,
                        x_bind,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                        self.uni_tapered_subfmt,
                    )
                } else if self.can_uni_shifted_2bit_fast
                    && act_dtype == LSI4_DTYPE_BF16
                    && !draft_plane_a
                    && n_tokens <= 4
                {
                    vk.record_gemv_bf16_shifted_2bit_fast(
                        graph,
                        planes_bind,
                        mc,
                        x_bind,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                    )
                } else if self.can_uni_split15_fast
                    && act_dtype == LSI4_DTYPE_BF16
                    && (n_tokens == 1 || (!draft_plane_a && n_tokens <= 4))
                {
                    vk.record_gemv_bf16_split15_fast(
                        graph,
                        None,
                        planes_bind,
                        mc,
                        x_bind,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                        draft_plane_a && n_tokens == 1,
                    )
                } else if n_tokens <= 4 || (self.supports_bf16_plane_a_draft && n_tokens <= 5) {
                    vk.record_gemv_bf16_fast(
                        graph, planes_bind, mc, td_bind, x_bind, csr_ro, csr_ck, csr_v, b_bind, y_bind,
                        ps_sig32, ps_ef, m, n_tokens, k, dtypes_packed, call_flags, out_row_stride,
                    )
                } else {
                    vk.record_gemm_bf16_fast(
                        graph, planes_bind, mc, td_bind, x_bind, csr_ro, csr_ck, csr_v, b_bind, y_bind,
                        ps_sig32, ps_ef, m, n_tokens, k, dtypes_packed, call_flags, out_row_stride,
                    )
                }
            }
            VulkanLinearFamily::Fp16Fast => {
                let mc = mc_bind.ok_or_else(|| "missing mc_plan_buf for Fp16Fast".to_string())?;
                if n_tokens <= 4 {
                    vk.record_gemv_fp16_fast_ex(
                        graph,
                        planes_bind,
                        mc,
                        td_bind,
                        x_bind,
                        csr_ro,
                        csr_ck,
                        csr_v,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                        self.fp16_inline_pc.as_ref().map(|(c, w)| (*c, w)),
                        self.tile_packed_csr,
                    )
                } else {
                    vk.record_gemm_fp16_fast(
                        graph, planes_bind, mc, td_bind, x_bind, csr_ro, csr_ck, csr_v, b_bind, y_bind,
                        ps_sig32, ps_ef, m, n_tokens, k, dtypes_packed, call_flags, out_row_stride,
                    )
                }
            }
            VulkanLinearFamily::PrequantInt => {
                let mc =
                    mc_bind.ok_or_else(|| "missing mc_plan_buf for PrequantInt".to_string())?;
                let (x_gemv_act_bind, x_gemm_h64_bind) = if self.any_h64_swiz {
                    let num_b64 = k.div_ceil(64) as usize;
                    let mut h64_guard = self.h64_scratch.lock().unwrap();
                    let need_alloc = h64_guard
                        .as_ref()
                        .is_none_or(|(cap_n, _)| *cap_n < n_tokens);
                    if need_alloc {
                        let cap_n = n_tokens.max(16);
                        let cap_bytes = (cap_n as usize)
                            .saturating_mul(num_b64)
                            .saturating_mul(RDNA4_ACT_TILE_STRIDE_WORDS * 4)
                            .max(16);
                        let buf = vk.create_rw_uninit_buf("vk_lin_h64_act", cap_bytes)?;
                        *h64_guard = Some((cap_n, buf));
                    }
                    let b_h64 = VulkanBackend::buf_binding(&h64_guard.as_ref().unwrap().1);
                    drop(h64_guard);
                    let sm_bind = self.sign_mask_buf.as_ref().map(VulkanBackend::buf_binding);
                    let tkind = encode_act_quant_transform_kind(
                        0,
                        self.transform_kind.max(1),
                        ACT_VIEW_NONE,
                        ACT_VIEW_IU8,
                    ) | ACT_QUANT_BFP24_PROMOTE_BITS;
                    vk.record_h64_quant_act_tiles(
                        graph,
                        x_bind,
                        None,
                        sm_bind,
                        self.sign_seed_u64,
                        None,
                        Some(b_h64),
                        None,
                        1.0f32,
                        n_tokens,
                        k,
                        act_dtype as u32,
                        tkind,
                    )?;
                    graph.cmd_barrier_compute_rw();
                    (Some(b_h64), Some(b_h64))
                } else {
                    (None, None)
                };
                if n_tokens == 1 && self.can_uni_int8_funnel_n1 && act_dtype == LSI4_DTYPE_BF16 {
                    vk.record_gemv_int8_dense_n1(
                        graph,
                        planes_bind,
                        mc,
                        x_bind,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                    )
                } else if n_tokens <= 4 {
                    match self.native_dtype {
                        LSI4_DTYPE_F8_E4M3 => vk.record_gemv_fp8_fast_ex(
                            graph, planes_bind, mc, td_bind, x_bind, x_gemv_act_bind, sc_bind,
                            gi_bind, csr_ro, csr_ck, csr_v, b_bind, y_bind, ps_sig32, ps_ef,
                            1.0f32, m, n_tokens, k, dtypes_packed, call_flags, out_row_stride,
                        ),
                        LSI4_DTYPE_NVFP4 => vk.record_gemv_nvfp4_fast_ex(
                            graph, planes_bind, mc, td_bind, x_bind, x_gemv_act_bind, sc_bind,
                            gi_bind, csr_ro, csr_ck, csr_v, b_bind, y_bind, ps_sig32, ps_ef,
                            1.0f32, m, n_tokens, k, dtypes_packed, call_flags, out_row_stride,
                        ),
                        LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_NF4 => {
                            vk.record_gemv_gptq_fast_ex(
                                graph, planes_bind, mc, td_bind, x_bind, x_gemv_act_bind, sc_bind,
                                qz_bind, gi_bind, csr_ro, csr_ck, csr_v, b_bind, y_bind, ps_sig32,
                                ps_ef, 1.0f32, m, n_tokens, k, dtypes_packed, call_flags,
                                out_row_stride,
                            )
                        }
                        _ => vk.record_gemv_int8_fast_ex(
                            graph, planes_bind, mc, td_bind, x_bind, x_gemv_act_bind, sc_bind, qz_bind,
                            gi_bind, csr_ro, csr_ck, csr_v, b_bind, y_bind, ps_sig32, ps_ef,
                            1.0f32, m, n_tokens, k, dtypes_packed, call_flags, out_row_stride,
                        ),
                    }
                } else {
                    vk.record_gemm_direct_int_ex(
                        graph,
                        self.use_u128_companion,
                        false,
                        planes_bind,
                        Some(mc),
                        td_bind,
                        x_bind,
                        x_gemm_h64_bind,
                        sc_bind,
                        qz_bind,
                        gi_bind,
                        csr_ro,
                        csr_ck,
                        csr_v,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        1.0f32,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                        self.scale_cfg,
                        self.group_size_pk,
                        self.scale_cols,
                    )
                }
            }
            VulkanLinearFamily::StrictBf16Fp16 | VulkanLinearFamily::StrictFp32U128 => {
                let is_u128 = self.family == VulkanLinearFamily::StrictFp32U128;
                if n_tokens <= 4 {
                    vk.record_gemv_strict_ex(
                        graph,
                        is_u128,
                        false,
                        planes_bind,
                        mc_bind,
                        td_bind,
                        pb_bind,
                        x_bind,
                        sc_bind,
                        qz_bind,
                        gi_bind,
                        csr_ro,
                        csr_ck,
                        csr_v,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        1.0f32,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                    )
                } else {
                    vk.record_gemm_dyadic_strict_ex(
                        graph,
                        is_u128,
                        false,
                        planes_bind,
                        mc_bind,
                        td_bind,
                        pb_bind,
                        x_bind,
                        sc_bind,
                        qz_bind,
                        gi_bind,
                        csr_ro,
                        csr_ck,
                        csr_v,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        1.0f32,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                    )
                }
            }
            VulkanLinearFamily::RawPassthrough => {
                let d = self.native_dtype;
                let unit_post_scale =
                    self.tensor_scale_secondary == 1.0f32 && self.post_scale_f32 == 1.0f32;
                if d == LSI4_DTYPE_BF16
                    && act_dtype == LSI4_DTYPE_BF16
                    && out_dtype == LSI4_DTYPE_BF16
                    && unit_post_scale
                    && self.scale_buf.is_none()
                    && self.qzeros_buf.is_none()
                    && self.g_idx_buf.is_none()
                {
                    return vk.record_gemv_gemm_bf16_passthrough_bf16_two_plane(
                        graph,
                        planes_bind,
                        x_bind,
                        b_bind,
                        y_bind,
                        m,
                        n_tokens,
                        k,
                        0,
                        0,
                        0,
                        self.bias_dtype,
                        out_row_stride,
                    );
                }
                let strict_raw_gemm_only = d == LSI4_DTYPE_F64
                    || d == LSI4_DTYPE_F32
                    || (n_tokens > 4
                        && (matches!(d, LSI4_DTYPE_NF4 | LSI4_DTYPE_F8_E5M2)
                            || (matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
                                && sc_bind.is_some())));
                if d == LSI4_DTYPE_F64 || (d == LSI4_DTYPE_F32 && sc_bind.is_none()) || strict_raw_gemm_only && n_tokens > 4 {
                    let is_u128_raw = matches!(d, LSI4_DTYPE_F32 | LSI4_DTYPE_F64);
                    if n_tokens <= 4 {
                        vk.record_gemv_strict_ex(
                            graph,
                            is_u128_raw,
                            true,
                            planes_bind,
                            mc_bind,
                            None,
                            None,
                            x_bind,
                            sc_bind,
                            qz_bind,
                            gi_bind,
                            None,
                            None,
                            None,
                            b_bind,
                            y_bind,
                            ps_sig32,
                            ps_ef,
                            1.0f32,
                            m,
                            n_tokens,
                            k,
                            dtypes_packed,
                            call_flags,
                            out_row_stride,
                        )
                    } else {
                        vk.record_gemm_dyadic_strict_ex(
                            graph,
                            is_u128_raw,
                            true,
                            planes_bind,
                            mc_bind,
                            None,
                            None,
                            x_bind,
                            sc_bind,
                            qz_bind,
                            gi_bind,
                            None,
                            None,
                            None,
                            b_bind,
                            y_bind,
                            ps_sig32,
                            ps_ef,
                            1.0f32,
                            m,
                            n_tokens,
                            k,
                            dtypes_packed,
                            call_flags,
                            out_row_stride,
                        )
                    }
                } else if d == LSI4_DTYPE_BF16 && sc_bind.is_none() && n_tokens > 4 {
                    vk.record_gemm_passthrough_bf16(
                        graph, planes_bind, x_bind, b_bind, y_bind, ps_sig32, ps_ef, m, n_tokens, k,
                        dtypes_packed, call_flags, out_row_stride,
                    )
                } else if d == LSI4_DTYPE_F16 && sc_bind.is_none() && n_tokens > 4 {
                    vk.record_gemm_passthrough_fp16(
                        graph, planes_bind, x_bind, b_bind, y_bind, ps_sig32, ps_ef, m, n_tokens, k,
                        dtypes_packed, call_flags, out_row_stride,
                    )
                } else if n_tokens <= 4 {
                    if matches!(
                        d,
                        LSI4_DTYPE_I8
                            | LSI4_DTYPE_U8
                            | LSI4_DTYPE_I4_PACKED
                            | LSI4_DTYPE_U4_PACKED
                            | LSI4_DTYPE_NVFP4
                            | LSI4_DTYPE_F8_E4M3
                            | LSI4_DTYPE_F8_E5M2
                    ) {
                        vk.record_gemv_prequant_raw(
                            graph,
                            planes_bind,
                            sc_bind,
                            qz_bind,
                            gi_bind,
                            x_bind,
                            b_bind,
                            y_bind,
                            ps_sig32,
                            ps_ef,
                            1.0f32,
                            m,
                            n_tokens,
                            k,
                            d as u32,
                            act_dtype as u32,
                            out_dtype as u32,
                            self.scale_cfg,
                            self.group_size_pk,
                            self.scale_cols,
                            out_row_stride,
                            self.bias_dtype as u32,
                            call_flags,
                        )
                    } else {
                        vk.record_gemv_passthrough_native(
                            graph,
                            planes_bind,
                            sc_bind,
                            qz_bind,
                            gi_bind,
                            x_bind,
                            b_bind,
                            y_bind,
                            ps_sig32,
                            ps_ef,
                            1.0f32,
                            m,
                            n_tokens,
                            k,
                            d as u32,
                            act_dtype as u32,
                            out_dtype as u32,
                            self.scale_cfg,
                            self.group_size_pk,
                            self.scale_cols,
                            out_row_stride,
                            self.bias_dtype as u32,
                            call_flags,
                        )
                    }
                } else {
                    vk.record_gemm_direct_int(
                        graph,
                        self.use_u128_companion,
                        true,
                        planes_bind,
                        None,
                        None,
                        x_bind,
                        sc_bind,
                        qz_bind,
                        gi_bind,
                        None,
                        None,
                        None,
                        b_bind,
                        y_bind,
                        ps_sig32,
                        ps_ef,
                        1.0f32,
                        m,
                        n_tokens,
                        k,
                        dtypes_packed,
                        call_flags,
                        out_row_stride,
                        self.scale_cfg,
                        self.group_size_pk,
                        self.scale_cols,
                    )
                }
            }
        }
    }
}

/// Parsed Version 0.3 swizzled Wave32 tile, `block64`, two-plane `ENC_SPLIT3_BF16`, and `H_64`
/// projection metadata shared by `VulkanLinearPlan`, `VulkanEmbedPlan`, and Vulkan `MoE` plan
/// binders (`Core Rule 2` — single canonical parser, `0` CPU re-encode, `0` bulk `Plane-A` D2H on `HipDevice`).
pub(super) struct VulkanParsedV3Proj {
    pub(super) planes_dmabuf: Option<Arc<VulkanImportedDmabuf>>,
    pub(super) planes_byte_len: usize,
    pub(super) plane_b_tail_bytes: Option<Vec<u8>>,
    pub(super) plane_b_byte_len: u32,
    pub(super) parsed_swiz: Vec<(V3PlaneEntry, SwizzledTilePlaneHeader)>,
    pub(super) csr_outliers: Vec<(usize, usize, f32)>,
    pub(super) mc_words: Vec<u32>,
    pub(super) tile_dir_words: Option<Vec<u32>>,
    pub(super) csr_ro: Option<Vec<u32>>,
    pub(super) csr_col: Option<Vec<u32>>,
    pub(super) csr_val: Option<Vec<f32>>,
    pub(super) embedded_bias: Option<(Vec<u8>, u8)>,
    pub(super) sign_mask_bytes: Option<Vec<u8>>,
    pub(super) sign_seed_u64: u64,
    pub(super) transform_kind: u32,
    pub(super) has_block64_a: bool,
    pub(super) has_plane_b: bool,
    pub(super) any_h64: bool,
    pub(super) has_h64_csr: bool,
    pub(super) all_bf16_fast: bool,
    pub(super) all_fp16_fast: bool,
    pub(super) all_swiz_int_unpack: bool,
    pub(super) sub64_comp: bool,
    pub(super) pure_blk64_clz_fast_ok: bool,
    pub(super) gidx_per_g16: bool,
    pub(super) scale_cfg: u32,
    pub(super) group_size_pk: u32,
    pub(super) gidx_bytes: Option<Vec<u8>>,
}

/// Reusable GPU scratch buffers for a precompiled `VulkanFunnelPlan` (`wg_counter_buf` is zeroed
/// ONCE at allocation time; `funnel_pass2_norm_max` resets both `n_surv_buf` and `wg_counter_buf`
/// via its self-resetting acquire-release atomic arrival counter -> `0` `vkCmdFillBuffer` on replay).
pub(super) struct VulkanFunnelScratch {
    pub(super) scores_buf: VulkanDeviceBuffer,
    pub(super) wg_partials_buf: VulkanDeviceBuffer,
    pub(super) wg_counter_buf: VulkanDeviceBuffer,
    pub(super) x_norm_buf: VulkanDeviceBuffer,
    pub(super) max_lb_buf: VulkanDeviceBuffer,
    pub(super) surv_idx_buf: VulkanDeviceBuffer,
    pub(super) n_surv_buf: VulkanDeviceBuffer,
    pub(super) max_n: u32,
    pub(super) max_counter_n: u32,
    pub(super) surv_cap: u32,
}

impl VulkanFunnelScratch {
    pub(super) fn allocate(
        vk: &VulkanBackend,
        m: u32,
        max_n: u32,
        surv_cap: u32,
    ) -> Result<Self, String> {
        let n_eff = max_n.max(1);
        let counter_n_eff = n_eff.max(2048);
        let cap_eff = surv_cap.max(1);
        let scores_bytes = (m as usize).saturating_mul(n_eff as usize).saturating_mul(4).max(16);
        let partials_bytes = (n_eff as usize).saturating_mul(64).saturating_mul(4).max(16);
        let per_tok_bytes = (n_eff as usize).saturating_mul(4).max(16);
        let counter_bytes = (counter_n_eff as usize).saturating_mul(4).max(16);
        let surv_idx_bytes = (n_eff as usize)
            .saturating_mul(cap_eff as usize)
            .saturating_mul(4)
            .max(16);
        Ok(Self {
            scores_buf: vk.create_rw_uninit_buf("vk_funnel_scores", scores_bytes)?,
            wg_partials_buf: vk.create_rw_uninit_buf("vk_funnel_wg_partials", partials_bytes)?,
            wg_counter_buf: vk.create_rw_zero_buf("vk_funnel_wg_counter", counter_bytes)?,
            x_norm_buf: vk.create_rw_uninit_buf("vk_funnel_x_norm", per_tok_bytes)?,
            max_lb_buf: vk.create_rw_uninit_buf("vk_funnel_max_lb", per_tok_bytes)?,
            surv_idx_buf: vk.create_rw_uninit_buf("vk_funnel_surv_idx", surv_idx_bytes)?,
            n_surv_buf: vk.create_rw_zero_buf("vk_funnel_n_surv", counter_bytes)?,
            max_n: n_eff,
            max_counter_n: counter_n_eff,
            surv_cap: cap_eff,
        })
    }

    /// Grow overwritten funnel scratch buffers on larger `n_tokens` with `0` caller-thread host waits
    /// whenever `n <= max_counter_n` (`wg_counter_buf` and `n_surv_buf` stay pre-zeroed and self-resetting).
    pub(super) fn ensure_capacity(
        &mut self,
        vk: &VulkanBackend,
        m: u32,
        n: u32,
    ) -> Result<(), String> {
        if n <= self.max_n {
            return Ok(());
        }
        let n_eff = n.max(1);
        let scores_bytes = (m as usize).saturating_mul(n_eff as usize).saturating_mul(4).max(16);
        let partials_bytes = (n_eff as usize).saturating_mul(64).saturating_mul(4).max(16);
        let per_tok_bytes = (n_eff as usize).saturating_mul(4).max(16);
        let surv_idx_bytes = (n_eff as usize)
            .saturating_mul(self.surv_cap as usize)
            .saturating_mul(4)
            .max(16);
        self.scores_buf = vk.create_rw_uninit_buf("vk_funnel_scores", scores_bytes)?;
        self.wg_partials_buf = vk.create_rw_uninit_buf("vk_funnel_wg_partials", partials_bytes)?;
        self.x_norm_buf = vk.create_rw_uninit_buf("vk_funnel_x_norm", per_tok_bytes)?;
        self.max_lb_buf = vk.create_rw_uninit_buf("vk_funnel_max_lb", per_tok_bytes)?;
        self.surv_idx_buf = vk.create_rw_uninit_buf("vk_funnel_surv_idx", surv_idx_bytes)?;
        if n_eff > self.max_counter_n {
            let counter_n_eff = n_eff.next_power_of_two().max(2048);
            let counter_bytes = (counter_n_eff as usize).saturating_mul(4).max(16);
            self.wg_counter_buf = vk.create_rw_zero_buf("vk_funnel_wg_counter", counter_bytes)?;
            self.n_surv_buf = vk.create_rw_zero_buf("vk_funnel_n_surv", counter_bytes)?;
            self.max_counter_n = counter_n_eff;
        }
        self.max_n = n_eff;
        Ok(())
    }
}

/// Precompiled zero-parse Vulkan `1.3+` two-plane `Plane-B` `ExactFunnel` execution handle.
///
/// Physical layout & drop-order safety:
///   - `exec_ring` and `captured_nodes` are declared BEFORE all GPU / host-mapped buffers so Rust's
///     declaration-order `Drop` glue drains all in-flight command buffers before destroying any
///     `VkBuffer`, DMA-BUF import, or `VulkanMappedHostBuffer`.
///   - `Plane-A` (`planes_u8[..plane_b_base_off]`) lives in VRAM (`planes_buf` or zero-copy
///     `planes_dmabuf`) with `0` bulk `Plane-A` D2H downloads.
///   - `Plane-B` `Plane-B` lives strictly in `VulkanMappedHostBuffer` (`0` VRAM copies).
pub(super) struct VulkanFunnelPlan {
    pub(super) exec_ring: Mutex<VulkanCommandGraphRing>,
    pub(super) captured_nodes: Mutex<Vec<Arc<VulkanCapturedHostNode>>>,
    pub(super) init_scratch: Option<VulkanFunnelScratch>,
    pub(super) overflow_scratch: Mutex<Option<VulkanFunnelScratch>>,
    pub(super) planes_buf: Option<VulkanDeviceBuffer>,
    pub(super) planes_dmabuf: Option<Arc<VulkanImportedDmabuf>>,
    pub(super) plane_b_vram: Option<VulkanDeviceBuffer>,
    pub(super) plane_b_host: Option<VulkanMappedHostBuffer>,
    pub(super) plane_b_rel_off: u64,
    pub(super) plane_b_byte_len: u32,
    pub(super) mc_plan_buf: Option<VulkanDeviceBuffer>,
    pub(super) row_err_buf: Option<VulkanDeviceBuffer>,
    pub(super) row_err_in_planes_off: Option<u64>,
    pub(super) row_scale_buf: Option<VulkanDeviceBuffer>,
    pub(super) row_scale_dtype: u8,
    pub(super) bias_buf: Option<VulkanDeviceBuffer>,
    pub(super) bias_dtype: u8,
    pub(super) native_dtype: u8,
    pub(super) tensor_scale_secondary: f32,
    pub(super) post_scale_f32: f32,
    pub(super) s2_sig32: u32,
    pub(super) s2_exp_flags: u32,
    pub(super) tot_sig32: u32,
    pub(super) tot_exp_flags: u32,
    pub(super) bias_inv_ps_bits: u32,
    pub(super) use_fp32_u128: bool,
    pub(super) int8_p1_n1_ok: bool,
    pub(super) int8_p1_batch_ok: bool,
    pub(super) int8_p3_w16_ok: bool,
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) is_vocab_head: bool,
    pub(super) pipe_p1_int8_n1: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_p1_int8_batch_tier_a: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_p1_int8_batch: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_p1_n1: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_p2_norm_max: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_p2_mark_surv: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_p3_int8_w16: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_p3_generic: Option<Arc<VulkanComputePipeline>>,
    pub(super) bf16_two_plane: Option<Bf16TwoPlaneBuffers>,
    pub(super) bf16_two_plane_cast_scratch: Mutex<Option<Bf16TwoPlaneCastScratch>>,
    pub(super) bf16_two_plane_embed_scratch: Mutex<Option<Bf16TwoPlaneEmbedScratch>>,
    pub(super) _dmabuf_cache_guard: ClearDmabufCacheOnDrop,
}

impl VulkanFunnelPlan {
    #[inline]
    pub(super) fn planes_binding(&self) -> (VkBuffer, u64, u64) {
        if let Some(ref b) = self.planes_buf {
            VulkanBackend::buf_binding(b)
        } else {
            VulkanBackend::dmabuf_binding(self.planes_dmabuf.as_ref().unwrap())
        }
    }

    #[inline]
    pub(super) fn plane_b_binding(&self) -> (VkBuffer, u64, u64) {
        let (buf, base_off, total_len) = if let Some(ref vb) = self.plane_b_vram {
            VulkanBackend::buf_binding(vb)
        } else {
            VulkanBackend::mapped_host_binding(
                self.plane_b_host
                    .as_ref()
                    .expect("VulkanFunnelPlan missing plane_b_host"),
            )
        };
        let rel = self.plane_b_rel_off;
        let len = total_len.saturating_sub(rel).max(16);
        (buf, base_off + rel, len)
    }

    #[inline]
    pub(super) fn row_err_binding(&self) -> (VkBuffer, u64, u64) {
        if let Some(ref b) = self.row_err_buf {
            VulkanBackend::buf_binding(b)
        } else {
            let (buf, base_off, _) = self.planes_binding();
            let rel = self.row_err_in_planes_off.unwrap_or(0);
            (buf, base_off + rel, (self.m as u64).saturating_mul(4).max(16))
        }
    }

    /// Record the complete 3-pass `Plane-B` `ExactFunnel` pipeline directly into an open
    /// `VulkanCommandGraph` (`0` `vkCmdFillBuffer`, `0` host syncs — shared by `model_runner`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_y: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        self.record_into_graph_strided_ex(
            vk, graph, b_x, b_y, act_dtype, out_dtype, n_tokens, self.m, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph_ex(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_y: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        draft_plane_a: bool,
    ) -> Result<(), String> {
        self.record_into_graph_strided_ex(
            vk,
            graph,
            b_x,
            b_y,
            act_dtype,
            out_dtype,
            n_tokens,
            self.m,
            draft_plane_a,
        )
    }

    /// Record the complete 3-pass `Plane-B` `ExactFunnel` pipeline into `graph` with explicit
    /// `out_row_stride` (`self.m` for single-chunk `[N, M]`, or `m_total` for `L3MC` row slices).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph_strided_ex(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_y: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        out_row_stride: u32,
        draft_plane_a: bool,
    ) -> Result<(), String> {
        if self.m == 0 || self.k == 0 || n_tokens == 0 {
            return Ok(());
        }
        if let Some(ref two_plane_bf16) = self.bf16_two_plane {
            let b_planes = self.planes_binding();
            let (b_tiles, b_row_offs, b_row_csr) = two_plane_bf16.resolve_bindings(b_planes);
            let b_row_err_u = self.row_err_binding();
            let b_bias = self.bias_buf.as_ref().map(VulkanBackend::buf_binding);
            let unit_post_scale =
                self.tensor_scale_secondary == 1.0f32 && self.post_scale_f32 == 1.0f32;
            let total_scale = self.tensor_scale_secondary * self.post_scale_f32;
            let m = self.m;
            let k = self.k;
            return Bf16TwoPlaneCastScratch::exec_bf16_op_with_casts(
                &self.bf16_two_plane_cast_scratch,
                vk,
                graph,
                b_x,
                b_y,
                b_bias,
                self.bias_dtype,
                m,
                n_tokens,
                k,
                act_dtype,
                out_dtype,
                out_row_stride,
                unit_post_scale,
                total_scale,
                |g, eff_x, eff_bias, eff_y, eff_bdt, eff_stride| {
                    vk.record_funnel_bf16_two_plane_bf16(
                        g,
                        b_tiles,
                        b_row_offs,
                        b_row_csr,
                        b_row_err_u,
                        eff_x,
                        eff_bias,
                        eff_y,
                        m,
                        n_tokens,
                        k,
                        eff_bdt,
                        eff_stride,
                    )
                },
            );
        }
        let init_scratch = self
            .init_scratch
            .as_ref()
            .ok_or_else(|| "missing init_scratch in legacy VulkanFunnelPlan".to_string())?;
        let overflow_guard = if self.is_vocab_head && n_tokens > init_scratch.max_n {
            let mut g = self.overflow_scratch.lock().unwrap();
            if let Some(ref mut sc) = *g {
                sc.ensure_capacity(vk, self.m, n_tokens)?;
            } else {
                *g = Some(VulkanFunnelScratch::allocate(
                    vk,
                    self.m,
                    n_tokens,
                    init_scratch.surv_cap,
                )?);
            }
            Some(g)
        } else {
            None
        };
        let scratch: &VulkanFunnelScratch = match overflow_guard.as_deref() {
            Some(Some(sc)) => sc,
            _ => init_scratch,
        };
        let b_planes = self.planes_binding();
        let b_plane_b = self.plane_b_binding();
        let b_mc_plan = VulkanBackend::buf_binding(
            self.mc_plan_buf
                .as_ref()
                .ok_or_else(|| "missing mc_plan_buf in legacy VulkanFunnelPlan".to_string())?,
        );
        let b_row_err = self.row_err_binding();
        let b_row_scale = self.row_scale_buf.as_ref().map(VulkanBackend::buf_binding);
        let b_bias = self.bias_buf.as_ref().map(VulkanBackend::buf_binding);
        let b_scores = VulkanBackend::buf_binding(&scratch.scores_buf);
        let b_wg_partials = VulkanBackend::buf_binding(&scratch.wg_partials_buf);
        let b_wg_counter = VulkanBackend::buf_binding(&scratch.wg_counter_buf);
        let b_x_norm = VulkanBackend::buf_binding(&scratch.x_norm_buf);
        let b_max_lb = VulkanBackend::buf_binding(&scratch.max_lb_buf);
        let b_surv_idx = VulkanBackend::buf_binding(&scratch.surv_idx_buf);
        let b_n_surv = VulkanBackend::buf_binding(&scratch.n_surv_buf);
        let p1_dtypes_pk = (act_dtype as u32)
            | ((out_dtype as u32) << 8)
            | ((self.bias_dtype as u32) << 16)
            | ((self.row_scale_dtype as u32) << 24);
        let p3_dtypes_pk = (act_dtype as u32)
            | ((out_dtype as u32) << 8)
            | ((self.bias_dtype as u32) << 16)
            | ((self.native_dtype as u32) << 24);
        let use_p3_int8_w16 = self.int8_p3_w16_ok
            && matches!(act_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && matches!(out_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32);

        if !self.is_vocab_head {
            return if use_p3_int8_w16 {
                vk.record_funnel_pass3_int8_funnel_w16_i64(
                    graph,
                    self.pipe_p3_int8_w16.as_deref(),
                    b_planes,
                    b_plane_b,
                    b_mc_plan,
                    b_x,
                    b_surv_idx,
                    b_n_surv,
                    b_y,
                    self.m,
                    n_tokens,
                    self.k,
                    scratch.surv_cap,
                    act_dtype,
                    out_dtype,
                    self.native_dtype,
                    true,
                    out_row_stride,
                    self.plane_b_byte_len,
                )
            } else {
                vk.record_funnel_pass3_exact_ex_with_pipe(
                    graph,
                    self.pipe_p3_generic.as_deref(),
                    self.use_fp32_u128,
                    b_planes,
                    b_plane_b,
                    b_mc_plan,
                    b_x,
                    b_surv_idx,
                    b_n_surv,
                    b_row_scale,
                    b_bias,
                    b_y,
                    self.tot_sig32,
                    self.tot_exp_flags,
                    self.m,
                    n_tokens,
                    self.k,
                    scratch.surv_cap,
                    p3_dtypes_pk,
                    self.row_scale_dtype as u32,
                    false,
                    true,
                    out_row_stride,
                    self.plane_b_byte_len,
                )
            };
        }

        let x_step_b = (self.k as u64) * 2;
        let scores_step_b = (self.m as u64) * 4;
        let y_step_b = (out_row_stride as u64) * 2;
        // Phase V.66 fix: restrict `int8_dense_n1` loop strictly to `n_tokens == 1` so `n_tokens >= 2`
        // (including `N = 6` self-speculative verify) uses single-read pure-integer
        // `funnel_pass1_batched` (`SINT8 CoopMat`, `0 OpTypeFloat`), saving `(N - 1) * Plane-A`
        // GDDR6 traffic (`3.16 GB -> 0.63 GB` on `Qwen3-8B` `lm_head`, Lean Primary Theorem 10 Clause 4).
        let can_loop_int8_funnel_n1 = n_tokens == 1
            && self.int8_p1_n1_ok
            && matches!(act_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && matches!(out_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && (out_row_stride % 2) == 0;

        if can_loop_int8_funnel_n1 {
            for t in 0..(n_tokens as u64) {
                let b_x_t = (b_x.0, b_x.1 + t * x_step_b, x_step_b);
                let b_scores_t = (b_scores.0, b_scores.1 + t * scores_step_b, scores_step_b);
                let b_y_t = (b_y.0, b_y.1 + t * y_step_b, (self.m as u64) * 2);
                vk.record_funnel_pass1_int8_funnel_n1(
                    graph,
                    self.pipe_p1_int8_n1.as_deref(),
                    b_planes,
                    b_mc_plan,
                    b_x_t,
                    b_scores_t,
                    b_y_t,
                    self.m,
                    self.k,
                    p1_dtypes_pk,
                    out_row_stride,
                )?;
            }
        } else if (2..=16).contains(&n_tokens)
            && self.int8_p1_batch_ok
            && matches!(act_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && matches!(out_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && (out_row_stride % 2) == 0
        {
            let p1_batch_pipe = if n_tokens >= 4 && vk.can_use_tier_a_int8() {
                self.pipe_p1_int8_batch_tier_a.as_deref()
            } else {
                self.pipe_p1_int8_batch.as_deref()
            };
            vk.record_funnel_pass1_int8_funnel_batch(
                graph,
                p1_batch_pipe,
                b_planes,
                b_mc_plan,
                b_x,
                b_scores,
                b_y,
                self.m,
                n_tokens,
                self.k,
                p1_dtypes_pk,
                out_row_stride,
            )?;
        } else if n_tokens <= 1 {
            vk.record_funnel_pass1_n1_with_pipe(
                graph,
                self.pipe_p1_n1.as_deref(),
                b_planes,
                b_mc_plan,
                b_x,
                b_row_scale,
                b_bias,
                b_scores,
                b_y,
                self.s2_sig32,
                self.s2_exp_flags,
                self.tot_sig32,
                self.tot_exp_flags,
                self.bias_inv_ps_bits,
                self.m,
                self.k,
                p1_dtypes_pk,
                false,
                out_row_stride,
            )?;
        } else {
            vk.record_funnel_pass1_batched(
                graph,
                b_planes,
                b_mc_plan,
                b_x,
                b_row_scale,
                b_bias,
                b_scores,
                b_y,
                self.s2_sig32,
                self.s2_exp_flags,
                self.tot_sig32,
                self.tot_exp_flags,
                self.bias_inv_ps_bits,
                self.m,
                n_tokens,
                self.k,
                p1_dtypes_pk,
                false,
                out_row_stride,
            )?;
        }
        if draft_plane_a && n_tokens == 1 {
            // Self-speculative draft step: `Pass-1` already wrote coarse `Plane-A` `BF16` logits
            // to `b_y`; skip `Pass-2` and `Plane-B` `Pass-3` (`0` `Plane-B` reads, exactness
            // enforced on batched `N = K + 1` verification).
            return Ok(());
        }
        graph.cmd_barrier_compute_rw();
        vk.record_funnel_pass2_norm_max_with_pipe(
            graph,
            self.pipe_p2_norm_max.as_deref(),
            b_x,
            b_scores,
            b_row_err,
            b_wg_partials,
            b_wg_counter,
            b_x_norm,
            b_max_lb,
            b_n_surv,
            self.m,
            n_tokens,
            self.k,
            act_dtype as u32,
            0x3F80_0000u32,
        )?;
        graph.cmd_barrier_compute_rw();
        vk.record_funnel_pass2_mark_surv_with_pipe(
            graph,
            self.pipe_p2_mark_surv.as_deref(),
            b_scores,
            b_row_err,
            b_x_norm,
            b_max_lb,
            b_surv_idx,
            b_n_surv,
            self.m,
            n_tokens,
            scratch.surv_cap,
        )?;
        graph.cmd_barrier_compute_rw();
        if use_p3_int8_w16 {
            vk.record_funnel_pass3_int8_funnel_w16_i64(
                graph,
                self.pipe_p3_int8_w16.as_deref(),
                b_planes,
                b_plane_b,
                b_mc_plan,
                b_x,
                b_surv_idx,
                b_n_surv,
                b_y,
                self.m,
                n_tokens,
                self.k,
                scratch.surv_cap,
                act_dtype,
                out_dtype,
                self.native_dtype,
                false,
                out_row_stride,
                self.plane_b_byte_len,
            )
        } else {
            vk.record_funnel_pass3_exact_ex_with_pipe(
                graph,
                self.pipe_p3_generic.as_deref(),
                self.use_fp32_u128,
                b_planes,
                b_plane_b,
                b_mc_plan,
                b_x,
                b_surv_idx,
                b_n_surv,
                b_row_scale,
                b_bias,
                b_y,
                self.tot_sig32,
                self.tot_exp_flags,
                self.m,
                n_tokens,
                self.k,
                scratch.surv_cap,
                p3_dtypes_pk,
                self.row_scale_dtype as u32,
                false,
                false,
                out_row_stride,
                self.plane_b_byte_len,
            )
        }
    }
}

/// Precompiled zero-parse Vulkan `1.3+` `O(1)` embedding gather handle (`RawPassthrough` or
/// compressed Version 0.3 swizzled + optional `Plane-B` `Plane-B`, `CSR`, `H_64`/`K_16`, companions).
///
/// Drop order safety: `exec_ring` and `captured_nodes` are declared BEFORE all GPU buffers.
pub(super) struct VulkanEmbedPlan {
    pub(super) exec_ring: Mutex<VulkanCommandGraphRing>,
    pub(super) captured_nodes: Mutex<Vec<Arc<VulkanCapturedHostNode>>>,
    pub(super) is_raw_passthrough: bool,
    pub(super) can_blk64_fast: bool,
    pub(super) is_bf16_two_plane: bool,
    pub(super) bf16_two_plane: Option<Bf16TwoPlaneBuffers>,
    pub(super) bf16_two_plane_scratch: Mutex<Option<Bf16TwoPlaneEmbedScratch>>,
    pub(super) planes_buf: Option<VulkanDeviceBuffer>,
    pub(super) planes_dmabuf: Option<Arc<VulkanImportedDmabuf>>,
    pub(super) mc_plan_buf: Option<VulkanDeviceBuffer>,
    pub(super) tile_dir_buf: Option<VulkanDeviceBuffer>,
    pub(super) plane_b_host: Option<VulkanMappedHostBuffer>,
    pub(super) plane_b_rel_off: u64,
    pub(super) plane_b_byte_len: u32,
    pub(super) scale_buf: Option<VulkanDeviceBuffer>,
    pub(super) qzeros_buf: Option<VulkanDeviceBuffer>,
    pub(super) g_idx_buf: Option<VulkanDeviceBuffer>,
    pub(super) csr_ro_buf: Option<VulkanDeviceBuffer>,
    pub(super) csr_col_buf: Option<VulkanDeviceBuffer>,
    pub(super) csr_val_buf: Option<VulkanDeviceBuffer>,
    pub(super) bias_buf: Option<VulkanDeviceBuffer>,
    pub(super) bias_dtype: u8,
    pub(super) native_dtype: u8,
    pub(super) tot_sig32: u32,
    pub(super) tot_exp_flags: u32,
    pub(super) v_rows: u32,
    pub(super) k: u32,
    pub(super) gidx_g16: bool,
    pub(super) scale_cfg: u32,
    pub(super) group_size_pk: u32,
    pub(super) scale_cols: u32,
    pub(super) transform_kind: u32,
    pub(super) sign_seed_u64: u64,
    pub(super) pipe_raw: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_blk64_fast: Option<Arc<VulkanComputePipeline>>,
    pub(super) pipe_v3: Option<Arc<VulkanComputePipeline>>,
    pub(super) _dmabuf_cache_guard: ClearDmabufCacheOnDrop,
}

impl VulkanEmbedPlan {
    #[inline]
    pub(super) fn planes_binding(&self) -> (VkBuffer, u64, u64) {
        if let Some(ref b) = self.planes_buf {
            VulkanBackend::buf_binding(b)
        } else {
            VulkanBackend::dmabuf_binding(self.planes_dmabuf.as_ref().unwrap())
        }
    }

    #[inline]
    pub(super) fn plane_b_binding(&self) -> Option<(VkBuffer, u64, u64)> {
        let pb = self.plane_b_host.as_ref()?;
        let (buf, base_off, total_len) = VulkanBackend::mapped_host_binding(pb);
        let rel = self.plane_b_rel_off;
        let len = total_len.saturating_sub(rel).max(16);
        Some((buf, base_off + rel, len))
    }

    /// Record `O(1)` Vulkan embedding gather directly into an open `VulkanCommandGraph`
    /// (`0` host syncs — shared by `model_runner`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_ids: (VkBuffer, u64, u64),
        id_d: u8,
        b_y: (VkBuffer, u64, u64),
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        self.record_into_graph_chunk(vk, graph, b_ids, id_d, b_y, out_dtype, n_tokens, 0, 0)
    }

    /// Record `O(1)` Vulkan embedding gather for row slice `[row_offset .. row_offset + self.v_rows)`
    /// of a `total_v_rows` multi-chunk vocabulary (`0, 0` for single-chunk).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph_chunk(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_ids: (VkBuffer, u64, u64),
        id_d: u8,
        b_y: (VkBuffer, u64, u64),
        out_dtype: u8,
        n_tokens: u32,
        row_offset: u32,
        total_v_rows: u32,
    ) -> Result<(), String> {
        let id_is_i64 = u32::from(id_d == crate::common::dtypes::LSI4_DTYPE_I64);
        let dtypes_packed = (self.native_dtype as u32)
            | ((out_dtype as u32) << 8)
            | ((self.bias_dtype as u32) << 16)
            | (id_is_i64 << 24);
        let b_planes = self.planes_binding();
        if self.is_bf16_two_plane {
            let two_plane_bf16 = self
                .bf16_two_plane
                .as_ref()
                .ok_or_else(|| "missing bf16_two_plane buffers for VulkanEmbedPlan".to_string())?;
            let b_bias = self.bias_buf.as_ref().map(VulkanBackend::buf_binding);
            return Bf16TwoPlaneEmbedScratch::record_gather(
                &self.bf16_two_plane_scratch,
                vk,
                graph,
                b_planes,
                two_plane_bf16,
                b_bias,
                self.bias_dtype,
                b_ids,
                id_d,
                b_y,
                out_dtype,
                self.v_rows,
                self.k,
                n_tokens,
                1.0,
            );
        }
        if self.is_raw_passthrough {
            let b_scale = self.scale_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_qzeros = self.qzeros_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_g_idx = self.g_idx_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_bias = self.bias_buf.as_ref().map(VulkanBackend::buf_binding);
            vk.record_embed_gather_raw_chunk_with_pipe(
                graph,
                self.pipe_raw.as_deref(),
                b_ids,
                b_planes,
                b_scale,
                b_qzeros,
                b_g_idx,
                b_bias,
                b_y,
                self.v_rows,
                self.k,
                n_tokens,
                dtypes_packed,
                self.gidx_g16,
                self.scale_cfg,
                self.group_size_pk,
                self.scale_cols,
                self.tot_sig32,
                self.tot_exp_flags,
                self.k,
                row_offset,
                total_v_rows,
            )?;
        } else if self.can_blk64_fast
            && out_dtype == self.native_dtype
            && (out_dtype == LSI4_DTYPE_F32 || (self.k & 1) == 0)
        {
            let b_mc_plan = VulkanBackend::buf_binding(
                self.mc_plan_buf
                    .as_ref()
                    .ok_or_else(|| "missing mc_plan_buf in VulkanEmbedPlan".to_string())?,
            );
            vk.record_embed_gather_block64_fast_chunk(
                graph,
                self.pipe_blk64_fast.as_deref(),
                b_ids,
                b_planes,
                b_mc_plan,
                b_y,
                self.v_rows,
                self.k,
                n_tokens,
                dtypes_packed,
                self.k,
                row_offset,
                total_v_rows,
            )?;
        } else {
            let b_mc_plan = VulkanBackend::buf_binding(
                self.mc_plan_buf
                    .as_ref()
                    .ok_or_else(|| "missing mc_plan_buf in VulkanEmbedPlan".to_string())?,
            );
            let b_tile_dir = self.tile_dir_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_plane_b = self.plane_b_binding();
            let b_scale = self.scale_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_qzeros = self.qzeros_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_g_idx = self.g_idx_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_csr_ro = self.csr_ro_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_csr_ck = self.csr_col_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_csr_cv = self.csr_val_buf.as_ref().map(VulkanBackend::buf_binding);
            let b_bias = self.bias_buf.as_ref().map(VulkanBackend::buf_binding);
            vk.record_embed_gather_v3_chunk_with_pipe(
                graph,
                self.pipe_v3.as_deref(),
                b_ids,
                b_planes,
                b_mc_plan,
                b_tile_dir,
                b_plane_b,
                b_scale,
                b_qzeros,
                b_g_idx,
                b_csr_ro,
                b_csr_ck,
                b_csr_cv,
                b_bias,
                b_y,
                self.v_rows,
                self.k,
                n_tokens,
                dtypes_packed,
                self.gidx_g16,
                self.scale_cfg,
                self.group_size_pk,
                self.scale_cols,
                self.tot_sig32,
                self.tot_exp_flags,
                self.k,
                self.transform_kind,
                self.sign_seed_u64,
                self.plane_b_byte_len,
                row_offset,
                total_v_rows,
            )?;
        }
        Ok(())
    }
}

/// Per-chunk execution plan inside `VulkanMultiChunkLinearPlan` (`DESC_FLAG_IS_MULTI_CHUNK_PLANES` / `L3MC`).
pub(super) enum VulkanLinearChunkItem {
    Funnel(Arc<VulkanFunnelPlan>),
    Linear(Arc<VulkanLinearPlan>),
}

/// Precompiled multi-chunk (`L3MC`) Vulkan `1.3+` linear / `ExactFunnel` plan produced under
/// `--mem-max` streaming quantization (`0` `vkCmdFillBuffer`, `0` host syncs, graph-replayable).
///
/// Drop order safety: `exec_ring` and `captured_nodes` are declared BEFORE chunk plans and scratch buffers.
pub(super) struct VulkanMultiChunkLinearPlan {
    pub(super) exec_ring: Mutex<VulkanCommandGraphRing>,
    pub(super) captured_nodes: Mutex<Vec<Arc<VulkanCapturedHostNode>>>,
    pub(super) unaligned_tmp: Mutex<Option<(usize, VulkanDeviceBuffer)>>,
    pub(super) chunks: Vec<(u32, u32, VulkanLinearChunkItem)>,
    pub(super) m_total: u32,
    pub(super) k: u32,
    pub(super) _dmabuf_cache_guard: ClearDmabufCacheOnDrop,
}

impl VulkanMultiChunkLinearPlan {
    /// Record all row chunks `[row_off .. row_off + chunk_rows)` into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_y: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        self.record_into_graph_ex(vk, graph, b_x, b_y, act_dtype, out_dtype, n_tokens, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph_ex(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_y: (VkBuffer, u64, u64),
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        draft_plane_a: bool,
        is_prefill_gemm: bool,
    ) -> Result<(), String> {
        let out_eb = dtype_byte_len(out_dtype, 1);
        let align = vk
            .caps()
            .min_storage_buffer_offset_alignment
            .max(4);
        let total_row_pitch = (self.m_total as usize) * out_eb;

        for &(row_off, chunk_rows, ref item) in &self.chunks {
            let row_byte_off = (row_off as u64) * (out_eb as u64);
            let chunk_row_bytes = (chunk_rows as usize) * out_eb;
            let dst_off = b_y.1 + row_byte_off;
            if (dst_off % align) == 0 {
                let b_y_chunk = (b_y.0, dst_off, b_y.2.saturating_sub(row_byte_off).max(16));
                match item {
                    VulkanLinearChunkItem::Funnel(vkf) => {
                        vkf.record_into_graph_strided_ex(
                            vk,
                            graph,
                            b_x,
                            b_y_chunk,
                            act_dtype,
                            out_dtype,
                            n_tokens,
                            self.m_total,
                            draft_plane_a,
                        )?;
                    }
                    VulkanLinearChunkItem::Linear(vkl) => {
                        vkl.record_dispatch_strided_ex(
                            vk,
                            graph,
                            b_x,
                            b_y_chunk,
                            act_dtype,
                            out_dtype,
                            n_tokens,
                            self.m_total,
                            draft_plane_a,
                            is_prefill_gemm,
                        )?;
                    }
                }
            } else {
                let need_tmp = ((n_tokens as usize) * chunk_row_bytes).max(16);
                let mut tmp_guard = self.unaligned_tmp.lock().unwrap();
                let rebuild = tmp_guard.as_ref().is_none_or(|(cap, _)| *cap < need_tmp);
                if rebuild {
                    let b = vk.create_rw_zero_buf("vk_mc_chunk_tmp", need_tmp)?;
                    *tmp_guard = Some((need_tmp, b));
                }
                let b_tmp = VulkanBackend::buf_binding(&tmp_guard.as_ref().unwrap().1);
                match item {
                    VulkanLinearChunkItem::Funnel(vkf) => {
                        vkf.record_into_graph_strided_ex(
                            vk,
                            graph,
                            b_x,
                            b_tmp,
                            act_dtype,
                            out_dtype,
                            n_tokens,
                            chunk_rows,
                            draft_plane_a,
                        )?;
                    }
                    VulkanLinearChunkItem::Linear(vkl) => {
                        vkl.record_dispatch_strided_ex(
                            vk,
                            graph,
                            b_x,
                            b_tmp,
                            act_dtype,
                            out_dtype,
                            n_tokens,
                            chunk_rows,
                            draft_plane_a,
                            is_prefill_gemm,
                        )?;
                    }
                }
                graph.cmd_barrier_compute_to_transfer();
                let mut regions = Vec::with_capacity(n_tokens as usize);
                for tok in 0..(n_tokens as usize) {
                    regions.push(crate::backends::vulkan::loader::VkBufferCopy {
                        src_offset: b_tmp.1 + (tok * chunk_row_bytes) as u64,
                        dst_offset: b_y.1 + (tok * total_row_pitch) as u64 + row_byte_off,
                        size: chunk_row_bytes as u64,
                    });
                }
                graph.cmd_copy_buffer_regions(b_tmp.0, b_y.0, &regions);
                graph.cmd_barrier_transfer_to_compute();
            }
        }
        Ok(())
    }

    /// Record tied `O(1)` embedding gather across all row chunks of `self` (`0` duplicate VRAM uploads).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_tied_embed_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_ids: (VkBuffer, u64, u64),
        id_d: u8,
        b_y: (VkBuffer, u64, u64),
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        let id_is_i64 = u32::from(id_d == crate::common::dtypes::LSI4_DTYPE_I64);
        for &(row_off, _chunk_rows, ref item) in &self.chunks {
            match item {
                VulkanLinearChunkItem::Funnel(vkf) => {
                    if let Some(ref two_plane_bf16) = vkf.bf16_two_plane {
                        if self.chunks.len() > 1 || row_off != 0 {
                            return Err("multi-chunk tied subfmt 32 embed requires single-chunk payload".to_string());
                        }
                        Bf16TwoPlaneEmbedScratch::record_gather(
                            &vkf.bf16_two_plane_embed_scratch,
                            vk,
                            graph,
                            vkf.planes_binding(),
                            two_plane_bf16,
                            vkf.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkf.bias_dtype,
                            b_ids,
                            id_d,
                            b_y,
                            out_dtype,
                            vkf.m,
                            vkf.k,
                            n_tokens,
                            vkf.tensor_scale_secondary * vkf.post_scale_f32,
                        )?;
                        vk.telemetry_embed_gpu_launches
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                    let (tot_sig32, tot_exp_flags) =
                        crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32(
                            vkf.tensor_scale_secondary,
                            vkf.post_scale_f32,
                        );
                    let dtypes_packed = (vkf.native_dtype as u32)
                        | ((out_dtype as u32) << 8)
                        | ((vkf.bias_dtype as u32) << 16)
                        | (id_is_i64 << 24);
                    let mc_buf = vkf
                        .mc_plan_buf
                        .as_ref()
                        .ok_or_else(|| "missing mc_plan_buf on tied VulkanFunnelPlan".to_string())?;
                    vk.record_embed_gather_v3_chunk(
                        graph,
                        b_ids,
                        vkf.planes_binding(),
                        VulkanBackend::buf_binding(mc_buf),
                        None,
                        Some(vkf.plane_b_binding()),
                        vkf.row_scale_buf.as_ref().map(VulkanBackend::buf_binding),
                        None,
                        None,
                        None,
                        None,
                        None,
                        vkf.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                        b_y,
                        vkf.m,
                        vkf.k,
                        n_tokens,
                        dtypes_packed,
                        false,
                        0,
                        0,
                        0,
                        tot_sig32,
                        tot_exp_flags,
                        vkf.k,
                        0,
                        0,
                        vkf.plane_b_byte_len,
                        row_off,
                        self.m_total,
                    )?;
                }
                VulkanLinearChunkItem::Linear(vkl) => {
                    if matches!(vkl.family, VulkanLinearFamily::Bf16TwoPlane4Bit) {
                        let two_plane_bf16 = vkl
                            .bf16_two_plane
                            .as_ref()
                            .ok_or_else(|| "missing bf16_two_plane buffers on tied Bf16TwoPlane4Bit".to_string())?;
                        if self.chunks.len() > 1 || row_off != 0 {
                            return Err("multi-chunk tied subfmt 32 embed requires single-chunk payload".to_string());
                        }
                        Bf16TwoPlaneEmbedScratch::record_gather(
                            &vkl.bf16_two_plane_embed_scratch,
                            vk,
                            graph,
                            vkl.planes_binding(),
                            two_plane_bf16,
                            vkl.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.bias_dtype,
                            b_ids,
                            id_d,
                            b_y,
                            out_dtype,
                            vkl.m,
                            vkl.k,
                            n_tokens,
                            vkl.tensor_scale_secondary * vkl.post_scale_f32,
                        )?;
                        vk.telemetry_embed_gpu_launches
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                    let (tot_sig32, tot_exp_flags) =
                        crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32(
                            vkl.tensor_scale_secondary,
                            vkl.post_scale_f32,
                        );
                    let dtypes_packed = (vkl.native_dtype as u32)
                        | ((out_dtype as u32) << 8)
                        | ((vkl.bias_dtype as u32) << 16)
                        | (id_is_i64 << 24);
                    if matches!(vkl.family, VulkanLinearFamily::RawPassthrough) {
                        vk.record_embed_gather_raw_chunk(
                            graph,
                            b_ids,
                            vkl.planes_binding(),
                            vkl.scale_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.qzeros_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.g_idx_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                            b_y,
                            vkl.m,
                            vkl.k,
                            n_tokens,
                            dtypes_packed,
                            vkl.gidx_g16,
                            vkl.scale_cfg,
                            vkl.group_size_pk,
                            vkl.scale_cols,
                            tot_sig32,
                            tot_exp_flags,
                            vkl.k,
                            row_off,
                            self.m_total,
                        )?;
                    } else {
                        let mc = VulkanBackend::buf_binding(
                            vkl.mc_plan_buf
                                .as_ref()
                                .ok_or_else(|| "missing mc_plan_buf on tied VulkanLinear".to_string())?,
                        );
                        vk.record_embed_gather_v3_chunk(
                            graph,
                            b_ids,
                            vkl.planes_binding(),
                            mc,
                            vkl.tile_dir_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.plane_b_binding(),
                            vkl.scale_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.qzeros_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.g_idx_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.csr_ro_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.csr_col_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.csr_val_buf.as_ref().map(VulkanBackend::buf_binding),
                            vkl.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                            b_y,
                            vkl.m,
                            vkl.k,
                            n_tokens,
                            dtypes_packed,
                            vkl.gidx_g16,
                            vkl.scale_cfg,
                            vkl.group_size_pk,
                            vkl.scale_cols,
                            tot_sig32,
                            tot_exp_flags,
                            vkl.k,
                            vkl.transform_kind,
                            vkl.sign_seed_u64,
                            vkl.plane_b_byte_len,
                            row_off,
                            self.m_total,
                        )?;
                    }
                }
            }
            vk.telemetry_embed_gpu_launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }
}

/// Precompiled multi-chunk (`L3MC`) Vulkan `1.3+` `O(1)` embedding gather plan.
///
/// Drop order safety: `exec_ring` and `captured_nodes` are declared BEFORE chunk plans.
pub(super) struct VulkanMultiChunkEmbedPlan {
    pub(super) exec_ring: Mutex<VulkanCommandGraphRing>,
    pub(super) captured_nodes: Mutex<Vec<Arc<VulkanCapturedHostNode>>>,
    pub(super) chunks: Vec<(u32, Arc<VulkanEmbedPlan>)>,
    pub(super) merged_bf16_two_plane_embed: Option<Arc<VulkanEmbedPlan>>,
    pub(super) total_v_rows: u32,
    pub(super) k: u32,
    pub(super) _dmabuf_cache_guard: ClearDmabufCacheOnDrop,
}

impl VulkanMultiChunkEmbedPlan {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        b_ids: (VkBuffer, u64, u64),
        id_d: u8,
        b_y: (VkBuffer, u64, u64),
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        if let Some(ref merged) = self.merged_bf16_two_plane_embed {
            return merged.record_into_graph(vk, graph, b_ids, id_d, b_y, out_dtype, n_tokens);
        }
        for &(row_off, ref cplan) in &self.chunks {
            cplan.record_into_graph_chunk(
                vk,
                graph,
                b_ids,
                id_d,
                b_y,
                out_dtype,
                n_tokens,
                row_off,
                self.total_v_rows,
            )?;
        }
        Ok(())
    }
}

pub(super) enum PrecompiledLinearFast {
    VulkanLinear(Arc<VulkanLinearPlan>),
    ExactFunnelVulkan(Arc<VulkanFunnelPlan>),
    VulkanMultiChunk(Arc<VulkanMultiChunkLinearPlan>),
    MatrixCoreSingle {
        planes_dev: *const c_void,
        mc_plan_dev: *const c_void,
        perm_k_dev: *const c_void,
        sign_mask_dev: *const c_void,
        sign_seed_u64: u64,
        transform_kind: u32,
        needs_nat: bool,
        needs_h64: bool,
        nat_views: u8,
        h64_views: u8,
        needs_x_h64_f32: bool,
        bias_dev: *const c_void,
        bias_dtype: u8,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        k: u32,
        output_referred_bit: u32,
        fused_gemv_mode: Option<u8>,
        _keep_v3: Option<Arc<V3HipPlan>>,
        _keep_raw: Option<Arc<RawMcHipPlan>>,
        _keep_w: Option<HipBuffer<u8>>,
        _keep_bias: Option<HipBuffer<u8>>,
    },
    MatrixCoreMultiChunk {
        chunks: Vec<(usize, usize, *const c_void, Option<HipBuffer<u8>>, Arc<V3HipPlan>)>,
        sign_mask_dev: *const c_void,
        sign_seed_u64: u64,
        transform_kind: u32,
        any_nat: bool,
        any_h64: bool,
        union_nat_views: u8,
        union_h64_views: u8,
        any_xh64: bool,
        bias_dev: *const c_void,
        bias_dtype: u8,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m_total: usize,
        k: usize,
        output_referred_bit: u32,
        _keep_bias: Option<HipBuffer<u8>>,
    },
    ExactFunnelHip {
        chunks: Vec<(usize, usize, *const c_void, Option<HipBuffer<u8>>, Arc<V3HipPlan>)>,
        bias_dev: *const c_void,
        bias_dtype: u8,
        m_total: usize,
        k: usize,
        _keep_bias: Option<HipBuffer<u8>>,
    },
    NativeFloatHipBlasLt {
        w_dev: *const c_void,
        bias_dev: *const c_void,
        bias_dtype: u8,
        post_scale_f32: f32,
        native_dtype: u8,
        m: usize,
        k: usize,
        _keep_w: Option<HipBuffer<u8>>,
        _keep_bias: Option<HipBuffer<u8>>,
    },
    Fallback,
}

unsafe impl Send for PrecompiledLinearFast {}
unsafe impl Sync for PrecompiledLinearFast {}

/// Precompiled zero-parse linear and two-plane `ExactFunnel` execution handle created via
/// `Lsi4Runtime::create_linear_plan` (`lsi4_linear_plan_create`) and executed per token via
/// `Lsi4Runtime::exec_linear_plan` or `Lsi4Runtime::exec_lm_head_funnel_plan`.
///
/// Lifetime exactness: Owns `hip_api: Option<Arc<HipApi>>` independently of `Lsi4Runtime`; if any GPU
/// kernel was launched on this plan (`gpu_launched == true`), `Drop` calls `hipDeviceSynchronize`
/// before releasing owned `HipBuffer` allocations, making destruction safe even while a non-blocking
/// HIP stream is running or after `lsi4_runtime_destroy(ctx)`.
///
/// Used by: `Lsi4Runtime::{create_linear_plan, exec_linear_plan, exec_lm_head_funnel_plan}`,
/// `Lsi4ModelHandle`, and C/Python `Lsi4Linear` / `Lsi4VllmLinearMethod` layers.
/// Calls: `HipApi::device_synchronize` on `Drop`.
pub struct Lsi4LinearPlan {
    pub(super) desc: TensorRuntimeDesc,
    pub(super) planes_ptr: *const c_void,
    pub(super) planes_len: usize,
    pub(super) aux_copy: Option<Lsi4AuxTensors>,
    pub(super) resolved_aux: ResolvedAux,
    pub(super) host_funnel: Option<PreboundHostFunnel>,
    pub(super) mem_flags: u32,
    pub(super) sibling_tag: u32,
    pub(super) fast: PrecompiledLinearFast,
    pub(super) hip_api: Option<Arc<HipApi>>,
    pub(super) gpu_launched: std::sync::atomic::AtomicBool,
    pub(super) _keepalive: Option<Arc<dyn std::any::Any + Send + Sync>>,
    pub(super) _resident_guards: Vec<ResidentWeightGuard>,
}

unsafe impl Send for Lsi4LinearPlan {}
unsafe impl Sync for Lsi4LinearPlan {}

impl Lsi4LinearPlan {
    #[inline]
    pub(super) fn vk_linear_plan(&self) -> Option<&VulkanLinearPlan> {
        match &self.fast {
            PrecompiledLinearFast::VulkanLinear(p) => Some(p),
            _ => None,
        }
    }
}

#[cfg(test)]
impl Lsi4LinearPlan {
    pub(crate) fn is_exact_funnel_vulkan(&self) -> bool {
        matches!(self.fast, PrecompiledLinearFast::ExactFunnelVulkan(_))
    }

    pub(crate) fn is_vulkan_linear(&self) -> bool {
        matches!(self.fast, PrecompiledLinearFast::VulkanLinear(_))
    }

    pub(crate) fn is_vulkan_prequant_int(&self) -> bool {
        matches!(
            &self.fast,
            PrecompiledLinearFast::VulkanLinear(p)
                if matches!(p.family, VulkanLinearFamily::PrequantInt)
        )
    }

    pub(crate) fn vk_uses_zero_copy_dmabuf_only(&self) -> bool {
        match &self.fast {
            PrecompiledLinearFast::ExactFunnelVulkan(p) => {
                p.planes_dmabuf.is_some() && p.planes_buf.is_none()
            }
            PrecompiledLinearFast::VulkanLinear(p) => {
                p.planes_dmabuf.is_some() && p.planes_buf.is_none()
            }
            _ => false,
        }
    }
}

impl Drop for Lsi4LinearPlan {
    /// Synchronize the active HIP device if any asynchronous GPU kernel was launched through `self`
    /// before releasing prebound `HipBuffer` allocations.
    ///
    /// Used by: Rust `Drop` glue when an `Lsi4LinearPlan` is destroyed (including `lsi4_linear_plan_destroy`).
    /// Calls: `AtomicBool::load` and `HipDriverApi::device_synchronize`.
    fn drop(&mut self) {
        if self.gpu_launched.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(ref api) = self.hip_api {
                unsafe {
                    let _ = (api.device_synchronize)();
                }
            }
        }
    }
}

/// Fast-path GPU dispatch variant bound once inside `Lsi4EmbedPlan` at `create_embed_plan` time.
///
/// Used by: `Lsi4Runtime::create_embed_plan` and `Lsi4Runtime::exec_embed_plan`.
/// Calls: None.
pub(super) enum PrecompiledEmbedFast {
    VulkanEmbed(Arc<VulkanEmbedPlan>),
    VulkanMultiChunkEmbed(Arc<VulkanMultiChunkEmbedPlan>),
    RawPassthroughHip {
        raw_dev: *const c_void,
        v_rows: u32,
        k: u32,
        native_dtype: u8,
        sign_seed_u64: u64,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        _keep_w: Option<HipBuffer<u8>>,
    },
    V3CompressedSingleHip {
        planes_dev: *const c_void,
        plan_desc_dev: *const c_void,
        sign_mask_dev: *const c_void,
        v_rows: u32,
        k: u32,
        native_dtype: u8,
        sign_seed_u64: u64,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        _keep_v3: Arc<V3HipPlan>,
        _keep_w: Option<HipBuffer<u8>>,
    },
    V3CompressedMultiChunkHip {
        chunks: Vec<(usize, usize, *const c_void, Option<HipBuffer<u8>>, Arc<V3HipPlan>)>,
        k: usize,
        native_dtype: u8,
        sign_seed_u64: u64,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
    },
    Fallback,
}

unsafe impl Send for PrecompiledEmbedFast {}
unsafe impl Sync for PrecompiledEmbedFast {}

/// Precompiled zero-parse vocabulary embedding-gather handle created via `Lsi4Runtime::create_embed_plan`
/// (`lsi4_embed_plan_create`) and executed per step via `Lsi4Runtime::exec_embed_plan` (`lsi4_exec_embed_plan`).
///
/// Lifetime exactness: Owns `hip_api: Option<Arc<HipApi>>` independently of `Lsi4Runtime`; if any GPU
/// kernel was launched on this plan (`gpu_launched == true`), `Drop` calls `hipDeviceSynchronize`
/// before freeing owned `HipBuffer` allocations, making destruction safe while a stream is running or
/// after `lsi4_runtime_destroy(ctx)`.
///
/// Used by: `Lsi4Runtime::{create_embed_plan, exec_embed_plan}`, `Lsi4ModelHandle`, and C/Python
/// `Lsi4Embedding` layers.
/// Calls: `HipApi::device_synchronize` on `Drop`.
pub struct Lsi4EmbedPlan {
    pub(super) desc: TensorRuntimeDesc,
    pub(super) planes_ptr: *const c_void,
    pub(super) planes_len: usize,
    pub(super) aux_copy: Option<Lsi4AuxTensors>,
    pub(super) resolved_aux: ResolvedAux,
    pub(super) mem_flags: u32,
    pub(super) fast: PrecompiledEmbedFast,
    pub(super) hip_api: Option<Arc<HipApi>>,
    pub(super) gpu_launched: std::sync::atomic::AtomicBool,
    pub(super) _keepalive: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

unsafe impl Send for Lsi4EmbedPlan {}
unsafe impl Sync for Lsi4EmbedPlan {}

#[cfg(test)]
impl Lsi4EmbedPlan {
    pub(crate) fn is_vulkan_embed(&self) -> bool {
        matches!(self.fast, PrecompiledEmbedFast::VulkanEmbed(_))
    }

    pub(crate) fn vk_uses_zero_copy_dmabuf_only(&self) -> bool {
        match &self.fast {
            PrecompiledEmbedFast::VulkanEmbed(p) => {
                p.planes_dmabuf.is_some() && p.planes_buf.is_none()
            }
            _ => false,
        }
    }
}

impl Drop for Lsi4EmbedPlan {
    /// Synchronize the active HIP device if any asynchronous GPU embedding gather was launched through
    /// `self` before releasing prebound `HipBuffer` allocations.
    ///
    /// Used by: Rust `Drop` glue when an `Lsi4EmbedPlan` is destroyed (including `lsi4_embed_plan_destroy`).
    /// Calls: `AtomicBool::load` and `HipDriverApi::device_synchronize`.
    fn drop(&mut self) {
        if self.gpu_launched.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(ref api) = self.hip_api {
                unsafe {
                    let _ = (api.device_synchronize)();
                }
            }
        }
    }
}

/// Core multi-backend execution context (`CPU AVX-512` / `AMD HIP` / `Vulkan`) managing hardware
/// handles, bounded `VRAM`/host-memory budgets, and thread-safe compiled plan caches.
///
/// Used by: All `crate::runtime` executors, `Lsi4ModelHandle`, `liblsi4.so` C-ABI callers, and tests.
/// Calls: `HipBackend`, `VulkanBackend`, `CpuCaps`, and `crate::runtime` plan/execution methods.
pub struct Lsi4Runtime {
    pub opts: Lsi4RuntimeOpts,
    pub effective_disabled_mask: u32,
    pub vram_budget_bytes: u64,
    pub mem_budget_bytes: u64,
    pub cpu_caps: CpuCaps,
    pub hip: Option<HipBackend>,
    pub vulkan: Option<VulkanBackend>,
    pub active_backend: u8,
    pub(super) resident_bytes: Mutex<u64>,
    pub(super) gpu_cache: Mutex<HashMap<GpuWeightKey, Arc<CachedGpuWeight>>>,
    pub(super) v3_hip_cache: Mutex<HashMap<V3PlanKey, Arc<V3HipPlan>>>,
    pub(super) raw_mc_cache: Mutex<HashMap<RawMcPlanKey, Arc<RawMcHipPlan>>>,
    pub(super) sibling_group_reqs: Mutex<HashMap<(u32, u32), [Option<SiblingSlotReq>; 16]>>,
    pub(super) perm_k_cache: Mutex<HashMap<Vec<u32>, Arc<HipBuffer<u32>>>>,
    pub(super) scalar_f64_cache: Mutex<HashMap<(usize, u8, u32, u32, u64, u64), f64>>,
    pub(super) hdr24_cache: Mutex<HashMap<(usize, usize), [u8; 24]>>,
    pub(super) mc_dir_cache: Mutex<HashMap<(usize, usize), Vec<(usize, usize, usize)>>>,
    pub(super) compressed_host_bytes: Mutex<u64>,
    pub(super) compressed_host_cache:
        Mutex<HashMap<(usize, usize, u32, u32, u8, u64), Arc<Vec<u8>>>>,
    pub(super) plan_meta_slab: Mutex<Option<(Arc<HipBuffer<u8>>, usize)>>,
    pub(super) telemetry_exec_meta_in_place_binds: std::sync::atomic::AtomicU64,
}

/// Infer exact group or block size from `(dim_len, n_groups)` when `dim_len` is padded or unaligned
/// to `16`-column sub-blocks (for example `k = 4304` with `34` `GPTQ` groups -> `128`).
fn infer_group_size_from_counts(dim_len: usize, n_groups: usize) -> usize {
    if n_groups <= 1 {
        return dim_len.max(1);
    }
    if dim_len % n_groups == 0 && ((dim_len / n_groups) % 16) == 0 {
        return dim_len / n_groups;
    }
    for cand in [16usize, 32, 64, 128, 256, 512, 1024] {
        if dim_len.div_ceil(cand) == n_groups {
            return cand;
        }
    }
    if dim_len % n_groups == 0 {
        return dim_len / n_groups;
    }
    let raw_ceil = dim_len.div_ceil(n_groups);
    let aligned16 = (raw_ceil + 15) & !15usize;
    if aligned16 > 0 && dim_len.div_ceil(aligned16) == n_groups {
        return aligned16;
    }
    raw_ceil.max(1)
}

impl Lsi4Runtime {
    /// Initialize a multi-backend `Lsi4Runtime` from optional `Lsi4RuntimeOpts` (`32` bytes).
    ///
    /// Automatically raises `RLIMIT_NOFILE >= 4096` once per process, validates `Lsi4RuntimeOpts.size_bytes`,
    /// resolves `effective_disabled_dtypes_mask`, probes `CpuCaps`, initializes `HipBackend` and/or
    /// `VulkanBackend` and/or `HipBackend` according to `backend_pref` and `BITLOCK_BACKEND` /
    /// `LSI4_BACKEND` (`Vulkan -> HIP -> CPU` under `LSI4_BACKEND_AUTO`), and computes `VRAM` and
    /// host-memory budgets.
    ///
    /// Used by: `Lsi4ModelHandle::open`, `lsi4_runtime_create`, and Rust integration tests.
    /// Calls: `ensure_process_rlimit_nofile_once`, `effective_disabled_dtypes_mask`, `CpuCaps::detect`,
    /// `HipBackend::new`, `VulkanBackend::new`, `detect_vram_max_bytes`, and `detect_mem_max_bytes`.
    pub fn new(opts_in: Option<&Lsi4RuntimeOpts>) -> Result<Self, String> {
        ensure_process_rlimit_nofile_once();
        let opts = opts_in.copied().unwrap_or_default();
        if opts.size_bytes != 0 && opts.size_bytes != size_of::<Lsi4RuntimeOpts>() as u32 {
            return Err(format!(
                "Lsi4RuntimeOpts.size_bytes mismatch: got {}, expected {}",
                opts.size_bytes,
                size_of::<Lsi4RuntimeOpts>()
            ));
        }

        let effective_disabled_mask =
            effective_disabled_dtypes_mask(opts.disabled_dtypes_mask, opts.honor_env != 0);
        let cpu_caps = CpuCaps::detect();

        let env_backend = std::env::var("BITLOCK_BACKEND")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| std::env::var("LSI4_BACKEND").ok())
            .map(|s| match s.trim().to_ascii_lowercase().as_str() {
                "cpu" => LSI4_BACKEND_CPU,
                "hip" => LSI4_BACKEND_HIP,
                "vulkan" | "vk" => LSI4_BACKEND_VULKAN,
                _ => LSI4_BACKEND_AUTO,
            })
            .unwrap_or(LSI4_BACKEND_AUTO);

        let pref = if opts.backend_pref != LSI4_BACKEND_AUTO {
            opts.backend_pref
        } else {
            env_backend
        };

        let mut hip = None;
        let mut vulkan = None;

        if pref == LSI4_BACKEND_VULKAN || pref == LSI4_BACKEND_AUTO {
            match VulkanBackend::new() {
                Ok(v) => vulkan = Some(v),
                Err(e) => {
                    if pref == LSI4_BACKEND_VULKAN {
                        return Err(format!("requested Vulkan backend unavailable: {}", e));
                    }
                }
            }
        }
        if (pref == LSI4_BACKEND_HIP) || (pref == LSI4_BACKEND_AUTO && vulkan.is_none()) {
            match HipBackend::new() {
                Ok(h) => hip = Some(h),
                Err(e) => {
                    if pref == LSI4_BACKEND_HIP {
                        return Err(format!("requested HIP backend unavailable: {}", e));
                    }
                }
            }
        }

        let active_backend = if pref == LSI4_BACKEND_CPU {
            LSI4_BACKEND_CPU
        } else if vulkan.is_some() {
            LSI4_BACKEND_VULKAN
        } else if hip.is_some() {
            LSI4_BACKEND_HIP
        } else {
            LSI4_BACKEND_CPU
        };

        let vram_budget_bytes =
            detect_vram_max_bytes(opts.vram_max_bytes, hip.as_ref(), vulkan.as_ref());
        let mem_budget_bytes = detect_mem_max_bytes(opts.mem_max_bytes);
        let plan_meta_slab = if let Some(ref h) = hip {
            let init_slab = HipBuffer::alloc(h, 524_288).ok().map(|b| (Arc::new(b), 0usize));
            h.reset_telemetry();
            init_slab
        } else {
            None
        };

        Ok(Self {
            opts,
            effective_disabled_mask,
            vram_budget_bytes,
            mem_budget_bytes,
            cpu_caps,
            hip,
            vulkan,
            active_backend,
            resident_bytes: Mutex::new(0),
            gpu_cache: Mutex::new(HashMap::new()),
            v3_hip_cache: Mutex::new(HashMap::new()),
            raw_mc_cache: Mutex::new(HashMap::new()),
            sibling_group_reqs: Mutex::new(HashMap::new()),
            perm_k_cache: Mutex::new(HashMap::new()),
            scalar_f64_cache: Mutex::new(HashMap::new()),
            hdr24_cache: Mutex::new(HashMap::new()),
            mc_dir_cache: Mutex::new(HashMap::new()),
            compressed_host_bytes: Mutex::new(0),
            compressed_host_cache: Mutex::new(HashMap::new()),
            plan_meta_slab: Mutex::new(plan_meta_slab),
            telemetry_exec_meta_in_place_binds: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Zero all atomic GPU kernel-launch and synchronization telemetry counters on the active GPU backend.
    ///
    /// Used by: `lsi4_runtime_reset_telemetry` and telemetry parity tests.
    /// Calls: `HipBackend::reset_telemetry` and `VulkanBackend::reset_telemetry`.
    pub fn reset_telemetry(&self) {
        self.telemetry_exec_meta_in_place_binds
            .store(0, std::sync::atomic::Ordering::Relaxed);
        if let Some(ref hip) = self.hip {
            hip.reset_telemetry();
        }
        if let Some(ref vk) = self.vulkan {
            vk.reset_telemetry();
        }
    }

    /// Snapshot all atomic GPU kernel-launch and synchronization telemetry counters into `Lsi4RuntimeTelemetry`.
    ///
    /// Used by: `lsi4_runtime_get_telemetry` and telemetry parity tests.
    /// Calls: `AtomicU64::load` and `VulkanBackend::telemetry_stream_sync_calls`.
    pub fn get_telemetry(&self) -> Lsi4RuntimeTelemetry {
        use std::sync::atomic::Ordering::Relaxed;
        if self.active_backend == LSI4_BACKEND_VULKAN {
            let Some(ref vk) = self.vulkan else {
                return Lsi4RuntimeTelemetry::default();
            };
            return Lsi4RuntimeTelemetry {
                matrix_core_launches: vk.telemetry_matrix_core_launches.load(Relaxed),
                h64_act_quant_launches: vk.telemetry_h64_act_quant_launches.load(Relaxed),
                act_cache_hits: vk.telemetry_act_cache_hits.load(Relaxed),
                embed_gpu_launches: vk.telemetry_embed_gpu_launches.load(Relaxed),
                hipblaslt_float_launches: 0,
                scratch_unpack_launches: 0,
                stream_sync_calls: vk.telemetry_stream_sync_calls(),
            };
        }
        let Some(ref hip) = self.hip else {
            return Lsi4RuntimeTelemetry::default();
        };
        Lsi4RuntimeTelemetry {
            matrix_core_launches: hip.telemetry_matrix_core_launches.load(Relaxed),
            h64_act_quant_launches: hip.telemetry_h64_act_quant_launches.load(Relaxed),
            act_cache_hits: hip.telemetry_act_cache_hits.load(Relaxed),
            embed_gpu_launches: hip.telemetry_embed_gpu_launches.load(Relaxed),
            hipblaslt_float_launches: hip.telemetry_hipblaslt_float_launches.load(Relaxed),
            scratch_unpack_launches: hip.telemetry_scratch_unpack_launches.load(Relaxed),
            stream_sync_calls: hip.telemetry_stream_sync_calls.load(Relaxed),
        }
    }

    /// Return the cumulative count of non-null `HipBackend::classify_pointer` (`hipPointerGetAttributes`)
    /// driver queries on the active HIP backend since initialization or `Self::reset_telemetry`.
    ///
    /// Used by: Telemetry integration tests verifying `LSI4_MEM_HIP_DATA_HOST_DESC` and cached plans.
    /// Calls: `HipBackend::pointer_query_calls`.
    #[inline]
    pub fn pointer_query_calls(&self) -> u64 {
        self.hip
            .as_ref()
            .map(|h| h.pointer_query_calls())
            .unwrap_or(0)
    }

    /// Return the cumulative count of `hipMalloc` driver allocations since initialization or `Self::reset_telemetry`.
    ///
    /// Used by: Zero-allocation parity and C-ABI telemetry tests (`engine/tests/`).
    /// Calls: `HipBackend::hip_malloc_calls`.
    #[inline]
    pub fn hip_malloc_calls(&self) -> u64 {
        self.hip
            .as_ref()
            .map(|h| h.hip_malloc_calls())
            .unwrap_or(0)
    }

    /// Return the cumulative byte volume downloaded from GPU VRAM to host (`D2H`) since initialization
    /// or `Self::reset_telemetry`.
    ///
    /// Used by: Zero-`D2H` plan-binding and MoE parity tests (`engine/tests/`).
    /// Calls: `HipBackend::d2h_transfer_bytes`.
    #[inline]
    pub fn d2h_transfer_bytes(&self) -> u64 {
        self.hip
            .as_ref()
            .map(|h| h.d2h_transfer_bytes())
            .unwrap_or(0)
    }

    /// Return the cumulative count of `V3HipPlan` binds resolved directly from `PLANE_ID_GPU_EXEC_META`.
    ///
    /// Used by: In-place `PLANE_ID_GPU_EXEC_META` plan-binding parity tests (`engine/tests/`).
    /// Calls: `AtomicU64::load`.
    #[inline]
    pub fn exec_meta_in_place_binds(&self) -> u64 {
        self.telemetry_exec_meta_in_place_binds
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Sub-allocate a `256`-byte-aligned slice inside `self.plan_meta_slab` (`0` per-tensor `hipMalloc` calls
    /// while the `512 KiB` slab page has remaining capacity).
    ///
    /// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan_inner` and `Lsi4Runtime::try_bind_v3_hip_plan_from_exec_meta`.
    /// Calls: `HipBuffer::alloc` and `HipBuffer::upload_into_slab`.
    pub(super) fn upload_plan_slice_from_slab<T: Copy>(
        &self,
        hip: &HipBackend,
        slice: &[T],
    ) -> Result<HipBuffer<T>, String> {
        let needed_bytes = slice.len() * size_of::<T>();
        let alloc_bytes = needed_bytes.max(4);
        let mut guard = self
            .plan_meta_slab
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((ref slab, ref mut cur)) = *guard {
            let aligned = (*cur + 255) & !255usize;
            if aligned + alloc_bytes <= slab.byte_len() {
                *cur = aligned + alloc_bytes;
                return HipBuffer::upload_into_slab(slab, aligned, slice);
            }
        }
        let slab_cap = alloc_bytes.next_multiple_of(256).max(524_288);
        let new_slab = Arc::new(HipBuffer::alloc(hip, slab_cap)?);
        let out = HipBuffer::upload_into_slab(&new_slab, 0, slice)?;
        *guard = Some((new_slab, alloc_bytes));
        Ok(out)
    }

    /// Combine runtime-level and tensor-descriptor-level disabled data-type masks via bitwise OR.
    ///
    /// Used by: Plan builders and linear/Mixture-of-Experts executors.
    /// Calls: None.
    #[inline]
    pub(super) fn effective_mask_for_desc(&self, desc: &TensorRuntimeDesc) -> DisabledDtypesMask {
        DisabledDtypesMask(self.effective_disabled_mask | desc.disabled_dtypes_mask)
    }

    /// Choose a 16-row-aligned streaming row chunk size fitting comfortably inside `min(vram_budget, mem_budget) / 4`.
    ///
    /// Used by: `Lsi4Runtime::try_exec_direct_hip`.
    /// Calls: None.
    #[inline]
    pub(super) fn choose_chunk_rows(&self, row_bytes_est: usize, total_rows: usize) -> usize {
        let budget = self
            .vram_budget_bytes
            .min(self.mem_budget_bytes)
            .max(4 * 1024 * 1024);
        let double_buf_target = (budget / 4) as usize;
        let rb = row_bytes_est.max(64);
        let max_rows = (double_buf_target / rb).max(16);
        let aligned = (max_rows / 16).max(1) * 16;
        aligned.min(total_rows).max(1)
    }

    /// Borrow host-resident weight planes directly or download HIP device-resident planes into a
    /// bounded (`<= mem_budget_bytes / 2`) host cache so repeated host/plan accesses avoid redundant transfers.
    ///
    /// Used by: `try_get_or_build_v3_hip_plan` and host fallback paths across linear, funnel,
    /// embedding, Mixture-of-Experts, and dequantization executors.
    /// Calls: `HipBackend::download_bytes_async`, `HipBackend::stream_synchronize`, `HipBackend::device_synchronize`.
    pub(super) fn read_planes_cached<'a>(
        &self,
        ptr: *const c_void,
        byte_len: usize,
        loc: PtrLocation,
        desc: &TensorRuntimeDesc,
        hip_stream: *mut c_void,
    ) -> Result<CachedBytes<'a>, String> {
        if byte_len == 0 {
            return Ok(CachedBytes::Borrowed(&[]));
        }
        match loc {
            PtrLocation::Null => {
                Err("null planes pointer supplied for non-empty buffer".to_string())
            }
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(ptr as *const u8, byte_len) };
                Ok(CachedBytes::Borrowed(s))
            }
            PtrLocation::HipDevice(dptr) => {
                let allow_cache = (self.opts.flags & 1) != 0;
                let key = (
                    ptr as usize,
                    byte_len,
                    desc.m_rows,
                    desc.k_cols,
                    desc.native_dtype,
                    desc.sign_seed_u64
                        ^ ((desc.flags as u64) << 48)
                        ^ ((desc.post_scale_f32.to_bits() as u64) << 16),
                );
                if allow_cache {
                    if let Some(hit) = self.compressed_host_cache.lock().unwrap().get(&key).cloned()
                    {
                        return Ok(CachedBytes::Shared(hit));
                    }
                }
                let host_buf = if let Some(hip) = self.hip.as_ref() {
                    let mut buf = vec![0u8; byte_len];
                    hip.download_bytes_async(&mut buf, dptr as *const c_void, hip_stream)?;
                    if !hip_stream.is_null() {
                        hip.stream_synchronize(hip_stream)?;
                    } else {
                        hip.device_synchronize()?;
                    }
                    buf
                } else if let Some(vk) = self.vulkan.as_ref() {
                    vk.read_hip_device_bytes(dptr as *const c_void, byte_len, hip_stream)?
                } else {
                    return Err(
                        "HIP device pointer passed without initialized HIP or Vulkan backend"
                            .to_string(),
                    );
                };
                let budget_half = self.mem_budget_bytes / 2;
                let need = byte_len as u64;
                if allow_cache && need <= self.mem_budget_bytes / 4 && need <= budget_half {
                    let mut used = self.compressed_host_bytes.lock().unwrap();
                    let mut map = self.compressed_host_cache.lock().unwrap();
                    if *used + need > budget_half {
                        map.clear();
                        *used = 0;
                    }
                    let arc = Arc::new(host_buf);
                    map.insert(key, Arc::clone(&arc));
                    *used += need;
                    return Ok(CachedBytes::Shared(arc));
                }
                Ok(CachedBytes::Owned(host_buf))
            }
        }
    }

    /// Validate and resolve optional `Lsi4AuxTensors` (`96` bytes) into a `ResolvedAux` descriptor.
    ///
    /// Mathematical exactness: Never multiplies linear floating-point activations by calibration-only
    /// `input_scale_ptr`; overwrites `tensor_scale_secondary` with `weight_scale_2_ptr` (rather than squaring
    /// `s2 * s2` when both carry the global scale); folds scalar `LSI4_SCALE_SCALAR` into `tensor_scale_secondary`;
    /// and classifies `AutoGPTQ` v1 column-major `qweight` / `qzeros + 1` layouts accurately.
    ///
    /// Read and decode a single scalar companion element (`weight_scale_2_ptr` or `LSI4_SCALE_SCALAR`
    /// `weight_scale_ptr`) at full `64`-bit `f64` precision, caching verified GPU device scalars in
    /// `scalar_f64_cache`.
    ///
    /// Exactness & zero-sync guarantee:
    /// 1. When `classify_aux_ptr_safe` yields `PtrLocation::HipDevice(dp)`, probes `scalar_f64_cache`
    ///    first (`O(1)` lock, `0` `hipPointerGetAttributes` calls, `0` stream syncs on steady-state hits).
    /// 2. On a cold miss under explicit device outer flags (`mem_flags != LSI4_MEM_AUTO`), attempts
    ///    direct `read_ptr_to_host(..., PtrLocation::HipDevice(dp), ...)` (`0` `hipPointerGetAttributes`
    ///    calls), inserting into `scalar_f64_cache` on `Ok` and falling back to
    ///    `classify_ptr_safe(ptr, LSI4_MEM_AUTO, hip_ref)` on `Err(_)` without caching CPU stack pointers.
    /// 3. On a cold miss under `mem_flags == LSI4_MEM_AUTO`, classifies `ptr` via
    ///    `classify_ptr_safe(ptr, LSI4_MEM_AUTO, hip_ref)` so mixed `LSI4_AUX_MEM_HIP_DEVICE` + CPU
    ///    stack scalar callers read host memory cleanly without poisoning `scalar_f64_cache` even on
    ///    Unified/Large-BAR ROCm systems, inserting into `scalar_f64_cache` strictly when `HipDevice`.
    ///
    /// Used by: `Self::resolve_aux_bundle`.
    /// Calls: `classify_aux_ptr_safe`, `classify_ptr_safe`, `read_ptr_to_host`, `dtype_byte_len`,
    /// `decode_scale_f64`.
    fn resolve_scalar_companion_f64(
        &self,
        desc: &TensorRuntimeDesc,
        ptr: *const c_void,
        elem_dtype: u8,
        aux_mem_flags: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<f64, String> {
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let nbytes = dtype_byte_len(elem_dtype, 1).max(1);
        let loc = classify_aux_ptr_safe_with_vk(ptr, aux_mem_flags, mem_flags, hip_ref, vk_ref);
        match loc {
            PtrLocation::HipDevice(dp) => {
                let key = (
                    dp as usize,
                    elem_dtype,
                    desc.m_rows,
                    desc.k_cols,
                    desc.sign_seed_u64,
                    desc.planes_byte_len,
                );
                if let Some(v) = self.scalar_f64_cache.lock().unwrap().get(&key).copied() {
                    return Ok(v);
                }
                if (mem_flags & 0xFF) != LSI4_MEM_AUTO {
                    if let Ok(bytes) =
                        read_ptr_to_host_with_vk(ptr, nbytes, loc, hip_ref, vk_ref, hip_stream)
                    {
                        let v = decode_scale_f64(&bytes, 0, elem_dtype);
                        let mut sc_map = self.scalar_f64_cache.lock().unwrap();
                        if sc_map.len() < 16384 {
                            sc_map.insert(key, v);
                        }
                        return Ok(v);
                    }
                }
                let actual_loc = classify_ptr_safe_with_vk(ptr, LSI4_MEM_AUTO, hip_ref, vk_ref);
                let bytes =
                    read_ptr_to_host_with_vk(ptr, nbytes, actual_loc, hip_ref, vk_ref, hip_stream)?;
                let v = decode_scale_f64(&bytes, 0, elem_dtype);
                if matches!(actual_loc, PtrLocation::HipDevice(_)) {
                    let mut sc_map = self.scalar_f64_cache.lock().unwrap();
                    if sc_map.len() < 16384 {
                        sc_map.insert(key, v);
                    }
                }
                Ok(v)
            }
            _ => {
                let bytes =
                    read_ptr_to_host_with_vk(ptr, nbytes, loc, hip_ref, vk_ref, hip_stream)?;
                Ok(decode_scale_f64(&bytes, 0, elem_dtype))
            }
        }
    }

    /// Resolve an optional `96`-byte `Lsi4AuxTensors` structure into a validated `ResolvedAux` bundle.
    ///
    /// Used by: `create_linear_plan`, `create_embed_plan`, `exec_linear_desc_tagged_with_aux`,
    /// `exec_lm_head_funnel_desc`, `exec_embed_desc_with_aux`, `exec_moe_grouped_desc`, and `dequant_desc`.
    /// Calls: `Self::resolve_scalar_companion_f64`, `classify_aux_ptr_safe`, `dtype_byte_len`.
    pub(super) fn resolve_aux_bundle(
        &self,
        desc: &TensorRuntimeDesc,
        aux_opt: Option<&Lsi4AuxTensors>,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<ResolvedAux, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let base_s2_f32 = desc.tensor_scale_secondary;
        let base_post_f32 = desc.post_scale_f32;
        let mut out = ResolvedAux {
            tensor_scale_secondary: base_s2_f32,
            tensor_scale_secondary_f64: base_s2_f32 as f64,
            post_scale_f32: base_post_f32,
            post_scale_f64: base_post_f32 as f64,
            ..Default::default()
        };

        let Some(aux) = aux_opt else {
            return Ok(out);
        };
        if aux.size_bytes != 0 && aux.size_bytes != size_of::<Lsi4AuxTensors>() as u32 {
            return Err(format!(
                "Lsi4AuxTensors.size_bytes mismatch: got {}, expected {}",
                aux.size_bytes,
                size_of::<Lsi4AuxTensors>()
            ));
        }
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();

        // `input_scale_ptr` is strictly calibration metadata; never multiply linear float output by `input_scale`.
        // `desc.tensor_scale_secondary` may mirror `weight_scale_2`; when `aux.weight_scale_2_ptr` is provided,
        // take the pointer's scalar value directly instead of squaring `s2 * s2`, caching device scalars
        // in `scalar_f64_cache` so steady-state `LSI4_MEM_HIP_DATA_HOST_DESC` calls perform `0` D2H syncs.
        if !aux.weight_scale_2_ptr.is_null() {
            let s2_f64 = self.resolve_scalar_companion_f64(
                desc,
                aux.weight_scale_2_ptr,
                LSI4_DTYPE_F32,
                aux.aux_mem_flags,
                mem_flags,
                hip_stream,
            )?;
            out.tensor_scale_secondary_f64 = s2_f64;
            out.tensor_scale_secondary = s2_f64 as f32;
        }

        if !aux.weight_scale_ptr.is_null() {
            let s_dtype = if aux.scale_dtype != 0 {
                aux.scale_dtype
            } else {
                LSI4_DTYPE_F32
            };
            out.scale_dtype = s_dtype;
            let sr = aux.scale_rows.max(1) as usize;
            let sc = aux.scale_cols.max(1) as usize;
            let mut n_elems = sr * sc;
            if aux.scale_kind == LSI4_SCALE_PER_ROW && aux.scale_rows == 0 {
                n_elems = m;
            } else if aux.scale_kind == LSI4_SCALE_SCALAR {
                n_elems = 1;
            }
            let loc = classify_aux_ptr_safe_with_vk(
                aux.weight_scale_ptr,
                aux.aux_mem_flags,
                mem_flags,
                hip_ref,
                vk_ref,
            );
            if aux.scale_kind == LSI4_SCALE_SCALAR {
                let sc_val_f64 = self.resolve_scalar_companion_f64(
                    desc,
                    aux.weight_scale_ptr,
                    s_dtype,
                    aux.aux_mem_flags,
                    mem_flags,
                    hip_stream,
                )?;
                out.tensor_scale_secondary_f64 *= sc_val_f64;
                out.tensor_scale_secondary = out.tensor_scale_secondary_f64 as f32;
            } else {
                out.scale_loc = loc;
                out.scale_ptr = aux.weight_scale_ptr;
                out.scale_len_bytes = dtype_byte_len(s_dtype, n_elems);
                out.scale_rows = sr;
                out.scale_cols = sc;
                out.block_n = if aux.scale_inv_block_n > 0 {
                    aux.scale_inv_block_n as usize
                } else if aux.scale_kind == LSI4_SCALE_BLOCK2D_INV {
                    infer_group_size_from_counts(m, sr)
                } else {
                    1
                };
                out.block_k = if aux.scale_inv_block_k > 0 {
                    aux.scale_inv_block_k as usize
                } else if aux.scale_kind == LSI4_SCALE_BLOCK2D_INV {
                    infer_group_size_from_counts(k, sc)
                } else {
                    1
                };
                out.group_size = if aux.group_size > 0 {
                    aux.group_size as usize
                } else if aux.scale_kind == LSI4_SCALE_BLOCK2D_INV {
                    out.block_k.max(1)
                } else if aux.scale_kind == LSI4_SCALE_PER_BLK16 {
                    16
                } else if aux.scale_kind == LSI4_SCALE_GROUP_WISE && sc == m {
                    infer_group_size_from_counts(k, sr)
                } else if aux.scale_kind == LSI4_SCALE_GROUP_WISE {
                    infer_group_size_from_counts(k, sc)
                } else {
                    16
                };

                out.scale_mode = match aux.scale_kind {
                    LSI4_SCALE_PER_ROW => COMP_SCALE_PER_ROW,
                    LSI4_SCALE_PER_BLK16 => COMP_SCALE_PER_BLK16,
                    LSI4_SCALE_BLOCK2D_INV => COMP_SCALE_BLOCK2D_INV,
                    LSI4_SCALE_GROUP_WISE => {
                        let is_k_major_i32 =
                            matches!(desc.native_dtype, LSI4_DTYPE_I32 | LSI4_DTYPE_U32);
                        if sc == m
                            && (sr != m
                                || aux.zero_dtype == LSI4_DTYPE_I32
                                || aux.zero_dtype == LSI4_DTYPE_U32
                                || is_k_major_i32)
                        {
                            out.gptq_k_major = is_k_major_i32;
                            COMP_SCALE_GROUP_KMAJ
                        } else {
                            out.scale_cols = sc;
                            COMP_SCALE_GROUP_ROWMAJ
                        }
                    }
                    LSI4_SCALE_PER_COL => COMP_SCALE_GROUP_ROWMAJ,
                    _ => COMP_SCALE_NONE,
                };
            }
        }

        if !aux.qzeros_ptr.is_null() {
            let z_dtype = if aux.zero_dtype != 0 {
                aux.zero_dtype
            } else {
                LSI4_DTYPE_I32
            };
            out.zero_dtype = z_dtype;
            out.qzeros_loc = classify_aux_ptr_safe_with_vk(
                aux.qzeros_ptr,
                aux.aux_mem_flags,
                mem_flags,
                hip_ref,
                vk_ref,
            );
            out.qzeros_ptr = aux.qzeros_ptr;
            let gs = if out.group_size > 0 {
                out.group_size
            } else {
                128
            };
            let n_groups = if out.scale_mode == COMP_SCALE_GROUP_KMAJ
                || z_dtype == LSI4_DTYPE_I32
                || z_dtype == LSI4_DTYPE_U32
            {
                if aux.scale_rows > 0 {
                    aux.scale_rows as usize
                } else {
                    k.div_ceil(gs)
                }
            } else if aux.scale_cols > 0 {
                aux.scale_cols as usize
            } else {
                k.div_ceil(gs)
            };
            if z_dtype == LSI4_DTYPE_I32 || z_dtype == LSI4_DTYPE_U32 {
                // AutoGPTQ v1 packs `zero_point - 1` into `[n_groups, M / 8]` `i32` words.
                out.gptq_v1_plus_one = true;
                out.qzeros_len_bytes = n_groups * m.div_ceil(8) * 4;
            } else if out.scale_mode == COMP_SCALE_PER_ROW
                || (out.scale_mode == COMP_SCALE_NONE && aux.scale_cols <= 1)
            {
                out.qzeros_len_bytes = dtype_byte_len(z_dtype, m * out.scale_cols.max(1));
            } else {
                out.qzeros_len_bytes = dtype_byte_len(z_dtype, m * n_groups.max(1));
            }
        }

        if !aux.g_idx_ptr.is_null() {
            out.g_idx_loc = classify_aux_ptr_safe_with_vk(
                aux.g_idx_ptr,
                aux.aux_mem_flags,
                mem_flags,
                hip_ref,
                vk_ref,
            );
            out.g_idx_ptr = aux.g_idx_ptr;
            out.g_idx_len_bytes = k * 4;
        }

        if !aux.bias_ptr.is_null() {
            let b_dtype = if aux.bias_dtype != 0 {
                aux.bias_dtype
            } else {
                LSI4_DTYPE_BF16
            };
            out.bias_dtype = b_dtype;
            out.bias_loc = classify_aux_ptr_safe_with_vk(
                aux.bias_ptr,
                aux.aux_mem_flags,
                mem_flags,
                hip_ref,
                vk_ref,
            );
            out.bias_ptr = aux.bias_ptr;
            out.bias_len_bytes = dtype_byte_len(b_dtype, m);
        }

        Ok(out)
    }

    /// Look up or upload `host_bytes` into bounded HIP `VRAM` (`resident_bytes <= vram_budget_bytes`).
    ///
    /// Used by: `try_exec_direct_hip` and `try_exec_hipblaslt_linear`.
    /// Calls: `GpuWeightKey::from_desc`, `HipBackend::upload_bytes`.
    pub(super) fn try_get_or_upload_hip_resident(
        &self,
        desc: &TensorRuntimeDesc,
        host_bytes: &[u8],
    ) -> Result<Option<Arc<CachedGpuWeight>>, String> {
        let Some(hip) = self.hip.as_ref() else {
            return Ok(None);
        };
        if (self.opts.flags & 1) == 0 || host_bytes.is_empty() {
            return Ok(None);
        }
        let key = GpuWeightKey::from_desc(desc, host_bytes);
        {
            let guard = self.gpu_cache.lock().unwrap();
            if let Some(hit) = guard.get(&key) {
                if hit.byte_len == host_bytes.len() && hit.hip_buf.is_some() {
                    return Ok(Some(Arc::clone(hit)));
                }
            }
        }
        let need = host_bytes.len() as u64;
        let mut res_guard = self.resident_bytes.lock().unwrap();
        if *res_guard + need > self.vram_budget_bytes {
            return Ok(None);
        }
        let buf = hip.upload_bytes(host_bytes)?;
        *res_guard += need;
        let entry = Arc::new(CachedGpuWeight {
            hip_buf: Some(buf),
            byte_len: host_bytes.len(),
        });
        self.gpu_cache
            .lock()
            .unwrap()
            .insert(key, Arc::clone(&entry));
        Ok(Some(entry))
    }

    /// Determine whether `planes` holds unframed raw passthrough weight bytes rather than a V3 directory.
    ///
    /// Mathematical exactness: Guards against raw floating-point tensors starting with `0.0`
    /// (`num_planes == 0`) or coincidental bit patterns from being misclassified as V3 headers.
    ///
    /// Used by: `try_unwrap_direct_passthrough`, `try_get_or_build_v3_hip_plan`, and host linear,
    /// funnel, embedding, Mixture-of-Experts, and dequantization executors.
    /// Calls: `parse_v3_payload_directory`.
    #[inline]
    pub(super) fn is_raw_passthrough_bytes(
        desc: &TensorRuntimeDesc,
        planes: &[u8],
        expected_raw: usize,
    ) -> bool {
        is_raw_passthrough_payload_bytes(desc, planes, expected_raw)
    }

    /// Unwrap either raw unframed passthrough weights or a single-plane 24-byte-headered `ENC_PASSTHROUGH`
    /// V3 container into `(raw_ptr, raw_byte_len, raw_loc)` without copying weight payloads.
    ///
    /// Used by: `create_linear_plan`, `exec_linear_desc_tagged`, and `exec_embed_desc`.
    /// Calls: `dtype_byte_len`, `is_raw_passthrough_bytes`, `HipBackend::download_bytes_async`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_unwrap_direct_passthrough(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        gptq_k_major: bool,
        hip_ref: Option<&HipBackend>,
        hip_stream: *mut c_void,
    ) -> Result<Option<(*const c_void, usize, PtrLocation)>, String> {
        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
            return Ok(None);
        }
        let total_elems = (desc.m_rows as usize) * (desc.k_cols as usize);
        let expected_raw = if gptq_k_major {
            total_elems.div_ceil(2)
        } else {
            dtype_byte_len(desc.native_dtype, total_elems)
        };
        let planes_h_opt = if matches!(planes_loc, PtrLocation::Host) {
            Some(unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) })
        } else {
            None
        };
        if (desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0 && planes_len == expected_raw {
            return Ok(Some((planes_ptr, planes_len, planes_loc)));
        }
        if let Some(p) = planes_h_opt {
            if Self::is_raw_passthrough_bytes(desc, p, expected_raw) {
                return Ok(Some((planes_ptr, planes_len, planes_loc)));
            }
        }
        if expected_raw > 0
            && planes_len >= 24 + expected_raw
            && planes_len <= 24 + expected_raw + 8
        {
            let mut hdr24 = [0u8; 24];
            let got_hdr = match planes_loc {
                PtrLocation::Host => {
                    hdr24.copy_from_slice(&planes_h_opt.unwrap()[..24]);
                    true
                }
                PtrLocation::HipDevice(dp) => {
                    let allow_cache = (self.opts.flags & 1) != 0;
                    let hkey = (dp as usize, planes_len);
                    let cached_hdr = if allow_cache {
                        self.hdr24_cache.lock().unwrap().get(&hkey).copied()
                    } else {
                        None
                    };
                    if let Some(hit) = cached_hdr {
                        hdr24 = hit;
                        true
                    } else if let Some(hip) = hip_ref {
                        hip.download_bytes_async(&mut hdr24, dp as *const c_void, hip_stream)?;
                        if !hip_stream.is_null() {
                            hip.stream_synchronize(hip_stream)?;
                        } else {
                            hip.device_synchronize()?;
                        }
                        if allow_cache {
                            self.hdr24_cache.lock().unwrap().insert(hkey, hdr24);
                        }
                        true
                    } else if let Some(vk) = self.vulkan.as_ref() {
                        let bytes = vk.read_hip_device_bytes(dp as *const c_void, 24, hip_stream)?;
                        hdr24.copy_from_slice(&bytes);
                        if allow_cache {
                            self.hdr24_cache.lock().unwrap().insert(hkey, hdr24);
                        }
                        true
                    } else {
                        false
                    }
                }
                PtrLocation::Null => false,
            };
            if got_hdr {
                let hdr: V3PayloadHeader = *bytemuck::from_bytes(&hdr24[0..8]);
                let ent: V3PlaneEntry = *bytemuck::from_bytes(&hdr24[8..24]);
                if hdr.num_planes == 1
                    && matches!(hdr.block_size, 16 | 64)
                    && ent.encoding == ENC_PASSTHROUGH
                    && (ent.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
                    && ent.offset_u32 == 24
                    && ent.byte_len_u32 as usize == expected_raw
                {
                    let sub_ptr = unsafe { planes_ptr.byte_add(24) };
                    let sub_loc = match planes_loc {
                        PtrLocation::HipDevice(dp) => {
                            PtrLocation::HipDevice(unsafe { dp.byte_add(24) })
                        }
                        other => other,
                    };
                    return Ok(Some((sub_ptr, expected_raw, sub_loc)));
                }
            }
        }
        Ok(None)
    }

    /// Read and cache an `L3MC` multi-chunk planes directory from either host memory or HIP device `VRAM`.
    ///
    /// Downloads only the compact `8 + 16 * num_chunks`-byte directory header (never the multi-megabyte
    /// chunk payloads) when `planes_ptr` resides on device.
    ///
    /// Used by: `create_linear_plan`, `linear_executor`, `embedding_executor`, and `funnel_executor`.
    /// Calls: `parse_multi_chunk_dir`, `read_u32_le`, `HipBackend::download_bytes_async`.
    pub(super) fn parse_multi_chunk_dir_any_loc(
        &self,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<Vec<(usize, usize, usize)>, String> {
        if planes_len < 8 {
            return Err("truncated multi-chunk planes header".to_string());
        }
        match planes_loc {
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
                parse_multi_chunk_dir(s)
            }
            PtrLocation::HipDevice(dp) => {
                let allow_cache = (self.opts.flags & 1) != 0;
                let ckey = (dp as usize, planes_len);
                if allow_cache {
                    if let Some(hit) = self.mc_dir_cache.lock().unwrap().get(&ckey).cloned() {
                        return Ok(hit);
                    }
                }
                let mut hdr8 = [0u8; 8];
                hip.download_bytes_async(&mut hdr8, dp as *const c_void, hip_stream)?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
                let magic = read_u32_le(&hdr8, 0);
                if magic != LSI4_MULTI_CHUNK_MAGIC {
                    return Err(format!("invalid MULTI_CHUNK_MAGIC 0x{:08x}", magic));
                }
                let num_chunks = read_u32_le(&hdr8, 1) as usize;
                let dir_bytes = 8usize.saturating_add(num_chunks.saturating_mul(16));
                if dir_bytes > planes_len {
                    return Err("truncated device multi-chunk directory".to_string());
                }
                let mut dir_buf = vec![0u8; dir_bytes];
                hip.download_bytes_async(&mut dir_buf, dp as *const c_void, hip_stream)?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
                let parsed = parse_multi_chunk_dir(&dir_buf)?;
                if allow_cache {
                    self.mc_dir_cache
                        .lock()
                        .unwrap()
                        .insert(ckey, parsed.clone());
                }
                Ok(parsed)
            }
            PtrLocation::Null => Err("null multi-chunk planes".to_string()),
        }
    }

    /// Extract an explicit bit-packed Rademacher sign-mask sideband (`PLANE_TIER_SIGN_MASK`, excluding
    /// 8-byte `ENC_SIGN_MASK` seed records) from `planes` if present.
    ///
    /// Used by: `try_get_or_build_v3_hip_plan`, `linear_executor`, `funnel_executor`, `embedding_executor`,
    /// and `moe_executor`.
    /// Calls: `parse_v3_payload_directory`, `v3_plane_slice`.
    pub(super) fn extract_v3_sign_mask(&self, planes: &[u8]) -> Option<Vec<u8>> {
        if let Ok((_hdr, entries)) = parse_v3_payload_directory_slice(planes) {
            for e in entries {
                if e.tier_id == PLANE_TIER_SIGN_MASK
                    && e.encoding != ENC_SIGN_MASK
                    && e.byte_len_u32 > 0
                {
                    if let Ok(s) = v3_plane_slice(planes, e) {
                        if !s.is_empty() {
                            return Some(s.to_vec());
                        }
                    }
                }
            }
        }
        None
    }

    /// Extract an embedded linear bias sideband (`PLANE_TIER_BIAS`) and its `elem_dtype` from `planes`.
    ///
    /// Used by: `try_get_or_build_v3_hip_plan` and `Lsi4Runtime::exec_linear_general_bytes`.
    /// Calls: `parse_v3_payload_directory`, `v3_plane_slice`.
    pub(super) fn extract_v3_bias_bytes(&self, planes: &[u8]) -> Option<(Vec<u8>, u8)> {
        if let Ok((_hdr, entries)) = parse_v3_payload_directory_slice(planes) {
            for e in entries {
                if e.tier_id == PLANE_TIER_BIAS {
                    if let Ok(s) = v3_plane_slice(planes, e) {
                        return Some((s.to_vec(), e.elem_dtype));
                    }
                }
            }
        }
        None
    }

    /// Return `true` when any V3 plane inside `planes` (or its first multi-chunk slice) carries `PLANE_FLAG_H64`.
    ///
    /// Used by: `linear_executor`, `funnel_executor`, and `moe_executor`.
    /// Calls: `parse_v3_payload_directory`, `parse_multi_chunk_dir`.
    pub(super) fn payload_has_h64(&self, planes: &[u8], is_multi_chunk: bool) -> bool {
        let check = |buf: &[u8]| -> bool {
            if let Ok((_, entries)) = parse_v3_payload_directory_slice(buf) {
                return entries.iter().any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0);
            }
            false
        };
        if !is_multi_chunk {
            return check(planes);
        }
        if let Ok(chunks) = parse_multi_chunk_dir(planes) {
            if let Some((off, len, _)) = chunks.first() {
                if off + len <= planes.len() {
                    return check(&planes[*off..off + len]);
                }
            }
        }
        false
    }

    /// Return `true` when runtime execution must enforce `StrictBitwise` (`Kulisch896` integer
    /// accumulation) rather than compact fast-inference mode (`accuracy_mode == 1`).
    ///
    /// Exactness: Enforces cold `StrictBitwise` integer accumulation whenever the tensor was
    /// encoded with `DESC_FLAG_STRICT` (`AccuracyMode::StrictBitwise`) or the runtime context
    /// explicitly requests `opts.accuracy_mode == 0`, while routing compact (`accuracy_mode == 1`,
    /// `DESC_FLAG_STRICT == 0`) checkpoints onto dedicated fast-inference GPU kernels.
    #[inline]
    pub(super) fn effective_is_strict(&self, desc: &TensorRuntimeDesc) -> bool {
        (desc.flags & DESC_FLAG_STRICT) != 0 || self.opts.accuracy_mode == 0
    }

    /// Decide whether dynamic GPU input activations must promote to `3`-limb `24`-bit `BFP24`
    /// (`ACT_QUANT_BFP24_PROMOTE_BITS`, hardware `b0 == 0` ballot-skip) for `desc`.
    ///
    /// Mathematical exactness:
    /// - Two-Plane `ExactFunnel` (`ENC_SPLIT3_BF16`, `DESC_FLAG_HAS_SIMHASH_FUNNEL != 0` without
    ///   `DESC_FLAG_USE_24BIT_ACT_LOW`) keeps `2`-limb `16`-bit `BFP16` screening unless `DESC_FLAG_STRICT`
    ///   or asymmetric `qzeros` (`has_qz`) is present.
    /// - Compressed floating-point projections (`BF16`, `FP16`, `FP32` with `DESC_FLAG_IS_PASSTHROUGH == 0`)
    ///   and quantized floating-point / `4`-bit families (`FP8` `E4M3`/`E5M2`, `NVFP4`, `NF4`,
    ///   packed `INT4`/`UINT4`) promote to `BFP24` so dynamic activation slicing adds zero extra
    ///   octave truncation error against `FP32` / `BF16` native reduction oracles.
    /// - `W8A8` `INT8`/`UINT8` (`LSI4_DTYPE_I8`, `LSI4_DTYPE_U8`) is never auto-promoted unless
    ///   `DESC_FLAG_STRICT`, `DESC_FLAG_USE_24BIT_ACT_LOW`, or `has_qz` is active, preserving exact `BFP16`
    ///   parity with `W8A8` `BF16` channel-scaled oracles.
    ///
    /// Used by: `Lsi4Runtime::choose_k16_anchor_bit`, `Lsi4Runtime::try_get_or_build_v3_hip_plan_inner`,
    /// `Lsi4Runtime::try_bind_v3_hip_plan_from_exec_meta`, `Lsi4Runtime::try_get_or_build_raw_mc_hip_plan`,
    /// and `crate::runtime::moe_executor::Lsi4Runtime::bind_stacked_moe_proj_rdna4`.
    /// Calls: None.
    #[inline]
    pub(super) fn should_promote_bfp24(desc: &TensorRuntimeDesc, has_qz: bool) -> bool {
        if (desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL) != 0
            && (desc.flags & DESC_FLAG_USE_24BIT_ACT_LOW) == 0
        {
            return (desc.flags & DESC_FLAG_STRICT) != 0 || has_qz;
        }
        (desc.flags & (DESC_FLAG_STRICT | DESC_FLAG_USE_24BIT_ACT_LOW)) != 0
            || has_qz
            || ((desc.flags & DESC_FLAG_IS_PASSTHROUGH) == 0
                && matches!(
                    desc.native_dtype,
                    LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32
                ))
            || matches!(
                desc.native_dtype,
                LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
                    | LSI4_DTYPE_NVFP4
                    | LSI4_DTYPE_NF4
                    | LSI4_DTYPE_I4_PACKED
                    | LSI4_DTYPE_U4_PACKED
            )
    }

    /// Return natural-domain activation slicer flags (`ACT_QUANT_K16_SINGLE_BIT` when sub-64-column
    /// companion scales/zero-points require 16-column sub-block scale anchors, plus
    /// `ACT_QUANT_BFP24_PROMOTE_BITS` when `Self::should_promote_bfp24` selects `3`-limb `BFP24`
    /// activation slicing with hardware `b0 == 0` ballot-skip).
    ///
    /// Used by: `create_linear_plan` and `Lsi4Runtime::try_exec_matrix_core_hip`.
    /// Calls: `Self::should_promote_bfp24`.
    #[inline]
    pub(super) fn choose_k16_anchor_bit(desc: &TensorRuntimeDesc, aux: &ResolvedAux) -> u32 {
        let has_comp = !aux.scale_ptr.is_null()
            || !aux.qzeros_ptr.is_null()
            || !aux.g_idx_ptr.is_null()
            || (desc.flags
                & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_WEIGHT_SCALE_INV))
                != 0;
        let per_row_only = !aux.scale_ptr.is_null()
            && aux.scale_mode == COMP_SCALE_PER_ROW
            && aux.zero_dtype == 0
            && aux.qzeros_ptr.is_null()
            && aux.g_idx_ptr.is_null();
        let k16 = if has_comp && !per_row_only {
            ACT_QUANT_K16_SINGLE_BIT
        } else {
            0u32
        };
        let has_qz = !aux.qzeros_ptr.is_null()
            || aux.zero_dtype != 0
            || (desc.flags & DESC_FLAG_HAS_QZEROS) != 0;
        let bfp24 = if Self::should_promote_bfp24(desc, has_qz) {
            ACT_QUANT_BFP24_PROMOTE_BITS
        } else {
            0u32
        };
        k16 | bfp24
    }

    /// Record a sibling projection slot's natural and `H_64` activation view requirements under
    /// `(sibling_tag >> 4, k_cols)` so the first sibling projection slices `X` once for all siblings.
    ///
    /// Used by: `Lsi4Runtime::create_linear_plan`.
    /// Calls: `std::array::from_fn`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn register_sibling_group_req(
        &self,
        sibling_tag: u32,
        k_cols: u32,
        nat_views: u8,
        h64_views: u8,
        needs_x_h64_f32: bool,
        k16_bit: u32,
        h64_tkind: u32,
        sign_seed_u64: u64,
        sign_mask_buf: Option<&Arc<HipBuffer<u32>>>,
    ) {
        let clean_tag = sibling_tag & LSI4_SIBLING_TAG_VALUE_MASK;
        let group_id = clean_tag >> 4;
        if group_id == 0 || (nat_views == 0 && h64_views == 0) {
            return;
        }
        let slot_idx = (clean_tag & 0xF) as usize;
        let mut map = self.sibling_group_reqs.lock().unwrap();
        let slots = map
            .entry((group_id, k_cols))
            .or_insert_with(|| std::array::from_fn(|_| None));
        if slot_idx == 0 && slots[0].is_some() {
            for s in slots.iter_mut() {
                *s = None;
            }
        }
        slots[slot_idx] = Some(SiblingSlotReq {
            nat_views,
            h64_views,
            needs_x_h64_f32,
            k16_bit,
            h64_tkind: h64_tkind & 0xFF,
            sign_seed_u64,
            sign_mask_buf: sign_mask_buf.cloned(),
        });
    }

    /// Look up or build a cached device-resident `V3HipPlan` (`34`-word `plan_desc_buf` plus optional
    /// `32 + 8 * num_buckets`-word `mc_plan_buf`) for a single-chunk V3 tensor payload.
    ///
    /// Mathematical & ABI exactness: Writes every pointer and configuration field at the exact
    /// `MC_WORD_*`, `MC_BUCKET_WORD_*`, and `V3_DESC_*` indices locked in `include/lsi4_gpu_abi.h`
    /// and `crate::common::gpu_abi_layout`.
    ///
    /// Used by: `try_exec_matrix_core_hip`, `try_exec_hipblaslt_linear`, `try_exec_v3_hip`,
    /// `try_exec_v3_funnel_hip`, `exec_embed_desc`, and `dequant_desc`.
    /// Calls: `Self::try_get_or_build_v3_hip_plan_inner`.
    /// Cache and upload canonical sorted column permutation (`perm_k`) buffers on HIP so
    /// sibling projections sharing identical `.g_idx` reuse the same device pointer in `ws.act_cache`.
    fn get_or_upload_perm_k(
        &self,
        hip: &HipBackend,
        order: Vec<u32>,
    ) -> Result<Arc<HipBuffer<u32>>, String> {
        if let Some(hit) = self.perm_k_cache.lock().unwrap().get(&order).cloned() {
            return Ok(hit);
        }
        let (pkb, _) = HipBuffer::upload_raw(&hip.api_arc(), &order)?;
        let arc = Arc::new(pkb);
        let mut pmap = self.perm_k_cache.lock().unwrap();
        if pmap.len() < 1024 {
            pmap.insert(order, Arc::clone(&arc));
        }
        Ok(arc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_get_or_build_v3_hip_plan(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<Option<Arc<V3HipPlan>>, String> {
        self.try_get_or_build_v3_hip_plan_inner(
            desc, planes_ptr, planes_len, planes_loc, aux, hip, hip_stream, true,
        )
    }

    /// Build or look up a cached `V3HipPlan`, optionally enabling `resident_planes_buf` substitution
    /// on device-resident inputs (`caller_uses_resident_on_dev == true`) for `create_linear_plan` and
    /// `create_embed_plan`.
    ///
    /// Used by: `try_get_or_build_v3_hip_plan`, `create_linear_plan`, and `create_embed_plan`.
    /// Calls: `effective_mask_for_desc`, `fast_sample_hash64`, `read_planes_cached`,
    /// `parse_v3_payload_directory`, `parse_swizzled_tile_plane_header`,
    /// `transcode_v3_payload_bf16_compat`, `Self::should_promote_bfp24`,
    /// `RuntimeIntPrecisionTier::select`, and `HipBuffer::upload_raw`.
    #[allow(clippy::too_many_arguments)]
    fn try_get_or_build_v3_hip_plan_inner(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        hip: &HipBackend,
        hip_stream: *mut c_void,
        caller_uses_resident_on_dev: bool,
    ) -> Result<Option<Arc<V3HipPlan>>, String> {
        self.try_get_or_build_v3_hip_plan_impl(
            desc,
            planes_ptr,
            planes_len,
            planes_loc,
            aux,
            hip,
            hip_stream,
            caller_uses_resident_on_dev,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_get_or_build_v3_hip_plan_impl(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        hip: &HipBackend,
        hip_stream: *mut c_void,
        caller_uses_resident_on_dev: bool,
        allow_cache_override: bool,
    ) -> Result<Option<Arc<V3HipPlan>>, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        if m == 0
            || k == 0
            || desc.num_experts > 1
            || aux.gptq_k_major
            || !hip.has_v03_general_kernels()
            || !matches!(
                d,
                LSI4_DTYPE_F8_E5M2
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_BF16
                    | LSI4_DTYPE_F16
                    | LSI4_DTYPE_F32
                    | LSI4_DTYPE_I8
                    | LSI4_DTYPE_U8
                    | LSI4_DTYPE_I4_PACKED
                    | LSI4_DTYPE_NVFP4
                    | LSI4_DTYPE_U4_PACKED
                    | LSI4_DTYPE_NF4
            )
        {
            return Ok(None);
        }

        let mask = self.effective_mask_for_desc(desc);
        let allow_cache = allow_cache_override && ((self.opts.flags & 1) != 0);
        let sample_hash = match planes_loc {
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
                fast_sample_hash64(s) ^ ((desc.flags as u64) << 48)
            }
            PtrLocation::HipDevice(dp) => {
                desc.sign_seed_u64
                    ^ (dp as usize as u64).rotate_left(13)
                    ^ ((desc.flags as u64) << 48)
                    ^ ((desc.post_scale_f32.to_bits() as u64) << 16)
                    ^ ((desc.tier_mask as u64) << 32)
            }
            PtrLocation::Null => return Ok(None),
        };
        let key = V3PlanKey {
            planes_ptr: planes_ptr as usize,
            planes_len,
            sample_hash,
            m_rows: desc.m_rows,
            k_cols: desc.k_cols,
            native_dtype: d,
            disabled_mask: mask.0,
            scale_ptr: aux.scale_ptr as usize,
            qzeros_ptr: aux.qzeros_ptr as usize,
            g_idx_ptr: aux.g_idx_ptr as usize,
            scale_mode: aux.scale_mode,
            scale_cols: aux.scale_cols,
            block_n: aux.block_n,
            block_k: aux.block_k,
            caller_uses_resident_on_dev,
        };
        if allow_cache {
            if let Some(hit) = self.v3_hip_cache.lock().unwrap().get(&key).cloned() {
                return Ok(Some(hit));
            }
        }

        // If host-resident and exceeds half VRAM budget, let bounded chunked host/GPU path handle it.
        if allow_cache_override
            && matches!(planes_loc, PtrLocation::Host)
            && (planes_len as u64) > (self.vram_budget_bytes / 2)
        {
            return Ok(None);
        }

        let expected_raw = dtype_byte_len(d, m * k);
        // Zero-weight-D2H, zero-hipMalloc fast path when weights already reside in GPU VRAM (`HipDevice`)
        // and carry `256`-byte-aligned `PLANE_ID_GPU_EXEC_META`.
        if let PtrLocation::HipDevice(dp) = planes_loc {
            if (desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0 && planes_len == expected_raw {
                return Ok(None);
            }
            if planes_len >= size_of::<V3PayloadHeader>() + size_of::<V3PlaneEntry>() {
                let prefix_len = planes_len.min(512);
                let mut hdr_stack = [0u8; 512];
                hip.download_bytes_async(
                    &mut hdr_stack[..prefix_len],
                    dp as *const c_void,
                    hip_stream,
                )?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
                let hdr: V3PayloadHeader = bytemuck::pod_read_unaligned(&hdr_stack[0..8]);
                if hdr.num_planes == 0 {
                    if (desc.tier_mask & 1) == 0 || expected_raw > 8 {
                        return Ok(None);
                    }
                } else if hdr.block_size != 64 {
                    return Ok(None);
                } else if hdr.num_planes <= 256 {
                    let dir_bytes = 8usize + (hdr.num_planes as usize) * size_of::<V3PlaneEntry>();
                    if dir_bytes <= planes_len {
                        let dir_vec;
                        let dir_slice: &[u8] = if dir_bytes <= prefix_len {
                            &hdr_stack[..dir_bytes]
                        } else {
                            let mut dv = vec![0u8; dir_bytes];
                            hip.download_bytes_async(&mut dv, dp as *const c_void, hip_stream)?;
                            if !hip_stream.is_null() {
                                hip.stream_synchronize(hip_stream)?;
                            } else {
                                hip.device_synchronize()?;
                            }
                            dir_vec = dv;
                            &dir_vec
                        };
                        let init_entries: Vec<V3PlaneEntry> = (0..(hdr.num_planes as usize))
                            .map(|pi| {
                                let o = 8 + pi * size_of::<V3PlaneEntry>();
                                bytemuck::pod_read_unaligned(&dir_slice[o..o + size_of::<V3PlaneEntry>()])
                            })
                            .collect();
                        if let Some(meta_ent) = init_entries
                            .iter()
                            .find(|e| e.tier_id == PLANE_ID_GPU_EXEC_META)
                        {
                            let m_off = meta_ent.offset_u32 as usize;
                            let m_len = meta_ent.byte_len_u32 as usize;
                            if m_off % 256 == 0
                                && m_len >= 256
                                && m_off.saturating_add(m_len) <= planes_len
                            {
                                let mut meta_bytes = vec![0u8; m_len];
                                hip.download_bytes_async(
                                    &mut meta_bytes,
                                    unsafe { (dp as *const c_void).byte_add(m_off) },
                                    hip_stream,
                                )?;
                                if !hip_stream.is_null() {
                                    hip.stream_synchronize(hip_stream)?;
                                } else {
                                    hip.device_synchronize()?;
                                }
                                if let Ok((_, mut meta_hdr, _)) =
                                    parse_gpu_exec_meta_slice(m_off, &meta_bytes)
                                {
                                    // If device-resident payload contains separated-mantissa `BF16`
                                    // (`subfmt 26`/`27`), repack in place to native RDNA 4 `subfmt 21`/`22`
                                    // (`0` extra VRAM allocated, `0` runtime overhead on write-locked HIP).
                                    let has_bf16_split_26_27 = {
                                        let nb = meta_hdr.mc_num_buckets_u32 as usize;
                                        let boff = meta_hdr.mc_buckets_off_u32 as usize;
                                        let bend = boff + nb * MC_BUCKET_STRIDE_WORDS * 4;
                                        bend <= meta_bytes.len()
                                            && (0..nb).any(|bi| {
                                                let cfg4 = read_u32_le(
                                                    &meta_bytes[boff..bend],
                                                    bi * MC_BUCKET_STRIDE_WORDS
                                                        + MC_BUCKET_WORD_SUBFMT_CFG,
                                                );
                                                let sf = (cfg4 & 0xFF) as u8;
                                                matches!(
                                                    sf,
                                                    TILE_SUBFMT_BF16_SPLIT15_6P6
                                                        | TILE_SUBFMT_BF16_SPLIT8_6P5
                                                )
                                            })
                                    };
                                    if has_bf16_split_26_27 {
                                        let mut tmp_planes = vec![0u8; planes_len];
                                        hip.download_bytes_async(
                                            &mut tmp_planes,
                                            dp as *const c_void,
                                            hip_stream,
                                        )?;
                                        if !hip_stream.is_null() {
                                            hip.stream_synchronize(hip_stream)?;
                                        } else {
                                            hip.device_synchronize()?;
                                        }
                                        if repack_bf16_split_payload_to_21_22_in_place(
                                            &mut tmp_planes,
                                        )? {
                                            hip.upload_bytes_async(
                                                dp as *mut c_void,
                                                &tmp_planes,
                                                hip_stream,
                                            )?;
                                            if !hip_stream.is_null() {
                                                hip.stream_synchronize(hip_stream)?;
                                            } else {
                                                hip.device_synchronize()?;
                                            }
                                            meta_bytes.copy_from_slice(
                                                &tmp_planes[m_off..m_off + m_len],
                                            );
                                            if let Ok((_, mh2, _)) =
                                                parse_gpu_exec_meta_slice(m_off, &meta_bytes)
                                            {
                                                meta_hdr = mh2;
                                            }
                                        }
                                    }
                                    let mslice = &meta_bytes[..meta_hdr.total_meta_bytes_u32 as usize];
                                    match self.try_bind_v3_hip_plan_from_exec_meta(
                                        desc,
                                        planes_len,
                                        dp as usize as u64,
                                        None,
                                        &init_entries,
                                        m_off,
                                        &meta_hdr,
                                        mslice,
                                        mask,
                                        aux,
                                        hip,
                                        hip_stream,
                                        None,
                                    )? {
                                        ExecMetaBindOutcome::Bound(plan) => {
                                            if allow_cache {
                                                let mut used = self.resident_bytes.lock().unwrap();
                                                let mut map = self.v3_hip_cache.lock().unwrap();
                                                let need = plan.vram_bytes as u64;
                                                if *used + need <= self.vram_budget_bytes {
                                                    *used += need;
                                                    map.insert(key, Arc::clone(&plan));
                                                }
                                            }
                                            return Ok(Some(plan));
                                        }
                                        ExecMetaBindOutcome::Disallowed => return Ok(None),
                                        ExecMetaBindOutcome::CompatTranscodeNeeded => {
                                            if !caller_uses_resident_on_dev {
                                                return Ok(None);
                                            }
                                        }
                                        ExecMetaBindOutcome::UnsupportedFallback => {}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut planes_h =
            self.read_planes_cached(planes_ptr, planes_len, planes_loc, desc, hip_stream)?;
        if Self::is_raw_passthrough_bytes(desc, &planes_h, expected_raw) {
            return Ok(None);
        }
        if payload_has_bf16_split_subfmt(&planes_h) {
            let mut owned = planes_h.to_vec();
            let _ = repack_bf16_split_payload_to_21_22_in_place(&mut owned)?;
            planes_h = CachedBytes::Owned(owned);
        }
        let has_comp_init = !aux.scale_ptr.is_null()
            || !aux.qzeros_ptr.is_null()
            || !aux.g_idx_ptr.is_null();
        let sub64_comp_hip = has_comp_init
            && !(aux.scale_mode == COMP_SCALE_PER_ROW && aux.zero_dtype == 0);
        let comp_k16_hip = has_comp_init
            && matches!(
                aux.scale_mode,
                COMP_SCALE_PER_BLK16
                    | COMP_SCALE_PER_BLK16_ALT4
                    | COMP_SCALE_PER_BLK16_ALT5
                    | COMP_SCALE_BLOCK2D_INV
                    | COMP_SCALE_GROUP_ROWMAJ
                    | COMP_SCALE_GROUP_KMAJ
            )
            && (if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                aux.block_k
            } else {
                aux.group_size
            }) <= 16;
        let mut orig_dyadic_outliers: Vec<(usize, usize, f32)> = Vec::new();
        if let Ok(Some((m_off, meta_hdr, mslice))) = parse_gpu_exec_meta_from_payload(&planes_h) {
            visit_dyadic_outliers_in_meta(&meta_hdr, mslice, |rg, kg, vf, is_nz| {
                if !is_nz && rg < m && kg < k {
                    orig_dyadic_outliers.push((rg, kg, vf as f32));
                }
            })?;
            if matches!(planes_loc, PtrLocation::Host) && allow_cache {
                let can_fit_planes = {
                    let used = *self.resident_bytes.lock().unwrap();
                    used.saturating_add(planes_h.len() as u64)
                        .saturating_add(4096)
                        <= self.vram_budget_bytes
                };
                if can_fit_planes {
                    let (_, init_entries) = parse_v3_payload_directory_slice(&planes_h)?;
                    let sup_20_21 = hsaco_supports_subfmt_20_21(hip);
                    let sup_octave8 = hsaco_supports_octave8_22_25(hip);
                    let needs_compat = (!sup_octave8
                        && (meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS) != 0)
                        || {
                            let nb = meta_hdr.mc_num_buckets_u32 as usize;
                            let boff = meta_hdr.mc_buckets_off_u32 as usize;
                            let bend = boff + nb * MC_BUCKET_STRIDE_WORDS * 4;
                            bend <= mslice.len()
                                && (0..nb).any(|bi| {
                                    let cfg4 = read_u32_le(
                                        &mslice[boff..bend],
                                        bi * MC_BUCKET_STRIDE_WORDS + MC_BUCKET_WORD_SUBFMT_CFG,
                                    );
                                    let cfg5 = read_u32_le(
                                        &mslice[boff..bend],
                                        bi * MC_BUCKET_STRIDE_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG,
                                    );
                                    let sf = (cfg4 & 0xFF) as u8;
                                    let scf = ((cfg4 >> 8) & 0xFF) as u8;
                                    let edt = (cfg5 & 0xFF) as u8;
                                    let is_vk_split = (26..=32).contains(&sf);
                                    let is_p1 = (22..=25).contains(&sf);
                                    let is_20_21 = !is_vk_split
                                        && (sf == TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
                                            || sf == TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
                                            || (scf == TILE_SCALE_EXP8_16 && !is_p1));
                                    is_vk_split
                                        || (!sup_20_21 && is_20_21)
                                        || (!sup_octave8 && is_p1)
                                        || (sub64_comp_hip
                                            && !hip_supports_sub64_comp_bucket(
                                                sf,
                                                edt,
                                                comp_k16_hip,
                                            ))
                                })
                        };
                    if !needs_compat
                        && !init_entries
                            .iter()
                            .any(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0)
                    {
                        let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), &planes_h)?;
                        let arc_b = Arc::new(b);
                        let dev_addr = arc_b.as_raw_ptr() as usize as u64;
                        match self.try_bind_v3_hip_plan_from_exec_meta(
                            desc,
                            planes_h.len(),
                            dev_addr,
                            Some(arc_b),
                            init_entries,
                            m_off,
                            &meta_hdr,
                            mslice,
                            mask,
                            aux,
                            hip,
                            hip_stream,
                            None,
                        )? {
                            ExecMetaBindOutcome::Bound(plan) => {
                                let mut used = self.resident_bytes.lock().unwrap();
                                let mut map = self.v3_hip_cache.lock().unwrap();
                                let need = plan.vram_bytes as u64;
                                if *used + need <= self.vram_budget_bytes {
                                    *used += need;
                                    map.insert(key, Arc::clone(&plan));
                                }
                                return Ok(Some(plan));
                            }
                            ExecMetaBindOutcome::Disallowed => return Ok(None),
                            _ => {}
                        }
                    }
                }
            }
        }
        let any_h64 = {
            let Ok((hdr, init_entries)) = parse_v3_payload_directory_slice(&planes_h) else {
                return Ok(None);
            };
            if hdr.block_size != 64 {
                return Ok(None);
            }
            for e in init_entries {
                if !tier_entry_allowed_under_mask(e, d, mask) {
                    return Ok(None);
                }
                if e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT {
                    return Ok(None);
                }
                if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                {
                    return Ok(None);
                }
                if (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    && e.tier_id > 0
                    && e.tier_id < 0x80
                    && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                {
                    let pslice = v3_plane_slice(&planes_h, e)?;
                    let Ok(shdr) = parse_swizzled_tile_plane_header(pslice) else {
                        return Ok(None);
                    };
                    if !swizzled_subfmt_allowed_under_mask(shdr.subfmt, e.elem_dtype, mask) {
                        return Ok(None);
                    }
                }
            }
            let ah = init_entries
                .iter()
                .any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0);
            if ah && (k % 64 != 0) {
                return Ok(None);
            }
            ah
        };

        let compat_transcoded = transcode_v3_payload_bf16_compat(
            &planes_h,
            d,
            hsaco_supports_subfmt_20_21(hip),
            hsaco_supports_octave8_22_25(hip),
            sub64_comp_hip,
            comp_k16_hip,
        )?;
        let needs_compat_transcode = compat_transcoded.is_some();
        if let Some(trans_vec) = compat_transcoded {
            if !caller_uses_resident_on_dev && matches!(planes_loc, PtrLocation::HipDevice(_)) {
                return Ok(None);
            }
            let used = *self.resident_bytes.lock().unwrap();
            if used
                .saturating_add(trans_vec.len() as u64)
                .saturating_add(4096)
                > self.vram_budget_bytes
            {
                return Ok(None);
            }
            planes_h = CachedBytes::Owned(trans_vec);
        }
        let (_, entries) = parse_v3_payload_directory_slice(&planes_h)?;
        let eff_planes_len = planes_h.len();

        let total_b64 = (m * k).div_ceil(64).max(1);

        let a_entries: Vec<&V3PlaneEntry> = entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    && e.tier_id > 0
                    && e.tier_id < 0x80
            })
            .collect();
        let b_entries: Vec<&V3PlaneEntry> = entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    && e.tier_id < 0x80
            })
            .collect();

        let swizzled_a_entries: Vec<&V3PlaneEntry> = a_entries
            .iter()
            .copied()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
            .collect();
        let block64_a_entries: Vec<&V3PlaneEntry> = a_entries
            .iter()
            .copied()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0)
            .collect();

        let (blk_dir_a_buf, uni_a_off, uni_a_meta, uni_a_stride) = if block64_a_entries.is_empty() {
            (None, 0u32, BLK_META_ZERO_SENTINEL, 0u32)
        } else if block64_a_entries.len() == 1
            && swizzled_a_entries.is_empty()
            && (block64_a_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
        {
            let e = block64_a_entries[0];
            let pslice = v3_plane_slice(&planes_h, e)?;
            let stride = (pslice.len() / total_b64) as u32;
            (None, e.offset_u32, pack_v3_block64_meta_word(e), stride)
        } else {
            let mut a_with_slices = Vec::with_capacity(block64_a_entries.len());
            for &e in &block64_a_entries {
                a_with_slices.push((*e, v3_plane_slice(&planes_h, e)?));
            }
            let dir = build_v3_block64_dir_words(&a_with_slices, total_b64)?;
            let (buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &dir)?;
            (Some(buf), 0u32, BLK_META_ZERO_SENTINEL, 0u32)
        };

        let has_plane_b = !b_entries.is_empty();
        let (blk_dir_b_buf, uni_b_off, uni_b_meta, uni_b_stride) = if !has_plane_b {
            (None, 0u32, BLK_META_ZERO_SENTINEL, 0u32)
        } else if b_entries.len() == 1
            && (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
        {
            let e = b_entries[0];
            let pslice = v3_plane_slice(&planes_h, e)?;
            let stride = (pslice.len() / total_b64) as u32;
            (None, e.offset_u32, pack_v3_block64_meta_word(e), stride)
        } else {
            let mut b_with_slices = Vec::with_capacity(b_entries.len());
            for &e in &b_entries {
                b_with_slices.push((*e, v3_plane_slice(&planes_h, e)?));
            }
            let dir = build_v3_block64_dir_words(&b_with_slices, total_b64)?;
            let (buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &dir)?;
            (Some(buf), 0u32, BLK_META_ZERO_SENTINEL, 0u32)
        };

        let eff_sign_seed = effective_v3_sign_seed(desc.sign_seed_u64, &planes_h);
        let sign_mask_buf = if any_h64 {
            if let Some(sm_bytes) = self.extract_v3_sign_mask(&planes_h) {
                let num_col_b64 = k / 64;
                let mut sm_words = vec![0u32; num_col_b64 * 2];
                for b in 0..num_col_b64 {
                    if (b + 1) * 8 <= sm_bytes.len() {
                        sm_words[b * 2] = read_u32_le(&sm_bytes, b * 2);
                        sm_words[b * 2 + 1] = read_u32_le(&sm_bytes, b * 2 + 1);
                    }
                }
                let (buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &sm_words)?;
                Some(Arc::new(buf))
            } else {
                None
            }
        } else {
            None
        };

        let sub64_comp_scale = !aux.scale_ptr.is_null()
            && aux.scale_mode != COMP_SCALE_NONE
            && !(aux.scale_mode == COMP_SCALE_PER_ROW && aux.zero_dtype == 0);
        let aux_comp_opt =
            if !aux.scale_ptr.is_null() || (aux.tensor_scale_secondary_f64 - 1.0).abs() > 0.0 {
                Some(AuxCompanionHost::load(aux, k, Some(hip), hip_stream)?)
            } else {
                None
            };

        let build_csr_domain = |want_h64: bool| -> Result<
            (
                Option<HipBuffer<u32>>,
                Option<HipBuffer<u32>>,
                Option<HipBuffer<f32>>,
            ),
            String,
        > {
            let has_dom = entries.iter().any(|e| {
                (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (((e.plane_flags & PLANE_FLAG_H64) != 0) == want_h64)
            }) || (!want_h64 && !orig_dyadic_outliers.is_empty());
            if !has_dom {
                return Ok((None, None, None));
            }
            let mut counts = vec![0u32; m];
            for e in entries {
                if (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    || (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                    || (((e.plane_flags & PLANE_FLAG_H64) != 0) != want_h64)
                {
                    continue;
                }
                let pslice = v3_plane_slice(&planes_h, e)?;
                let n_recs = csr_patch_record_count(pslice, e.elem_dtype)?;
                for rec_idx in 0..n_recs {
                    let (e_idx, _, _) = decode_csr_patch_record_f64(pslice, rec_idx, e.elem_dtype);
                    let rg = e_idx / k;
                    if rg < m {
                        counts[rg] += 1;
                    }
                }
            }
            if !want_h64 {
                for &(rg, _, _) in &orig_dyadic_outliers {
                    if rg < m {
                        counts[rg] += 1;
                    }
                }
            }
            let mut row_off = vec![0u32; m + 1];
            for r in 0..m {
                row_off[r + 1] = row_off[r] + counts[r];
            }
            let nnz = row_off[m] as usize;
            if nnz == 0 {
                return Ok((None, None, None));
            }
            let mut wpos = row_off[..m].to_vec();
            let mut col_k = vec![0u32; nnz];
            let mut vals = vec![0.0f32; nnz];
            for e in entries {
                if (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    || (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                    || (((e.plane_flags & PLANE_FLAG_H64) != 0) != want_h64)
                {
                    continue;
                }
                let pslice = v3_plane_slice(&planes_h, e)?;
                let n_recs = csr_patch_record_count(pslice, e.elem_dtype)?;
                for rec_idx in 0..n_recs {
                    let (e_idx, val_f64, _) =
                        decode_csr_patch_record_f64(pslice, rec_idx, e.elem_dtype);
                    let rg = e_idx / k;
                    let kg = e_idx % k;
                    if rg < m {
                        let p = wpos[rg] as usize;
                        wpos[rg] += 1;
                        col_k[p] = kg as u32;
                        let eff_val = if !want_h64 && sub64_comp_scale {
                            if let Some(ref aux_comp) = aux_comp_opt {
                                val_f64 * aux_comp.comp_elem_scale_at(rg, kg, m, k)
                            } else {
                                val_f64
                            }
                        } else {
                            val_f64
                        };
                        vals[p] = eff_val as f32;
                    }
                }
            }
            if !want_h64 {
                for &(rg, kg, vf) in &orig_dyadic_outliers {
                    if rg < m {
                        let p = wpos[rg] as usize;
                        wpos[rg] += 1;
                        col_k[p] = kg as u32;
                        let eff_val = if sub64_comp_scale {
                            if let Some(ref aux_comp) = aux_comp_opt {
                                (vf as f64) * aux_comp.comp_elem_scale_at(rg, kg, m, k)
                            } else {
                                vf as f64
                            }
                        } else {
                            vf as f64
                        };
                        vals[p] = eff_val as f32;
                    }
                }
            }
            let bro = self.upload_plan_slice_from_slab(hip, &row_off)?;
            let bck = self.upload_plan_slice_from_slab(hip, &col_k)?;
            let bv = self.upload_plan_slice_from_slab(hip, &vals)?;
            Ok((Some(bro), Some(bck), Some(bv)))
        };

        let (csr_ro_buf, csr_ck_buf, csr_v_buf) = build_csr_domain(false)?;
        let (h64_csr_ro_buf, h64_csr_ck_buf, h64_csr_v_buf) = build_csr_domain(true)?;

        let compute_row_max_sc = |aux_comp_opt: &Option<AuxCompanionHost>, r: usize| -> f64 {
            if let Some(ref aux_comp) = aux_comp_opt {
                match aux.scale_mode {
                    COMP_SCALE_NONE => aux.tensor_scale_secondary_f64.abs(),
                    COMP_SCALE_PER_ROW => aux_comp.scale_at(r, 0, m, k).abs(),
                    _ => {
                        let step = if matches!(
                            aux.scale_mode,
                            COMP_SCALE_PER_BLK16
                                | COMP_SCALE_PER_BLK16_ALT4
                                | COMP_SCALE_PER_BLK16_ALT5
                        ) {
                            16
                        } else if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                            aux.block_k.max(1)
                        } else {
                            aux.group_size.max(1)
                        };
                        let mut ms = 0.0f64;
                        let mut kg = 0usize;
                        while kg < k {
                            ms = ms.max(aux_comp.scale_at(r, kg, m, k).abs());
                            kg += step;
                        }
                        ms
                    }
                }
            } else {
                1.0
            }
        };

        let mut all_zero_err = true;
        let row_err_buf =
            if let Some(renv) = entries.iter().find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE) {
                let renv_bytes = v3_plane_slice(&planes_h, renv)?;
                if renv_bytes.len() >= m * 16 {
                    let mut row_err_f32 = vec![0.0f32; m];
                    for (r, slot) in row_err_f32.iter_mut().enumerate() {
                        let res_sq = read_f32_le(renv_bytes, r * 4 + 3).max(0.0) as f64;
                        if res_sq == 0.0 {
                            *slot = 0.0;
                            continue;
                        }
                        let prod = res_sq.sqrt() * compute_row_max_sc(&aux_comp_opt, r);
                        *slot = if prod == 0.0 {
                            0.0
                        } else {
                            ((prod as f32).max(0.0)).next_up()
                        };
                    }
                    all_zero_err = row_err_f32.iter().all(|&v| v == 0.0);
                    let (ber, _) = HipBuffer::upload_raw(&hip.api_arc(), &row_err_f32)?;
                    Some(ber)
                } else {
                    None
                }
            } else if has_plane_b
                && b_entries.len() == 1
                && b_entries[0].encoding == ENC_SWIZZLED_INT8
                && (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
            {
                let pslice = v3_plane_slice(&planes_h, b_entries[0])?;
                if let Ok(shdr) = parse_swizzled_tile_plane_header(pslice) {
                    let num_tm = m.div_ceil(16);
                    let num_tk = k.div_ceil(64);
                    let sc_stride = match shdr.scale_fmt {
                        TILE_SCALE_NONE
                        | TILE_SCALE_BF16_16
                        | TILE_SCALE_F32_16
                        | TILE_SCALE_BF16_PAIR_16
                        | TILE_SCALE_EXP8_16 => tile_scale_stride_bytes(shdr.scale_fmt),
                        _ => usize::MAX,
                    };
                    let weight_slice_stride = (shdr.weight_slice_count as usize) * 256;
                    let total_t = num_tm * num_tk;
                    let weight_slice_end = (shdr.weight_slice_offset as usize).saturating_add(total_t * weight_slice_stride);
                    let sc_end = (shdr.scale_offset as usize)
                        .saturating_add(total_t.saturating_mul(sc_stride));
                    if shdr.subfmt == TILE_SUBFMT_DENSE_INT8
                        && shdr.idx_offset == 0
                        && (shdr.tile_count as usize) >= total_t
                        && sc_stride != usize::MAX
                        && weight_slice_end <= pslice.len()
                        && sc_end <= pslice.len()
                    {
                        let mut row_err_f32 = vec![0.0f32; m];
                        for tm in 0..num_tm {
                            for r in 0..16usize {
                                let row = tm * 16 + r;
                                if row >= m {
                                    continue;
                                }
                                let max_sc = compute_row_max_sc(&aux_comp_opt, row);
                                let mut sq_sum = 0.0f64;
                                for cb in 0..num_tk {
                                    let tid = tm * num_tk + cb;
                                    let sc_off = (shdr.scale_offset as usize) + tid * sc_stride;
                                    let tsc = match shdr.scale_fmt {
                                        TILE_SCALE_NONE => 1.0f64,
                                        TILE_SCALE_BF16_16 => {
                                            let u = u16::from_le_bytes([
                                                pslice[sc_off + r * 2],
                                                pslice[sc_off + r * 2 + 1],
                                            ]);
                                            f32::from_bits((u as u32) << 16) as f64
                                        }
                                        TILE_SCALE_EXP8_16 => {
                                            let e = pslice[sc_off + r];
                                            if e == 0 {
                                                0.0
                                            } else {
                                                2.0f64.powi((e as i32) - 141)
                                            }
                                        }
                                        _ => f32::from_le_bytes(
                                            pslice[sc_off + r * 4..sc_off + r * 4 + 4]
                                                .try_into()
                                                .unwrap(),
                                        ) as f64,
                                    };
                                    if tsc == 0.0 {
                                        continue;
                                    }
                                    let weight_slice_off = (shdr.weight_slice_offset as usize) + tid * weight_slice_stride;
                                    for g in 0..4usize {
                                        for half in 0..2usize {
                                            let lane = (half << 4) | r;
                                            for b in 0..8usize {
                                                let col = cb * 64 + g * 16 + half * 8 + b;
                                                if col < k {
                                                    let q8 = pslice
                                                        [weight_slice_off + g * 256 + lane * 8 + b]
                                                        as i8 as f64;
                                                    let v = q8 * tsc;
                                                    sq_sum += v * v;
                                                }
                                            }
                                        }
                                    }
                                }
                                let prod = sq_sum.sqrt() * max_sc;
                                row_err_f32[row] = if prod == 0.0 {
                                    0.0
                                } else {
                                    ((prod as f32).max(0.0)).next_up()
                                };
                            }
                        }
                        all_zero_err = row_err_f32.iter().all(|&v| v == 0.0);
                        let (ber, _) = HipBuffer::upload_raw(&hip.api_arc(), &row_err_f32)?;
                        Some(ber)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if let Ok(Some((_, meta_h, msl))) = parse_gpu_exec_meta_from_payload(&planes_h) {
                let re_off = meta_h.row_err_off_u32 as usize;
                let re_end = re_off.saturating_add(m * 4);
                if re_off != 0 && (meta_h.row_err_count_u32 as usize) >= m && re_end <= msl.len() {
                    if aux.scale_ptr.is_null()
                        && (aux.tensor_scale_secondary - meta_h.tensor_scale_secondary_f32).abs() == 0.0
                    {
                        let mut row_err_f32 = vec![0.0f32; m];
                        for (r, slot) in row_err_f32.iter_mut().enumerate() {
                            *slot = read_f32_le(&msl[re_off..re_end], r);
                        }
                        all_zero_err = row_err_f32.iter().all(|&v| v == 0.0);
                        Some(self.upload_plan_slice_from_slab(hip, &row_err_f32)?)
                    } else {
                        let base_s2 = (meta_h.tensor_scale_secondary_f32 as f64).abs().max(1e-38);
                        let mut row_err_f32 = vec![0.0f32; m];
                        for (r, slot) in row_err_f32.iter_mut().enumerate() {
                            let pre_err = read_f32_le(&msl[re_off..re_end], r).max(0.0) as f64;
                            if pre_err == 0.0 {
                                *slot = 0.0;
                                continue;
                            }
                            let unscaled = if (meta_h.tensor_scale_secondary_f32 - 1.0).abs() > 0.0
                                && meta_h.tensor_scale_secondary_f32 != 0.0
                            {
                                pre_err / base_s2
                            } else {
                                pre_err
                            };
                            let prod = unscaled * compute_row_max_sc(&aux_comp_opt, r);
                            *slot = if prod == 0.0 {
                                0.0
                            } else {
                                ((prod as f32).max(0.0)).next_up()
                            };
                        }
                        all_zero_err = row_err_f32.iter().all(|&v| v == 0.0);
                        Some(self.upload_plan_slice_from_slab(hip, &row_err_f32)?)
                    }
                } else {
                    None
                }
            } else {
                None
            };

        let mut scale_buf = None;
        let scale_dev_addr: u64 = match aux.scale_loc {
            PtrLocation::Null => 0,
            PtrLocation::HipDevice(dp) => dp as usize as u64,
            PtrLocation::Host => {
                let s =
                    unsafe { std::slice::from_raw_parts(aux.scale_ptr as *const u8, aux.scale_len_bytes) };
                let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                let addr = b.as_raw_ptr() as usize as u64;
                scale_buf = Some(b);
                addr
            }
        };

        let mut qzeros_buf = None;
        let qzeros_dev_addr: u64 = match aux.qzeros_loc {
            PtrLocation::Null => 0,
            PtrLocation::HipDevice(dp) => dp as usize as u64,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.qzeros_ptr as *const u8, aux.qzeros_len_bytes)
                };
                let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                let addr = b.as_raw_ptr() as usize as u64;
                qzeros_buf = Some(b);
                addr
            }
        };

        let mut g_idx_buf = None;
        let mut perm_k_buf: Option<Arc<HipBuffer<u32>>> = None;
        let mut g_idx_dev_addr: u64 = match aux.g_idx_loc {
            PtrLocation::Null => 0,
            PtrLocation::HipDevice(dp) => dp as usize as u64,
            PtrLocation::Host => {
                let s =
                    unsafe { std::slice::from_raw_parts(aux.g_idx_ptr as *const u8, aux.g_idx_len_bytes) };
                let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                let addr = b.as_raw_ptr() as usize as u64;
                g_idx_buf = Some(b);
                addr
            }
        };

        let mut emb_bias_buf = None;
        let mut emb_bias_dtype = 0u8;
        if aux.bias_ptr.is_null() {
            if let Some((bvec, bdt)) = self.extract_v3_bias_bytes(&planes_h) {
                if bvec.len() >= dtype_byte_len(bdt, m) {
                    let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), &bvec)?;
                    emb_bias_buf = Some(b);
                    emb_bias_dtype = bdt;
                }
            }
        }

        let resident_planes_buf = if needs_compat_transcode {
            if matches!(planes_loc, PtrLocation::Null) {
                return Ok(None);
            }
            let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), &planes_h)?;
            Some(Arc::new(b))
        } else {
            match planes_loc {
                PtrLocation::HipDevice(_) => None,
                PtrLocation::Host => {
                    let can_fit_planes = allow_cache && {
                        let used = *self.resident_bytes.lock().unwrap();
                        used.saturating_add(planes_h.len() as u64)
                            .saturating_add(4096)
                            <= self.vram_budget_bytes
                    };
                    if can_fit_planes {
                        let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), &planes_h)?;
                        Some(Arc::new(b))
                    } else {
                        None
                    }
                }
                PtrLocation::Null => return Ok(None),
            }
        };

        let has_companion = scale_dev_addr != 0 || qzeros_dev_addr != 0 || g_idx_dev_addr != 0;
        let static_flags: u32 = (if has_plane_b {
            V3_STATIC_FLAG_HAS_PLANE_B
        } else {
            0
        }) | (if has_companion {
            V3_STATIC_FLAG_HAS_COMPANION
        } else {
            0
        }) | (if any_h64 {
            V3_STATIC_FLAG_ANY_H64
        } else {
            0
        });

        let dir_a_addr = blk_dir_a_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let dir_b_addr = blk_dir_b_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let sm_addr = sign_mask_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let csr_ro_addr = csr_ro_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let csr_ck_addr = csr_ck_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let csr_v_addr = csr_v_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let h64_csr_ro_addr = h64_csr_ro_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let h64_csr_ck_addr = h64_csr_ck_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let h64_csr_v_addr = h64_csr_v_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let csr_flag: u32 = if csr_ro_addr != 0 && csr_ck_addr != 0 && csr_v_addr != 0 {
            1
        } else {
            0
        };
        let h64_csr_flag: bool =
            h64_csr_ro_addr != 0 && h64_csr_ck_addr != 0 && h64_csr_v_addr != 0;
        let comp_cfg0: u32 = (aux.scale_dtype as u32)
            | ((aux.zero_dtype as u32) << 8)
            | ((aux.scale_mode & 0xFF) << 16)
            | (if aux.gptq_v1_plus_one { 1u32 << 24 } else { 0 });
        let group_size_packed: u32 = if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
            ((aux.block_k & 0xFFFF) | ((aux.block_n & 0xFFFF) << 16)) as u32
        } else {
            (aux.group_size & 0xFFFF) as u32
        };

        // Build `mc_plan_buf` (`32 + 8 * num_buckets` words) whenever `SwizzledTilePlaneHeader` planes exist
        // or when a `[16*TM, 64*TK]` tensor is `100%` `T0` Zero (`a_entries` & `b_entries` empty).
        let can_build_mc = m >= 1
            && k >= 1
            && (hsaco_supports_subfmt_20_21(hip)
                || (m >= 16 && m % 16 == 0 && k >= 64 && k % 64 == 0))
            && (!swizzled_a_entries.is_empty()
                || (block64_a_entries.is_empty() && b_entries.is_empty()));
        if !can_build_mc && (!swizzled_a_entries.is_empty() || h64_csr_flag) {
            return Ok(None);
        }

        let mut tile_dir_buf: Option<HipBuffer<u32>> = None;
        let mut mc_plan_buf: Option<HipBuffer<u32>> = None;
        let mut needs_nat = false;
        let mut needs_h64 = false;
        let mut nat_views: u8 = 0;
        let mut h64_views: u8 = 0;
        let needs_x_h64_f32 = h64_csr_flag;
        let mut can_run_mc_gemm = false;
        let mut hip_embed_swiz_ok = true;
        let mut mc_fam_flags: u32 = 0;
        let mut fused_gemv_mode: Option<u8> = None;

        if can_build_mc {
            let num_tiles_m = m.div_ceil(16);
            let num_b64_col = k.div_ceil(64);
            let total_tiles = num_tiles_m * num_b64_col;
            let has_rem_blocks = !block64_a_entries.is_empty() || has_plane_b;
            let comp_k16 = has_companion
                && matches!(
                    aux.scale_mode,
                    COMP_SCALE_PER_BLK16
                        | COMP_SCALE_PER_BLK16_ALT4
                        | COMP_SCALE_PER_BLK16_ALT5
                        | COMP_SCALE_BLOCK2D_INV
                        | COMP_SCALE_GROUP_ROWMAJ
                        | COMP_SCALE_GROUP_KMAJ
                )
                && (if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                    aux.block_k
                } else {
                    aux.group_size
                }) <= 16;
            let per_row_comp_only =
                has_companion && aux.scale_mode == COMP_SCALE_PER_ROW && aux.zero_dtype == 0;
            let sub64_comp = has_companion && !per_row_comp_only;
            if sub64_comp && aux.scale_mode == COMP_SCALE_BLOCK2D_INV && (aux.block_k % 16 != 0) {
                can_run_mc_gemm = false;
            } else {
                can_run_mc_gemm = !has_rem_blocks;
            }

            let mut buckets_words: Vec<u32> =
                Vec::with_capacity(swizzled_a_entries.len() * MC_BUCKET_STRIDE_WORDS);
            let mut parsed_swiz: Vec<(&V3PlaneEntry, SwizzledTilePlaneHeader, &[u8])> =
                Vec::with_capacity(swizzled_a_entries.len());
            for e in &swizzled_a_entries {
                let pslice = v3_plane_slice(&planes_h, e)?;
                let shdr = parse_swizzled_tile_plane_header(pslice)?;
                let is_h = (e.plane_flags & PLANE_FLAG_H64) != 0;
                let v = if hip.is_rdna4() {
                    subfmt_act_views_rdna4(shdr.subfmt, e.elem_dtype, comp_k16, sub64_comp)
                } else {
                    ACT_VIEW_IU8
                };
                if is_h {
                    needs_h64 = true;
                    h64_views |= v;
                } else {
                    needs_nat = true;
                    nat_views |= v;
                }
                if sub64_comp {
                    let sub_ok = mc_family_bit_for_bucket(shdr.subfmt, shdr.weight_slice_count, true) != 0
                        && (shdr.subfmt != TILE_SUBFMT_SPARSE_INT4_2OF4
                            || (e.elem_dtype == LSI4_DTYPE_NVFP4 && comp_k16));
                    if !sub_ok {
                        can_run_mc_gemm = false;
                    }
                }
                mc_fam_flags |= mc_family_bit_for_bucket(shdr.subfmt, shdr.weight_slice_count, sub64_comp);
                let cfg4 = (shdr.subfmt as u32)
                    | ((shdr.scale_fmt as u32) << 8)
                    | ((shdr.weight_slice_count as u32) << 16)
                    | ((shdr.aux_stride_64 as u32) << 24);
                let cfg5 = (e.elem_dtype as u32) | (if is_h { 1u32 << 8 } else { 0 });
                let mut bkt = [0u32; MC_BUCKET_STRIDE_WORDS];
                bkt[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                bkt[MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = shdr.weight_slice_offset;
                bkt[MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
                bkt[MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
                bkt[MC_BUCKET_WORD_SUBFMT_CFG] = cfg4;
                bkt[MC_BUCKET_WORD_ELEM_H64_CFG] = cfg5;
                bkt[MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
                buckets_words.extend_from_slice(&bkt);
                if shdr.subfmt > 25 {
                    hip_embed_swiz_ok = false;
                }
                parsed_swiz.push((e, shdr, pslice));
            }
            if h64_csr_flag {
                needs_h64 = true;
                h64_views |= ACT_VIEW_IU8;
            }

            let is_uniform_single = parsed_swiz.len() == 1
                && parsed_swiz[0].1.idx_offset == 0
                && (parsed_swiz[0].1.tile_count as usize) == total_tiles
                && block64_a_entries.is_empty();

            let mut any_t0_tile = parsed_swiz.is_empty();
            if !is_uniform_single && !parsed_swiz.is_empty() {
                let mut tdir = vec![0u32; total_tiles * 2];
                if !block64_a_entries.is_empty() {
                    for e in &block64_a_entries {
                        let pslice = v3_plane_slice(&planes_h, e)?;
                        if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
                            let (count, _, idx_slice, _, _) = unpack_indexed_plane_local(pslice)?;
                            for i in 0..count {
                                let blk_id = read_u32_le(idx_slice, i) as usize;
                                if blk_id < total_b64 {
                                    let r = blk_id / num_b64_col;
                                    let cb = blk_id % num_b64_col;
                                    let tid = (r / 16) * num_b64_col + cb;
                                    if tid < total_tiles {
                                        tdir[tid * 2 + 1] = TILE_DIR_FALLBACK_BLOCK64;
                                    }
                                }
                            }
                        } else {
                            for tid in 0..total_tiles {
                                tdir[tid * 2 + 1] = TILE_DIR_FALLBACK_BLOCK64;
                            }
                        }
                    }
                }
                for (b_idx, &(_e, shdr, pslice)) in parsed_swiz.iter().enumerate() {
                    if shdr.idx_offset == 0 {
                        for t_idx in 0..(shdr.tile_count as usize).min(total_tiles) {
                            tdir[t_idx * 2] = t_idx as u32;
                            tdir[t_idx * 2 + 1] = (b_idx as u32) | ((shdr.subfmt as u32) << 8);
                        }
                    } else {
                        let ioff = shdr.idx_offset as usize;
                        let cnt = shdr.tile_count as usize;
                        if ioff + cnt * 4 > pslice.len() {
                            return Ok(None);
                        }
                        let idx_s = &pslice[ioff..ioff + cnt * 4];
                        for t_idx in 0..cnt {
                            let tid = read_u32_le(idx_s, t_idx) as usize;
                            if tid < total_tiles {
                                tdir[tid * 2] = t_idx as u32;
                                tdir[tid * 2 + 1] = (b_idx as u32) | ((shdr.subfmt as u32) << 8);
                            }
                        }
                    }
                }
                any_t0_tile = (0..total_tiles).any(|tid| ((tdir[tid * 2 + 1] >> 8) & 0xFF) == 0);
                let (tbuf, _) = HipBuffer::upload_raw(&hip.api_arc(), &tdir)?;
                tile_dir_buf = Some(tbuf);
            }
            let gidx_canon_sorted = parsed_swiz
                .iter()
                .any(|&(e, _, _)| (e.plane_flags & PLANE_FLAG_GIDX_CANON_SORTED) != 0);
            let mut gidx_per_g16 = false;
            if !aux.g_idx_ptr.is_null() && can_run_mc_gemm {
                let gb = read_ptr_to_host(
                    aux.g_idx_ptr,
                    aux.g_idx_len_bytes,
                    aux.g_idx_loc,
                    Some(hip),
                    hip_stream,
                )?;
                if gidx_canon_sorted {
                    if let Some((g16, order)) = derive_canon_gidx_g16_and_perm(&gb, k) {
                        let (gb16, _) = HipBuffer::upload_raw(
                            &hip.api_arc(),
                            bytemuck::cast_slice::<u32, u8>(&g16),
                        )?;
                        g_idx_dev_addr = gb16.as_raw_ptr() as usize as u64;
                        g_idx_buf = Some(gb16);
                        gidx_per_g16 = true;
                        perm_k_buf = Some(self.get_or_upload_perm_k(hip, order)?);
                    } else {
                        can_run_mc_gemm = false;
                    }
                } else if gb.len() >= k * 4 {
                    for b16 in 0..(k / 16) {
                        let g0 = read_u32_le(&gb, b16 * 16);
                        if (1..16).any(|j| read_u32_le(&gb, b16 * 16 + j) != g0) {
                            can_run_mc_gemm = false;
                            break;
                        }
                    }
                }
            }
            if !aux.qzeros_ptr.is_null() && aux.zero_dtype != 0 && any_t0_tile {
                can_run_mc_gemm = false;
            }

            let tdir_addr = tile_dir_buf
                .as_ref()
                .map(|b| b.as_raw_ptr() as usize as u64)
                .unwrap_or(0);
            let mc_static_flags: u32 = (if has_companion {
                MC_STATIC_FLAG_HAS_COMPANION
            } else {
                0
            }) | (if csr_flag != 0 {
                MC_STATIC_FLAG_HAS_NAT_CSR
            } else {
                0
            }) | (if h64_csr_flag {
                MC_STATIC_FLAG_HAS_H64_CSR
            } else {
                0
            }) | (if comp_k16 {
                MC_STATIC_FLAG_COMP_K16
            } else {
                0
            }) | (if gidx_per_g16 {
                MC_STATIC_FLAG_G_IDX_PER_G16
            } else {
                0
            });

            let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + buckets_words.len()];
            mc_words[MC_WORD_TILE_DIR_LO] = tdir_addr as u32;
            mc_words[MC_WORD_TILE_DIR_HI] = (tdir_addr >> 32) as u32;
            mc_words[MC_WORD_SCALE_DEV_LO] = scale_dev_addr as u32;
            mc_words[MC_WORD_SCALE_DEV_HI] = (scale_dev_addr >> 32) as u32;
            mc_words[MC_WORD_QZEROS_DEV_LO] = qzeros_dev_addr as u32;
            mc_words[MC_WORD_QZEROS_DEV_HI] = (qzeros_dev_addr >> 32) as u32;
            mc_words[MC_WORD_G_IDX_DEV_LO] = g_idx_dev_addr as u32;
            mc_words[MC_WORD_G_IDX_DEV_HI] = (g_idx_dev_addr >> 32) as u32;
            mc_words[MC_WORD_NAT_CSR_ROW_OFF_LO] = csr_ro_addr as u32;
            mc_words[MC_WORD_NAT_CSR_ROW_OFF_HI] = (csr_ro_addr >> 32) as u32;
            mc_words[MC_WORD_NAT_CSR_COL_IDX_LO] = csr_ck_addr as u32;
            mc_words[MC_WORD_NAT_CSR_COL_IDX_HI] = (csr_ck_addr >> 32) as u32;
            mc_words[MC_WORD_NAT_CSR_VALS_LO] = csr_v_addr as u32;
            mc_words[MC_WORD_NAT_CSR_VALS_HI] = (csr_v_addr >> 32) as u32;
            mc_words[MC_WORD_H64_CSR_ROW_OFF_LO] = h64_csr_ro_addr as u32;
            mc_words[MC_WORD_H64_CSR_ROW_OFF_HI] = (h64_csr_ro_addr >> 32) as u32;
            mc_words[MC_WORD_H64_CSR_COL_IDX_LO] = h64_csr_ck_addr as u32;
            mc_words[MC_WORD_H64_CSR_COL_IDX_HI] = (h64_csr_ck_addr >> 32) as u32;
            mc_words[MC_WORD_H64_CSR_VALS_LO] = h64_csr_v_addr as u32;
            mc_words[MC_WORD_H64_CSR_VALS_HI] = (h64_csr_v_addr >> 32) as u32;
            mc_words[MC_WORD_PLANES_BYTE_LEN] = eff_planes_len as u32;
            mc_words[MC_WORD_COMPANION_DTYPE_CFG] = comp_cfg0;
            mc_words[MC_WORD_GROUP_SIZE_PACKED] = group_size_packed;
            mc_words[MC_WORD_SCALE_COLS] = aux.scale_cols as u32;
            mc_words[MC_WORD_STATIC_FLAGS] = mc_static_flags;
            mc_words[MC_WORD_NUM_BUCKETS] = parsed_swiz.len() as u32;
            mc_words[MC_WORD_NATIVE_DTYPE] = d as u32;
            let act_dt = if Self::should_promote_bfp24(desc, !aux.qzeros_ptr.is_null()) {
                LSI4_DTYPE_F32
            } else {
                LSI4_DTYPE_BF16
            };
            let prec_tier = RuntimeIntPrecisionTier::select(d, act_dt);
            mc_words[MC_WORD_ACT_PRECISION_CFG] = (act_dt as u32) | ((prec_tier as u32) << 8);
            let master_lut_addr = hip.master_lut_dev_addr();
            mc_words[MC_WORD_MASTER_LUT_LO] = master_lut_addr as u32;
            mc_words[MC_WORD_MASTER_LUT_HI] = (master_lut_addr >> 32) as u32;
            mc_words[MC_PLAN_HEADER_WORDS..].copy_from_slice(&buckets_words);

            let eff_is_strict = self.effective_is_strict(desc);
            if can_run_mc_gemm && mc_fam_flags == 0 {
                mc_fam_flags = MC_CALL_FAM_DIRECT;
            }
            fused_gemv_mode = compute_v3_rdna4_fused_gemv_mode(
                hip,
                d,
                eff_is_strict,
                aux,
                m,
                k,
                can_run_mc_gemm,
                needs_h64,
                h64_csr_flag,
                csr_flag != 0,
                has_plane_b,
                has_companion,
                &buckets_words,
            );
            if perm_k_buf.is_some() {
                fused_gemv_mode = None;
            }
            let mbuf = self.upload_plan_slice_from_slab(hip, &mc_words)?;
            mc_plan_buf = Some(mbuf);
        }

        let funnel_b_swiz7_ok = b_entries.len() == 1
            && b_entries[0].encoding == ENC_SWIZZLED_INT8
            && (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
            && v3_plane_slice(&planes_h, b_entries[0])
                .ok()
                .and_then(|s| parse_swizzled_tile_plane_header(s).ok())
                .is_some_and(|sh| {
                    sh.subfmt == TILE_SUBFMT_DENSE_INT8 && sh.idx_offset == 0
                });
        let funnel_b_plane_b_ok = b_entries.len() == 1
            && b_entries[0].encoding == ENC_SPLIT3_BF16
            && (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
            && v3_plane_slice(&planes_h, b_entries[0])
                .ok()
                .is_some_and(is_split3_plane_b);
        let funnel_int8_ok = mc_plan_buf.is_some()
            && !swizzled_a_entries.is_empty()
            && block64_a_entries.is_empty()
            && swizzled_a_entries.iter().all(|e| {
                v3_plane_slice(&planes_h, e)
                    .ok()
                    .and_then(|s| parse_swizzled_tile_plane_header(s).ok())
                    .is_some_and(|sh| matches!(sh.subfmt, 0 | TILE_SUBFMT_DENSE_INT8))
            })
            && (b_entries.is_empty()
                || funnel_b_swiz7_ok
                || funnel_b_plane_b_ok
                || (k % 64 == 0
                    && b_entries.iter().all(|e| {
                        matches!(
                            e.encoding,
                            ENC_PASSTHROUGH | ENC_BF16_CAST | ENC_F16_CAST | ENC_F32_CAST
                        )
                    })));
        let funnel_block64_ok = swizzled_a_entries.is_empty()
            && (k % 64 == 0)
            && block64_a_entries.iter().all(|e| {
                matches!(
                    e.encoding,
                    ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ
                        | ENC_SPLIT3_BF16
                        | ENC_PASSTHROUGH
                        | ENC_BF16_CAST
                        | ENC_F16_CAST
                        | ENC_F32_CAST
                )
            })
            && b_entries.iter().all(|e| e.encoding == ENC_SPLIT3_BF16);
        let is_moe_proj_role = matches!(
            desc.role,
            r if r == TensorRole::MoeExpert3D as u8 || r == TensorRole::MoeRouterGate as u8
        );
        let is_2d3d_proj_role = TensorRole::is_projection_u8(desc.role);
        let can_run_funnel_mc = hip.has_matrix_core_kernels()
            && !is_moe_proj_role
            && (!b_entries.is_empty()
                || (!is_2d3d_proj_role
                    && (desc.role == TensorRole::EmbedOrTiedLmHead as u8
                        || desc.role == TensorRole::GenericNd as u8)))
            && csr_ro_buf.is_none()
            && h64_csr_ro_buf.is_none()
            && aux.qzeros_ptr.is_null()
            && matches!(aux.scale_mode, COMP_SCALE_NONE | COMP_SCALE_PER_ROW)
            && matches!(
                d,
                LSI4_DTYPE_BF16
                    | LSI4_DTYPE_F16
                    | LSI4_DTYPE_F32
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
                    | LSI4_DTYPE_I8
            )
            && (funnel_int8_ok || funnel_block64_ok);
        let funnel_uses_int8_plane_a = funnel_int8_ok;
        let funnel_plane_a_int8_only = funnel_int8_ok;
        let funnel_b_is_plane_b = funnel_int8_ok
            && funnel_b_plane_b_ok
            && matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32);
        let is_strict = self.effective_is_strict(desc);
        let downstream_alpha_f32 =
            if desc.downstream_alpha_f32 > 0.0 && desc.downstream_alpha_f32.is_finite() {
                desc.downstream_alpha_f32
            } else {
                1.0
            };

        let can_run_embed_gpu = (k % 64 == 0)
            && (hsaco_supports_subfmt_20_21(hip)
                || !needs_compat_transcode
                || (desc.flags & DESC_FLAG_STRICT) == 0)
            && (mc_plan_buf.is_some() || swizzled_a_entries.is_empty())
            && hip_embed_swiz_ok
            && block64_a_entries.iter().all(|e| {
                matches!(
                    e.encoding,
                    ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ
                        | ENC_SPLIT3_BF16
                        | ENC_PASSTHROUGH
                        | ENC_BF16_CAST
                        | ENC_F16_CAST
                        | ENC_F32_CAST
                )
            })
            && b_entries.iter().all(|e| e.encoding == ENC_SPLIT3_BF16)
            && (b_entries.is_empty() || swizzled_a_entries.is_empty())
            && (aux.qzeros_ptr.is_null()
                || !swizzled_a_entries.is_empty()
                || !block64_a_entries.is_empty());

        let mc_plan_addr = mc_plan_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let mut plan_desc = [0u32; V3_HIP_PLAN_DESC_WORDS];
        plan_desc[V3_DESC_BLK_DIR_A_PTR_LO] = dir_a_addr as u32;
        plan_desc[V3_DESC_BLK_DIR_A_PTR_HI] = (dir_a_addr >> 32) as u32;
        plan_desc[V3_DESC_BLK_DIR_B_PTR_LO] = dir_b_addr as u32;
        plan_desc[V3_DESC_BLK_DIR_B_PTR_HI] = (dir_b_addr >> 32) as u32;
        plan_desc[V3_DESC_SIGN_MASK_PTR_LO] = sm_addr as u32;
        plan_desc[V3_DESC_SIGN_MASK_PTR_HI] = (sm_addr >> 32) as u32;
        plan_desc[V3_DESC_SCALE_PTR_LO] = scale_dev_addr as u32;
        plan_desc[V3_DESC_SCALE_PTR_HI] = (scale_dev_addr >> 32) as u32;
        plan_desc[V3_DESC_QZEROS_PTR_LO] = qzeros_dev_addr as u32;
        plan_desc[V3_DESC_QZEROS_PTR_HI] = (qzeros_dev_addr >> 32) as u32;
        plan_desc[V3_DESC_G_IDX_PTR_LO] = g_idx_dev_addr as u32;
        plan_desc[V3_DESC_G_IDX_PTR_HI] = (g_idx_dev_addr >> 32) as u32;
        plan_desc[V3_DESC_PLANES_BYTE_LEN] = eff_planes_len as u32;
        plan_desc[V3_DESC_UNI_A_OFF] = uni_a_off;
        plan_desc[V3_DESC_UNI_A_META] = uni_a_meta;
        plan_desc[V3_DESC_UNI_A_STRIDE] = uni_a_stride;
        plan_desc[V3_DESC_UNI_B_OFF] = uni_b_off;
        plan_desc[V3_DESC_UNI_B_META] = uni_b_meta;
        plan_desc[V3_DESC_UNI_B_STRIDE] = uni_b_stride;
        plan_desc[V3_DESC_COMPANION_DTYPE_CFG] = comp_cfg0;
        plan_desc[V3_DESC_GROUP_SIZE_PACKED] = group_size_packed;
        plan_desc[V3_DESC_SCALE_COLS] = aux.scale_cols as u32;
        plan_desc[V3_DESC_STATIC_FLAGS] = static_flags;
        plan_desc[V3_DESC_CSR_FLAG] = csr_flag;
        plan_desc[V3_DESC_CSR_ROW_OFF_PTR_LO] = csr_ro_addr as u32;
        plan_desc[V3_DESC_CSR_ROW_OFF_PTR_HI] = (csr_ro_addr >> 32) as u32;
        plan_desc[V3_DESC_CSR_COL_IDX_PTR_LO] = csr_ck_addr as u32;
        plan_desc[V3_DESC_CSR_COL_IDX_PTR_HI] = (csr_ck_addr >> 32) as u32;
        plan_desc[V3_DESC_CSR_VALS_PTR_LO] = csr_v_addr as u32;
        plan_desc[V3_DESC_CSR_VALS_PTR_HI] = (csr_v_addr >> 32) as u32;
        plan_desc[V3_DESC_MC_PLAN_PTR_LO] = mc_plan_addr as u32;
        plan_desc[V3_DESC_MC_PLAN_PTR_HI] = (mc_plan_addr >> 32) as u32;
        plan_desc[V3_DESC_SIGN_SEED_LO] = eff_sign_seed as u32;
        plan_desc[V3_DESC_SIGN_SEED_HI] = (eff_sign_seed >> 32) as u32;
        let plan_desc_buf = self.upload_plan_slice_from_slab(hip, &plan_desc)?;

        let vram_bytes = resident_planes_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + blk_dir_a_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + blk_dir_b_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + tile_dir_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + mc_plan_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + sign_mask_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + scale_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + qzeros_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + g_idx_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + row_err_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + csr_ro_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + csr_ck_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + csr_v_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + h64_csr_ro_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + h64_csr_ck_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + h64_csr_v_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + plan_desc_buf.byte_len();

        let plan = Arc::new(V3HipPlan {
            resident_planes_buf,
            _blk_dir_a_buf: blk_dir_a_buf,
            _blk_dir_b_buf: blk_dir_b_buf,
            _tile_dir_buf: tile_dir_buf,
            mc_plan_buf,
            sign_mask_buf,
            _scale_buf: scale_buf,
            _qzeros_buf: qzeros_buf,
            _g_idx_buf: g_idx_buf,
            perm_k_buf,
            _mapped_plane_b: None,
            plan_desc_buf,
            row_err_buf,
            all_zero_err,
            has_plane_b,
            any_h64,
            needs_nat,
            needs_h64,
            nat_views,
            h64_views,
            needs_x_h64_f32,
            can_run_mc_gemm,
            mc_fam_flags,
            fused_gemv_mode,
            can_run_funnel_mc,
            funnel_plane_a_int8_only,
            funnel_uses_int8_plane_a,
            funnel_b_is_plane_b,
            is_strict,
            downstream_alpha_f32,
            can_run_embed_gpu,
            csr_ro_buf,
            csr_ck_buf,
            csr_v_buf,
            _h64_csr_ro_buf: h64_csr_ro_buf,
            _h64_csr_ck_buf: h64_csr_ck_buf,
            _h64_csr_v_buf: h64_csr_v_buf,
            emb_bias_buf,
            emb_bias_dtype,
            vram_bytes,
        });

        if allow_cache {
            let mut used = self.resident_bytes.lock().unwrap();
            let mut map = self.v3_hip_cache.lock().unwrap();
            let need = plan.vram_bytes as u64;
            if *used + need <= self.vram_budget_bytes {
                *used += need;
                map.insert(key, Arc::clone(&plan));
            }
        }
        Ok(Some(plan))
    }

    /// Bind a `V3HipPlan` directly in-place from a validated `256`-byte-aligned `PLANE_ID_GPU_EXEC_META`
    /// plane at `base_dev_addr + meta_off` (`0` weight-plane D2H downloads, `0` directory `hipMalloc` calls,
    /// `0` runtime `.sqrt()`).
    ///
    /// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan_inner`.
    /// Calls: `tier_entry_allowed_under_mask`, `swizzled_subfmt_allowed_under_mask`,
    /// `hsaco_supports_subfmt_20_21`, `HipBuffer::non_owning_view`, `visit_dyadic_outliers_in_meta`,
    /// `Lsi4Runtime::upload_plan_slice_from_slab`, `AuxCompanionHost::load`, `subfmt_act_views_rdna4`,
    /// `mc_family_bit_for_bucket`, `Self::should_promote_bfp24`, `RuntimeIntPrecisionTier::select`,
    /// and `read_ptr_to_host`.
    #[allow(clippy::too_many_arguments)]
    fn try_bind_v3_hip_plan_from_exec_meta(
        &self,
        desc: &TensorRuntimeDesc,
        eff_planes_len: usize,
        base_dev_addr: u64,
        resident_planes_buf: Option<Arc<HipBuffer<u8>>>,
        init_entries: &[V3PlaneEntry],
        meta_off: usize,
        meta: &Lsi4GpuExecMeta,
        mslice: &[u8],
        mask: DisabledDtypesMask,
        aux: &ResolvedAux,
        hip: &HipBackend,
        hip_stream: *mut c_void,
        split_b_opt: Option<SplitPlaneBSpec<'_>>,
    ) -> Result<ExecMetaBindOutcome, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        for e in init_entries {
            if !tier_entry_allowed_under_mask(e, d, mask) {
                return Ok(ExecMetaBindOutcome::Disallowed);
            }
            if e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT {
                return Ok(ExecMetaBindOutcome::Disallowed);
            }
            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 {
                return Ok(ExecMetaBindOutcome::UnsupportedFallback);
            }
        }
        let any_h64 = init_entries
            .iter()
            .any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0);
        if any_h64 && (k % 64 != 0) {
            return Ok(ExecMetaBindOutcome::Disallowed);
        }

        let num_b = meta.mc_num_buckets_u32 as usize;
        let b_off = meta.mc_buckets_off_u32 as usize;
        let b_end = b_off.saturating_add(num_b * MC_BUCKET_STRIDE_WORDS * 4);
        if b_end > mslice.len() {
            return Ok(ExecMetaBindOutcome::UnsupportedFallback);
        }
        let mut buckets_words = Vec::with_capacity(num_b * MC_BUCKET_STRIDE_WORDS);
        for wi in 0..(num_b * MC_BUCKET_STRIDE_WORDS) {
            buckets_words.push(read_u32_le(&mslice[b_off..b_end], wi));
        }
        if !hsaco_supports_octave8_22_25(hip)
            && (meta.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS) != 0
        {
            return Ok(ExecMetaBindOutcome::CompatTranscodeNeeded);
        }
        let has_comp_init = !aux.scale_ptr.is_null()
            || !aux.qzeros_ptr.is_null()
            || !aux.g_idx_ptr.is_null();
        let sub64_comp_init = has_comp_init
            && !(aux.scale_mode == COMP_SCALE_PER_ROW && aux.zero_dtype == 0);
        let comp_k16_init = has_comp_init
            && matches!(
                aux.scale_mode,
                COMP_SCALE_PER_BLK16
                    | COMP_SCALE_PER_BLK16_ALT4
                    | COMP_SCALE_PER_BLK16_ALT5
                    | COMP_SCALE_BLOCK2D_INV
                    | COMP_SCALE_GROUP_ROWMAJ
                    | COMP_SCALE_GROUP_KMAJ
            )
            && (if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                aux.block_k
            } else {
                aux.group_size
            }) <= 16;
        for bi in 0..num_b {
            let cfg4 = buckets_words[bi * MC_BUCKET_STRIDE_WORDS + MC_BUCKET_WORD_SUBFMT_CFG];
            let subfmt = (cfg4 & 0xFF) as u8;
            let scale_fmt = ((cfg4 >> 8) & 0xFF) as u8;
            let cfg5 = buckets_words[bi * MC_BUCKET_STRIDE_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG];
            let elem_dtype = (cfg5 & 0xFF) as u8;
            if !swizzled_subfmt_allowed_under_mask(subfmt, elem_dtype, mask) {
                return Ok(ExecMetaBindOutcome::Disallowed);
            }
            let is_octave8 = (22..=25).contains(&subfmt);
            let need_20_21 = !hsaco_supports_subfmt_20_21(hip)
                && (subfmt == TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
                    || subfmt == TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
                    || (scale_fmt == TILE_SCALE_EXP8_16 && !is_octave8));
            let need_octave8 = !hsaco_supports_octave8_22_25(hip) && is_octave8;
            let need_sub64 = sub64_comp_init
                && !hip_supports_sub64_comp_bucket(subfmt, elem_dtype, comp_k16_init);
            if (26..=32).contains(&subfmt) || need_20_21 || need_octave8 || need_sub64 {
                return Ok(ExecMetaBindOutcome::CompatTranscodeNeeded);
            }
        }

        let a_entries: Vec<&V3PlaneEntry> = init_entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    && e.tier_id > 0
                    && e.tier_id < 0x80
            })
            .collect();
        let swizzled_a_entries: Vec<&V3PlaneEntry> = a_entries
            .iter()
            .copied()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
            .collect();
        let block64_a_entries: Vec<&V3PlaneEntry> = a_entries
            .iter()
            .copied()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0)
            .collect();
        let b_entries: Vec<&V3PlaneEntry> = init_entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    && e.tier_id < 0x80
            })
            .collect();

        if !swizzled_a_entries.is_empty() && num_b != swizzled_a_entries.len() {
            return Ok(ExecMetaBindOutcome::UnsupportedFallback);
        }

        let total_b64 = (m * k).div_ceil(64).max(1);
        let pack_meta = |e: &V3PlaneEntry| -> u32 {
            ((e.encoding as u32) & BLK_META_ENC_MASK)
                | (((e.elem_dtype as u32) & BLK_META_DTYPE_MASK) << BLK_META_DTYPE_SHIFT)
                | (if (e.plane_flags & PLANE_FLAG_H64) != 0 {
                    BLK_META_H64_BIT
                } else {
                    0
                })
        };

        let meta_dev_base = base_dev_addr + (meta_off as u64);
        let keep_owner = resident_planes_buf.clone();

        let (dir_a_addr, uni_a_off, uni_a_meta, uni_a_stride) = if meta.blk_dir_a_off_u32 != 0 {
            (
                meta_dev_base + (meta.blk_dir_a_off_u32 as u64),
                0u32,
                BLK_META_ZERO_SENTINEL,
                0u32,
            )
        } else if block64_a_entries.len() == 1
            && swizzled_a_entries.is_empty()
            && (block64_a_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
        {
            let e = block64_a_entries[0];
            (
                0u64,
                e.offset_u32,
                pack_meta(e),
                e.byte_len_u32 / (total_b64 as u32),
            )
        } else {
            (0u64, 0u32, BLK_META_ZERO_SENTINEL, 0u32)
        };

        let has_plane_b = !b_entries.is_empty();
        let (dir_b_addr, uni_b_off, uni_b_meta, uni_b_stride) = if meta.blk_dir_b_off_u32 != 0 {
            (
                meta_dev_base + (meta.blk_dir_b_off_u32 as u64),
                0u32,
                BLK_META_ZERO_SENTINEL,
                0u32,
            )
        } else if b_entries.len() == 1
            && (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
        {
            let e = b_entries[0];
            (
                0u64,
                e.offset_u32,
                pack_meta(e),
                e.byte_len_u32 / (total_b64 as u32),
            )
        } else {
            (0u64, 0u32, BLK_META_ZERO_SENTINEL, 0u32)
        };

        let eff_sign_seed = if desc.sign_seed_u64 != 0 {
            desc.sign_seed_u64
        } else {
            meta.sign_seed_u64
        };
        let (sign_mask_buf, sm_addr) =
            if any_h64 && meta.sign_mask_off_u32 != 0 && meta.sign_mask_bytes_u32 >= 8 {
                let addr = meta_dev_base + (meta.sign_mask_off_u32 as u64);
                let words = (meta.sign_mask_bytes_u32 as usize) / 4;
                (
                    Some(Arc::new(HipBuffer::non_owning_view(
                        &hip.api_arc(),
                        addr as usize as *mut c_void,
                        words,
                        keep_owner.clone(),
                    ))),
                    addr,
                )
            } else {
                (None, 0u64)
            };

        // Materialize 32-lane 4-byte dyadic outlier strips into slab-backed CSR views while pre-3C `.hsaco` is active.
        let sub64_comp_scale = !aux.scale_ptr.is_null()
            && aux.scale_mode != COMP_SCALE_NONE
            && !(aux.scale_mode == COMP_SCALE_PER_ROW && aux.zero_dtype == 0);
        let has_meta_outliers = (meta.meta_flags_u32
            & (LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS | LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS))
            != 0;
        let need_aux_comp_for_row_err = meta.row_err_off_u32 != 0
            && (meta.row_err_count_u32 as usize) >= m
            && (meta.row_err_off_u32 as usize).saturating_add(m * 4) <= mslice.len()
            && (!aux.scale_ptr.is_null()
                || (aux.tensor_scale_secondary - meta.tensor_scale_secondary_f32).abs() != 0.0);
        let aux_comp_opt = if (sub64_comp_scale && has_meta_outliers) || need_aux_comp_for_row_err
        {
            Some(AuxCompanionHost::load(aux, k, Some(hip), hip_stream)?)
        } else {
            None
        };

        let mut csr_ro_buf: Option<HipBuffer<u32>> = None;
        let mut csr_ck_buf: Option<HipBuffer<u32>> = None;
        let mut csr_v_buf: Option<HipBuffer<f32>> = None;
        if has_meta_outliers {
            let mut outliers: Vec<(usize, usize, f32)> = Vec::new();
            visit_dyadic_outliers_in_meta(meta, mslice, |rg, kg, vf, is_nz| {
                if !is_nz && rg < m && kg < k {
                    let eff_vf = if sub64_comp_scale {
                        if let Some(ref aux_comp) = aux_comp_opt {
                            vf * aux_comp.comp_elem_scale_at(rg, kg, m, k)
                        } else {
                            vf
                        }
                    } else {
                        vf
                    };
                    outliers.push((rg, kg, eff_vf as f32));
                }
            })?;
            if !outliers.is_empty() {
                let mut counts = vec![0u32; m];
                for &(rg, _, _) in &outliers {
                    counts[rg] += 1;
                }
                let mut row_off = vec![0u32; m + 1];
                for r in 0..m {
                    row_off[r + 1] = row_off[r] + counts[r];
                }
                let nnz = row_off[m] as usize;
                let mut wpos = row_off[..m].to_vec();
                let mut col_k = vec![0u32; nnz];
                let mut vals = vec![0.0f32; nnz];
                for &(rg, kg, vf) in &outliers {
                    let p = wpos[rg] as usize;
                    wpos[rg] += 1;
                    col_k[p] = kg as u32;
                    vals[p] = vf;
                }
                csr_ro_buf = Some(self.upload_plan_slice_from_slab(hip, &row_off)?);
                csr_ck_buf = Some(self.upload_plan_slice_from_slab(hip, &col_k)?);
                csr_v_buf = Some(self.upload_plan_slice_from_slab(hip, &vals)?);
            }
        }

        let mut all_zero_err = true;
        let row_err_buf = if meta.row_err_off_u32 != 0 && (meta.row_err_count_u32 as usize) >= m {
            let re_off = meta.row_err_off_u32 as usize;
            let re_end = re_off.saturating_add(m * 4);
            if re_end > mslice.len() {
                return Ok(ExecMetaBindOutcome::UnsupportedFallback);
            }
            if aux.scale_ptr.is_null()
                && (aux.tensor_scale_secondary - meta.tensor_scale_secondary_f32).abs() == 0.0
            {
                all_zero_err = (meta.mc_call_flags_u32 & LSI4_EXEC_META_MC_ROW_ERR_NONZERO) == 0;
                let re_addr = meta_dev_base + (meta.row_err_off_u32 as u64);
                Some(HipBuffer::non_owning_view(
                    &hip.api_arc(),
                    re_addr as usize as *mut c_void,
                    m,
                    keep_owner.clone(),
                ))
            } else {
                let base_s2 = (meta.tensor_scale_secondary_f32 as f64).abs().max(1e-38);
                let loaded_aux_comp;
                let aux_comp = match aux_comp_opt.as_ref() {
                    Some(c) => c,
                    None => {
                        loaded_aux_comp = AuxCompanionHost::load(aux, k, Some(hip), hip_stream)?;
                        &loaded_aux_comp
                    }
                };
                let mut row_err_f32 = vec![0.0f32; m];
                for (r, slot) in row_err_f32.iter_mut().enumerate() {
                    let pre_err = read_f32_le(&mslice[re_off..re_end], r).max(0.0) as f64;
                    if pre_err == 0.0 {
                        *slot = 0.0;
                        continue;
                    }
                    let unscaled = if (meta.tensor_scale_secondary_f32 - 1.0).abs() > 0.0
                        && meta.tensor_scale_secondary_f32 != 0.0
                    {
                        pre_err / base_s2
                    } else {
                        pre_err
                    };
                    let max_sc = match aux.scale_mode {
                        COMP_SCALE_NONE => aux.tensor_scale_secondary_f64.abs(),
                        COMP_SCALE_PER_ROW => aux_comp.scale_at(r, 0, m, k).abs(),
                        _ => {
                            let step = if matches!(
                                aux.scale_mode,
                                COMP_SCALE_PER_BLK16
                                    | COMP_SCALE_PER_BLK16_ALT4
                                    | COMP_SCALE_PER_BLK16_ALT5
                            ) {
                                16
                            } else if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                                aux.block_k.max(1)
                            } else {
                                aux.group_size.max(1)
                            };
                            let mut ms = 0.0f64;
                            let mut kg = 0usize;
                            while kg < k {
                                ms = ms.max(aux_comp.scale_at(r, kg, m, k).abs());
                                kg += step;
                            }
                            ms
                        }
                    };
                    let prod = unscaled * max_sc;
                    *slot = if prod == 0.0 {
                        0.0
                    } else {
                        ((prod as f32).max(0.0)).next_up()
                    };
                }
                all_zero_err = row_err_f32.iter().all(|&v| v == 0.0);
                Some(self.upload_plan_slice_from_slab(hip, &row_err_f32)?)
            }
        } else {
            None
        };

        let mut scale_buf = None;
        let scale_dev_addr: u64 = match aux.scale_loc {
            PtrLocation::Null => 0,
            PtrLocation::HipDevice(dp) => dp as usize as u64,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.scale_ptr as *const u8, aux.scale_len_bytes)
                };
                let b = self.upload_plan_slice_from_slab(hip, s)?;
                let addr = b.as_raw_ptr() as usize as u64;
                scale_buf = Some(b);
                addr
            }
        };
        let mut qzeros_buf = None;
        let qzeros_dev_addr: u64 = match aux.qzeros_loc {
            PtrLocation::Null => 0,
            PtrLocation::HipDevice(dp) => dp as usize as u64,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.qzeros_ptr as *const u8, aux.qzeros_len_bytes)
                };
                let b = self.upload_plan_slice_from_slab(hip, s)?;
                let addr = b.as_raw_ptr() as usize as u64;
                qzeros_buf = Some(b);
                addr
            }
        };
        let mut g_idx_buf = None;
        let mut perm_k_buf: Option<Arc<HipBuffer<u32>>> = None;
        let mut g_idx_dev_addr: u64 = match aux.g_idx_loc {
            PtrLocation::Null => 0,
            PtrLocation::HipDevice(dp) => dp as usize as u64,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.g_idx_ptr as *const u8, aux.g_idx_len_bytes)
                };
                let b = self.upload_plan_slice_from_slab(hip, s)?;
                let addr = b.as_raw_ptr() as usize as u64;
                g_idx_buf = Some(b);
                addr
            }
        };

        let mut emb_bias_buf = None;
        let mut emb_bias_dtype = 0u8;
        if aux.bias_ptr.is_null() {
            if let Some(be) = init_entries.iter().find(|e| e.tier_id == PLANE_TIER_BIAS) {
                let blen = be.byte_len_u32 as usize;
                if blen >= dtype_byte_len(be.elem_dtype, m) {
                    let b_addr = base_dev_addr + (be.offset_u32 as u64);
                    emb_bias_buf = Some(HipBuffer::non_owning_view(
                        &hip.api_arc(),
                        b_addr as usize as *mut c_void,
                        blen,
                        keep_owner.clone(),
                    ));
                    emb_bias_dtype = be.elem_dtype;
                }
            }
        }

        let has_companion = scale_dev_addr != 0 || qzeros_dev_addr != 0 || g_idx_dev_addr != 0;
        let static_flags: u32 = (if has_plane_b {
            V3_STATIC_FLAG_HAS_PLANE_B
        } else {
            0
        }) | (if has_companion {
            V3_STATIC_FLAG_HAS_COMPANION
        } else {
            0
        }) | (if any_h64 {
            V3_STATIC_FLAG_ANY_H64
        } else {
            0
        });

        let csr_ro_addr = csr_ro_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let csr_ck_addr = csr_ck_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let csr_v_addr = csr_v_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let csr_flag: u32 = if csr_ro_addr != 0 && csr_ck_addr != 0 && csr_v_addr != 0 {
            1
        } else {
            0
        };
        let comp_cfg0: u32 = (aux.scale_dtype as u32)
            | ((aux.zero_dtype as u32) << 8)
            | ((aux.scale_mode & 0xFF) << 16)
            | (if aux.gptq_v1_plus_one { 1u32 << 24 } else { 0 });
        let group_size_packed: u32 = if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
            ((aux.block_k & 0xFFFF) | ((aux.block_n & 0xFFFF) << 16)) as u32
        } else {
            (aux.group_size & 0xFFFF) as u32
        };

        let can_build_mc = m >= 1
            && k >= 1
            && (hsaco_supports_subfmt_20_21(hip)
                || (m >= 16 && m % 16 == 0 && k >= 64 && k % 64 == 0))
            && (num_b > 0
                || (swizzled_a_entries.is_empty()
                    && block64_a_entries.is_empty()
                    && b_entries.is_empty()));
        if !can_build_mc && !swizzled_a_entries.is_empty() {
            return Ok(ExecMetaBindOutcome::Disallowed);
        }

        let mut mc_plan_buf: Option<HipBuffer<u32>> = None;
        let mut needs_nat = (meta.mc_call_flags_u32 & LSI4_EXEC_META_MC_NEEDS_NAT) != 0;
        let mut needs_h64 = (meta.mc_call_flags_u32 & LSI4_EXEC_META_MC_NEEDS_H64) != 0;
        let mut nat_views: u8 = 0;
        let mut h64_views: u8 = 0;
        let needs_x_h64_f32 = (meta.mc_call_flags_u32 & LSI4_EXEC_META_MC_NEEDS_X_H64_F32) != 0;
        let mut can_run_mc_gemm = false;
        let mut mc_fam_flags: u32 = 0;
        let mut fused_gemv_mode: Option<u8> = None;

        if can_build_mc {
            let has_rem_blocks =
                (meta.mc_call_flags_u32 & LSI4_EXEC_META_MC_ALL_SWIZZLED) == 0 || has_plane_b;
            let comp_k16 = has_companion
                && matches!(
                    aux.scale_mode,
                    COMP_SCALE_PER_BLK16
                        | COMP_SCALE_PER_BLK16_ALT4
                        | COMP_SCALE_PER_BLK16_ALT5
                        | COMP_SCALE_BLOCK2D_INV
                        | COMP_SCALE_GROUP_ROWMAJ
                        | COMP_SCALE_GROUP_KMAJ
                )
                && (if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                    aux.block_k
                } else {
                    aux.group_size
                }) <= 16;
            let per_row_comp_only =
                has_companion && aux.scale_mode == COMP_SCALE_PER_ROW && aux.zero_dtype == 0;
            let sub64_comp = has_companion && !per_row_comp_only;
            if sub64_comp && aux.scale_mode == COMP_SCALE_BLOCK2D_INV && (aux.block_k % 16 != 0) {
                can_run_mc_gemm = false;
            } else {
                can_run_mc_gemm = !has_rem_blocks;
            }

            for bi in 0..num_b {
                let cfg4 = buckets_words[bi * MC_BUCKET_STRIDE_WORDS + MC_BUCKET_WORD_SUBFMT_CFG];
                let subfmt = (cfg4 & 0xFF) as u8;
                let weight_slice_count = ((cfg4 >> 16) & 0xFF) as u8;
                let cfg5 = buckets_words[bi * MC_BUCKET_STRIDE_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG];
                let elem_dtype = (cfg5 & 0xFF) as u8;
                let is_h = (cfg5 & 0x100) != 0;
                let v = if hip.is_rdna4() {
                    subfmt_act_views_rdna4(subfmt, elem_dtype, comp_k16, sub64_comp)
                } else {
                    ACT_VIEW_IU8
                };
                if is_h {
                    needs_h64 = true;
                    h64_views |= v;
                } else {
                    needs_nat = true;
                    nat_views |= v;
                }
                if sub64_comp {
                    let sub_ok = mc_family_bit_for_bucket(subfmt, weight_slice_count, true) != 0
                        && (subfmt != TILE_SUBFMT_SPARSE_INT4_2OF4
                            || (elem_dtype == LSI4_DTYPE_NVFP4 && comp_k16));
                    if !sub_ok {
                        can_run_mc_gemm = false;
                    }
                }
                mc_fam_flags |= mc_family_bit_for_bucket(subfmt, weight_slice_count, sub64_comp);
            }
            let gidx_canon_sorted = swizzled_a_entries
                .iter()
                .any(|e| (e.plane_flags & PLANE_FLAG_GIDX_CANON_SORTED) != 0);
            let mut gidx_per_g16 = false;
            if !aux.g_idx_ptr.is_null() && can_run_mc_gemm {
                let gb = read_ptr_to_host(
                    aux.g_idx_ptr,
                    aux.g_idx_len_bytes,
                    aux.g_idx_loc,
                    Some(hip),
                    hip_stream,
                )?;
                if gidx_canon_sorted {
                    if let Some((g16, order)) = derive_canon_gidx_g16_and_perm(&gb, k) {
                        let gb16 = self.upload_plan_slice_from_slab(
                            hip,
                            bytemuck::cast_slice::<u32, u8>(&g16),
                        )?;
                        g_idx_dev_addr = gb16.as_raw_ptr() as usize as u64;
                        g_idx_buf = Some(gb16);
                        gidx_per_g16 = true;
                        perm_k_buf = Some(self.get_or_upload_perm_k(hip, order)?);
                    } else {
                        can_run_mc_gemm = false;
                    }
                } else if gb.len() >= k * 4 {
                    for b16 in 0..(k / 16) {
                        let g0 = read_u32_le(&gb, b16 * 16);
                        if (1..16).any(|j| read_u32_le(&gb, b16 * 16 + j) != g0) {
                            can_run_mc_gemm = false;
                            break;
                        }
                    }
                }
            }
            let any_t0_tile = (meta.mc_call_flags_u32 & LSI4_EXEC_META_MC_ANY_ZERO_TILE) != 0;
            if !aux.qzeros_ptr.is_null() && aux.zero_dtype != 0 && any_t0_tile {
                can_run_mc_gemm = false;
            }

            let uniform_pa_single = num_b == 1
                && swizzled_a_entries.len() == 1
                && (swizzled_a_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
                && block64_a_entries.is_empty()
                && !any_t0_tile
                && buckets_words
                    .get(MC_BUCKET_WORD_TILE_COUNT)
                    .copied()
                    .unwrap_or(0)
                    == (m.div_ceil(16) * k.div_ceil(64)) as u32;
            let tdir_addr = if meta.tile_dir_off_u32 != 0 && !uniform_pa_single {
                meta_dev_base + (meta.tile_dir_off_u32 as u64)
            } else {
                0u64
            };
            let mc_static_flags: u32 = (if has_companion {
                MC_STATIC_FLAG_HAS_COMPANION
            } else {
                0
            }) | (if csr_flag != 0 {
                MC_STATIC_FLAG_HAS_NAT_CSR
            } else {
                0
            }) | (if comp_k16 {
                MC_STATIC_FLAG_COMP_K16
            } else {
                0
            }) | (if gidx_per_g16 {
                MC_STATIC_FLAG_G_IDX_PER_G16
            } else {
                0
            });

            let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + buckets_words.len()];
            mc_words[MC_WORD_TILE_DIR_LO] = tdir_addr as u32;
            mc_words[MC_WORD_TILE_DIR_HI] = (tdir_addr >> 32) as u32;
            mc_words[MC_WORD_SCALE_DEV_LO] = scale_dev_addr as u32;
            mc_words[MC_WORD_SCALE_DEV_HI] = (scale_dev_addr >> 32) as u32;
            mc_words[MC_WORD_QZEROS_DEV_LO] = qzeros_dev_addr as u32;
            mc_words[MC_WORD_QZEROS_DEV_HI] = (qzeros_dev_addr >> 32) as u32;
            mc_words[MC_WORD_G_IDX_DEV_LO] = g_idx_dev_addr as u32;
            mc_words[MC_WORD_G_IDX_DEV_HI] = (g_idx_dev_addr >> 32) as u32;
            mc_words[MC_WORD_NAT_CSR_ROW_OFF_LO] = csr_ro_addr as u32;
            mc_words[MC_WORD_NAT_CSR_ROW_OFF_HI] = (csr_ro_addr >> 32) as u32;
            mc_words[MC_WORD_NAT_CSR_COL_IDX_LO] = csr_ck_addr as u32;
            mc_words[MC_WORD_NAT_CSR_COL_IDX_HI] = (csr_ck_addr >> 32) as u32;
            mc_words[MC_WORD_NAT_CSR_VALS_LO] = csr_v_addr as u32;
            mc_words[MC_WORD_NAT_CSR_VALS_HI] = (csr_v_addr >> 32) as u32;
            mc_words[MC_WORD_PLANES_BYTE_LEN] = eff_planes_len as u32;
            mc_words[MC_WORD_COMPANION_DTYPE_CFG] = comp_cfg0;
            mc_words[MC_WORD_GROUP_SIZE_PACKED] = group_size_packed;
            mc_words[MC_WORD_SCALE_COLS] = aux.scale_cols as u32;
            mc_words[MC_WORD_STATIC_FLAGS] = mc_static_flags;
            mc_words[MC_WORD_NUM_BUCKETS] = num_b as u32;
            mc_words[MC_WORD_NATIVE_DTYPE] = d as u32;
            let act_dt = if Self::should_promote_bfp24(desc, !aux.qzeros_ptr.is_null()) {
                LSI4_DTYPE_F32
            } else {
                meta.act_dtype_u8.max(LSI4_DTYPE_BF16)
            };
            let prec_tier = RuntimeIntPrecisionTier::select(d, act_dt);
            mc_words[MC_WORD_ACT_PRECISION_CFG] = (act_dt as u32) | ((prec_tier as u32) << 8);
            let master_lut_addr = hip.master_lut_dev_addr();
            mc_words[MC_WORD_MASTER_LUT_LO] = master_lut_addr as u32;
            mc_words[MC_WORD_MASTER_LUT_HI] = (master_lut_addr >> 32) as u32;
            mc_words[MC_PLAN_HEADER_WORDS..].copy_from_slice(&buckets_words);

            let eff_is_strict = self.effective_is_strict(desc);
            if can_run_mc_gemm && mc_fam_flags == 0 {
                mc_fam_flags = MC_CALL_FAM_DIRECT;
            }
            fused_gemv_mode = compute_v3_rdna4_fused_gemv_mode(
                hip,
                d,
                eff_is_strict,
                aux,
                m,
                k,
                can_run_mc_gemm,
                needs_h64,
                needs_x_h64_f32,
                csr_flag != 0,
                has_plane_b,
                has_companion,
                &buckets_words,
            );
            if perm_k_buf.is_some() {
                fused_gemv_mode = None;
            }
            mc_plan_buf = Some(self.upload_plan_slice_from_slab(hip, &mc_words)?);
        }

        let funnel_b_swiz7_ok = b_entries.len() == 1
            && b_entries[0].encoding == ENC_SWIZZLED_INT8
            && (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
            && meta.blk_dir_b_off_u32 == 0;
        let funnel_b_plane_b_ok = b_entries.len() == 1
            && b_entries[0].encoding == ENC_SPLIT3_BF16
            && (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
            && meta.blk_dir_b_off_u32 == 0
            && (b_entries[0].byte_len_u32 as usize) >= 16
            && match split_b_opt.as_ref() {
                Some(sb) => {
                    let e_off = b_entries[0].offset_u32 as usize;
                    e_off >= sb.base_off
                        && (e_off - sb.base_off) + 16 <= sb.host_slice.len()
                        && is_split3_plane_b(&sb.host_slice[e_off - sb.base_off..])
                }
                None => true,
            };
        let funnel_int8_ok = mc_plan_buf.is_some()
            && !swizzled_a_entries.is_empty()
            && block64_a_entries.is_empty()
            && (0..num_b).all(|bi| {
                let sf = (buckets_words[bi * MC_BUCKET_STRIDE_WORDS + MC_BUCKET_WORD_SUBFMT_CFG]
                    & 0xFF) as u8;
                matches!(sf, 0 | TILE_SUBFMT_DENSE_INT8)
            })
            && (b_entries.is_empty()
                || funnel_b_swiz7_ok
                || funnel_b_plane_b_ok
                || (k % 64 == 0
                    && b_entries.iter().all(|e| {
                        matches!(
                            e.encoding,
                            ENC_PASSTHROUGH | ENC_BF16_CAST | ENC_F16_CAST | ENC_F32_CAST
                        )
                    })));
        let funnel_block64_ok = swizzled_a_entries.is_empty()
            && (k % 64 == 0)
            && block64_a_entries.iter().all(|e| {
                matches!(
                    e.encoding,
                    ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ
                        | ENC_SPLIT3_BF16
                        | ENC_PASSTHROUGH
                        | ENC_BF16_CAST
                        | ENC_F16_CAST
                        | ENC_F32_CAST
                )
            })
            && b_entries.iter().all(|e| e.encoding == ENC_SPLIT3_BF16);
        let is_moe_proj_role = matches!(
            desc.role,
            r if r == TensorRole::MoeExpert3D as u8 || r == TensorRole::MoeRouterGate as u8
        );
        let is_2d3d_proj_role = TensorRole::is_projection_u8(desc.role);
        let can_run_funnel_mc = hip.has_matrix_core_kernels()
            && !is_moe_proj_role
            && (!b_entries.is_empty()
                || (!is_2d3d_proj_role
                    && (desc.role == TensorRole::EmbedOrTiedLmHead as u8
                        || desc.role == TensorRole::GenericNd as u8)))
            && csr_ro_buf.is_none()
            && aux.qzeros_ptr.is_null()
            && matches!(aux.scale_mode, COMP_SCALE_NONE | COMP_SCALE_PER_ROW)
            && matches!(
                d,
                LSI4_DTYPE_BF16
                    | LSI4_DTYPE_F16
                    | LSI4_DTYPE_F32
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
                    | LSI4_DTYPE_I8
            )
            && (funnel_int8_ok || funnel_block64_ok);
        let funnel_uses_int8_plane_a = funnel_int8_ok;
        let funnel_plane_a_int8_only = funnel_int8_ok;
        let funnel_b_is_plane_b = funnel_int8_ok
            && funnel_b_plane_b_ok
            && matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32);
        let is_strict = self.effective_is_strict(desc);
        let downstream_alpha_f32 =
            if desc.downstream_alpha_f32 > 0.0 && desc.downstream_alpha_f32.is_finite() {
                desc.downstream_alpha_f32
            } else if meta.downstream_alpha_f32 > 0.0 && meta.downstream_alpha_f32.is_finite() {
                meta.downstream_alpha_f32
            } else {
                1.0
            };

        let can_run_embed_gpu = (k % 64 == 0)
            && (mc_plan_buf.is_some() || swizzled_a_entries.is_empty())
            && (0..num_b).all(|bi| {
                ((buckets_words[bi * MC_BUCKET_STRIDE_WORDS + MC_BUCKET_WORD_SUBFMT_CFG] & 0xFF)
                    as u8)
                    <= 25
            })
            && block64_a_entries.iter().all(|e| {
                matches!(
                    e.encoding,
                    ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ
                        | ENC_SPLIT3_BF16
                        | ENC_PASSTHROUGH
                        | ENC_BF16_CAST
                        | ENC_F16_CAST
                        | ENC_F32_CAST
                )
            })
            && b_entries.iter().all(|e| e.encoding == ENC_SPLIT3_BF16)
            && (b_entries.is_empty() || swizzled_a_entries.is_empty())
            && (aux.qzeros_ptr.is_null()
                || !swizzled_a_entries.is_empty()
                || !block64_a_entries.is_empty());

        let mc_plan_addr = mc_plan_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);
        let mut plan_desc = [0u32; V3_HIP_PLAN_DESC_WORDS];
        plan_desc[V3_DESC_BLK_DIR_A_PTR_LO] = dir_a_addr as u32;
        plan_desc[V3_DESC_BLK_DIR_A_PTR_HI] = (dir_a_addr >> 32) as u32;
        plan_desc[V3_DESC_BLK_DIR_B_PTR_LO] = dir_b_addr as u32;
        plan_desc[V3_DESC_BLK_DIR_B_PTR_HI] = (dir_b_addr >> 32) as u32;
        plan_desc[V3_DESC_SIGN_MASK_PTR_LO] = sm_addr as u32;
        plan_desc[V3_DESC_SIGN_MASK_PTR_HI] = (sm_addr >> 32) as u32;
        plan_desc[V3_DESC_SCALE_PTR_LO] = scale_dev_addr as u32;
        plan_desc[V3_DESC_SCALE_PTR_HI] = (scale_dev_addr >> 32) as u32;
        plan_desc[V3_DESC_QZEROS_PTR_LO] = qzeros_dev_addr as u32;
        plan_desc[V3_DESC_QZEROS_PTR_HI] = (qzeros_dev_addr >> 32) as u32;
        plan_desc[V3_DESC_G_IDX_PTR_LO] = g_idx_dev_addr as u32;
        plan_desc[V3_DESC_G_IDX_PTR_HI] = (g_idx_dev_addr >> 32) as u32;
        plan_desc[V3_DESC_PLANES_BYTE_LEN] = eff_planes_len as u32;
        plan_desc[V3_DESC_UNI_A_OFF] = uni_a_off;
        plan_desc[V3_DESC_UNI_A_META] = uni_a_meta;
        plan_desc[V3_DESC_UNI_A_STRIDE] = uni_a_stride;
        plan_desc[V3_DESC_UNI_B_OFF] = uni_b_off;
        plan_desc[V3_DESC_UNI_B_META] = uni_b_meta;
        plan_desc[V3_DESC_UNI_B_STRIDE] = uni_b_stride;
        plan_desc[V3_DESC_COMPANION_DTYPE_CFG] = comp_cfg0;
        plan_desc[V3_DESC_GROUP_SIZE_PACKED] = group_size_packed;
        plan_desc[V3_DESC_SCALE_COLS] = aux.scale_cols as u32;
        plan_desc[V3_DESC_STATIC_FLAGS] = static_flags;
        plan_desc[V3_DESC_CSR_FLAG] = csr_flag;
        plan_desc[V3_DESC_CSR_ROW_OFF_PTR_LO] = csr_ro_addr as u32;
        plan_desc[V3_DESC_CSR_ROW_OFF_PTR_HI] = (csr_ro_addr >> 32) as u32;
        plan_desc[V3_DESC_CSR_COL_IDX_PTR_LO] = csr_ck_addr as u32;
        plan_desc[V3_DESC_CSR_COL_IDX_PTR_HI] = (csr_ck_addr >> 32) as u32;
        plan_desc[V3_DESC_CSR_VALS_PTR_LO] = csr_v_addr as u32;
        plan_desc[V3_DESC_CSR_VALS_PTR_HI] = (csr_v_addr >> 32) as u32;
        plan_desc[V3_DESC_MC_PLAN_PTR_LO] = mc_plan_addr as u32;
        plan_desc[V3_DESC_MC_PLAN_PTR_HI] = (mc_plan_addr >> 32) as u32;
        plan_desc[V3_DESC_SIGN_SEED_LO] = eff_sign_seed as u32;
        plan_desc[V3_DESC_SIGN_SEED_HI] = (eff_sign_seed >> 32) as u32;
        let mapped_plane_b = if let Some(sb) = split_b_opt {
            let mb_addr = sb.mapped_buf.dev_ptr() as usize as u64;
            plan_desc[V3_DESC_PLANE_B_PTR_LO] = mb_addr as u32;
            plan_desc[V3_DESC_PLANE_B_PTR_HI] = (mb_addr >> 32) as u32;
            plan_desc[V3_DESC_PLANE_B_BYTE_LEN] = sb.byte_len as u32;
            plan_desc[V3_DESC_PLANE_B_BASE_OFF] = sb.base_off as u32;
            Some(sb.mapped_buf)
        } else {
            None
        };
        let plan_desc_buf = self.upload_plan_slice_from_slab(hip, &plan_desc)?;

        let vram_bytes = resident_planes_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + mc_plan_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + scale_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + qzeros_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + g_idx_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + csr_ro_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + csr_ck_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + csr_v_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + plan_desc_buf.byte_len();

        self.telemetry_exec_meta_in_place_binds
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        Ok(ExecMetaBindOutcome::Bound(Arc::new(V3HipPlan {
            resident_planes_buf,
            _blk_dir_a_buf: None,
            _blk_dir_b_buf: None,
            _tile_dir_buf: None,
            mc_plan_buf,
            sign_mask_buf,
            _scale_buf: scale_buf,
            _qzeros_buf: qzeros_buf,
            _g_idx_buf: g_idx_buf,
            perm_k_buf,
            _mapped_plane_b: mapped_plane_b,
            plan_desc_buf,
            row_err_buf,
            all_zero_err,
            has_plane_b,
            any_h64,
            needs_nat,
            needs_h64,
            nat_views,
            h64_views,
            needs_x_h64_f32,
            can_run_mc_gemm,
            mc_fam_flags,
            fused_gemv_mode,
            can_run_funnel_mc,
            funnel_plane_a_int8_only,
            funnel_uses_int8_plane_a,
            funnel_b_is_plane_b,
            is_strict,
            downstream_alpha_f32,
            can_run_embed_gpu,
            csr_ro_buf,
            csr_ck_buf,
            csr_v_buf,
            _h64_csr_ro_buf: None,
            _h64_csr_ck_buf: None,
            _h64_csr_v_buf: None,
            emb_bias_buf,
            emb_bias_dtype,
            vram_bytes,
        })))
    }

    /// Decode an offline `PLANE_FLAG_GIDX_CANON_SORTED` `GPTQ` `U4_PACKED` weight payload back to
    /// original `.g_idx` column order once at HIP plan-bind time so `try_get_or_build_raw_mc_hip_plan`
    /// builds the exact `1`-cycle `V_DOT` (`mode 6`) resident pre-swizzle (`0` runtime `perm_k`
    /// scatter or `u128` decode fallback).
    ///
    /// Mathematical exactness: Restores the inverse of `(g_idx[col], col)` canonical sorting via
    /// `decode_bitlock_v3_with_dtype(DtypeCode::U4, ...)` and `derive_canon_gidx_g16_and_perm`,
    /// producing exact row-major `[m, k / 2]` `U4_PACKED` bytes (`gptq_k_major = false`).
    ///
    /// Used by: `create_linear_plan` and `try_exec_matrix_core_hip`.
    /// Calls: `read_ptr_to_host`, `parse_v3_payload_directory_slice`,
    /// `decode_bitlock_v3_with_dtype`, and `derive_canon_gidx_g16_and_perm`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_unpack_canon_sorted_u4_for_hip(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<Option<Vec<u8>>, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        if desc.native_dtype != LSI4_DTYPE_U4_PACKED
            || (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0
            || aux.g_idx_ptr.is_null()
            || aux.g_idx_len_bytes < k * 4
            || m == 0
            || k < 64
            || (k % 64) != 0
            || planes_ptr.is_null()
            || planes_len == 0
        {
            return Ok(None);
        }
        let planes_h = read_ptr_to_host(planes_ptr, planes_len, planes_loc, Some(hip), hip_stream)?;
        let Ok((_hdr, entries)) = parse_v3_payload_directory_slice(&planes_h) else {
            return Ok(None);
        };
        let has_canon_sorted = entries.iter().any(|e| {
            e.tier_id > 0
                && e.tier_id < 0x80
                && (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                && (e.plane_flags & PLANE_FLAG_GIDX_CANON_SORTED) != 0
        });
        if !has_canon_sorted {
            return Ok(None);
        }
        let mut sorted_u4 = Vec::new();
        crate::codec::cascade_selector::decode_bitlock_v3_with_dtype(
            crate::common::dtypes::DtypeCode::U4,
            m * k,
            desc.sign_seed_u64,
            &planes_h,
            &mut sorted_u4,
        )?;
        let row_bytes_u4 = k / 2;
        if sorted_u4.len() < m * row_bytes_u4 {
            return Ok(None);
        }
        let gb = read_ptr_to_host(
            aux.g_idx_ptr,
            k * 4,
            aux.g_idx_loc,
            Some(hip),
            hip_stream,
        )?;
        let Some((_g16, order)) = derive_canon_gidx_g16_and_perm(&gb, k) else {
            return Ok(None);
        };
        let mut orig_u4 = vec![0u8; m * row_bytes_u4];
        for r in 0..m {
            let src_row = &sorted_u4[r * row_bytes_u4..(r + 1) * row_bytes_u4];
            let dst_row = &mut orig_u4[r * row_bytes_u4..(r + 1) * row_bytes_u4];
            for (new_c, &orig_c_u32) in order.iter().enumerate() {
                let orig_c = orig_c_u32 as usize;
                let nib = (src_row[new_c >> 1] >> ((new_c & 1) * 4)) & 0xF;
                dst_row[orig_c >> 1] |= nib << ((orig_c & 1) * 4);
            }
        }
        Ok(Some(orig_u4))
    }

    /// Look up or build a cached device-resident `RawMcHipPlan` for raw quantized passthrough weights
    /// (`NVFP4`, `GPTQ`, `AWQ`, `INT8`, `FP8` with `K % 16 == 0`).
    ///
    /// Mathematical exactness: When `GPTQ`/`AWQ` 4-bit weights carry `BF16` or `F16` group scales,
    /// decomposes `(w - izp) * sig_sc * 2^(e_sc - e_base)` in exact `i64` arithmetic across canonical
    /// `0..K` column order into 3-limb (`subfmt 13`) or 4-limb (`subfmt 17`) `INT8` Matrix-Core tiles
    /// (`perm_k_buf = None`), falling back to sorted `g_idx` permutation or direct raw Matrix-Core mode
    /// when outside dyadic prepack bounds.
    ///
    /// Used by: `create_linear_plan` and `try_exec_matrix_core_hip`.
    /// Calls: `effective_mask_for_desc`, `fast_sample_hash64`, `read_ptr_to_host`,
    /// `pack_weight_slice_wmma_int8_dense_tile`, `pack_f32_16_scales`, `Self::should_promote_bfp24`,
    /// `RuntimeIntPrecisionTier::select`, and `HipBuffer::upload_raw`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_get_or_build_raw_mc_hip_plan(
        &self,
        desc: &TensorRuntimeDesc,
        raw_ptr: *const c_void,
        raw_len: usize,
        raw_loc: PtrLocation,
        aux: &ResolvedAux,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<Option<Arc<RawMcHipPlan>>, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        if m == 0
            || k < 16
            || (k % 16) != 0
            || desc.num_experts > 1
            || desc.transform_kind != 0
            || !hip.has_matrix_core_kernels()
        {
            return Ok(None);
        }
        let is_quant_raw = matches!(
            d,
            LSI4_DTYPE_F8_E4M3
                | LSI4_DTYPE_I8
                | LSI4_DTYPE_U8
                | LSI4_DTYPE_I4_PACKED
                | LSI4_DTYPE_NVFP4
                | LSI4_DTYPE_U4_PACKED
        ) || (matches!(d, LSI4_DTYPE_I32 | LSI4_DTYPE_U32) && aux.gptq_k_major);
        if !is_quant_raw {
            return Ok(None);
        }
        if aux.scale_mode == COMP_SCALE_BLOCK2D_INV && (aux.block_k % 16 != 0) {
            return Ok(None);
        }
        if matches!(raw_loc, PtrLocation::Host)
            && (raw_len as u64) > (self.vram_budget_bytes / 2)
        {
            return Ok(None);
        }

        let allow_cache = (self.opts.flags & 1) != 0;
        let sample_hash = match raw_loc {
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                fast_sample_hash64(s) ^ ((desc.flags as u64) << 40)
            }
            PtrLocation::HipDevice(dp) => {
                (dp as usize as u64).rotate_left(17)
                    ^ ((desc.flags as u64) << 40)
                    ^ (m as u64).wrapping_mul(0x9e37_79b9)
                    ^ (k as u64)
            }
            PtrLocation::Null => return Ok(None),
        };
        let mask = self.effective_mask_for_desc(desc);
        let key = RawMcPlanKey {
            raw_ptr: raw_ptr as usize,
            raw_len,
            sample_hash,
            m_rows: desc.m_rows,
            k_cols: desc.k_cols,
            native_dtype: d,
            disabled_mask: mask.0,
            scale_ptr: aux.scale_ptr as usize,
            qzeros_ptr: aux.qzeros_ptr as usize,
            g_idx_ptr: aux.g_idx_ptr as usize,
            scale_dtype: aux.scale_dtype,
            zero_dtype: aux.zero_dtype,
            scale_mode: aux.scale_mode,
            group_size: aux.group_size,
            scale_cols: aux.scale_cols,
            block_n: aux.block_n,
            block_k: aux.block_k,
            gptq_k_major: aux.gptq_k_major,
            gptq_v1_plus_one: aux.gptq_v1_plus_one,
        };
        if allow_cache {
            if let Some(hit) = self.raw_mc_cache.lock().unwrap().get(&key).cloned() {
                return Ok(Some(hit));
            }
        }

        let mut perm_k_buf: Option<Arc<HipBuffer<u32>>> = None;
        let mut sorted_g16_buf: Option<HipBuffer<u32>> = None;
        let mut resident_w_buf: Option<HipBuffer<u8>> = None;
        let mut g_idx_buf: Option<HipBuffer<u8>> = None;
        let mut eff_gptq_k_major = aux.gptq_k_major;
        let mut g_idx_per_g16 = false;

        let per_row_only = !aux.scale_ptr.is_null()
            && aux.scale_mode == COMP_SCALE_PER_ROW
            && aux.zero_dtype == 0
            && aux.qzeros_ptr.is_null()
            && aux.g_idx_ptr.is_null();
        let want_dyadic_prepack = !hsaco_supports_octave8_22_25(hip)
            && mask.allows_int8()
            && !aux.scale_ptr.is_null()
            && !per_row_only
            && matches!(
                d,
                LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_I32 | LSI4_DTYPE_U32
            )
            && matches!(aux.scale_dtype, LSI4_DTYPE_F16 | LSI4_DTYPE_BF16)
            && matches!(
                aux.scale_mode,
                COMP_SCALE_PER_BLK16
                    | COMP_SCALE_PER_BLK16_ALT4
                    | COMP_SCALE_PER_BLK16_ALT5
                    | COMP_SCALE_GROUP_ROWMAJ
                    | COMP_SCALE_GROUP_KMAJ
            );
        let is_strict = self.effective_is_strict(desc);
        let can_fused_raw_per_col_gidx = !is_strict
            && !Self::is_test_mc_split_k_override_active()
            && !want_dyadic_prepack
            && hip.has_rdna4_fused_gemv()
            && !aux.g_idx_ptr.is_null()
            && !aux.scale_ptr.is_null()
            && matches!(
                d,
                LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_I32 | LSI4_DTYPE_U32
            )
            && matches!(aux.scale_dtype, LSI4_DTYPE_F16 | LSI4_DTYPE_BF16)
            && matches!(
                aux.zero_dtype,
                0 | LSI4_DTYPE_U4_PACKED
                    | LSI4_DTYPE_I4_PACKED
                    | LSI4_DTYPE_I32
                    | LSI4_DTYPE_U32
            )
            && matches!(
                aux.scale_mode,
                COMP_SCALE_GROUP_ROWMAJ | COMP_SCALE_GROUP_KMAJ
            );

        // Inspect `.g_idx` at plan-build time: if monotone canonical `col / group_size` (`0..K`),
        // route `group_size >= 64` (`% 64 == 0`) to fast `subfmt 14` `mode 4` (`iu4` pre-swizzle)
        // and omit redundant `g_idx` uploads; if scrambled `desc_act`, route to exact `mode 6` `IS_GPTQ_GIDX`.
        let mut gs_canon = aux.group_size.max(1);
        let mut is_canon_gidx = aux.g_idx_ptr.is_null();
        let mut need_col_sort = false;
        let mut g_idx_host: Vec<u32> = Vec::new();
        if !aux.g_idx_ptr.is_null() {
            if aux.g_idx_len_bytes < k * 4 {
                return Ok(None);
            }
            let gb = read_ptr_to_host(
                aux.g_idx_ptr,
                k * 4,
                aux.g_idx_loc,
                Some(hip),
                hip_stream,
            )?;
            if gb.len() < k * 4 {
                return Ok(None);
            }
            g_idx_host = (0..k).map(|i| read_u32_le(&gb, i)).collect();
            if (0..k).all(|c| g_idx_host[c] as usize == c / gs_canon) {
                is_canon_gidx = true;
            } else if !g_idx_host.is_empty() && g_idx_host[0] == 0 {
                let run0 = g_idx_host.iter().take_while(|&&g| g == 0).count();
                if run0 >= 16
                    && (run0 % 16) == 0
                    && (0..k).all(|c| g_idx_host[c] as usize == c / run0)
                {
                    gs_canon = run0;
                    is_canon_gidx = true;
                }
            }
            if !is_canon_gidx && !can_fused_raw_per_col_gidx {
                for b16 in 0..k.div_ceil(16) {
                    let g0 = g_idx_host[b16 * 16];
                    if g_idx_host[b16 * 16..(b16 * 16 + 16).min(k)]
                        .iter()
                        .any(|&x| x != g0)
                    {
                        need_col_sort = true;
                        break;
                    }
                }
            }
        }
        let want_i8_preswizzle = hip.is_rdna4()
            && d == LSI4_DTYPE_I8
            && desc.num_experts <= 1
            && desc.role != TensorRole::MoeExpert3D as u8
            && mask.allows_int8()
            && !need_col_sort
            && aux.qzeros_ptr.is_null()
            && aux.zero_dtype == 0
            && aux.g_idx_ptr.is_null()
            && ((aux.scale_mode == COMP_SCALE_NONE && aux.scale_ptr.is_null())
                || (aux.scale_mode == COMP_SCALE_PER_ROW && !aux.scale_ptr.is_null()))
            && k >= 16
            && (k % 16) == 0;
        let want_nvfp4_preswizzle = hip.is_rdna4()
            && d == LSI4_DTYPE_NVFP4
            && desc.num_experts <= 1
            && desc.role != TensorRole::MoeExpert3D as u8
            && mask.allows_fp4()
            && !need_col_sort
            && aux.qzeros_ptr.is_null()
            && aux.zero_dtype == 0
            && aux.g_idx_ptr.is_null()
            && ((aux.scale_mode == COMP_SCALE_NONE && aux.scale_ptr.is_null())
                || (matches!(
                    aux.scale_mode,
                    COMP_SCALE_PER_ROW
                        | COMP_SCALE_PER_BLK16
                        | COMP_SCALE_PER_BLK16_ALT4
                        | COMP_SCALE_PER_BLK16_ALT5
                ) && !aux.scale_ptr.is_null()))
            && k >= 16
            && (k % 16) == 0;
        let want_gptq_asym_affine_preswizzle = !is_strict
            && !Self::is_test_mc_split_k_override_active()
            && hip.has_rdna4_fused_gemv()
            && is_canon_gidx
            && gs_canon >= 64
            && (gs_canon % 64) == 0
            && desc.num_experts <= 1
            && desc.role != TensorRole::MoeExpert3D as u8
            && mask.allows_dense_int4()
            && !aux.scale_ptr.is_null()
            && matches!(
                d,
                LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_I32 | LSI4_DTYPE_U32
            )
            && matches!(
                aux.scale_dtype,
                LSI4_DTYPE_F16 | LSI4_DTYPE_BF16 | LSI4_DTYPE_F32
            )
            && matches!(
                aux.zero_dtype,
                0 | LSI4_DTYPE_I8
                    | LSI4_DTYPE_U8
                    | LSI4_DTYPE_I4_PACKED
                    | LSI4_DTYPE_U4_PACKED
                    | LSI4_DTYPE_I32
                    | LSI4_DTYPE_U32
            )
            && matches!(
                aux.scale_mode,
                COMP_SCALE_GROUP_ROWMAJ | COMP_SCALE_GROUP_KMAJ
            )
            && k >= 16
            && (k % 16) == 0;
        let want_preswizzle = !want_dyadic_prepack
            && (want_i8_preswizzle || want_nvfp4_preswizzle || want_gptq_asym_affine_preswizzle);
        if want_dyadic_prepack {
            let num_tiles_m = m.div_ceil(16);
            let num_b64 = k.div_ceil(64);
            let total_tiles = num_tiles_m * num_b64;
            let max_plan_bytes = total_tiles.saturating_mul(16 * 256 + 64);
            if max_plan_bytes <= (self.vram_budget_bytes as usize / 2)
                && max_plan_bytes <= (u32::MAX as usize)
            {
                let raw_host = read_ptr_to_host(raw_ptr, raw_len, raw_loc, Some(hip), hip_stream)?;
                let scale_host = read_ptr_to_host(
                    aux.scale_ptr,
                    aux.scale_len_bytes,
                    aux.scale_loc,
                    Some(hip),
                    hip_stream,
                )?;
                let qz_host = if !aux.qzeros_ptr.is_null() && aux.zero_dtype != 0 {
                    Some(read_ptr_to_host(
                        aux.qzeros_ptr,
                        aux.qzeros_len_bytes,
                        aux.qzeros_loc,
                        Some(hip),
                        hip_stream,
                    )?)
                } else {
                    None
                };

                let parse_u16_scale_dyadic = |bits: u16, sdt: u8| -> Option<(i64, i32)> {
                    let sign = (bits >> 15) & 1;
                    let (exp, mant, bias_sub) = if sdt == LSI4_DTYPE_BF16 {
                        (((bits >> 7) & 0xFF) as i32, (bits & 0x7F) as i64, 134i32)
                    } else {
                        (((bits >> 10) & 0x1F) as i32, (bits & 0x3FF) as i64, 25i32)
                    };
                    let max_e = if sdt == LSI4_DTYPE_BF16 { 255 } else { 31 };
                    if exp == max_e {
                        return None;
                    }
                    if exp == 0 && mant == 0 {
                        return Some((0, 0));
                    }
                    let (mut m_val, mut e_val) = if exp == 0 {
                        (mant, 1 - bias_sub)
                    } else {
                        let impl_bit = if sdt == LSI4_DTYPE_BF16 {
                            128i64
                        } else {
                            1024i64
                        };
                        (impl_bit | mant, exp - bias_sub)
                    };
                    let tz = m_val.trailing_zeros();
                    m_val >>= tz;
                    e_val += tz as i32;
                    Some((if sign != 0 { -m_val } else { m_val }, e_val))
                };

                let num_blks16 = k.div_ceil(16);
                let gs = if !aux.g_idx_ptr.is_null() && is_canon_gidx {
                    gs_canon
                } else {
                    aux.group_size.max(1)
                };
                let sc_cols = aux.scale_cols.max(1);
                let m8 = m.div_ceil(8);
                let mut prepack_ok = true;
                let mut need_4_limbs = false;
                let mut all_z: Vec<[[i32; 64]; 16]> = Vec::with_capacity(total_tiles);
                let mut all_scales: Vec<[f32; 16]> = Vec::with_capacity(total_tiles);

                'tile_loop: for tile_m in 0..num_tiles_m {
                    for col_blk in 0..num_b64 {
                        let mut tile_z = [[0i32; 64]; 16];
                        let mut tile_sc = [1.0f32; 16];
                        for r_loc in 0..16 {
                            let r = tile_m * 16 + r_loc;
                            if r >= m {
                                continue;
                            }
                            let mut prod = [0i64; 64];
                            let mut prod_e = [0i32; 64];
                            let mut e_min = i32::MAX;
                            for j in 0..64 {
                                let c = col_blk * 64 + j;
                                if c >= k {
                                    continue;
                                }
                                let w_int: i64 = if aux.gptq_k_major {
                                    let wi = (c >> 3) * m + r;
                                    if wi * 4 + 4 > raw_host.len() {
                                        prepack_ok = false;
                                        break 'tile_loop;
                                    }
                                    let w = read_u32_le(&raw_host, wi);
                                    ((w >> ((c & 7) * 4)) & 0xF) as i64
                                } else {
                                    let bi = r * (k / 2) + (c >> 1);
                                    if bi >= raw_host.len() {
                                        prepack_ok = false;
                                        break 'tile_loop;
                                    }
                                    let b = raw_host[bi];
                                    let nib = (b >> ((c & 1) * 4)) & 0xF;
                                    if d == LSI4_DTYPE_I4_PACKED {
                                        sign_extend_i4(nib) as i64
                                    } else {
                                        nib as i64
                                    }
                                };
                                let g_col = if !g_idx_host.is_empty() {
                                    g_idx_host[c] as usize
                                } else {
                                    c / gs
                                };
                                let s_idx = match aux.scale_mode {
                                    COMP_SCALE_PER_BLK16
                                    | COMP_SCALE_PER_BLK16_ALT4
                                    | COMP_SCALE_PER_BLK16_ALT5 => r * num_blks16 + (c >> 4),
                                    COMP_SCALE_GROUP_ROWMAJ => r * sc_cols + g_col,
                                    COMP_SCALE_GROUP_KMAJ => g_col * m + r,
                                    _ => {
                                        prepack_ok = false;
                                        break 'tile_loop;
                                    }
                                };
                                if s_idx * 2 + 2 > scale_host.len() {
                                    prepack_ok = false;
                                    break 'tile_loop;
                                }
                                let sbits = u16::from_le_bytes([
                                    scale_host[s_idx * 2],
                                    scale_host[s_idx * 2 + 1],
                                ]);
                                let Some((m_sc, e_sc)) =
                                    parse_u16_scale_dyadic(sbits, aux.scale_dtype)
                                else {
                                    prepack_ok = false;
                                    break 'tile_loop;
                                };
                                let izp: i64 = if let Some(ref zb) = qz_host {
                                    if aux.scale_mode == COMP_SCALE_GROUP_KMAJ
                                        || aux.gptq_v1_plus_one
                                    {
                                        let wi = g_col * m8 + (r >> 3);
                                        if wi * 4 + 4 > zb.len() {
                                            prepack_ok = false;
                                            break 'tile_loop;
                                        }
                                        let w = read_u32_le(zb, wi);
                                        (((w >> ((r & 7) * 4)) & 0xF) as i64)
                                            + if aux.gptq_v1_plus_one { 1 } else { 0 }
                                    } else {
                                        let zi = r * sc_cols + g_col;
                                        match aux.zero_dtype {
                                            LSI4_DTYPE_I8 => {
                                                if zi >= zb.len() {
                                                    prepack_ok = false;
                                                    break 'tile_loop;
                                                }
                                                (zb[zi] as i8) as i64
                                            }
                                            LSI4_DTYPE_U8 => {
                                                if zi >= zb.len() {
                                                    prepack_ok = false;
                                                    break 'tile_loop;
                                                }
                                                zb[zi] as i64
                                            }
                                            LSI4_DTYPE_I4_PACKED => {
                                                if (zi >> 1) >= zb.len() {
                                                    prepack_ok = false;
                                                    break 'tile_loop;
                                                }
                                                let nib = (zb[zi >> 1] >> ((zi & 1) * 4)) & 0xF;
                                                sign_extend_i4(nib) as i64
                                            }
                                            LSI4_DTYPE_U4_PACKED => {
                                                if (zi >> 1) >= zb.len() {
                                                    prepack_ok = false;
                                                    break 'tile_loop;
                                                }
                                                ((zb[zi >> 1] >> ((zi & 1) * 4)) & 0xF) as i64
                                            }
                                            LSI4_DTYPE_I32 => {
                                                if zi * 4 + 4 > zb.len() {
                                                    prepack_ok = false;
                                                    break 'tile_loop;
                                                }
                                                (read_u32_le(zb, zi) as i32) as i64
                                            }
                                            _ => {
                                                prepack_ok = false;
                                                break 'tile_loop;
                                            }
                                        }
                                    }
                                } else {
                                    0
                                };
                                let mut p = (w_int - izp) * m_sc;
                                if p != 0 {
                                    let tz = p.trailing_zeros();
                                    p >>= tz;
                                    let e_p = e_sc + tz as i32;
                                    prod[j] = p;
                                    prod_e[j] = e_p;
                                    e_min = e_min.min(e_p);
                                }
                            }
                            if e_min != i32::MAX {
                                let e_base = e_min.min(127);
                                if !(-126..=127).contains(&e_base) {
                                    prepack_ok = false;
                                    break 'tile_loop;
                                }
                                tile_sc[r_loc] = f32::from_bits(((e_base + 127) as u32) << 23);
                                for j in 0..64 {
                                    if prod[j] != 0 {
                                        let sh = prod_e[j] - e_base;
                                        if !(0..=30).contains(&sh) {
                                            prepack_ok = false;
                                            break 'tile_loop;
                                        }
                                        let Some(z64) = prod[j].checked_mul(1i64 << sh) else {
                                            prepack_ok = false;
                                            break 'tile_loop;
                                        };
                                        if z64 < (i32::MIN as i64) || z64 > (i32::MAX as i64) {
                                            prepack_ok = false;
                                            break 'tile_loop;
                                        }
                                        let z32 = z64 as i32;
                                        tile_z[r_loc][j] = z32;
                                        if !(-8_388_608..=8_388_607).contains(&z32) {
                                            need_4_limbs = true;
                                        }
                                    }
                                }
                            }
                        }
                        all_z.push(tile_z);
                        all_scales.push(tile_sc);
                    }
                }

                if prepack_ok {
                    let (subfmt, weight_slice_count) = if need_4_limbs {
                        (TILE_SUBFMT_SPLIT4_32B_INT8 as u32, 16usize)
                    } else {
                        (TILE_SUBFMT_SPLIT3_24B_INT8 as u32, 12usize)
                    };
                    let weight_slice_total_bytes = total_tiles * weight_slice_count * 256;
                    let total_bytes = weight_slice_total_bytes + total_tiles * 64;
                    let can_fit_prepack = !matches!(raw_loc, PtrLocation::Host)
                        || !allow_cache
                        || {
                            let used = *self.resident_bytes.lock().unwrap();
                            used.saturating_add(total_bytes as u64)
                                .saturating_add(4096)
                                <= self.vram_budget_bytes
                        };
                    if can_fit_prepack
                        && total_bytes <= (self.vram_budget_bytes as usize / 2)
                        && total_bytes <= (u32::MAX as usize)
                    {
                        let mut packed = vec![0u8; total_bytes];
                        let num_limbs = if need_4_limbs { 4usize } else { 3usize };
                        for t_idx in 0..total_tiles {
                            let tz = &all_z[t_idx];
                            let tile_weight_slice_base = t_idx * weight_slice_count * 256;
                            for limb in 0..num_limbs {
                                let shift = (num_limbs - 1 - limb) * 8;
                                let mut slice_bytes = [[0u8; 64]; 16];
                                for r_loc in 0..16 {
                                    for j in 0..64 {
                                        slice_bytes[r_loc][j] =
                                            ((tz[r_loc][j] >> shift) & 0xFF) as u8;
                                    }
                                }
                                let swiz = pack_weight_slice_wmma_int8_dense_tile(&slice_bytes);
                                let off = tile_weight_slice_base + limb * 1024;
                                packed[off..off + 1024].copy_from_slice(&swiz);
                            }
                            let sc_bytes = pack_f32_16_scales(&all_scales[t_idx]);
                            let sc_off = weight_slice_total_bytes + t_idx * 64;
                            packed[sc_off..sc_off + 64].copy_from_slice(&sc_bytes);
                        }
                        let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), &packed)?;
                        let mut mc_words = [0u32; MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS];
                        mc_words[MC_WORD_PLANES_BYTE_LEN] = total_bytes as u32;
                        mc_words[MC_WORD_NUM_BUCKETS] = 1;
                        mc_words[MC_WORD_NATIVE_DTYPE] = LSI4_DTYPE_I8 as u32;
                        let raw_act_dt =
                            if Self::should_promote_bfp24(desc, !aux.qzeros_ptr.is_null()) {
                                LSI4_DTYPE_F32
                            } else {
                                LSI4_DTYPE_BF16
                            };
                        let raw_prec_tier = RuntimeIntPrecisionTier::select(d, raw_act_dt);
                        mc_words[MC_WORD_ACT_PRECISION_CFG] =
                            (raw_act_dt as u32) | ((raw_prec_tier as u32) << 8);
                        let master_lut_addr = hip.master_lut_dev_addr();
                        mc_words[MC_WORD_MASTER_LUT_LO] = master_lut_addr as u32;
                        mc_words[MC_WORD_MASTER_LUT_HI] = (master_lut_addr >> 32) as u32;
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_PLANE_OFFSET] = 0;
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = 0;
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SCALE_OFFSET] =
                            weight_slice_total_bytes as u32;
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_AUX_OFFSET] =
                            total_bytes as u32;
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG] =
                            subfmt | ((TILE_SCALE_F32_16 as u32) << 8) | ((weight_slice_count as u32) << 16);
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG] =
                            LSI4_DTYPE_I8 as u32;
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_TILE_COUNT] =
                            total_tiles as u32;
                        let (mc_plan_buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &mc_words)?;
                        let vram_bytes = wb.byte_len() + mc_plan_buf.byte_len();
                        let plan = Arc::new(RawMcHipPlan {
                            resident_w_buf: Some(wb),
                            perm_k_buf: None,
                            _sorted_g16_buf: None,
                            _scale_buf: None,
                            _qzeros_buf: None,
                            _g_idx_buf: None,
                            _csr_ro_buf: None,
                            _csr_ck_buf: None,
                            _csr_v_buf: None,
                            mc_plan_buf,
                            nat_views: ACT_VIEW_IU8,
                            is_raw_mode: false,
                            mc_fam_flags: MC_CALL_FAM_DIRECT_FP32,
                            fused_gemv_mode: None,
                            vram_bytes,
                        });
                        if allow_cache {
                            let mut used = self.resident_bytes.lock().unwrap();
                            let mut map = self.raw_mc_cache.lock().unwrap();
                            let need = plan.vram_bytes as u64;
                            if *used + need <= self.vram_budget_bytes {
                                *used += need;
                                map.insert(key, Arc::clone(&plan));
                            }
                        }
                        return Ok(Some(plan));
                    }
                }
            }
        }

        if need_col_sort {
            let mut order: Vec<u32> = (0..(k as u32)).collect();
            order.sort_by_key(|&col| g_idx_host[col as usize]);
            let num_b16 = k.div_ceil(16);
            let mut g16_vec = Vec::with_capacity(num_b16);
            for b16 in 0..num_b16 {
                let start = b16 * 16;
                let end = (start + 16).min(k);
                let g0 = g_idx_host[order[start] as usize];
                for j in (start + 1)..end {
                    if g_idx_host[order[j] as usize] != g0 {
                        return Ok(None);
                    }
                }
                g16_vec.push(g0);
            }
            let raw_host = read_ptr_to_host(raw_ptr, raw_len, raw_loc, Some(hip), hip_stream)?;
            let mut sorted_w: Vec<u8>;
            if aux.gptq_k_major
                || matches!(
                    d,
                    LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_NVFP4
                )
            {
                sorted_w = vec![0u8; (m * k) / 2];
                for r in 0..m {
                    for new_k in 0..k {
                        let orig_k = order[new_k] as usize;
                        let nib = if aux.gptq_k_major {
                            let w = read_u32_le(&raw_host, (orig_k >> 3) * m + r);
                            ((w >> ((orig_k & 7) * 4)) & 0xF) as u8
                        } else {
                            let b = raw_host[r * (k / 2) + (orig_k >> 1)];
                            if (orig_k & 1) == 0 {
                                b & 0xF
                            } else {
                                b >> 4
                            }
                        };
                        let dst_idx = r * (k / 2) + (new_k >> 1);
                        if (new_k & 1) == 0 {
                            sorted_w[dst_idx] |= nib;
                        } else {
                            sorted_w[dst_idx] |= nib << 4;
                        }
                    }
                }
                eff_gptq_k_major = false;
            } else if matches!(
                d,
                LSI4_DTYPE_I8 | LSI4_DTYPE_U8 | LSI4_DTYPE_F8_E4M3 | LSI4_DTYPE_F8_E5M2
            ) {
                sorted_w = vec![0u8; m * k];
                for r in 0..m {
                    for new_k in 0..k {
                        sorted_w[r * k + new_k] = raw_host[r * k + (order[new_k] as usize)];
                    }
                }
            } else {
                return Ok(None);
            }
            let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), &sorted_w)?;
            let pkb_arc = if allow_cache {
                let cached_pk = self.perm_k_cache.lock().unwrap().get(&order).cloned();
                if let Some(hit) = cached_pk {
                    hit
                } else {
                    let (pkb, _) = HipBuffer::upload_raw(&hip.api_arc(), &order)?;
                    let arc = Arc::new(pkb);
                    let mut pmap = self.perm_k_cache.lock().unwrap();
                    if pmap.len() < 1024 {
                        pmap.insert(order, Arc::clone(&arc));
                    }
                    arc
                }
            } else {
                let (pkb, _) = HipBuffer::upload_raw(&hip.api_arc(), &order)?;
                Arc::new(pkb)
            };
            let (g16b, _) = HipBuffer::upload_raw(&hip.api_arc(), &g16_vec)?;
            resident_w_buf = Some(wb);
            perm_k_buf = Some(pkb_arc);
            sorted_g16_buf = Some(g16b);
            g_idx_per_g16 = true;
        } else if !want_preswizzle && matches!(raw_loc, PtrLocation::Host) && allow_cache {
            let can_fit_raw = {
                let used = *self.resident_bytes.lock().unwrap();
                used.saturating_add(raw_len as u64).saturating_add(4096) <= self.vram_budget_bytes
            };
            if can_fit_raw {
                let s = unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                resident_w_buf = Some(wb);
            }
        }

        let want_gptq_gidx_preswizzle = can_fused_raw_per_col_gidx && !is_canon_gidx;
        if want_gptq_gidx_preswizzle {
            let num_tiles_m = m.div_ceil(16);
            let num_b64 = k.div_ceil(64);
            let total_tiles = num_tiles_m * num_b64;
            let min_raw_bytes = if aux.gptq_k_major {
                (k / 8) * m * 4
            } else {
                m * (k / 2)
            };
            let raw_host = read_ptr_to_host(raw_ptr, raw_len, raw_loc, Some(hip), hip_stream)?;
            let scale_host = read_ptr_to_host(
                aux.scale_ptr,
                aux.scale_len_bytes,
                aux.scale_loc,
                Some(hip),
                hip_stream,
            )?;
            let qz_host_opt = if !aux.qzeros_ptr.is_null() && aux.zero_dtype != 0 {
                Some(read_ptr_to_host(
                    aux.qzeros_ptr,
                    aux.qzeros_len_bytes,
                    aux.qzeros_loc,
                    Some(hip),
                    hip_stream,
                )?)
            } else {
                None
            };
            if raw_host.len() >= min_raw_bytes && g_idx_host.len() >= k {
                let mc_native_dt_u8 = if matches!(d, LSI4_DTYPE_I32 | LSI4_DTYPE_U32) {
                    LSI4_DTYPE_U4_PACKED
                } else {
                    d
                };
                let is_f16_sc = aux.scale_dtype == LSI4_DTYPE_F16;
                let k_maj_qz = aux.scale_mode == COMP_SCALE_GROUP_KMAJ;
                let km_z = k_maj_qz || aux.gptq_v1_plus_one;
                let m8_words = m.div_ceil(8);
                let sc_cols = aux.scale_cols.max(1);
                let default_izp: i32 = if mc_native_dt_u8 == LSI4_DTYPE_U4_PACKED {
                    8
                } else {
                    0
                };
                let read_u32_padded = |buf: &[u8], word_idx: usize| -> Option<u32> {
                    let off = word_idx * 4;
                    if off >= buf.len() {
                        return None;
                    }
                    let mut b = [0u8; 4];
                    let take = (buf.len() - off).min(4);
                    b[..take].copy_from_slice(&buf[off..off + take]);
                    Some(u32::from_le_bytes(b))
                };
                let eval_elem_dyadic = |r: usize, col: usize| -> Option<(i64, i32)> {
                    if col >= k {
                        return Some((0, 0));
                    }
                    let w_int: i32 = if aux.gptq_k_major {
                        let wi = (col >> 3) * m + r;
                        let wn = read_u32_le(&raw_host, wi);
                        ((wn >> ((col & 7) * 4)) & 0xF) as i32
                    } else {
                        let b = raw_host[r * (k / 2) + (col >> 1)];
                        let nib = (b >> ((col & 1) * 4)) & 0xF;
                        if d == LSI4_DTYPE_I4_PACKED {
                            sign_extend_i4(nib) as i32
                        } else {
                            nib as i32
                        }
                    };
                    let gc = g_idx_host[col] as usize;
                    let izp: i32 = if let Some(ref zb) = qz_host_opt {
                        let zi = r * sc_cols + gc;
                        let qw_idx = if km_z {
                            gc * m8_words + (r >> 3)
                        } else {
                            zi >> 3
                        };
                        let qw = read_u32_padded(zb, qw_idx)?;
                        let sh = if km_z { (r & 7) * 4 } else { (zi & 7) * 4 };
                        let zn = (qw >> sh) & 0xF;
                        if aux.zero_dtype == LSI4_DTYPE_I4_PACKED && !aux.gptq_v1_plus_one {
                            sign_extend_i4(zn as u8) as i32
                        } else {
                            (zn as i32) + if aux.gptq_v1_plus_one { 1 } else { 0 }
                        }
                    } else {
                        default_izp
                    };
                    let sc_idx = if k_maj_qz {
                        gc * m + r
                    } else {
                        r * sc_cols + gc
                    };
                    if (sc_idx + 1) * 2 > scale_host.len() {
                        return None;
                    }
                    let sh16 = u16::from_le_bytes([
                        scale_host[sc_idx * 2],
                        scale_host[sc_idx * 2 + 1],
                    ]) as u32;
                    let e_raw = if is_f16_sc {
                        (sh16 >> 10) & 0x1F
                    } else {
                        (sh16 >> 7) & 0xFF
                    };
                    if e_raw == (if is_f16_sc { 31 } else { 255 }) {
                        return None;
                    }
                    let m_val = (sh16 & if is_f16_sc { 0x3FF } else { 0x7F })
                        | if e_raw != 0 {
                            if is_f16_sc { 0x400 } else { 0x80 }
                        } else {
                            0
                        };
                    let q = w_int - izp;
                    if q == 0 || m_val == 0 {
                        return Some((0, 0));
                    }
                    let ej = ((if e_raw != 0 { e_raw } else { 1 }) as i32)
                        - if is_f16_sc { 25 } else { 134 };
                    let pj = (if (sh16 & 0x8000) != 0 {
                        -(q as i64)
                    } else {
                        q as i64
                    }) * (m_val as i64);
                    let tz = pj.trailing_zeros();
                    Some((pj >> tz, ej + (tz as i32)))
                };

                let mut pre_ok = true;
                let mut n_limbs_max = 2usize;
                'scan_gidx: for tm in 0..num_tiles_m {
                    for kb in 0..num_b64 {
                        for g in 0..4usize {
                            let col_base = kb * 64 + g * 16;
                            for r_loc in 0..16usize {
                                let r = tm * 16 + r_loc;
                                if r >= m {
                                    continue;
                                }
                                let mut ps = [0i64; 16];
                                let mut es = [0i32; 16];
                                let mut e_min = i32::MAX;
                                for j in 0..16usize {
                                    let Some((p, e)) = eval_elem_dyadic(r, col_base + j) else {
                                        pre_ok = false;
                                        break 'scan_gidx;
                                    };
                                    ps[j] = p;
                                    es[j] = e;
                                    if p != 0 {
                                        e_min = e_min.min(e);
                                    }
                                }
                                if e_min == i32::MAX {
                                    continue;
                                }
                                let mut row_limbs = 1usize;
                                for j in 0..16usize {
                                    if ps[j] == 0 {
                                        continue;
                                    }
                                    let sh = es[j] - e_min;
                                    if !(0..=30).contains(&sh) {
                                        row_limbs = 4;
                                        break;
                                    }
                                    let Some(v) = ps[j].checked_mul(1i64 << sh) else {
                                        row_limbs = 4;
                                        break;
                                    };
                                    if (-128..=127).contains(&v) {
                                        row_limbs = row_limbs.max(1);
                                    } else if (-32_768..=32_767).contains(&v) {
                                        row_limbs = row_limbs.max(2);
                                    } else if (-8_388_608..=8_388_607).contains(&v) {
                                        row_limbs = row_limbs.max(3);
                                    } else {
                                        row_limbs = 4;
                                    }
                                }
                                n_limbs_max = n_limbs_max.max(row_limbs);
                            }
                        }
                    }
                }

                let weight_slice_region_bytes = total_tiles.saturating_mul(4 * n_limbs_max * 256);
                let meta_region_bytes = total_tiles.saturating_mul(128);
                let total_buf_bytes = weight_slice_region_bytes.saturating_add(meta_region_bytes);
                if pre_ok && total_buf_bytes > 0 && total_buf_bytes <= (u32::MAX as usize) {
                    let mut combined = vec![0u8; total_buf_bytes];
                    let mut gidx_csr_outliers: Vec<(usize, usize, f32)> = Vec::new();
                    'pack_gidx: for tm in 0..num_tiles_m {
                        for kb in 0..num_b64 {
                            let t_idx = tm * num_b64 + kb;
                            let mut eb_enc_tile = [[0u16; 4]; 16];
                            let mut nz_mask_tile = [0u16; 4];
                            for g in 0..4usize {
                                let col_base = kb * 64 + g * 16;
                                let mut z_sub = [[0i32; 16]; 16];
                                for r_loc in 0..16usize {
                                    let r = tm * 16 + r_loc;
                                    if r >= m {
                                        continue;
                                    }
                                    let mut ps = [0i64; 16];
                                    let mut es = [0i32; 16];
                                    let mut e_min = i32::MAX;
                                    let mut msb_max = i32::MIN;
                                    for j in 0..16usize {
                                        let (p, e) = eval_elem_dyadic(r, col_base + j).unwrap();
                                        ps[j] = p;
                                        es[j] = e;
                                        if p != 0 {
                                            e_min = e_min.min(e);
                                            let bit_len = 63 - (p.unsigned_abs().leading_zeros() as i32);
                                            msb_max = msb_max.max(e + bit_len);
                                        }
                                    }
                                    if e_min == i32::MAX {
                                        continue;
                                    }
                                    let fits_exact = (0..16usize).all(|j| {
                                        if ps[j] == 0 {
                                            return true;
                                        }
                                        let sh = es[j] - e_min;
                                        (0..=30).contains(&sh)
                                            && ps[j]
                                                .checked_mul(1i64 << sh)
                                                .is_some_and(|v| {
                                                    (i32::MIN as i64..=i32::MAX as i64).contains(&v)
                                                })
                                    });
                                    let mut v64 = [0i64; 16];
                                    let mut row_limbs = 1usize;
                                    let eff_e_min = if fits_exact {
                                        for j in 0..16usize {
                                            if ps[j] != 0 {
                                                let v = ps[j] << (es[j] - e_min);
                                                v64[j] = v;
                                                if !(-128..=127).contains(&v) {
                                                    if (-32_768..=32_767).contains(&v) {
                                                        row_limbs = row_limbs.max(2);
                                                    } else if (-8_388_608..=8_388_607).contains(&v)
                                                    {
                                                        row_limbs = row_limbs.max(3);
                                                    } else {
                                                        row_limbs = 4;
                                                    }
                                                }
                                            }
                                        }
                                        e_min
                                    } else {
                                        row_limbs = 4;
                                        let eb4 = msb_max - 30;
                                        for j in 0..16usize {
                                            if ps[j] == 0 {
                                                continue;
                                            }
                                            let sh = es[j] - eb4;
                                            if sh >= 0 {
                                                v64[j] = ps[j] << sh;
                                            } else if sh <= -63 {
                                                let vf = ((ps[j] as f64) * 2.0f64.powi(es[j])) as f32;
                                                if vf != 0.0 {
                                                    gidx_csr_outliers.push((r, col_base + j, vf));
                                                }
                                            } else {
                                                let div = 1i64 << (-sh);
                                                let q_hi = ps[j] / div;
                                                let rem_p = ps[j] - q_hi * div;
                                                v64[j] = q_hi;
                                                if rem_p != 0 {
                                                    let vf =
                                                        ((rem_p as f64) * 2.0f64.powi(es[j])) as f32;
                                                    if vf != 0.0 {
                                                        gidx_csr_outliers
                                                            .push((r, col_base + j, vf));
                                                    }
                                                }
                                            }
                                        }
                                        eb4
                                    };
                                    let left_sh = (n_limbs_max - row_limbs) * 8;
                                    let e_base_rg = eff_e_min - (left_sh as i32);
                                    let eb_enc = e_base_rg + 1024;
                                    if !(1..=4095).contains(&eb_enc) {
                                        pre_ok = false;
                                        break 'pack_gidx;
                                    }
                                    eb_enc_tile[r_loc][g] = eb_enc as u16;
                                    for j in 0..16usize {
                                        z_sub[r_loc][j] = (v64[j] as i32) << left_sh;
                                    }
                                }
                                let mut nz_mask = 0u16;
                                for ul in 0..n_limbs_max {
                                    let sh_ul = (n_limbs_max - 1 - ul) * 8;
                                    let slice_idx = (t_idx * 4 + g) * n_limbs_max + ul;
                                    let slice_base = slice_idx * 256;
                                    let mut any_nz = false;
                                    for half in 0..2usize {
                                        for r_loc in 0..16usize {
                                            let lane = (half << 4) | r_loc;
                                            let dst = slice_base + lane * 8;
                                            for c8 in 0..8usize {
                                                let b = ((z_sub[r_loc][half * 8 + c8] >> sh_ul)
                                                    & 0xFF) as u8;
                                                combined[dst + c8] = b;
                                                if b != 0 {
                                                    any_nz = true;
                                                }
                                            }
                                        }
                                    }
                                    if any_nz {
                                        nz_mask |= 1u16 << ul;
                                    }
                                }
                                nz_mask_tile[g] = nz_mask;
                            }
                            let meta_tile_base = weight_slice_region_bytes + t_idx * 128;
                            for r_loc in 0..16usize {
                                for g in 0..4usize {
                                    let m16 = ((nz_mask_tile[g] & 0xF) << 12)
                                        | (eb_enc_tile[r_loc][g] & 0xFFF);
                                    let mo = meta_tile_base + r_loc * 8 + g * 2;
                                    combined[mo..mo + 2].copy_from_slice(&m16.to_le_bytes());
                                }
                            }
                        }
                    }

                    if pre_ok {
                        let (csr_ro_buf, csr_ck_buf, csr_v_buf, csr_vram_bytes) =
                            if !gidx_csr_outliers.is_empty() {
                                gidx_csr_outliers.sort_unstable_by_key(|&(rg, kg, _)| (rg, kg));
                                let mut row_off = vec![0u32; m + 1];
                                for &(rg, _, _) in &gidx_csr_outliers {
                                    if rg < m {
                                        row_off[rg + 1] += 1;
                                    }
                                }
                                for r in 0..m {
                                    row_off[r + 1] += row_off[r];
                                }
                                let nnz = row_off[m] as usize;
                                let mut col_k = Vec::with_capacity(nnz);
                                let mut vals = Vec::with_capacity(nnz);
                                for &(rg, kg, vf) in &gidx_csr_outliers {
                                    if rg < m {
                                        col_k.push(kg as u32);
                                        vals.push(vf);
                                    }
                                }
                                let bro = self.upload_plan_slice_from_slab(hip, &row_off)?;
                                let bck = self.upload_plan_slice_from_slab(hip, &col_k)?;
                                let bv = self.upload_plan_slice_from_slab(hip, &vals)?;
                                let bytes = bro.byte_len() + bck.byte_len() + bv.byte_len();
                                (Some(bro), Some(bck), Some(bv), bytes)
                            } else {
                                (None, None, None, 0usize)
                            };
                        let csr_ro_addr = csr_ro_buf
                            .as_ref()
                            .map(|b| b.as_raw_ptr() as usize as u64)
                            .unwrap_or(0);
                        let csr_ck_addr = csr_ck_buf
                            .as_ref()
                            .map(|b| b.as_raw_ptr() as usize as u64)
                            .unwrap_or(0);
                        let csr_v_addr = csr_v_buf
                            .as_ref()
                            .map(|b| b.as_raw_ptr() as usize as u64)
                            .unwrap_or(0);
                        let has_csr = csr_ro_addr != 0 && csr_ck_addr != 0 && csr_v_addr != 0;

                        let (swiz_buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &combined)?;
                        let gidx_meta_addr =
                            (swiz_buf.as_raw_ptr() as usize as u64) + (weight_slice_region_bytes as u64);
                        let mut mc_words = [0u32; MC_PLAN_HEADER_WORDS];
                        mc_words[MC_WORD_G_IDX_DEV_LO] = gidx_meta_addr as u32;
                        mc_words[MC_WORD_G_IDX_DEV_HI] = (gidx_meta_addr >> 32) as u32;
                        mc_words[MC_WORD_NAT_CSR_ROW_OFF_LO] = csr_ro_addr as u32;
                        mc_words[MC_WORD_NAT_CSR_ROW_OFF_HI] = (csr_ro_addr >> 32) as u32;
                        mc_words[MC_WORD_NAT_CSR_COL_IDX_LO] = csr_ck_addr as u32;
                        mc_words[MC_WORD_NAT_CSR_COL_IDX_HI] = (csr_ck_addr >> 32) as u32;
                        mc_words[MC_WORD_NAT_CSR_VALS_LO] = csr_v_addr as u32;
                        mc_words[MC_WORD_NAT_CSR_VALS_HI] = (csr_v_addr >> 32) as u32;
                        mc_words[MC_WORD_PLANES_BYTE_LEN] = total_buf_bytes as u32;
                        mc_words[MC_WORD_STATIC_FLAGS] = if has_csr {
                            MC_STATIC_FLAG_HAS_NAT_CSR
                        } else {
                            0
                        };
                        mc_words[MC_WORD_NUM_BUCKETS] = n_limbs_max as u32;
                        mc_words[MC_WORD_NATIVE_DTYPE] = mc_native_dt_u8 as u32;
                        let raw_act_dt =
                            if Self::should_promote_bfp24(desc, !aux.qzeros_ptr.is_null()) {
                                LSI4_DTYPE_F32
                            } else {
                                LSI4_DTYPE_BF16
                            };
                        let raw_prec_tier = RuntimeIntPrecisionTier::select(d, raw_act_dt);
                        mc_words[MC_WORD_ACT_PRECISION_CFG] =
                            (raw_act_dt as u32) | ((raw_prec_tier as u32) << 8);
                        let master_lut_addr = hip.master_lut_dev_addr();
                        mc_words[MC_WORD_MASTER_LUT_LO] = master_lut_addr as u32;
                        mc_words[MC_WORD_MASTER_LUT_HI] = (master_lut_addr >> 32) as u32;

                        let (mc_plan_buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &mc_words)?;
                        let vram_bytes =
                            swiz_buf.byte_len() + mc_plan_buf.byte_len() + csr_vram_bytes;
                        let plan = Arc::new(RawMcHipPlan {
                            resident_w_buf: Some(swiz_buf),
                            perm_k_buf: None,
                            _sorted_g16_buf: None,
                            _scale_buf: None,
                            _qzeros_buf: None,
                            _g_idx_buf: None,
                            _csr_ro_buf: csr_ro_buf,
                            _csr_ck_buf: csr_ck_buf,
                            _csr_v_buf: csr_v_buf,
                            mc_plan_buf,
                            nat_views: ACT_VIEW_IU8,
                            is_raw_mode: false,
                            mc_fam_flags: if has_csr { MC_CALL_INLINE_CSR } else { 0 },
                            fused_gemv_mode: Some(6),
                            vram_bytes,
                        });
                        if allow_cache {
                            let mut used = self.resident_bytes.lock().unwrap();
                            let mut map = self.raw_mc_cache.lock().unwrap();
                            let need = plan.vram_bytes as u64;
                            if *used + need <= self.vram_budget_bytes {
                                *used += need;
                                map.insert(key, Arc::clone(&plan));
                            }
                        }
                        return Ok(Some(plan));
                    }
                }
            }
        }

        let mut scale_buf = None;
        let scale_dev_addr: u64 = match aux.scale_loc {
            PtrLocation::Null => 0,
            PtrLocation::HipDevice(dp) => dp as usize as u64,
            PtrLocation::Host => {
                let s =
                    unsafe { std::slice::from_raw_parts(aux.scale_ptr as *const u8, aux.scale_len_bytes) };
                let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                let addr = b.as_raw_ptr() as usize as u64;
                scale_buf = Some(b);
                addr
            }
        };

        let mut qzeros_buf = None;
        let qzeros_dev_addr: u64 = if want_gptq_asym_affine_preswizzle {
            0
        } else {
            match aux.qzeros_loc {
                PtrLocation::Null => 0,
                PtrLocation::HipDevice(dp) => dp as usize as u64,
                PtrLocation::Host => {
                    let s = unsafe {
                        std::slice::from_raw_parts(
                            aux.qzeros_ptr as *const u8,
                            aux.qzeros_len_bytes,
                        )
                    };
                    let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                    let addr = b.as_raw_ptr() as usize as u64;
                    qzeros_buf = Some(b);
                    addr
                }
            }
        };

        let g_idx_dev_addr: u64 = if is_canon_gidx {
            0
        } else if let Some(ref g16b) = sorted_g16_buf {
            g16b.as_raw_ptr() as usize as u64
        } else {
            match aux.g_idx_loc {
                PtrLocation::Null => 0,
                PtrLocation::HipDevice(dp) => dp as usize as u64,
                PtrLocation::Host => {
                    let s = unsafe {
                        std::slice::from_raw_parts(aux.g_idx_ptr as *const u8, aux.g_idx_len_bytes)
                    };
                    let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                    let addr = b.as_raw_ptr() as usize as u64;
                    g_idx_buf = Some(b);
                    addr
                }
            }
        };

        let has_companion = scale_dev_addr != 0 || qzeros_dev_addr != 0 || g_idx_dev_addr != 0;
        let comp_cfg0: u32 = (aux.scale_dtype as u32)
            | ((aux.zero_dtype as u32) << 8)
            | ((aux.scale_mode & 0xFF) << 16)
            | (if aux.gptq_v1_plus_one { 1u32 << 24 } else { 0 });
        let group_size_packed: u32 = if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
            ((aux.block_k & 0xFFFF) | ((aux.block_n & 0xFFFF) << 16)) as u32
        } else if !aux.g_idx_ptr.is_null() && is_canon_gidx {
            (gs_canon & 0xFFFF) as u32
        } else {
            (aux.group_size & 0xFFFF) as u32
        };
        let mc_native_dtype: u32 = if matches!(d, LSI4_DTYPE_I32 | LSI4_DTYPE_U32) {
            LSI4_DTYPE_U4_PACKED as u32
        } else {
            d as u32
        };

        if want_preswizzle {
            let num_tiles_m = m.div_ceil(16);
            let num_b64 = k.div_ceil(64);
            let total_tiles = num_tiles_m * num_b64;
            let (subfmt, scf_swiz, weight_slice_count, tile_bytes): (u8, u32, u32, usize) =
                if want_i8_preswizzle {
                    (TILE_SUBFMT_DENSE_INT8, 0u32, 4u32, 1024usize)
                } else if want_nvfp4_preswizzle {
                    (TILE_SUBFMT_NVFP4_E2M1_INT8, 0u32, 2u32, 512usize)
                } else {
                    (
                        TILE_SUBFMT_ASYM_AFFINE_INT4,
                        TILE_SCALE_F32_AFFINE_16 as u32,
                        2u32,
                        640usize,
                    )
                };
            let total_swiz_bytes = total_tiles.saturating_mul(tile_bytes);
            if total_swiz_bytes > 0 && total_swiz_bytes <= (u32::MAX as usize) {
                let raw_host = read_ptr_to_host(raw_ptr, raw_len, raw_loc, Some(hip), hip_stream)?;
                let min_raw_bytes = if want_i8_preswizzle {
                    m * k
                } else if aux.gptq_k_major {
                    (k / 8) * m * 4
                } else {
                    m * (k / 2)
                };
                let qz_host_opt =
                    if want_gptq_asym_affine_preswizzle && !aux.qzeros_ptr.is_null() && aux.zero_dtype != 0
                    {
                        Some(read_ptr_to_host(
                            aux.qzeros_ptr,
                            aux.qzeros_len_bytes,
                            aux.qzeros_loc,
                            Some(hip),
                            hip_stream,
                        )?)
                    } else {
                        None
                    };
                if raw_host.len() >= min_raw_bytes {
                    let mut swiz_bytes = Vec::with_capacity(total_swiz_bytes);
                    let mut swiz_ok = true;
                    if want_i8_preswizzle {
                        for tm in 0..num_tiles_m {
                            for kb in 0..num_b64 {
                                let k0 = kb * 64;
                                let mut bytes_64 = [[0u8; 64]; 16];
                                if k0 < k {
                                    let take = (k - k0).min(64);
                                    for r_local in 0..16usize {
                                        let rg = tm * 16 + r_local;
                                        if rg < m {
                                            let src_off = rg * k + k0;
                                            bytes_64[r_local][..take]
                                                .copy_from_slice(&raw_host[src_off..src_off + take]);
                                        }
                                    }
                                }
                                swiz_bytes
                                    .extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&bytes_64));
                            }
                        }
                    } else if want_nvfp4_preswizzle {
                        let k_half = k / 2;
                        for tm in 0..num_tiles_m {
                            for kb in 0..num_b64 {
                                let p0 = kb * 32;
                                let mut nibs_64 = [[0u8; 64]; 16];
                                if p0 < k_half {
                                    let take_p = (k_half - p0).min(32);
                                    for r_local in 0..16usize {
                                        let rg = tm * 16 + r_local;
                                        if rg < m {
                                            let src_off = rg * k_half + p0;
                                            for p in 0..take_p {
                                                let b = raw_host[src_off + p];
                                                nibs_64[r_local][p * 2] = b & 0xF;
                                                nibs_64[r_local][p * 2 + 1] = b >> 4;
                                            }
                                        }
                                    }
                                }
                                swiz_bytes
                                    .extend_from_slice(&pack_weight_slice_nvfp4_wmma_int8_tile(&nibs_64));
                            }
                        }
                    } else {
                        let weight_slice_total = total_tiles * 512;
                        swiz_bytes.resize(total_swiz_bytes, 0u8);
                        let m8 = m.div_ceil(8);
                        let sc_cols = aux.scale_cols.max(1);
                        let is_signed_i4 = d == LSI4_DTYPE_I4_PACKED;
                        let u4_base: i32 = if is_signed_i4 { 0 } else { 8 };
                        'swiz14: for tm in 0..num_tiles_m {
                            for kb in 0..num_b64 {
                                let t_idx = tm * num_b64 + kb;
                                let k0 = kb * 64;
                                let g_col = k0 / gs_canon;
                                let mut nibs_64 = [[0u8; 64]; 16];
                                let mut zps16 = [0.0f32; 16];
                                for r_local in 0..16usize {
                                    let rg = tm * 16 + r_local;
                                    if rg >= m {
                                        continue;
                                    }
                                    let izp: i32 = if let Some(ref zb) = qz_host_opt {
                                        if aux.scale_mode == COMP_SCALE_GROUP_KMAJ
                                            || aux.gptq_v1_plus_one
                                        {
                                            let wi = g_col * m8 + (rg >> 3);
                                            if wi * 4 + 4 > zb.len() {
                                                swiz_ok = false;
                                                break 'swiz14;
                                            }
                                            let w = read_u32_le(zb, wi);
                                            (((w >> ((rg & 7) * 4)) & 0xF) as i32)
                                                + if aux.gptq_v1_plus_one { 1 } else { 0 }
                                        } else {
                                            let zi = rg * sc_cols + g_col;
                                            match aux.zero_dtype {
                                                LSI4_DTYPE_I8 => {
                                                    if zi >= zb.len() {
                                                        swiz_ok = false;
                                                        break 'swiz14;
                                                    }
                                                    (zb[zi] as i8) as i32
                                                }
                                                LSI4_DTYPE_U8 => {
                                                    if zi >= zb.len() {
                                                        swiz_ok = false;
                                                        break 'swiz14;
                                                    }
                                                    zb[zi] as i32
                                                }
                                                LSI4_DTYPE_I4_PACKED => {
                                                    if (zi >> 1) >= zb.len() {
                                                        swiz_ok = false;
                                                        break 'swiz14;
                                                    }
                                                    let nib = (zb[zi >> 1] >> ((zi & 1) * 4)) & 0xF;
                                                    sign_extend_i4(nib) as i32
                                                }
                                                LSI4_DTYPE_U4_PACKED => {
                                                    if (zi >> 1) >= zb.len() {
                                                        swiz_ok = false;
                                                        break 'swiz14;
                                                    }
                                                    ((zb[zi >> 1] >> ((zi & 1) * 4)) & 0xF) as i32
                                                }
                                                LSI4_DTYPE_I32 | LSI4_DTYPE_U32 => {
                                                    if zi * 4 + 4 > zb.len() {
                                                        swiz_ok = false;
                                                        break 'swiz14;
                                                    }
                                                    read_u32_le(zb, zi) as i32
                                                }
                                                _ => {
                                                    swiz_ok = false;
                                                    break 'swiz14;
                                                }
                                            }
                                        }
                                    } else {
                                        u4_base
                                    };
                                    zps16[r_local] = (u4_base - izp) as f32;
                                    for j in 0..64usize {
                                        let c = k0 + j;
                                        if c >= k {
                                            nibs_64[r_local][j] = 0;
                                            continue;
                                        }
                                        let q_i4: i8 = if aux.gptq_k_major {
                                            let wi = (c >> 3) * m + rg;
                                            let w = read_u32_le(&raw_host, wi);
                                            let u4 = ((w >> ((c & 7) * 4)) & 0xF) as i32;
                                            (u4 - 8) as i8
                                        } else {
                                            let b = raw_host[rg * (k / 2) + (c >> 1)];
                                            let nib = (b >> ((c & 1) * 4)) & 0xF;
                                            if is_signed_i4 {
                                                sign_extend_i4(nib) as i8
                                            } else {
                                                (nib as i32 - 8) as i8
                                            }
                                        };
                                        nibs_64[r_local][j] = (q_i4 as u8) & 0xF;
                                    }
                                }
                                let weight_slice_off = t_idx * 512;
                                for s in 0..2usize {
                                    for half in 0..2usize {
                                        for row_m in 0..16usize {
                                            let lane = (half << 4) | row_m;
                                            let base_j = s * 32 + half * 16;
                                            for b_idx in 0..8usize {
                                                let n0 = nibs_64[row_m][base_j + 2 * b_idx] & 0xF;
                                                let n1 =
                                                    nibs_64[row_m][base_j + 2 * b_idx + 1] & 0xF;
                                                swiz_bytes[weight_slice_off + s * 256 + lane * 8 + b_idx] =
                                                    n0 | (n1 << 4);
                                            }
                                        }
                                    }
                                }
                                let sc_off = weight_slice_total + t_idx * 128;
                                for r_local in 0..16usize {
                                    let one_b = 1.0f32.to_bits().to_le_bytes();
                                    let zp_b = zps16[r_local].to_bits().to_le_bytes();
                                    swiz_bytes[sc_off + r_local * 4..sc_off + r_local * 4 + 4]
                                        .copy_from_slice(&one_b);
                                    swiz_bytes
                                        [sc_off + 64 + r_local * 4..sc_off + 64 + r_local * 4 + 4]
                                        .copy_from_slice(&zp_b);
                                }
                            }
                        }
                    }
                    if swiz_ok {
                        let (swiz_buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &swiz_bytes)?;
                        let comp_k16 = has_companion
                            && matches!(
                                aux.scale_mode,
                                COMP_SCALE_PER_BLK16
                                    | COMP_SCALE_PER_BLK16_ALT4
                                    | COMP_SCALE_PER_BLK16_ALT5
                            );
                        let mc_fam_flags = if comp_k16 || want_gptq_asym_affine_preswizzle {
                            MC_CALL_FAM_SUB64_COMP
                        } else {
                            MC_CALL_FAM_SPARSE_INT8
                        };
                        let mc_static_flags: u32 = (if has_companion {
                            MC_STATIC_FLAG_HAS_COMPANION
                        } else {
                            0
                        }) | (if comp_k16 {
                            MC_STATIC_FLAG_COMP_K16
                        } else {
                            0
                        });
                        let eff_comp_cfg0 = if want_gptq_asym_affine_preswizzle {
                            (aux.scale_dtype as u32) | ((aux.scale_mode & 0xFF) << 16)
                        } else {
                            comp_cfg0
                        };
                        let eff_native_dt = if want_gptq_asym_affine_preswizzle {
                            LSI4_DTYPE_I8
                        } else {
                            d
                        };
                        let eff_elem_dt = if want_gptq_asym_affine_preswizzle {
                            LSI4_DTYPE_I4_PACKED
                        } else {
                            d
                        };
                        let mut mc_words = [0u32; MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS];
                        mc_words[MC_WORD_SCALE_DEV_LO] = scale_dev_addr as u32;
                        mc_words[MC_WORD_SCALE_DEV_HI] = (scale_dev_addr >> 32) as u32;
                        mc_words[MC_WORD_PLANES_BYTE_LEN] = swiz_bytes.len() as u32;
                        mc_words[MC_WORD_COMPANION_DTYPE_CFG] = eff_comp_cfg0;
                        mc_words[MC_WORD_GROUP_SIZE_PACKED] = group_size_packed;
                        mc_words[MC_WORD_SCALE_COLS] = aux.scale_cols as u32;
                        mc_words[MC_WORD_STATIC_FLAGS] = mc_static_flags;
                        mc_words[MC_WORD_NUM_BUCKETS] = 1;
                        mc_words[MC_WORD_NATIVE_DTYPE] = eff_native_dt as u32;
                        let raw_act_dt =
                            if Self::should_promote_bfp24(desc, !aux.qzeros_ptr.is_null()) {
                                LSI4_DTYPE_F32
                            } else {
                                LSI4_DTYPE_BF16
                            };
                        let raw_prec_tier = RuntimeIntPrecisionTier::select(d, raw_act_dt);
                        mc_words[MC_WORD_ACT_PRECISION_CFG] =
                            (raw_act_dt as u32) | ((raw_prec_tier as u32) << 8);
                        let master_lut_addr = hip.master_lut_dev_addr();
                        mc_words[MC_WORD_MASTER_LUT_LO] = master_lut_addr as u32;
                        mc_words[MC_WORD_MASTER_LUT_HI] = (master_lut_addr >> 32) as u32;
                        if want_gptq_asym_affine_preswizzle {
                            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SCALE_OFFSET] =
                                (total_tiles * 512) as u32;
                            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_AUX_OFFSET] =
                                total_swiz_bytes as u32;
                        }
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG] =
                            (subfmt as u32) | (scf_swiz << 8) | (weight_slice_count << 16);
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG] =
                            eff_elem_dt as u32;
                        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_TILE_COUNT] =
                            total_tiles as u32;

                        let (mc_plan_buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &mc_words)?;
                        let vram_bytes = swiz_buf.byte_len()
                            + scale_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
                            + mc_plan_buf.byte_len();
                        let fused_gemv_mode = if !is_strict && hip.has_rdna4_fused_gemv() {
                            Some(4)
                        } else {
                            None
                        };
                        let plan = Arc::new(RawMcHipPlan {
                            resident_w_buf: Some(swiz_buf),
                            perm_k_buf: None,
                            _sorted_g16_buf: None,
                            _scale_buf: scale_buf,
                            _qzeros_buf: None,
                            _g_idx_buf: None,
                            _csr_ro_buf: None,
                            _csr_ck_buf: None,
                            _csr_v_buf: None,
                            mc_plan_buf,
                            nat_views: ACT_VIEW_IU8,
                            is_raw_mode: false,
                            mc_fam_flags,
                            fused_gemv_mode,
                            vram_bytes,
                        });
                        if allow_cache {
                            let mut used = self.resident_bytes.lock().unwrap();
                            let mut map = self.raw_mc_cache.lock().unwrap();
                            let need = plan.vram_bytes as u64;
                            if *used + need <= self.vram_budget_bytes {
                                *used += need;
                                map.insert(key, Arc::clone(&plan));
                            }
                        }
                        return Ok(Some(plan));
                    }
                }
            }
        }
        let per_row_comp_only =
            has_companion && aux.scale_mode == COMP_SCALE_PER_ROW && aux.zero_dtype == 0;
        let sub64_comp = has_companion && !per_row_comp_only;
        let nat_views = if hip.is_rdna4() {
            raw_mode_act_views_rdna4(mc_native_dtype as u8, sub64_comp)
        } else {
            ACT_VIEW_IU8
        };
        let mc_static_flags: u32 = (if has_companion {
            MC_STATIC_FLAG_HAS_COMPANION
        } else {
            0
        }) | MC_STATIC_FLAG_RAW_MODE
            | (if eff_gptq_k_major {
                MC_STATIC_FLAG_GPTQ_K_MAJOR
            } else {
                0
            })
            | (if g_idx_per_g16 {
                MC_STATIC_FLAG_G_IDX_PER_G16
            } else {
                0
            });

        let mut mc_words = [0u32; MC_PLAN_HEADER_WORDS];
        mc_words[MC_WORD_SCALE_DEV_LO] = scale_dev_addr as u32;
        mc_words[MC_WORD_SCALE_DEV_HI] = (scale_dev_addr >> 32) as u32;
        mc_words[MC_WORD_QZEROS_DEV_LO] = qzeros_dev_addr as u32;
        mc_words[MC_WORD_QZEROS_DEV_HI] = (qzeros_dev_addr >> 32) as u32;
        mc_words[MC_WORD_G_IDX_DEV_LO] = g_idx_dev_addr as u32;
        mc_words[MC_WORD_G_IDX_DEV_HI] = (g_idx_dev_addr >> 32) as u32;
        mc_words[MC_WORD_PLANES_BYTE_LEN] = raw_len as u32;
        mc_words[MC_WORD_COMPANION_DTYPE_CFG] = comp_cfg0;
        mc_words[MC_WORD_GROUP_SIZE_PACKED] = group_size_packed;
        mc_words[MC_WORD_SCALE_COLS] = aux.scale_cols as u32;
        mc_words[MC_WORD_STATIC_FLAGS] = mc_static_flags;
        mc_words[MC_WORD_NATIVE_DTYPE] = mc_native_dtype;
        let raw_act_dt = if Self::should_promote_bfp24(desc, !aux.qzeros_ptr.is_null()) {
            LSI4_DTYPE_F32
        } else {
            LSI4_DTYPE_BF16
        };
        let raw_prec_tier = RuntimeIntPrecisionTier::select(d, raw_act_dt);
        mc_words[MC_WORD_ACT_PRECISION_CFG] =
            (raw_act_dt as u32) | ((raw_prec_tier as u32) << 8);
        let master_lut_addr = hip.master_lut_dev_addr();
        mc_words[MC_WORD_MASTER_LUT_LO] = master_lut_addr as u32;
        mc_words[MC_WORD_MASTER_LUT_HI] = (master_lut_addr >> 32) as u32;

        let (mc_plan_buf, _) = HipBuffer::upload_raw(&hip.api_arc(), &mc_words)?;
        let vram_bytes = resident_w_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + perm_k_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + sorted_g16_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + scale_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + qzeros_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + g_idx_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + mc_plan_buf.byte_len();
        let fused_gemv_mode = if can_fused_raw_per_col_gidx && !is_canon_gidx {
            Some(6)
        } else if !is_strict
            && hip.has_rdna4_fused_gemv()
            && perm_k_buf.is_none()
            && (is_canon_gidx || g_idx_per_g16)
            && matches!(
                mc_native_dtype as u8,
                LSI4_DTYPE_I8
                    | LSI4_DTYPE_U8
                    | LSI4_DTYPE_I4_PACKED
                    | LSI4_DTYPE_U4_PACKED
                    | LSI4_DTYPE_NVFP4
                    | LSI4_DTYPE_F8_E4M3
            )
        {
            Some(3)
        } else {
            None
        };

        let plan = Arc::new(RawMcHipPlan {
            resident_w_buf,
            perm_k_buf,
            _sorted_g16_buf: sorted_g16_buf,
            _scale_buf: scale_buf,
            _qzeros_buf: qzeros_buf,
            _g_idx_buf: g_idx_buf,
            _csr_ro_buf: None,
            _csr_ck_buf: None,
            _csr_v_buf: None,
            mc_plan_buf,
            nat_views,
            is_raw_mode: true,
            mc_fam_flags: 0,
            fused_gemv_mode,
            vram_bytes,
        });

        if allow_cache {
            let mut used = self.resident_bytes.lock().unwrap();
            let mut map = self.raw_mc_cache.lock().unwrap();
            let need = plan.vram_bytes as u64;
            if *used + need <= self.vram_budget_bytes {
                *used += need;
                map.insert(key, Arc::clone(&plan));
            }
        }
        Ok(Some(plan))
    }

    /// Precompile a zero-parse `Lsi4LinearPlan` for repeated per-token `exec_linear_plan` and
    /// `exec_lm_head_funnel_plan` dispatches.
    ///
    /// Resolves companion tensors once at load time, pre-binds single-chunk/multi-chunk Matrix-Core,
    /// Two-Plane `ExactFunnel`, or `HipBlasLt` device pointers and host funnel envelopes, and registers
    /// `sibling_tag` view requirements so forward passes perform zero header parsing, zero companion
    /// resolution, zero `hipPointerGetAttributes` calls, and zero host synchronizations.
    ///
    /// Used by: `lsi4_linear_plan_create`, `Lsi4ModelHandle`, and Rust integration tests.
    /// Calls: `resolve_aux_bundle`, `classify_ptr_safe`, `try_unwrap_direct_passthrough`,
    /// `try_get_or_build_raw_mc_hip_plan`, `try_get_or_build_v3_hip_plan`, `register_sibling_group_req`.
    pub fn create_linear_plan(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        mem_flags: u32,
        sibling_tag: u32,
    ) -> Result<Lsi4LinearPlan, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        if m == 0 || k == 0 || planes_ptr.is_null() {
            return Err(
                "invalid descriptor or null planes_ptr in lsi4_linear_plan_create".to_string(),
            );
        }

        let resolved_aux =
            self.resolve_aux_bundle(desc, aux_opt, mem_flags, std::ptr::null_mut())?;
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let planes_loc = classify_ptr_safe_with_vk(planes_ptr, mem_flags, hip_ref, vk_ref);
        let hip_api = hip_ref.map(|h| h.api_arc());

        let mut host_funnel: Option<PreboundHostFunnel> = None;
        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
            && matches!(planes_loc, PtrLocation::Host)
        {
            let planes_s = unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
            let expected_raw_funnel = dtype_byte_len(desc.native_dtype, m * k);
            if !Self::is_raw_passthrough_bytes(desc, planes_s, expected_raw_funnel) {
                if let Ok((_, entries)) = parse_v3_payload_directory_slice(planes_s) {
                    let row_env_entry =
                        entries.iter().find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE);
                    let has_plane_b = entries
                        .iter()
                        .any(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0);
                    if let (Some(renv), true) = (row_env_entry, has_plane_b) {
                        if let Ok(renv_bytes) = v3_plane_slice(planes_s, renv) {
                            if renv_bytes.len() >= m * 16 {
                                if let Ok(aux_comp) = AuxCompanionHost::load_with_vk(
                                    &resolved_aux,
                                    k,
                                    hip_ref,
                                    vk_ref,
                                    std::ptr::null_mut(),
                                ) {
                                    let mut row_err_f32 = vec![0.0f32; m];
                                    let used_precomputed_err = resolved_aux.scale_ptr.is_null()
                                        && parse_gpu_exec_meta_from_payload(planes_s)
                                            .ok()
                                            .flatten()
                                            .is_some_and(|(_, meta_h, msl)| {
                                                let roff = meta_h.row_err_off_u32 as usize;
                                                let rend = roff.saturating_add(m * 4);
                                                if roff != 0
                                                    && (meta_h.row_err_count_u32 as usize) >= m
                                                    && rend <= msl.len()
                                                    && (resolved_aux.tensor_scale_secondary
                                                        - meta_h.tensor_scale_secondary_f32)
                                                        .abs()
                                                        == 0.0
                                                {
                                                    for r in 0..m {
                                                        row_err_f32[r] =
                                                            read_f32_le(&msl[roff..rend], r);
                                                    }
                                                    true
                                                } else {
                                                    false
                                                }
                                            });
                                    if !used_precomputed_err {
                                        for r in 0..m {
                                            let res_sq = read_f32_le(renv_bytes, r * 4 + 3);
                                            row_err_f32[r] = res_sq.max(0.0).sqrt();
                                        }
                                        if !resolved_aux.scale_ptr.is_null()
                                            || (resolved_aux.tensor_scale_secondary_f64 - 1.0).abs() > 0.0
                                        {
                                            for r in 0..m {
                                                let max_sc = match resolved_aux.scale_mode {
                                                    COMP_SCALE_NONE => {
                                                        resolved_aux.tensor_scale_secondary_f64.abs()
                                                    }
                                                    COMP_SCALE_PER_ROW => {
                                                        aux_comp.scale_at(r, 0, m, k).abs()
                                                    }
                                                    _ => {
                                                        let step = if matches!(
                                                            resolved_aux.scale_mode,
                                                            COMP_SCALE_PER_BLK16
                                                                | COMP_SCALE_PER_BLK16_ALT4
                                                                | COMP_SCALE_PER_BLK16_ALT5
                                                        ) {
                                                            16
                                                        } else if resolved_aux.scale_mode
                                                            == COMP_SCALE_BLOCK2D_INV
                                                        {
                                                            resolved_aux.block_k.max(1)
                                                        } else {
                                                            resolved_aux.group_size.max(1)
                                                        };
                                                        let mut ms = 0.0f64;
                                                        let mut kg = 0usize;
                                                        while kg < k {
                                                            ms = ms.max(
                                                                aux_comp
                                                                    .scale_at(r, kg, m, k)
                                                                    .abs(),
                                                            );
                                                            kg += step;
                                                        }
                                                        ms
                                                    }
                                                };
                                                let prod = (row_err_f32[r] as f64) * max_sc;
                                                row_err_f32[r] = if prod == 0.0 {
                                                    0.0
                                                } else {
                                                    ((prod as f32).max(0.0)).next_up()
                                                };
                                            }
                                        }
                                    }
                                    host_funnel = Some(PreboundHostFunnel {
                                        entries: entries.to_vec(),
                                        row_err_f32,
                                        scale: aux_comp.scale.map(|c| c.into_owned()),
                                        qzeros: aux_comp.qzeros.map(|c| c.into_owned()),
                                        g_idx: aux_comp.g_idx.map(|c| c.into_owned()),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut fast = PrecompiledLinearFast::Fallback;
        let mut resident_guards: Vec<ResidentWeightGuard> = Vec::new();
        if self.active_backend == LSI4_BACKEND_HIP
            && desc.num_experts <= 1
            && (m * k) <= 1_000_000_000
        {
            if let Some(hip) = hip_ref {
                let aux = &resolved_aux;
                let passthrough_unwrapped = self.try_unwrap_direct_passthrough(
                    desc,
                    planes_ptr,
                    planes_len,
                    planes_loc,
                    aux.gptq_k_major,
                    Some(hip),
                    std::ptr::null_mut(),
                )?;
                let eff_compact_mode = !self.effective_is_strict(desc);
                let stage_rne_mc_bit: u32 = if hip.is_rdna4()
                    && (sibling_tag & LSI4_SIBLING_TAG_TORCH_STAGE_RNE) != 0
                {
                    LSI4_MC_CALL_TORCH_STAGE_RNE
                } else {
                    0u32
                };
                let output_referred_bit: u32 =
                    (if eff_compact_mode {
                        MC_CALL_COMPACT_MODE
                    } else {
                        0u32
                    }) | stage_rne_mc_bit;

                let upload_bias_once =
                    || -> Result<(*const c_void, u8, Option<HipBuffer<u8>>), String> {
                        match aux.bias_loc {
                            PtrLocation::HipDevice(dp) => {
                                Ok((dp as *const c_void, aux.bias_dtype, None))
                            }
                            PtrLocation::Host => {
                                let s = unsafe {
                                    std::slice::from_raw_parts(
                                        aux.bias_ptr as *const u8,
                                        aux.bias_len_bytes,
                                    )
                                };
                                let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                let p = b.as_raw_ptr() as *const c_void;
                                Ok((p, aux.bias_dtype, Some(b)))
                            }
                            PtrLocation::Null => Ok((std::ptr::null(), 0, None)),
                        }
                    };

                let canon_orig_u4 =
                    if passthrough_unwrapped.is_none() && hip.has_matrix_core_kernels() {
                        self.try_unpack_canon_sorted_u4_for_hip(
                            desc,
                            planes_ptr,
                            planes_len,
                            planes_loc,
                            aux,
                            hip,
                            std::ptr::null_mut(),
                        )?
                    } else {
                        None
                    };
                let eff_raw = passthrough_unwrapped.or_else(|| {
                    canon_orig_u4
                        .as_ref()
                        .map(|b| (b.as_ptr() as *const c_void, b.len(), PtrLocation::Host))
                });
                let eff_aux_storage;
                let eff_aux = if canon_orig_u4.is_some() {
                    eff_aux_storage = {
                        let mut a = aux.clone();
                        a.gptq_k_major = false;
                        a
                    };
                    &eff_aux_storage
                } else {
                    aux
                };

                if let Some((raw_ptr, raw_len, raw_loc)) = eff_raw {
                    if hip.has_matrix_core_kernels() {
                        if let Some(rplan) = self.try_get_or_build_raw_mc_hip_plan(
                            desc,
                            raw_ptr,
                            raw_len,
                            raw_loc,
                            eff_aux,
                            hip,
                            std::ptr::null_mut(),
                        )? {
                            let mut keep_w: Option<HipBuffer<u8>> = None;
                            let w_dev: *const c_void = if let Some(ref wb) = rplan.resident_w_buf {
                                wb.as_raw_ptr() as *const c_void
                            } else {
                                match raw_loc {
                                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                                    PtrLocation::Host => {
                                        let s = unsafe {
                                            std::slice::from_raw_parts(raw_ptr as *const u8, raw_len)
                                        };
                                        let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                        let p = wb.as_raw_ptr() as *const c_void;
                                        keep_w = Some(wb);
                                        p
                                    }
                                    PtrLocation::Null => std::ptr::null(),
                                }
                            };
                            if !w_dev.is_null() {
                                if let Some(g) = hip.acquire_resident_weight_region(w_dev as usize as u64, raw_len) {
                                    resident_guards.push(g);
                                }
                                let (bias_dev, bias_dtype, keep_bias) = upload_bias_once()?;
                                let perm_k_dev = rplan
                                    .perm_k_buf
                                    .as_ref()
                                    .map(|b| b.as_raw_ptr() as *const c_void)
                                    .unwrap_or(std::ptr::null());
                                let mc_plan_dev = rplan.mc_plan_buf.as_raw_ptr() as *const c_void;
                                let raw_flag = if rplan.is_raw_mode {
                                    MC_CALL_FLAG_RAW_MODE
                                } else {
                                    0
                                };
                                let k16_bit = Self::choose_k16_anchor_bit(desc, eff_aux);
                                self.register_sibling_group_req(
                                    sibling_tag,
                                    k as u32,
                                    rplan.nat_views,
                                    ACT_VIEW_NONE,
                                    false,
                                    k16_bit,
                                    0,
                                    0,
                                    None,
                                );
                                let fg_mode = rplan.fused_gemv_mode;
                                fast = PrecompiledLinearFast::MatrixCoreSingle {
                                    planes_dev: w_dev,
                                    mc_plan_dev,
                                    perm_k_dev,
                                    sign_mask_dev: std::ptr::null(),
                                    sign_seed_u64: 0,
                                    transform_kind: k16_bit,
                                    needs_nat: true,
                                    needs_h64: false,
                                    nat_views: rplan.nat_views,
                                    h64_views: ACT_VIEW_NONE,
                                    needs_x_h64_f32: false,
                                    bias_dev,
                                    bias_dtype,
                                    tensor_scale_secondary: eff_aux.tensor_scale_secondary,
                                    post_scale_f32: eff_aux.post_scale_f32,
                                    m: m as u32,
                                    k: k as u32,
                                    output_referred_bit: output_referred_bit | raw_flag | rplan.mc_fam_flags,
                                    fused_gemv_mode: fg_mode,
                                    _keep_v3: None,
                                    _keep_raw: Some(rplan),
                                    _keep_w: keep_w,
                                    _keep_bias: keep_bias,
                                };
                            }
                        }
                    }

                    if matches!(fast, PrecompiledLinearFast::Fallback)
                        && hip.has_hipblaslt()
                        && matches!(
                            desc.native_dtype,
                            LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32
                        )
                        && desc.transform_kind == 0
                        && aux.scale_ptr.is_null()
                        && aux.qzeros_ptr.is_null()
                        && aux.g_idx_ptr.is_null()
                        && !aux.gptq_k_major
                        && !aux.gptq_v1_plus_one
                        && aux.tensor_scale_secondary_f64.is_finite()
                        && aux.post_scale_f64.is_finite()
                    {
                        let mut keep_w: Option<HipBuffer<u8>> = None;
                        let w_dev: *const c_void = match raw_loc {
                            PtrLocation::HipDevice(dp) => dp as *const c_void,
                            PtrLocation::Host if (raw_len as u64) <= (self.vram_budget_bytes / 2) =>
                            {
                                let s = unsafe {
                                    std::slice::from_raw_parts(raw_ptr as *const u8, raw_len)
                                };
                                let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                let p = wb.as_raw_ptr() as *const c_void;
                                keep_w = Some(wb);
                                p
                            }
                            _ => std::ptr::null(),
                        };
                        if !w_dev.is_null() {
                            if let Some(g) = hip.acquire_resident_weight_region(w_dev as usize as u64, raw_len) {
                                resident_guards.push(g);
                            }
                            let (bias_dev, bias_dtype, keep_bias) = upload_bias_once()?;
                            fast = PrecompiledLinearFast::NativeFloatHipBlasLt {
                                w_dev,
                                bias_dev,
                                bias_dtype,
                                post_scale_f32: aux.tensor_scale_secondary * aux.post_scale_f32,
                                native_dtype: desc.native_dtype,
                                m,
                                k,
                                _keep_w: keep_w,
                                _keep_bias: keep_bias,
                            };
                        }
                    }
                }
                if matches!(fast, PrecompiledLinearFast::Fallback)
                    && passthrough_unwrapped.is_none()
                    && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
                    && (hip.has_matrix_core_kernels() || hip.has_v03_general_kernels())
                {
                    if let Some(plan) = self.try_get_or_build_v3_hip_plan_inner(
                        desc,
                        planes_ptr,
                        planes_len,
                        planes_loc,
                        aux,
                        hip,
                        std::ptr::null_mut(),
                        true,
                    )? {
                        if hip.has_matrix_core_kernels()
                            && plan.can_run_mc_gemm
                            && plan.mc_plan_buf.is_some()
                        {
                            let mut keep_w: Option<HipBuffer<u8>> = None;
                            let p_dev: *const c_void =
                                if let Some(ref b) = plan.resident_planes_buf {
                                    b.as_raw_ptr() as *const c_void
                                } else {
                                    match planes_loc {
                                        PtrLocation::HipDevice(dp) => dp as *const c_void,
                                        PtrLocation::Host => {
                                            let s = unsafe {
                                                std::slice::from_raw_parts(
                                                    planes_ptr as *const u8,
                                                    planes_len,
                                                )
                                            };
                                            let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                            let p = wb.as_raw_ptr() as *const c_void;
                                            keep_w = Some(wb);
                                            p
                                        }
                                        PtrLocation::Null => std::ptr::null(),
                                    }
                                };
                            if !p_dev.is_null() {
                                if let Some(g) = hip.acquire_resident_weight_region(p_dev as usize as u64, planes_len) {
                                    resident_guards.push(g);
                                }
                                let (mut bias_dev, mut bias_dtype, keep_bias) = upload_bias_once()?;
                                if bias_dev.is_null() {
                                    if let Some(ref eb) = plan.emb_bias_buf {
                                        bias_dev = eb.as_raw_ptr() as *const c_void;
                                        bias_dtype = plan.emb_bias_dtype;
                                    }
                                }
                                let sm_dev = plan
                                    .sign_mask_buf
                                    .as_ref()
                                    .map(|b| b.as_raw_ptr() as *const c_void)
                                    .unwrap_or(std::ptr::null());
                                let mc_plan_dev =
                                    plan.mc_plan_buf.as_ref().unwrap().as_raw_ptr() as *const c_void;
                                let k16_bit = Self::choose_k16_anchor_bit(desc, aux);
                                let h64_tk = if desc.transform_kind != 0 {
                                    desc.transform_kind as u32
                                } else {
                                    1u32
                                };
                                let tkind = h64_tk | k16_bit;
                                self.register_sibling_group_req(
                                    sibling_tag,
                                    k as u32,
                                    plan.nat_views,
                                    plan.h64_views,
                                    plan.needs_x_h64_f32,
                                    k16_bit,
                                    h64_tk,
                                    desc.sign_seed_u64,
                                    plan.sign_mask_buf.as_ref(),
                                );
                                let csr_bit =
                                    if plan.csr_ro_buf.is_some() || plan._h64_csr_ro_buf.is_some() {
                                        MC_CALL_INLINE_CSR
                                    } else {
                                        0
                                    };
                                let perm_k_dev = plan
                                    .perm_k_buf
                                    .as_ref()
                                    .map(|b| b.as_raw_ptr() as *const c_void)
                                    .unwrap_or(std::ptr::null());
                                let fg_mode = plan.fused_gemv_mode;
                                fast = PrecompiledLinearFast::MatrixCoreSingle {
                                    planes_dev: p_dev,
                                    mc_plan_dev,
                                    perm_k_dev,
                                    sign_mask_dev: sm_dev,
                                    sign_seed_u64: desc.sign_seed_u64,
                                    transform_kind: tkind,
                                    needs_nat: plan.needs_nat,
                                    needs_h64: plan.needs_h64,
                                    nat_views: plan.nat_views,
                                    h64_views: plan.h64_views,
                                    needs_x_h64_f32: plan.needs_x_h64_f32,
                                    bias_dev,
                                    bias_dtype,
                                    tensor_scale_secondary: aux.tensor_scale_secondary,
                                    post_scale_f32: aux.post_scale_f32,
                                    m: m as u32,
                                    k: k as u32,
                                    output_referred_bit: output_referred_bit | csr_bit | plan.mc_fam_flags,
                                    fused_gemv_mode: fg_mode,
                                    _keep_v3: Some(plan),
                                    _keep_raw: None,
                                    _keep_w: keep_w,
                                    _keep_bias: keep_bias,
                                };
                            }
                        } else if desc.transform_kind == 0
                            && !matches!(
                                desc.role,
                                r if r == TensorRole::MoeExpert3D as u8
                                    || r == TensorRole::MoeRouterGate as u8
                            )
                            && hip.has_v03_general_kernels()
                            && plan.row_err_buf.is_some()
                            && plan.has_plane_b
                            && plan.csr_ro_buf.is_none()
                            && (!TensorRole::is_projection_u8(desc.role) || plan.can_run_funnel_mc)
                            && (!plan.funnel_b_is_plane_b || plan.can_run_funnel_mc)
                        {
                            let mut keep_w: Option<HipBuffer<u8>> = None;
                            let p_dev: *const c_void =
                                if let Some(ref b) = plan.resident_planes_buf {
                                    b.as_raw_ptr() as *const c_void
                                } else {
                                    match planes_loc {
                                        PtrLocation::HipDevice(dp) => dp as *const c_void,
                                        PtrLocation::Host => {
                                            if (planes_len as u64) <= (self.vram_budget_bytes / 2) {
                                                let s = unsafe {
                                                    std::slice::from_raw_parts(
                                                        planes_ptr as *const u8,
                                                        planes_len,
                                                    )
                                                };
                                                let (wb, _) =
                                                    HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                                let p = wb.as_raw_ptr() as *const c_void;
                                                keep_w = Some(wb);
                                                p
                                            } else {
                                                std::ptr::null()
                                            }
                                        }
                                        PtrLocation::Null => std::ptr::null(),
                                    }
                                };
                            if !p_dev.is_null() {
                                if let Some(g) = hip.acquire_resident_weight_region(p_dev as usize as u64, planes_len) {
                                    resident_guards.push(g);
                                }
                                let (mut bias_dev, mut bias_dtype, keep_bias) = upload_bias_once()?;
                                if bias_dev.is_null() {
                                    if let Some(ref eb) = plan.emb_bias_buf {
                                        bias_dev = eb.as_raw_ptr() as *const c_void;
                                        bias_dtype = plan.emb_bias_dtype;
                                    }
                                }
                                if hip.has_rdna4_n1_funnel() {
                                    hip.with_stream_workspace(std::ptr::null_mut(), |ws| {
                                        ws.ensure_funnel_n1_wg_ws(hip, std::ptr::null_mut())
                                            .map(|_| ())
                                    })?;
                                }
                                fast = PrecompiledLinearFast::ExactFunnelHip {
                                    chunks: vec![(0, m, p_dev, keep_w, plan)],
                                    bias_dev,
                                    bias_dtype,
                                    m_total: m,
                                    k,
                                    _keep_bias: keep_bias,
                                };
                            }
                        }
                    }
                } else if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0
                    && (hip.has_matrix_core_kernels() || hip.has_v03_general_kernels())
                {
                    if let Ok(chunks) = self.parse_multi_chunk_dir_any_loc(
                        planes_ptr,
                        planes_len,
                        planes_loc,
                        hip,
                        std::ptr::null_mut(),
                    ) {
                        if hip.has_matrix_core_kernels() {
                            let mut chunk_items: Vec<(
                                usize,
                                usize,
                                *const c_void,
                                Option<HipBuffer<u8>>,
                                Arc<V3HipPlan>,
                            )> = Vec::with_capacity(chunks.len());
                            let mut row_cursor = 0usize;
                            let mut all_ok = !chunks.is_empty();
                            for &(rel_off, blen, chunk_rows) in &chunks {
                                let is_last_chunk = row_cursor + chunk_rows == m;
                                if chunk_rows == 0
                                    || (!is_last_chunk
                                        && (chunk_rows < 16 || (chunk_rows % 16) != 0))
                                    || row_cursor + chunk_rows > m
                                    || rel_off + blen > planes_len
                                {
                                    all_ok = false;
                                    break;
                                }
                                let Some(sub_aux) =
                                    slice_aux_for_row_chunk(aux, row_cursor, chunk_rows, k)
                                else {
                                    all_ok = false;
                                    break;
                                };
                                let mut sub_desc = *desc;
                                sub_desc.m_rows = chunk_rows as u32;
                                sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                                sub_desc.planes_byte_len = blen as u64;
                                let (sub_ptr, sub_loc) =
                                    offset_ptr_loc(planes_ptr, planes_loc, rel_off);
                                let Some(plan) = self.try_get_or_build_v3_hip_plan_inner(
                                    &sub_desc,
                                    sub_ptr,
                                    blen,
                                    sub_loc,
                                    &sub_aux,
                                    hip,
                                    std::ptr::null_mut(),
                                    true,
                                )?
                                else {
                                    all_ok = false;
                                    break;
                                };
                                if !plan.can_run_mc_gemm || plan.mc_plan_buf.is_some() == false {
                                    all_ok = false;
                                    break;
                                };
                                let (dev_p, keep_c) =
                                    if let Some(ref b) = plan.resident_planes_buf {
                                        (b.as_raw_ptr() as *const c_void, None)
                                    } else {
                                        match sub_loc {
                                            PtrLocation::HipDevice(dp) => {
                                                (dp as *const c_void, None)
                                            }
                                            PtrLocation::Host => {
                                                let s = unsafe {
                                                    std::slice::from_raw_parts(
                                                        sub_ptr as *const u8,
                                                        blen,
                                                    )
                                                };
                                                let (wb, _) =
                                                    HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                                let p = wb.as_raw_ptr() as *const c_void;
                                                (p, Some(wb))
                                            }
                                            PtrLocation::Null => {
                                                all_ok = false;
                                                break;
                                            }
                                        }
                                    };
                                if let Some(g) = hip.acquire_resident_weight_region(dev_p as usize as u64, blen) {
                                    resident_guards.push(g);
                                }
                                chunk_items.push((row_cursor, chunk_rows, dev_p, keep_c, plan));
                                row_cursor += chunk_rows;
                            }
                            if all_ok && row_cursor == m {
                                let (bias_dev, bias_dtype, keep_bias) = upload_bias_once()?;
                                let any_nat = chunk_items.iter().any(|c| c.4.needs_nat);
                                let any_h64 = chunk_items.iter().any(|c| c.4.needs_h64);
                                let union_nat_views =
                                    chunk_items.iter().fold(0u8, |acc, c| acc | c.4.nat_views);
                                let union_h64_views =
                                    chunk_items.iter().fold(0u8, |acc, c| acc | c.4.h64_views);
                                let any_xh64 = chunk_items.iter().any(|c| c.4.needs_x_h64_f32);
                                let sm_dev = chunk_items
                                    .iter()
                                    .find_map(|c| {
                                        c.4.sign_mask_buf
                                            .as_ref()
                                            .map(|b| b.as_raw_ptr() as *const c_void)
                                    })
                                    .unwrap_or(std::ptr::null());
                                let k16_bit = Self::choose_k16_anchor_bit(desc, aux);
                                let tkind = (if desc.transform_kind != 0 {
                                    desc.transform_kind as u32
                                } else {
                                    1u32
                                }) | k16_bit;
                                fast = PrecompiledLinearFast::MatrixCoreMultiChunk {
                                    chunks: chunk_items,
                                    sign_mask_dev: sm_dev,
                                    sign_seed_u64: desc.sign_seed_u64,
                                    transform_kind: tkind,
                                    any_nat,
                                    any_h64,
                                    union_nat_views,
                                    union_h64_views,
                                    any_xh64,
                                    bias_dev,
                                    bias_dtype,
                                    tensor_scale_secondary: aux.tensor_scale_secondary,
                                    post_scale_f32: aux.post_scale_f32,
                                    m_total: m,
                                    k,
                                    output_referred_bit,
                                    _keep_bias: keep_bias,
                                };
                            }
                        }

                        if matches!(fast, PrecompiledLinearFast::Fallback)
                            && desc.transform_kind == 0
                            && !matches!(
                                desc.role,
                                r if r == TensorRole::MoeExpert3D as u8
                                    || r == TensorRole::MoeRouterGate as u8
                            )
                            && (!TensorRole::is_projection_u8(desc.role)
                                || hip.has_matrix_core_kernels())
                            && hip.has_v03_general_kernels()
                            && (planes_len as u64) <= (self.vram_budget_bytes / 2)
                        {
                            let mut funnel_chunks: Vec<(
                                usize,
                                usize,
                                *const c_void,
                                Option<HipBuffer<u8>>,
                                Arc<V3HipPlan>,
                            )> = Vec::with_capacity(chunks.len());
                            let mut row_cursor = 0usize;
                            let mut all_ok = !chunks.is_empty();
                            for &(rel_off, blen, chunk_rows) in &chunks {
                                if chunk_rows == 0
                                    || row_cursor + chunk_rows > m
                                    || rel_off + blen > planes_len
                                {
                                    all_ok = false;
                                    break;
                                }
                                let Some(sub_aux) =
                                    slice_aux_for_row_chunk(aux, row_cursor, chunk_rows, k)
                                else {
                                    all_ok = false;
                                    break;
                                };
                                let mut sub_desc = *desc;
                                sub_desc.m_rows = chunk_rows as u32;
                                sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                                sub_desc.planes_byte_len = blen as u64;
                                let (sub_ptr, sub_loc) =
                                    offset_ptr_loc(planes_ptr, planes_loc, rel_off);
                                let Some(plan) = self.try_get_or_build_v3_hip_plan(
                                    &sub_desc,
                                    sub_ptr,
                                    blen,
                                    sub_loc,
                                    &sub_aux,
                                    hip,
                                    std::ptr::null_mut(),
                                )?
                                else {
                                    all_ok = false;
                                    break;
                                };
                                if plan.row_err_buf.is_none()
                                    || !plan.has_plane_b
                                    || plan.csr_ro_buf.is_some()
                                    || (plan.funnel_b_is_plane_b && !plan.can_run_funnel_mc)
                                {
                                    all_ok = false;
                                    break;
                                }
                                let (dev_p, keep_c) = match sub_loc {
                                    PtrLocation::HipDevice(dp) => (dp as *const c_void, None),
                                    PtrLocation::Host => {
                                        if let Some(ref b) = plan.resident_planes_buf {
                                            (b.as_raw_ptr() as *const c_void, None)
                                        } else {
                                            let s = unsafe {
                                                std::slice::from_raw_parts(
                                                    sub_ptr as *const u8,
                                                    blen,
                                                )
                                            };
                                            let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                            let p = wb.as_raw_ptr() as *const c_void;
                                            (p, Some(wb))
                                        }
                                    }
                                    PtrLocation::Null => {
                                        all_ok = false;
                                        break;
                                    }
                                };
                                if let Some(g) = hip.acquire_resident_weight_region(dev_p as usize as u64, blen) {
                                    resident_guards.push(g);
                                }
                                funnel_chunks.push((row_cursor, chunk_rows, dev_p, keep_c, plan));
                                row_cursor += chunk_rows;
                            }
                            if all_ok && row_cursor == m {
                                if hip.has_rdna4_n1_funnel() {
                                    hip.with_stream_workspace(std::ptr::null_mut(), |ws| {
                                        ws.ensure_funnel_n1_wg_ws(hip, std::ptr::null_mut())
                                            .map(|_| ())
                                    })?;
                                }
                                let (bias_dev, bias_dtype, keep_bias) = upload_bias_once()?;
                                fast = PrecompiledLinearFast::ExactFunnelHip {
                                    chunks: funnel_chunks,
                                    bias_dev,
                                    bias_dtype,
                                    m_total: m,
                                    k,
                                    _keep_bias: keep_bias,
                                };
                            }
                        }
                    }
                }
            }
        } else if self.active_backend == LSI4_BACKEND_VULKAN
            && desc.num_experts <= 1
            && (m * k) <= 1_000_000_000
        {
            if let Some(vk) = self.vulkan.as_ref() {
                if vk.has_v03_linear_shaders() {
                    let is_vk_moe_proj_role = matches!(
                        desc.role,
                        r if r == TensorRole::MoeExpert3D as u8
                            || r == TensorRole::MoeRouterGate as u8
                    );
                    if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
                        if let Ok(chunks) =
                            self.parse_multi_chunk_dir_vk(planes_ptr, planes_len, planes_loc, vk)
                        {
                            let mut chunk_items: Vec<(u32, u32, VulkanLinearChunkItem)> =
                                Vec::with_capacity(chunks.len());
                            let mut row_cursor = 0usize;
                            let mut all_ok = !chunks.is_empty();
                            for &(rel_off, blen, chunk_rows) in &chunks {
                                if chunk_rows == 0
                                    || row_cursor + chunk_rows > m
                                    || rel_off + blen > planes_len
                                {
                                    all_ok = false;
                                    break;
                                }
                                let Some(sub_aux) =
                                    slice_aux_for_row_chunk(&resolved_aux, row_cursor, chunk_rows, k)
                                else {
                                    all_ok = false;
                                    break;
                                };
                                let mut sub_desc = *desc;
                                sub_desc.m_rows = chunk_rows as u32;
                                sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                                sub_desc.planes_byte_len = blen as u64;
                                let (sub_ptr, sub_loc) =
                                    offset_ptr_loc(planes_ptr, planes_loc, rel_off);
                                if matches!(sub_loc, PtrLocation::Host)
                                    && sub_desc.sign_seed_u64 == 0
                                {
                                    let s = unsafe {
                                        std::slice::from_raw_parts(sub_ptr as *const u8, blen)
                                    };
                                    sub_desc.sign_seed_u64 =
                                        effective_v3_sign_seed(desc.sign_seed_u64, s);
                                }
                                let mut built: Option<VulkanLinearChunkItem> = None;
                                if !is_vk_moe_proj_role && sub_desc.transform_kind == 0 {
                                    if let Some(vkf) = self.try_build_vulkan_funnel_plan_full(
                                        &sub_desc,
                                        sub_ptr,
                                        blen,
                                        sub_loc,
                                        &sub_aux,
                                        vk,
                                    )? {
                                        built = Some(VulkanLinearChunkItem::Funnel(Arc::new(vkf)));
                                    }
                                }
                                if built.is_none() {
                                    if let Some(vkl) = self.try_build_vulkan_linear_plan(
                                        &sub_desc,
                                        sub_ptr,
                                        blen,
                                        sub_loc,
                                        &sub_aux,
                                        sibling_tag,
                                        vk,
                                    )? {
                                        built = Some(VulkanLinearChunkItem::Linear(Arc::new(vkl)));
                                    }
                                }
                                let Some(item) = built else {
                                    all_ok = false;
                                    break;
                                };
                                chunk_items.push((row_cursor as u32, chunk_rows as u32, item));
                                row_cursor += chunk_rows;
                            }
                            if all_ok && row_cursor == m {
                                let exec_ring = vk.create_command_graph_ring(8)?;
                                fast = PrecompiledLinearFast::VulkanMultiChunk(Arc::new(
                                    VulkanMultiChunkLinearPlan {
                                        exec_ring: Mutex::new(exec_ring),
                                        captured_nodes: Mutex::new(Vec::new()),
                                        unaligned_tmp: Mutex::new(None),
                                        chunks: chunk_items,
                                        m_total: m as u32,
                                        k: k as u32,
                                        _dmabuf_cache_guard: ClearDmabufCacheOnDrop(
                                            vk.dmabuf_cache_arc(),
                                        ),
                                    },
                                ));
                            }
                        }
                    } else {
                        if !is_vk_moe_proj_role && desc.transform_kind == 0 {
                            if let Some(vk_funnel) = self.try_build_vulkan_funnel_plan_full(
                                desc,
                                planes_ptr,
                                planes_len,
                                planes_loc,
                                &resolved_aux,
                                vk,
                            )? {
                                fast = PrecompiledLinearFast::ExactFunnelVulkan(Arc::new(vk_funnel));
                            }
                        }
                        if matches!(fast, PrecompiledLinearFast::Fallback) {
                            if let Some(vk_plan) = self.try_build_vulkan_linear_plan(
                                desc,
                                planes_ptr,
                                planes_len,
                                planes_loc,
                                &resolved_aux,
                                sibling_tag,
                                vk,
                            )? {
                                fast = PrecompiledLinearFast::VulkanLinear(Arc::new(vk_plan));
                            }
                        }
                    }
                }
            }
        }

        Ok(Lsi4LinearPlan {
            desc: *desc,
            planes_ptr,
            planes_len,
            aux_copy: aux_opt.copied(),
            resolved_aux,
            host_funnel,
            mem_flags,
            sibling_tag,
            fast,
            hip_api,
            gpu_launched: std::sync::atomic::AtomicBool::new(false),
            _keepalive: None,
            _resident_guards: resident_guards,
        })
    }

    /// Parse a Version 0.3 payload header and plane directory directly from a zero-copy imported
    /// DMA-BUF by reading only the compact leading prefix (`<= 512 B`, expanding to `dir_end` only
    /// when a payload carries `> 31` planes), guaranteeing zero bulk `Plane-A` device-to-host reads.
    ///
    /// Used by: `try_build_vulkan_linear_plan`, `try_build_vulkan_funnel_plan_full`,
    /// `try_build_vulkan_embed_plan`, `parse_vulkan_v3_proj_meta`, and `moe_executor`.
    /// Calls: `VulkanBackend::read_dmabuf_slice`.
    pub(super) fn read_v3_directory_from_dmabuf(
        vk: &VulkanBackend,
        dma: &VulkanImportedDmabuf,
        total_len: usize,
    ) -> Result<Option<(V3PayloadHeader, Vec<V3PlaneEntry>)>, String> {
        if total_len < size_of::<V3PayloadHeader>() {
            return Ok(None);
        }
        let prefix_len = total_len.min(512);
        let mut hdr_stack = [0u8; 512];
        vk.read_dmabuf_slice(dma, 0, &mut hdr_stack[..prefix_len])?;
        let hdr: V3PayloadHeader = bytemuck::pod_read_unaligned(&hdr_stack[0..8]);
        if !matches!(hdr.block_size, 16 | 64) {
            return Ok(None);
        }
        let n = hdr.num_planes as usize;
        if n == 0 {
            if total_len == size_of::<V3PayloadHeader>() && hdr.tag_fmt == 0 {
                return Ok(Some((hdr, Vec::new())));
            }
            return Ok(None);
        }
        if n > 256 {
            return Ok(None);
        }
        let Some(dir_end) = size_of::<V3PayloadHeader>()
            .checked_add(n.saturating_mul(size_of::<V3PlaneEntry>()))
        else {
            return Ok(None);
        };
        if dir_end > total_len {
            return Ok(None);
        }
        let dir_owned: Vec<u8>;
        let dir_slice: &[u8] = if dir_end <= prefix_len {
            &hdr_stack[..dir_end]
        } else {
            let mut dv = vec![0u8; dir_end];
            vk.read_dmabuf_slice(dma, 0, &mut dv)?;
            dir_owned = dv;
            &dir_owned
        };
        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let off = size_of::<V3PayloadHeader>() + i * size_of::<V3PlaneEntry>();
            let e: V3PlaneEntry =
                bytemuck::pod_read_unaligned(&dir_slice[off..off + size_of::<V3PlaneEntry>()]);
            let Some(end) = (e.offset_u32 as usize).checked_add(e.byte_len_u32 as usize) else {
                return Ok(None);
            };
            if end > total_len {
                return Ok(None);
            }
            entries.push(e);
        }
        Ok(Some((hdr, entries)))
    }

    /// Parse Version 0.3 swizzled Wave32 tile buckets, `block64` planes, optional two-plane
    /// `ENC_SPLIT3_BF16`, `H_64` rotation metadata (`sign_seed`, `sign_mask`, `H_64` `CSR`),
    /// `NAT_CSR` outliers, and embedded bias directly from host memory or a zero-copy imported
    /// `HipDevice` DMA-BUF (`0` CPU re-encode, `0` bulk `Plane-A` D2H), returning `Ok(None)` for
    /// `T7 Passthrough` / unsupported layouts.
    ///
    /// Used by: `moe_executor` Vulkan grouped & 4-launch `MoE` plan builders (`Core Rule 2`).
    /// Calls: `Self::parse_vulkan_v3_proj_meta_ex`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn parse_vulkan_v3_proj_meta(
        &self,
        desc: &TensorRuntimeDesc,
        m_total_rows: usize,
        k_cols: usize,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanParsedV3Proj>, String> {
        self.parse_vulkan_v3_proj_meta_ex(
            desc,
            m_total_rows,
            k_cols,
            planes_ptr,
            planes_len,
            planes_loc,
            None,
            false,
            false,
            false,
            aux,
            vk,
        )
    }

    /// Extended canonical Version 0.3 swizzled Wave32 tile + `block64` + two-plane `ENC_SPLIT3_BF16`
    /// + `H_64` metadata parser shared across `VulkanLinearPlan`, `VulkanEmbedPlan`, and Vulkan `MoE`
    /// (`Core Rule 1` & `Core Rule 2`: `0` CPU re-encode, `0` bulk `Plane-A` D2H).
    #[allow(clippy::too_many_arguments)]
    fn parse_vulkan_v3_proj_meta_ex(
        &self,
        desc: &TensorRuntimeDesc,
        m_total_rows: usize,
        k_cols: usize,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        split_plane_b: Option<(&[u8], usize)>,
        allow_split_plane_b: bool,
        allow_funnel_plane_b: bool,
        is_embed_bias_k: bool,
        aux: &ResolvedAux,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanParsedV3Proj>, String> {
        let d = desc.native_dtype;
        if m_total_rows == 0
            || k_cols == 0
            || aux.gptq_k_major
            || (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0
        {
            return Ok(None);
        }
        let expected_raw = dtype_byte_len(d, m_total_rows * k_cols);
        let mut planes_dmabuf: Option<Arc<VulkanImportedDmabuf>> = None;
        let host_slice_opt: Option<&[u8]>;
        let (hdr, entries): (V3PayloadHeader, Vec<V3PlaneEntry>) =
            if let Some((pb_tail, pb_base)) = split_plane_b {
                if pb_base > planes_len {
                    return Ok(None);
                }
                let dir_bytes_vec: Vec<u8> = match planes_loc {
                    PtrLocation::Host => {
                        let s = unsafe {
                            std::slice::from_raw_parts(planes_ptr as *const u8, pb_base)
                        };
                        if s.len() < size_of::<V3PayloadHeader>() {
                            return Ok(None);
                        }
                        let h: V3PayloadHeader = bytemuck::pod_read_unaligned(&s[0..8]);
                        if h.block_size != 64 || h.num_planes == 0 || h.num_planes > 256 {
                            return Ok(None);
                        }
                        let db = size_of::<V3PayloadHeader>()
                            + (h.num_planes as usize) * size_of::<V3PlaneEntry>();
                        if db > s.len() {
                            return Ok(None);
                        }
                        host_slice_opt = Some(s);
                        s[..db].to_vec()
                    }
                    PtrLocation::HipDevice(dp) => {
                        let dma = vk.import_hip_device_ptr_fresh(dp as *const c_void, pb_base)?;
                        let pfx_len = pb_base.min(512);
                        let mut hdr_stack = [0u8; 512];
                        vk.read_dmabuf_slice(&dma, 0, &mut hdr_stack[..pfx_len])?;
                        let h: V3PayloadHeader = bytemuck::pod_read_unaligned(&hdr_stack[0..8]);
                        if h.block_size != 64 || h.num_planes == 0 || h.num_planes > 256 {
                            return Ok(None);
                        }
                        let db = size_of::<V3PayloadHeader>()
                            + (h.num_planes as usize) * size_of::<V3PlaneEntry>();
                        if db > pb_base {
                            return Ok(None);
                        }
                        let dv = if db <= pfx_len {
                            hdr_stack[..db].to_vec()
                        } else {
                            let mut v = vec![0u8; db];
                            vk.read_dmabuf_slice(&dma, 0, &mut v)?;
                            v
                        };
                        planes_dmabuf = Some(dma);
                        host_slice_opt = None;
                        dv
                    }
                    PtrLocation::Null => return Ok(None),
                };
                let h_parsed: V3PayloadHeader = bytemuck::pod_read_unaligned(&dir_bytes_vec[0..8]);
                let Some((es, _)) = Self::parse_v3_split_prefix_directory(
                    &dir_bytes_vec,
                    pb_base,
                    pb_tail.len(),
                ) else {
                    return Ok(None);
                };
                (h_parsed, es)
            } else {
                match planes_loc {
                    PtrLocation::Host => {
                        let s = unsafe {
                            std::slice::from_raw_parts(planes_ptr as *const u8, planes_len)
                        };
                        if Self::is_raw_passthrough_bytes(desc, s, expected_raw) {
                            return Ok(None);
                        }
                        let (h, es) = match parse_v3_payload_directory_slice(s) {
                            Ok(v) => v,
                            Err(_) => return Ok(None),
                        };
                        host_slice_opt = Some(s);
                        (h, es.to_vec())
                    }
                    PtrLocation::HipDevice(dp) => {
                        let dma =
                            vk.import_hip_device_ptr_fresh(dp as *const c_void, planes_len)?;
                        let Some((h, es)) =
                            Self::read_v3_directory_from_dmabuf(vk, &dma, planes_len)?
                        else {
                            return Ok(None);
                        };
                        if planes_len == expected_raw
                            && ((desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0
                                || (h.num_planes == 0
                                    && ((desc.tier_mask & 1) == 0 || expected_raw > 8))
                                || (h.num_planes > 0 && !matches!(h.block_size, 16 | 64)))
                        {
                            return Ok(None);
                        }
                        planes_dmabuf = Some(dma);
                        host_slice_opt = None;
                        (h, es)
                    }
                    PtrLocation::Null => return Ok(None),
                }
            };
        if hdr.block_size != 64 {
            return Ok(None);
        }

        let prefix_cap = split_plane_b.map_or(planes_len, |(_, pb_base)| pb_base);
        let read_meta_slice = |off: usize, len: usize| -> Result<Vec<u8>, String> {
            let end = off
                .checked_add(len)
                .ok_or_else(|| "V3 metadata slice offset overflow".to_string())?;
            if let Some((pb_tail, pb_base)) = split_plane_b {
                if off >= pb_base {
                    let rel = off - pb_base;
                    let rel_end = rel
                        .checked_add(len)
                        .ok_or_else(|| "V3 split Plane-B slice overflow".to_string())?;
                    if rel_end > pb_tail.len() {
                        return Err("V3 split Plane-B slice out of bounds".to_string());
                    }
                    return Ok(pb_tail[rel..rel_end].to_vec());
                }
            }
            if end > prefix_cap {
                return Err(format!(
                    "V3 metadata slice [{}..{}] out of bounds (cap={})",
                    off, end, prefix_cap
                ));
            }
            if let Some(ref dma) = planes_dmabuf {
                let mut out = vec![0u8; len];
                vk.read_dmabuf_slice(dma, off, &mut out)?;
                Ok(out)
            } else {
                Ok(host_slice_opt.unwrap()[off..end].to_vec())
            }
        };

        let include_neg_zero_csr =
            is_embed_bias_k || (desc.flags & DESC_FLAG_TIED_EMBED_LM_HEAD) != 0;
        let push_exact_f64_csr =
            |dst: &mut Vec<(usize, usize, f32)>, rg: usize, kg: usize, val: f64, is_nz: bool| {
                if is_nz {
                    if include_neg_zero_csr {
                        dst.push((rg, kg, f32::from_bits(0x8000_0000u32)));
                    }
                    return;
                }
                let hi = val as f32;
                dst.push((rg, kg, hi));
                if hi.is_finite() && val.is_finite() {
                    let rem1 = val - (hi as f64);
                    let lo1 = rem1 as f32;
                    if lo1 != 0.0 {
                        dst.push((rg, kg, lo1));
                        let lo2 = (rem1 - (lo1 as f64)) as f32;
                        if lo2 != 0.0 {
                            dst.push((rg, kg, lo2));
                        }
                    }
                }
            };

        let mut swizzled_a: Vec<V3PlaneEntry> = Vec::new();
        let mut block64_a: Vec<V3PlaneEntry> = Vec::new();
        let mut plane_b_entries: Vec<V3PlaneEntry> = Vec::new();
        let mut exec_meta_entry: Option<V3PlaneEntry> = None;
        let mut bias_entry: Option<V3PlaneEntry> = None;
        let mut sign_seed_entry: Option<V3PlaneEntry> = None;
        let mut sign_mask_entry: Option<V3PlaneEntry> = None;
        let mut any_h64 = desc.transform_kind != 0;
        let mut csr_outliers: Vec<(usize, usize, f32)> = Vec::new();
        let mut h64_csr_outliers: Vec<(usize, usize, u64)> = Vec::new();
        let mut saw_nat_csr_plane = false;

        for &e in &entries {
            if e.tier_id == PLANE_ID_GPU_EXEC_META {
                exec_meta_entry = Some(e);
                continue;
            }
            if e.tier_id == PLANE_TIER_BIAS {
                bias_entry = Some(e);
                continue;
            }
            if e.tier_id == PLANE_TIER_SIGN_MASK {
                if e.encoding == ENC_SIGN_MASK && e.byte_len_u32 == 8 {
                    sign_seed_entry = Some(e);
                } else if e.byte_len_u32 >= 8 {
                    sign_mask_entry = Some(e);
                }
                continue;
            }
            if e.tier_id == PLANE_TIER_ROW_ENVELOPE
                || e.tier_id == crate::common::gpu_abi_layout::PLANE_TIER_W_SUM
                || (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
            {
                continue;
            }
            if (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
                if e.encoding != ENC_SPLIT3_BF16 {
                    return Ok(None);
                }
                plane_b_entries.push(e);
                continue;
            }
            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 {
                let is_h64_csr = (e.plane_flags & PLANE_FLAG_H64) != 0;
                if is_h64_csr {
                    any_h64 = true;
                } else {
                    saw_nat_csr_plane = true;
                }
                let pslice = read_meta_slice(e.offset_u32 as usize, e.byte_len_u32 as usize)?;
                let cnt = csr_patch_record_count(&pslice, e.elem_dtype)?;
                for ri in 0..cnt {
                    let (elem_idx, val, is_nz) =
                        decode_csr_patch_record_f64(&pslice, ri, e.elem_dtype);
                    let rg = elem_idx / k_cols;
                    let kg = elem_idx % k_cols;
                    if rg < m_total_rows && kg < k_cols {
                        if is_h64_csr {
                            if !is_nz {
                                h64_csr_outliers.push((rg, kg, val.to_bits()));
                            }
                        } else {
                            push_exact_f64_csr(&mut csr_outliers, rg, kg, val, is_nz);
                        }
                    }
                }
                continue;
            }
            if (e.plane_flags & PLANE_FLAG_H64) != 0 {
                any_h64 = true;
            }
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                swizzled_a.push(e);
            } else if is_vulkan_block64_a_enc(e.encoding) {
                block64_a.push(e);
            } else {
                return Ok(None);
            }
        }

        if swizzled_a.is_empty() && block64_a.is_empty() && h64_csr_outliers.is_empty() {
            return Ok(None);
        }

        let bias_elem_need = if is_embed_bias_k {
            k_cols
        } else {
            m_total_rows
        };
        let embedded_bias_early = if let Some(be) = bias_entry {
            let blen = be.byte_len_u32 as usize;
            if blen >= dtype_byte_len(be.elem_dtype, bias_elem_need) {
                Some((read_meta_slice(be.offset_u32 as usize, blen)?, be.elem_dtype))
            } else {
                None
            }
        } else {
            None
        };

        let mut exec_meta_dir_a: Option<Vec<u32>> = None;
        let mut exec_meta_dir_b: Option<Vec<u32>> = None;
        let mut exec_meta_sign_seed: u64 = 0;
        let mut exec_meta_sign_mask: Option<Vec<u8>> = None;
        let mut exec_meta_tkind: u8 = 0;
        let total_b64 = if !swizzled_a.is_empty() {
            (m_total_rows.div_ceil(16) * 16 * k_cols.div_ceil(64))
                .max((m_total_rows * k_cols).div_ceil(64))
                .max(1)
        } else {
            (m_total_rows * k_cols).div_ceil(64).max(1)
        };

        if let Some(meta_ent) = exec_meta_entry {
            let m_off = meta_ent.offset_u32 as usize;
            let m_len = meta_ent.byte_len_u32 as usize;
            if m_off % 256 == 0
                && m_len >= LSI4_GPU_EXEC_META_HEADER_BYTES
                && m_off.saturating_add(m_len) <= prefix_cap
            {
                let hdr_bytes = read_meta_slice(m_off, LSI4_GPU_EXEC_META_HEADER_BYTES)?;
                let meta_hdr: Lsi4GpuExecMeta = bytemuck::pod_read_unaligned(&hdr_bytes);
                if meta_hdr.magic_u32 == LSI4_GPU_EXEC_META_MAGIC
                    && meta_hdr.version_u16 == LSI4_GPU_EXEC_META_VERSION
                    && meta_hdr.header_bytes_u16 == LSI4_GPU_EXEC_META_HEADER_BYTES as u16
                {
                    exec_meta_sign_seed = meta_hdr.sign_seed_u64;
                    exec_meta_tkind = meta_hdr.transform_kind_u8;
                    let has_outliers = !saw_nat_csr_plane
                        && (meta_hdr.meta_flags_u32
                            & (LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS
                                | LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS))
                            != 0
                        && meta_hdr.outlier_strips_count_u32 > 0;
                    let need_dir_a = !block64_a.is_empty()
                        && !(block64_a.len() == 1
                            && (block64_a[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0)
                        && meta_hdr.blk_dir_a_off_u32 != 0
                        && (meta_hdr.blk_dir_count_u32 as usize) == total_b64;
                    let need_dir_b = !plane_b_entries.is_empty()
                        && !(plane_b_entries.len() == 1
                            && (plane_b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0)
                        && meta_hdr.blk_dir_b_off_u32 != 0
                        && (meta_hdr.blk_dir_count_u32 as usize) == total_b64;
                    let need_sm = any_h64
                        && meta_hdr.sign_mask_off_u32 != 0
                        && meta_hdr.sign_mask_bytes_u32 >= 8;

                    if has_outliers || need_dir_a || need_dir_b || need_sm {
                        let meta_bytes = read_meta_slice(m_off, m_len)?;
                        if let Ok((_, valid_hdr, mslice)) =
                            parse_gpu_exec_meta_slice(m_off, &meta_bytes)
                        {
                            if has_outliers && !saw_nat_csr_plane {
                                let _ = visit_dyadic_outliers_in_meta(
                                    &valid_hdr,
                                    mslice,
                                    |rg, kg, vf, is_nz| {
                                        if rg < m_total_rows && kg < k_cols {
                                            push_exact_f64_csr(
                                                &mut csr_outliers,
                                                rg,
                                                kg,
                                                vf,
                                                is_nz,
                                            );
                                        }
                                    },
                                );
                            }
                            let dir_bytes = total_b64 * 8;
                            if need_dir_a {
                                let off_a = valid_hdr.blk_dir_a_off_u32 as usize;
                                if off_a.saturating_add(dir_bytes) <= mslice.len() {
                                    let mut w = vec![0u32; total_b64 * 2];
                                    w.copy_from_slice(bytemuck::cast_slice(
                                        &mslice[off_a..off_a + dir_bytes],
                                    ));
                                    exec_meta_dir_a = Some(w);
                                }
                            }
                            if need_dir_b {
                                let off_b = valid_hdr.blk_dir_b_off_u32 as usize;
                                if off_b.saturating_add(dir_bytes) <= mslice.len() {
                                    let mut w = vec![0u32; total_b64 * 2];
                                    w.copy_from_slice(bytemuck::cast_slice(
                                        &mslice[off_b..off_b + dir_bytes],
                                    ));
                                    exec_meta_dir_b = Some(w);
                                }
                            }
                            if need_sm {
                                let sm_off = valid_hdr.sign_mask_off_u32 as usize;
                                let sm_len = valid_hdr.sign_mask_bytes_u32 as usize;
                                if sm_off.saturating_add(sm_len) <= mslice.len() {
                                    exec_meta_sign_mask =
                                        Some(mslice[sm_off..sm_off + sm_len].to_vec());
                                }
                            }
                        }
                    }
                }
            }
        }

        let sign_seed_u64 = if desc.sign_seed_u64 != 0 {
            desc.sign_seed_u64
        } else if exec_meta_sign_seed != 0 {
            exec_meta_sign_seed
        } else if let Some(se) = sign_seed_entry {
            let sb = read_meta_slice(se.offset_u32 as usize, 8)?;
            u64::from_le_bytes(sb[0..8].try_into().unwrap())
        } else {
            0
        };

        let sign_mask_bytes = if !any_h64 {
            None
        } else if let Some(sm) = exec_meta_sign_mask {
            Some(sm)
        } else if let Some(sme) = sign_mask_entry {
            Some(read_meta_slice(
                sme.offset_u32 as usize,
                sme.byte_len_u32 as usize,
            )?)
        } else {
            None
        };

        let transform_kind = if any_h64 {
            if desc.transform_kind != 0 {
                desc.transform_kind as u32
            } else if exec_meta_tkind != 0 {
                exec_meta_tkind as u32
            } else {
                1u32
            }
        } else {
            0u32
        };

        let has_block64_a = !block64_a.is_empty();
        let has_plane_b = !plane_b_entries.is_empty();
        let mut is_funnel_plane_b = false;
        let mut plane_b_split = false;
        let mut plane_b_base_u32 = 0u32;
        let mut plane_b_byte_len = 0u32;
        let mut plane_b_tail_bytes: Option<Vec<u8>> = None;
        let mut planes_a_len = prefix_cap;

        if has_plane_b {
            if plane_b_entries.len() == 1
                && (plane_b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
                && !swizzled_a.is_empty()
                && block64_a.is_empty()
            {
                let pbe = plane_b_entries[0];
                if (pbe.byte_len_u32 as usize) < 16 {
                    return Ok(None);
                }
                let pbhdr = read_meta_slice(pbe.offset_u32 as usize, 16)?;
                if is_split3_plane_b(&pbhdr) {
                    if !allow_funnel_plane_b {
                        return Ok(None);
                    }
                    is_funnel_plane_b = true;
                }
            }
            if is_funnel_plane_b {
                let pbe = plane_b_entries[0];
                let pbs = read_meta_slice(pbe.offset_u32 as usize, pbe.byte_len_u32 as usize)?;
                plane_b_byte_len = pbs.len() as u32;
                plane_b_base_u32 = pbe.offset_u32;
                plane_b_split = true;
                plane_b_tail_bytes = Some(pbs);
                let max_non_b_end = entries
                    .iter()
                    .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) == 0)
                    .map(|e| (e.offset_u32 as usize).saturating_add(e.byte_len_u32 as usize))
                    .max()
                    .unwrap_or(0);
                let pb_off = pbe.offset_u32 as usize;
                if split_plane_b.is_none() && pb_off >= max_non_b_end && (pb_off % 4) == 0 {
                    planes_a_len = pb_off;
                }
            } else if let Some((pb_tail, pb_base)) = split_plane_b {
                let max_b_end = plane_b_entries
                    .iter()
                    .map(|e| (e.offset_u32 as usize).saturating_add(e.byte_len_u32 as usize))
                    .max()
                    .unwrap_or(pb_base);
                let b_len = max_b_end.saturating_sub(pb_base);
                if b_len == 0 || b_len > pb_tail.len() {
                    return Ok(None);
                }
                plane_b_split = true;
                plane_b_base_u32 = pb_base as u32;
                plane_b_byte_len = b_len as u32;
                plane_b_tail_bytes = Some(pb_tail[..b_len].to_vec());
                planes_a_len = pb_base;
            } else if allow_split_plane_b {
                let min_b_off = plane_b_entries
                    .iter()
                    .map(|e| e.offset_u32 as usize)
                    .min()
                    .unwrap_or(0);
                let max_b_end = plane_b_entries
                    .iter()
                    .map(|e| (e.offset_u32 as usize).saturating_add(e.byte_len_u32 as usize))
                    .max()
                    .unwrap_or(0);
                let max_non_b_end = entries
                    .iter()
                    .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) == 0)
                    .map(|e| (e.offset_u32 as usize).saturating_add(e.byte_len_u32 as usize))
                    .max()
                    .unwrap_or(0);
                let dir_end =
                    size_of::<V3PayloadHeader>() + entries.len() * size_of::<V3PlaneEntry>();
                if min_b_off >= dir_end
                    && min_b_off >= max_non_b_end
                    && (min_b_off % 4) == 0
                    && max_b_end > min_b_off
                    && max_b_end <= planes_len
                {
                    let b_len = max_b_end - min_b_off;
                    let pbs = read_meta_slice(min_b_off, b_len)?;
                    plane_b_split = true;
                    plane_b_base_u32 = min_b_off as u32;
                    plane_b_byte_len = b_len as u32;
                    plane_b_tail_bytes = Some(pbs);
                    planes_a_len = min_b_off;
                }
            }
        }

        let (blk_dir_a_opt, uni_a_off, uni_a_meta, uni_a_stride) = if has_block64_a {
            build_vulkan_v3_block64_dir_zero_d2h(
                &block64_a,
                total_b64,
                exec_meta_dir_a,
                &read_meta_slice,
            )?
        } else {
            (None, 0, BLK_META_ZERO_SENTINEL, 0)
        };

        let (blk_dir_b_opt, uni_b_off, uni_b_meta, uni_b_stride) = if has_plane_b && !is_funnel_plane_b {
            build_vulkan_v3_block64_dir_zero_d2h(
                &plane_b_entries,
                total_b64,
                exec_meta_dir_b,
                &read_meta_slice,
            )?
        } else {
            (None, 0, BLK_META_ZERO_SENTINEL, 0)
        };

        let eff_zero_dtype = if matches!(aux.zero_dtype, LSI4_DTYPE_I32 | LSI4_DTYPE_U32)
            && (m_total_rows % 8 == 0)
        {
            LSI4_DTYPE_U4_PACKED
        } else {
            aux.zero_dtype
        };
        let scale_cfg: u32 = (aux.scale_dtype as u32)
            | ((eff_zero_dtype as u32) << 8)
            | ((aux.scale_mode & 0xFF) << 16)
            | (if aux.gptq_v1_plus_one { 1u32 << 24 } else { 0 });
        let group_size_pk: u32 = if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
            ((aux.block_k & 0xFFFF) | ((aux.block_n & 0xFFFF) << 16)) as u32
        } else {
            (aux.group_size & 0xFFFF) as u32
        };

        let num_tiles_m = m_total_rows.div_ceil(16);
        let num_b64_col = k_cols.div_ceil(64);
        let total_tiles = num_tiles_m * num_b64_col;
        let has_companion = !aux.scale_ptr.is_null() || !aux.qzeros_ptr.is_null();
        let comp_k16 = has_companion
            && matches!(
                aux.scale_mode,
                COMP_SCALE_PER_BLK16
                    | COMP_SCALE_PER_BLK16_ALT4
                    | COMP_SCALE_PER_BLK16_ALT5
                    | COMP_SCALE_BLOCK2D_INV
                    | COMP_SCALE_GROUP_ROWMAJ
                    | COMP_SCALE_GROUP_KMAJ
            )
            && (if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                aux.block_k
            } else {
                aux.group_size
            }) <= 16;
        let per_row_comp_only =
            has_companion && aux.scale_mode == COMP_SCALE_PER_ROW && aux.zero_dtype == 0;
        let sub64_comp = has_companion && !per_row_comp_only;

        let mut buckets_words: Vec<u32> =
            Vec::with_capacity(swizzled_a.len() * MC_BUCKET_STRIDE_WORDS);
        let mut parsed_swiz: Vec<(V3PlaneEntry, SwizzledTilePlaneHeader)> =
            Vec::with_capacity(swizzled_a.len());
        let mut all_bf16_fast = d == LSI4_DTYPE_BF16
            && !has_companion
            && !has_block64_a
            && !has_plane_b
            && !any_h64
            && !swizzled_a.is_empty();
        let mut all_fp16_fast = d == LSI4_DTYPE_F16
            && !has_companion
            && !has_block64_a
            && !has_plane_b
            && !any_h64
            && !swizzled_a.is_empty();
        let mut all_swiz_int_unpack = d != LSI4_DTYPE_F32
            && d != LSI4_DTYPE_F64
            && !has_block64_a
            && !has_plane_b
            && h64_csr_outliers.is_empty()
            && !swizzled_a.is_empty();

        for &e in &swizzled_a {
            if (e.byte_len_u32 as usize) < 32 {
                return Ok(None);
            }
            let shdr_bytes = read_meta_slice(e.offset_u32 as usize, 32)?;
            let shdr = parse_swizzled_tile_plane_header(&shdr_bytes)?;
            if !(matches!(shdr.scale_fmt, 0 | 1 | 2 | 5)
                && (matches!(
                    shdr.subfmt,
                    0 | 21
                        | 22
                        | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_SPLIT8_6P5
                        | TILE_SUBFMT_BF16_TAPERED10
                        | TILE_SUBFMT_BF16_TAPERED9
                        | TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT
                ) || (shdr.subfmt == 16 && shdr.weight_slice_count == 6)))
            {
                all_bf16_fast = false;
            }
            if !(matches!(shdr.scale_fmt, 0 | 1 | 2 | 5)
                && (matches!(shdr.subfmt, 0 | 19 | 23)
                    || (shdr.subfmt == 16 && shdr.weight_slice_count == 7)))
            {
                all_fp16_fast = false;
            }
            if !is_vulkan_swiz_int_unpack_subfmt(shdr.subfmt) {
                all_swiz_int_unpack = false;
            }
            let cfg4 = (shdr.subfmt as u32)
                | ((shdr.scale_fmt as u32) << 8)
                | ((shdr.weight_slice_count as u32) << 16)
                | ((shdr.aux_stride_64 as u32) << 24);
            let is_bkt_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0 || desc.transform_kind != 0;
            let cfg5 = (e.elem_dtype as u32) | (if is_bkt_h64 { 1u32 << 8 } else { 0 });
            let mut bkt = [0u32; MC_BUCKET_STRIDE_WORDS];
            bkt[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
            bkt[MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = shdr.weight_slice_offset;
            bkt[MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
            bkt[MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
            bkt[MC_BUCKET_WORD_SUBFMT_CFG] = cfg4;
            bkt[MC_BUCKET_WORD_ELEM_H64_CFG] = cfg5;
            bkt[MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
            buckets_words.extend_from_slice(&bkt);
            parsed_swiz.push((e, shdr));
        }

        let tile_dir_words = if parsed_swiz.is_empty() {
            None
        } else {
            let is_uniform_single = !has_block64_a
                && parsed_swiz.len() == 1
                && parsed_swiz[0].1.idx_offset == 0
                && (parsed_swiz[0].1.tile_count as usize) == total_tiles;
            if is_uniform_single {
                None
            } else {
                let mut tdir = vec![0u32; total_tiles * 2];
                if has_block64_a {
                    for slot in tdir.chunks_exact_mut(2) {
                        slot[1] = TILE_DIR_FALLBACK_BLOCK64;
                    }
                }
                for (b_idx, &(e, shdr)) in parsed_swiz.iter().enumerate() {
                    if shdr.idx_offset == 0 {
                        for t_idx in 0..(shdr.tile_count as usize).min(total_tiles) {
                            tdir[t_idx * 2] = t_idx as u32;
                            tdir[t_idx * 2 + 1] = (b_idx as u32) | ((shdr.subfmt as u32) << 8);
                        }
                    } else {
                        let ioff = shdr.idx_offset as usize;
                        let cnt = shdr.tile_count as usize;
                        let idx_len = cnt.saturating_mul(4);
                        if ioff.saturating_add(idx_len) > e.byte_len_u32 as usize {
                            return Ok(None);
                        }
                        let idx_s = read_meta_slice((e.offset_u32 as usize) + ioff, idx_len)?;
                        for t_idx in 0..cnt {
                            let tid = read_u32_le(&idx_s, t_idx) as usize;
                            if tid < total_tiles {
                                tdir[tid * 2] = t_idx as u32;
                                tdir[tid * 2 + 1] =
                                    (b_idx as u32) | ((shdr.subfmt as u32) << 8);
                            }
                        }
                    }
                }
                Some(tdir)
            }
        };

        if planes_a_len < prefix_cap {
            if let PtrLocation::HipDevice(dp) = planes_loc {
                drop(planes_dmabuf);
                planes_dmabuf =
                    Some(vk.import_hip_device_ptr_fresh(dp as *const c_void, planes_a_len)?);
            }
        }

        let (csr_ro, csr_col, csr_val) = if !csr_outliers.is_empty() {
            csr_outliers.sort_by_key(|&(r, c, _)| (r, c));
            let mut row_off = vec![0u32; m_total_rows + 1];
            let mut col_idx = Vec::with_capacity(csr_outliers.len());
            let mut vals = Vec::with_capacity(csr_outliers.len());
            for &(r, c, v) in &csr_outliers {
                row_off[r + 1] += 1;
                col_idx.push(c as u32);
                vals.push(v);
            }
            for r in 0..m_total_rows {
                row_off[r + 1] += row_off[r];
            }
            (Some(row_off), Some(col_idx), Some(vals))
        } else {
            (None, None, None)
        };

        let gidx_canon_sorted = parsed_swiz
            .iter()
            .any(|&(e, _)| (e.plane_flags & PLANE_FLAG_GIDX_CANON_SORTED) != 0);
        let mut gidx_per_g16 = false;
        let mut gidx_has_perm_k = false;
        let gidx_bytes = if !aux.g_idx_ptr.is_null() && aux.g_idx_len_bytes > 0 {
            let gb = read_ptr_to_host_with_vk(
                aux.g_idx_ptr,
                aux.g_idx_len_bytes,
                aux.g_idx_loc,
                self.hip.as_ref(),
                Some(vk),
                std::ptr::null_mut(),
            )?;
            if gidx_canon_sorted {
                if !all_swiz_int_unpack {
                    return Ok(None);
                }
                let Some((g16, order)) = derive_canon_gidx_g16_and_perm(&gb, k_cols) else {
                    return Ok(None);
                };
                let mut combined = vec![0u32; k_cols * 2];
                combined[..g16.len()].copy_from_slice(&g16);
                combined[k_cols..k_cols * 2].copy_from_slice(&order);
                gidx_per_g16 = true;
                gidx_has_perm_k = true;
                Some(bytemuck::cast_slice(&combined).to_vec())
            } else {
                if gb.len() >= k_cols * 4 {
                    gidx_per_g16 = (0..(k_cols / 16)).all(|b16| {
                        let g0 = read_u32_le(&gb, b16 * 16);
                        (1..16).all(|j| read_u32_le(&gb, b16 * 16 + j) == g0)
                    });
                }
                Some(gb.into_owned())
            }
        } else {
            None
        };

        let has_h64_csr = !h64_csr_outliers.is_empty();
        let has_sign_mask = sign_mask_bytes.is_some();
        let mc_static_flags: u32 = (if has_companion {
            MC_STATIC_FLAG_HAS_COMPANION
        } else {
            0
        }) | (if has_h64_csr {
            MC_STATIC_FLAG_HAS_H64_CSR
        } else {
            0
        }) | (if csr_ro.is_some() {
            MC_STATIC_FLAG_HAS_NAT_CSR
        } else {
            0
        }) | (if comp_k16 { MC_STATIC_FLAG_COMP_K16 } else { 0 })
            | (if gidx_per_g16 {
                MC_STATIC_FLAG_G_IDX_PER_G16
            } else {
                0
            })
            | (if has_block64_a {
                VK_MC_FLAG_HAS_BLK64_A
            } else {
                0
            })
            | (if has_plane_b && !is_funnel_plane_b {
                VK_MC_FLAG_HAS_PLANE_B
            } else {
                0
            })
            | (if has_sign_mask {
                VK_MC_FLAG_HAS_SIGN_MASK
            } else {
                0
            })
            | (if any_h64 { VK_MC_FLAG_ANY_H64 } else { 0 })
            | (if plane_b_split && !is_funnel_plane_b {
                VK_MC_FLAG_PLANE_B_SPLIT
            } else {
                0
            })
            | (if gidx_has_perm_k {
                VK_MC_FLAG_GIDX_HAS_PERM_K
            } else {
                0
            });

        let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + buckets_words.len()];
        mc_words[VK_MC_WORD_UNI_A_OFF] = uni_a_off;
        mc_words[VK_MC_WORD_UNI_A_META] = uni_a_meta;
        mc_words[VK_MC_WORD_UNI_A_STRIDE] = uni_a_stride;
        mc_words[VK_MC_WORD_UNI_B_OFF] = uni_b_off;
        mc_words[VK_MC_WORD_UNI_B_META] = uni_b_meta;
        mc_words[VK_MC_WORD_UNI_B_STRIDE] = uni_b_stride;
        mc_words[VK_MC_WORD_PLANE_B_BASE] = plane_b_base_u32;
        mc_words[VK_MC_WORD_PLANE_B_LEN] = plane_b_byte_len;
        mc_words[VK_MC_WORD_SIGN_SEED_LO] = sign_seed_u64 as u32;
        mc_words[VK_MC_WORD_SIGN_SEED_HI] = (sign_seed_u64 >> 32) as u32;
        mc_words[MC_WORD_PLANES_BYTE_LEN] = planes_a_len as u32;
        mc_words[MC_WORD_COMPANION_DTYPE_CFG] = scale_cfg;
        mc_words[MC_WORD_GROUP_SIZE_PACKED] = group_size_pk;
        mc_words[MC_WORD_SCALE_COLS] = aux.scale_cols as u32;
        mc_words[MC_WORD_STATIC_FLAGS] = mc_static_flags;
        mc_words[MC_WORD_NUM_BUCKETS] = parsed_swiz.len() as u32;
        mc_words[MC_WORD_NATIVE_DTYPE] = d as u32;
        mc_words[MC_PLAN_HEADER_WORDS..].copy_from_slice(&buckets_words);

        if let Some(ref dir_a) = blk_dir_a_opt {
            mc_words[VK_MC_WORD_BLK_DIR_A_OFF] = mc_words.len() as u32;
            mc_words.extend_from_slice(dir_a);
        }
        if let Some(ref dir_b) = blk_dir_b_opt {
            mc_words[VK_MC_WORD_BLK_DIR_B_OFF] = mc_words.len() as u32;
            mc_words.extend_from_slice(dir_b);
        }
        if let Some(ref sm_bytes) = sign_mask_bytes {
            let sm_words_len = sm_bytes.len().div_ceil(4);
            let sm_off = mc_words.len();
            mc_words[VK_MC_WORD_SIGN_MASK_OFF] = sm_off as u32;
            mc_words.resize(sm_off + sm_words_len, 0u32);
            bytemuck::cast_slice_mut::<u32, u8>(&mut mc_words[sm_off..])[..sm_bytes.len()]
                .copy_from_slice(sm_bytes);
        }
        if has_h64_csr {
            h64_csr_outliers.sort_by_key(|&(r, c, _)| (r, c));
            let mut hro = vec![0u32; m_total_rows + 1];
            let mut hck = Vec::with_capacity(h64_csr_outliers.len());
            let mut hcv = Vec::with_capacity(h64_csr_outliers.len() * 2);
            for &(r, c, bits64) in &h64_csr_outliers {
                hro[r + 1] += 1;
                hck.push(c as u32);
                hcv.push(bits64 as u32);
                hcv.push((bits64 >> 32) as u32);
            }
            for r in 0..m_total_rows {
                hro[r + 1] += hro[r];
            }
            mc_words[VK_MC_WORD_H64_CSR_ROW_OFF] = mc_words.len() as u32;
            mc_words.extend_from_slice(&hro);
            mc_words[VK_MC_WORD_H64_CSR_COL_IDX_OFF] = mc_words.len() as u32;
            mc_words.extend_from_slice(&hck);
            mc_words[VK_MC_WORD_H64_CSR_VALS_OFF] = mc_words.len() as u32;
            mc_words.extend_from_slice(&hcv);
        }

        let pure_blk64_clz_fast_ok = matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && (k_cols % 64) == 0
            && has_block64_a
            && swizzled_a.is_empty()
            && !has_plane_b
            && !any_h64
            && !has_companion
            && csr_outliers.is_empty()
            && h64_csr_outliers.is_empty()
            && sign_mask_bytes.is_none()
            && desc.transform_kind == 0
            && block64_a.iter().all(|e| {
                (e.plane_flags & PLANE_FLAG_H64) == 0
                    && e.elem_dtype == d
                    && matches!(e.encoding, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ | ENC_PASSTHROUGH)
            });

        Ok(Some(VulkanParsedV3Proj {
            planes_dmabuf,
            planes_byte_len: planes_a_len,
            plane_b_tail_bytes,
            plane_b_byte_len,
            parsed_swiz,
            csr_outliers,
            mc_words,
            tile_dir_words,
            csr_ro,
            csr_col,
            csr_val,
            embedded_bias: embedded_bias_early,
            sign_mask_bytes,
            sign_seed_u64,
            transform_kind,
            has_block64_a,
            has_plane_b,
            any_h64,
            has_h64_csr,
            all_bf16_fast,
            all_fp16_fast,
            all_swiz_int_unpack,
            sub64_comp,
            pure_blk64_clz_fast_ok,
            gidx_per_g16,
            scale_cfg,
            group_size_pk,
            gidx_bytes,
        }))
    }

    /// Precompile a zero-parse `VulkanLinearPlan` for `T7 Passthrough` or Version 0.3 swizzled
    /// Wave32 tile / `block64` / two-plane `ENC_SPLIT3_BF16` / `H_64` (`T0..T6`) weights across all
    /// `7` input dtypes with zero dense float decompression and zero bulk D2H, delegating compressed
    /// Version 0.3 swizzled Wave32 tile parsing to `Self::parse_vulkan_v3_proj_meta_ex` (`Core Rule 2`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_build_vulkan_linear_plan(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        sibling_tag: u32,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanLinearPlan>, String> {
        self.try_build_vulkan_linear_plan_ex(
            desc,
            planes_ptr,
            planes_len,
            planes_loc,
            None,
            aux,
            sibling_tag,
            vk,
        )
    }

    /// Precompile a zero-parse `VulkanLinearPlan` with optional pre-split host-mapped `Plane-B` tail.
    #[allow(clippy::too_many_arguments)]
    fn try_build_vulkan_linear_plan_ex(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        split_plane_b: Option<(&[u8], usize)>,
        aux: &ResolvedAux,
        sibling_tag: u32,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanLinearPlan>, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        if m == 0 || k == 0 {
            return Ok(None);
        }
        let hip_ref = self.hip.as_ref();
        let upload_opt_aux = |ptr: *const c_void,
                              len: usize,
                              loc: PtrLocation,
                              label: &str|
         -> Result<Option<VulkanDeviceBuffer>, String> {
            if ptr.is_null() || len == 0 {
                return Ok(None);
            }
            let bytes =
                read_ptr_to_host_with_vk(ptr, len, loc, hip_ref, Some(vk), std::ptr::null_mut())?;
            Ok(Some(vk.create_ro_bytes_padded(label, &bytes)?))
        };

        let eff_zero_dtype = if matches!(aux.zero_dtype, LSI4_DTYPE_I32 | LSI4_DTYPE_U32)
            && (m % 8 == 0)
        {
            LSI4_DTYPE_U4_PACKED
        } else {
            aux.zero_dtype
        };
        let scale_cfg: u32 = (aux.scale_dtype as u32)
            | ((eff_zero_dtype as u32) << 8)
            | ((aux.scale_mode & 0xFF) << 16)
            | (if aux.gptq_v1_plus_one { 1u32 << 24 } else { 0 });
        let group_size_pk: u32 = if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
            ((aux.block_k & 0xFFFF) | ((aux.block_n & 0xFFFF) << 16)) as u32
        } else {
            (aux.group_size & 0xFFFF) as u32
        };
        let eff_is_strict = self.effective_is_strict(desc);

        // 1. Direct T7 Passthrough (raw unmodified weights, zero copy via DMA-BUF when HipDevice;
        // AutoGPTQ k-major packed `i32` tensors repack at load time to row-major `U4_PACKED` in
        // original `0..K` column order, preserving `256`-column chunk boundaries with raw `g_idx`).
        let passthrough_unwrapped = if split_plane_b.is_none() {
            self.try_unwrap_direct_passthrough(
                desc,
                planes_ptr,
                planes_len,
                planes_loc,
                aux.gptq_k_major,
                hip_ref,
                std::ptr::null_mut(),
            )?
        } else {
            None
        };
        if let Some((raw_ptr, raw_len, raw_loc)) = passthrough_unwrapped {
            let mut planes_buf = None;
            let mut planes_dmabuf = None;
            let mut eff_native_dtype = d;
            if aux.gptq_k_major {
                if m % 8 != 0 || k % 8 != 0 || raw_len < (m * k) / 2 {
                    return Ok(None);
                }
                let raw_host = read_ptr_to_host_with_vk(
                    raw_ptr,
                    raw_len,
                    raw_loc,
                    hip_ref,
                    Some(vk),
                    std::ptr::null_mut(),
                )?;
                let mut repacked_w = vec![0u8; (m * k) / 2];
                for r in 0..m {
                    let row_off = r * (k / 2);
                    for col in 0..k {
                        let w = read_u32_le(&raw_host, (col >> 3) * m + r);
                        let nib = ((w >> ((col & 7) * 4)) & 0xF) as u8;
                        let dst_idx = row_off + (col >> 1);
                        if (col & 1) == 0 {
                            repacked_w[dst_idx] |= nib;
                        } else {
                            repacked_w[dst_idx] |= nib << 4;
                        }
                    }
                }
                planes_buf = Some(vk.create_ro_bytes_padded("vk_gptq_repacked_w", &repacked_w)?);
                eff_native_dtype = LSI4_DTYPE_U4_PACKED;
            } else {
                match raw_loc {
                    PtrLocation::HipDevice(dp) => {
                        planes_dmabuf =
                            Some(vk.import_hip_device_ptr_fresh(dp as *const c_void, raw_len)?);
                    }
                    PtrLocation::Host => {
                        let s =
                            unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                        planes_buf = Some(vk.create_ro_bytes_padded("vk_raw_w", s)?);
                    }
                    PtrLocation::Null => return Ok(None),
                }
            }
            let mut raw_gidx_g16 = false;
            let g_idx_buf = if !aux.g_idx_ptr.is_null() && aux.g_idx_len_bytes > 0 {
                let gb = read_ptr_to_host_with_vk(
                    aux.g_idx_ptr,
                    aux.g_idx_len_bytes,
                    aux.g_idx_loc,
                    hip_ref,
                    Some(vk),
                    std::ptr::null_mut(),
                )?;
                if gb.len() >= k * 4 {
                    raw_gidx_g16 = (0..(k / 16)).all(|b16| {
                        let g0 = read_u32_le(&gb, b16 * 16);
                        (1..16).all(|j| read_u32_le(&gb, b16 * 16 + j) == g0)
                    });
                }
                Some(vk.create_ro_bytes_padded("vk_raw_gi", &gb)?)
            } else {
                None
            };
            let scale_buf =
                upload_opt_aux(aux.scale_ptr, aux.scale_len_bytes, aux.scale_loc, "vk_raw_sc")?;
            let qzeros_buf = upload_opt_aux(
                aux.qzeros_ptr,
                aux.qzeros_len_bytes,
                aux.qzeros_loc,
                "vk_raw_qz",
            )?;
            let bias_buf =
                upload_opt_aux(aux.bias_ptr, aux.bias_len_bytes, aux.bias_loc, "vk_raw_bias")?;
            let raw_mc_plan_buf = if scale_buf.is_some() || qzeros_buf.is_some() {
                let mut mw = [0u32; MC_PLAN_HEADER_WORDS];
                mw[MC_WORD_PLANES_BYTE_LEN] = raw_len as u32;
                mw[MC_WORD_COMPANION_DTYPE_CFG] = scale_cfg;
                mw[MC_WORD_GROUP_SIZE_PACKED] = group_size_pk;
                mw[MC_WORD_SCALE_COLS] = aux.scale_cols as u32;
                mw[MC_WORD_STATIC_FLAGS] = MC_STATIC_FLAG_HAS_COMPANION
                    | if raw_gidx_g16 {
                        MC_STATIC_FLAG_G_IDX_PER_G16
                    } else {
                        0
                    };
                mw[MC_WORD_NATIVE_DTYPE] = eff_native_dtype as u32;
                Some(vk.create_ro_bytes_padded("vk_raw_mc_plan", bytemuck::cast_slice(&mw))?)
            } else {
                None
            };
            let use_u128_raw = matches!(d, LSI4_DTYPE_F32 | LSI4_DTYPE_F64)
                || (scale_buf.is_some()
                    && !matches!(
                        aux.scale_mode,
                        COMP_SCALE_NONE
                            | COMP_SCALE_PER_ROW
                            | COMP_SCALE_GROUP_KMAJ
                            | COMP_SCALE_GROUP_ROWMAJ
                    ));
            let exec_ring = vk.create_command_graph_ring(8)?;
            return Ok(Some(VulkanLinearPlan {
                exec_ring: Mutex::new(exec_ring),
                captured_nodes: Mutex::new(Vec::new()),
                family: VulkanLinearFamily::RawPassthrough,
                planes_buf,
                planes_dmabuf,
                plane_b_host: None,
                plane_b_rel_off: 0,
                plane_b_byte_len: 0,
                mc_plan_buf: raw_mc_plan_buf,
                tile_dir_buf: None,
                sign_mask_buf: None,
                h64_scratch: Mutex::new(None),
                scale_buf,
                qzeros_buf,
                g_idx_buf,
                csr_ro_buf: None,
                csr_col_buf: None,
                csr_val_buf: None,
                bias_buf,
                bias_dtype: aux.bias_dtype,
                native_dtype: eff_native_dtype,
                tensor_scale_secondary: aux.tensor_scale_secondary,
                post_scale_f32: aux.post_scale_f32,
                m: m as u32,
                k: k as u32,
                scale_cfg,
                group_size_pk,
                scale_cols: aux.scale_cols as u32,
                sign_seed_u64: 0,
                transform_kind: 0,
                any_h64_swiz: false,
                has_h64_csr: false,
                gidx_g16: raw_gidx_g16,
                use_u128_companion: use_u128_raw,
                eff_is_strict,
                torch_stage_rne: false,
                supports_bf16_plane_a_draft: false,
                can_uni_split15_fast: false,
                can_uni_shifted_2bit_fast: false,
                can_uni_int8_funnel_n1: false,
                uni_tapered_subfmt: 0,
                fp16_inline_pc: None,
                tile_packed_csr: false,
                bf16_two_plane: None,
                bf16_two_plane_cast_scratch: Mutex::new(None),
                bf16_two_plane_embed_scratch: Mutex::new(None),
                _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
            }));
        }
        if aux.gptq_k_major {
            return Ok(None);
        }

        // 2. Version 0.3 swizzled Wave32 tile / block64 / two-plane ENC_SPLIT3_BF16 / H_64 compressed
        // payload (`T0..T6`, single canonical zero-D2H parser `Core Rule 2`).
        let Some(parsed) = self.parse_vulkan_v3_proj_meta_ex(
            desc,
            m,
            k,
            planes_ptr,
            planes_len,
            planes_loc,
            split_plane_b,
            true,
            false,
            false,
            aux,
            vk,
        )?
        else {
            return Ok(None);
        };

        let scale_buf =
            upload_opt_aux(aux.scale_ptr, aux.scale_len_bytes, aux.scale_loc, "vk_scale")?;
        let qzeros_buf = upload_opt_aux(
            aux.qzeros_ptr,
            aux.qzeros_len_bytes,
            aux.qzeros_loc,
            "vk_qzeros",
        )?;
        let g_idx_buf = if let Some(ref gb) = parsed.gidx_bytes {
            Some(vk.create_ro_bytes_padded("vk_gidx", gb)?)
        } else {
            None
        };
        let (bias_buf, bias_dtype) = if !aux.bias_ptr.is_null() && aux.bias_len_bytes > 0 {
            (
                upload_opt_aux(aux.bias_ptr, aux.bias_len_bytes, aux.bias_loc, "vk_bias")?,
                aux.bias_dtype,
            )
        } else if let Some((ref bvec, bdt)) = parsed.embedded_bias {
            (
                Some(vk.create_ro_bytes_padded("vk_emb_bias", bvec)?),
                bdt,
            )
        } else {
            (None, 0)
        };

        let total_tiles = m.div_ceil(16) * k.div_ceil(64);
        let is_uniform_single = parsed.tile_dir_words.is_none() && !parsed.has_block64_a;
        let tile_dir_buf = if let Some(ref tdir) = parsed.tile_dir_words {
            Some(vk.create_ro_bytes_padded("vk_tdir", bytemuck::cast_slice(tdir))?)
        } else {
            None
        };

        // Keep 3-buffer `(ro, ck, cv)` CSR layout whenever `DESC_FLAG_TIED_EMBED_LM_HEAD` is set
        // so `model_runner` `VkEmbedOp::BitLockTied` (`record_embed_gather_v3`) applies every
        // `FP16`/`BF16`/`FP32` outlier losslessly.
        let is_tied_embed_lm_head = (desc.flags & DESC_FLAG_TIED_EMBED_LM_HEAD) != 0;
        let no_dup_csr_rc = parsed
            .csr_outliers
            .windows(2)
            .all(|w| w[0].0 != w[1].0 || w[0].1 != w[1].1);
        let all_f16_exact_csr = !parsed.csr_outliers.is_empty()
            && no_dup_csr_rc
            && parsed.csr_outliers.iter().all(|&(_r, _c, v)| {
                let h16 = crate::common::float_formats::f32_to_f16_bits_rne_safe(v);
                ((h16 >> 10) & 0x1F) < 31
                    && crate::common::float_formats::f16_bits_to_f32(h16).to_bits() == v.to_bits()
            });
        let (csr_ro_buf, csr_col_buf, csr_val_buf, tile_packed_csr) = if !parsed.csr_outliers.is_empty() {
            let mut row_nnz_ok = true;
            if (!eff_is_strict || total_tiles > 128)
                && !is_tied_embed_lm_head
                && parsed.all_fp16_fast
                && d == LSI4_DTYPE_F16
                && k <= 65536
            {
                let mut rcnt = vec![0u32; m];
                for &(r, _, _) in &parsed.csr_outliers {
                    rcnt[r] += 1;
                    if rcnt[r] > 1024 {
                        row_nnz_ok = false;
                        break;
                    }
                }
            }
            let can_pack_f16_csr = (!eff_is_strict || total_tiles > 128)
                && !is_tied_embed_lm_head
                && parsed.all_fp16_fast
                && d == LSI4_DTYPE_F16
                && k <= 65536
                && row_nnz_ok
                && all_f16_exact_csr
                && parsed.csr_outliers.iter().all(|&(_r, c, _v)| c < 65536);
            let ro = parsed.csr_ro.as_ref().unwrap();
            if can_pack_f16_csr {
                let mut ro_vec = ro.clone();
                let mut packed_ck_f16 = Vec::with_capacity(parsed.csr_outliers.len());
                for &(_r, c, v) in &parsed.csr_outliers {
                    let h16 = crate::common::float_formats::f32_to_f16_bits_rne_safe(v) as u32;
                    packed_ck_f16.push((c as u32) | (h16 << 16));
                }
                let base_nnz = packed_ck_f16.len() as u32;
                let mut use_tile_packed = false;
                let num_b64 = k.div_ceil(64);
                if ro_vec.len() == m + 1
                    && ro_vec[m] == base_nnz
                    && total_tiles > 0
                    && total_tiles <= (1usize << 22)
                    && num_b64 > 0
                    && (base_nnz as usize) < 0x7FFF_0000
                {
                    let mut per_tile: Vec<Vec<(u8, u8, u16)>> = vec![Vec::new(); total_tiles];
                    for &(r, c, v) in &parsed.csr_outliers {
                        let tid = (r / 16) * num_b64 + (c / 64);
                        if tid < total_tiles {
                            let c_in_tile = (c & 63) as u8;
                            let lane32 =
                                ((((c_in_tile >> 3) & 1) << 4) | ((r & 15) as u8)) as u8;
                            let h16 = crate::common::float_formats::f32_to_f16_bits_rne_safe(v);
                            per_tile[tid].push((lane32, c_in_tile, h16));
                        }
                    }
                    let tile_ro_start = ro_vec.len();
                    ro_vec.resize(tile_ro_start + total_tiles * 2, 0u32);
                    let mut overflow = false;
                    let mut runs: Vec<(u8, usize, usize)> = Vec::with_capacity(32);
                    'tile_pack: for (tid, mut items) in per_tile.into_iter().enumerate() {
                        if items.is_empty() {
                            continue;
                        }
                        items.sort_by_key(|&(lane32, c_in_tile, _)| (lane32, c_in_tile));
                        runs.clear();
                        let mut lane_mask32 = 0u32;
                        let mut has_multi = false;
                        let mut i = 0usize;
                        while i < items.len() {
                            let l = items[i].0;
                            let start = i;
                            while i < items.len() && items[i].0 == l {
                                i += 1;
                            }
                            let cnt = i - start;
                            if cnt > 32 {
                                overflow = true;
                                break 'tile_pack;
                            }
                            if cnt >= 2 {
                                has_multi = true;
                            }
                            lane_mask32 |= 1u32 << (l as u32);
                            runs.push((l, start, i));
                        }
                        let ck_base = packed_ck_f16.len() as u32;
                        if ck_base >= 0x7FFF_F000u32 {
                            overflow = true;
                            break 'tile_pack;
                        }
                        if !has_multi {
                            for &(_, start, _) in &runs {
                                let (_, c_in_tile, h16) = items[start];
                                packed_ck_f16
                                    .push((c_in_tile as u32) | ((h16 as u32) << 16));
                            }
                            ro_vec[tile_ro_start + tid * 2] = ck_base;
                            ro_vec[tile_ro_start + tid * 2 + 1] = lane_mask32;
                        } else {
                            packed_ck_f16.resize((ck_base as usize) + runs.len(), 0u32);
                            for (rank, &(_, start, end)) in runs.iter().enumerate() {
                                let cnt = end - start;
                                if cnt == 1 {
                                    let (_, c_in_tile, h16) = items[start];
                                    packed_ck_f16[(ck_base as usize) + rank] =
                                        (c_in_tile as u32) | ((h16 as u32) << 16);
                                } else {
                                    let rel_off = (packed_ck_f16.len() as u32) - ck_base;
                                    if rel_off >= (1u32 << 20) {
                                        overflow = true;
                                        break 'tile_pack;
                                    }
                                    for &(_, c_in_tile, h16) in &items[start..end] {
                                        packed_ck_f16
                                            .push((c_in_tile as u32) | ((h16 as u32) << 16));
                                    }
                                    packed_ck_f16[(ck_base as usize) + rank] = 0x0040u32
                                        | ((((cnt - 2) as u32) & 0x1Fu32) << 7)
                                        | (rel_off << 12);
                                }
                            }
                            ro_vec[tile_ro_start + tid * 2] = ck_base | 0x8000_0000u32;
                            ro_vec[tile_ro_start + tid * 2 + 1] = lane_mask32;
                        }
                    }
                    if overflow {
                        ro_vec.truncate(tile_ro_start);
                        packed_ck_f16.truncate(base_nnz as usize);
                    } else {
                        use_tile_packed = true;
                    }
                }
                (
                    Some(vk.create_ro_bytes_padded("vk_csr_ro", bytemuck::cast_slice(&ro_vec))?),
                    Some(
                        vk.create_ro_bytes_padded(
                            "vk_csr_ck_f16",
                            bytemuck::cast_slice(&packed_ck_f16),
                        )?,
                    ),
                    None,
                    use_tile_packed,
                )
            } else {
                let ck = parsed.csr_col.as_ref().unwrap();
                let cv = parsed.csr_val.as_ref().unwrap();
                (
                    Some(vk.create_ro_bytes_padded("vk_csr_ro", bytemuck::cast_slice(ro))?),
                    Some(vk.create_ro_bytes_padded("vk_csr_ck", bytemuck::cast_slice(ck))?),
                    Some(vk.create_ro_bytes_padded("vk_csr_v", bytemuck::cast_slice(cv))?),
                    false,
                )
            }
        } else {
            (None, None, None, false)
        };

        let planes_host_slice_opt = if parsed.planes_dmabuf.is_some() {
            None
        } else {
            Some(unsafe {
                std::slice::from_raw_parts(planes_ptr as *const u8, parsed.planes_byte_len)
            })
        };
        let planes_buf = planes_host_slice_opt
            .map(|s| vk.create_ro_bytes_padded("vk_v3_planes", s))
            .transpose()?;
        let plane_b_host = if let Some(ref pbs) = parsed.plane_b_tail_bytes {
            Some(vk.create_mapped_host_buffer(pbs)?)
        } else {
            None
        };

        let can_uni_bf16_two_plane = d == LSI4_DTYPE_BF16
            && !parsed.has_block64_a
            && !parsed.has_plane_b
            && !parsed.any_h64
            && !parsed.has_h64_csr
            && csr_ro_buf.is_none()
            && scale_buf.is_none()
            && qzeros_buf.is_none()
            && g_idx_buf.is_none()
            && tile_dir_buf.is_none()
            && parsed.parsed_swiz.len() == 1
            && is_valid_bf16_two_plane_header(&parsed.parsed_swiz[0].0, &parsed.parsed_swiz[0].1, m, k);

        if can_uni_bf16_two_plane {
            let (e0, s0) = parsed.parsed_swiz[0];
            let bf16_two_plane = bind_bf16_two_plane_buffers(
                vk,
                planes_buf.as_ref(),
                parsed.planes_dmabuf.as_ref(),
                planes_host_slice_opt,
                &e0,
                &s0,
            )?;
            let exec_ring = vk.create_command_graph_ring(8)?;
            return Ok(Some(VulkanLinearPlan {
                exec_ring: Mutex::new(exec_ring),
                captured_nodes: Mutex::new(Vec::new()),
                family: VulkanLinearFamily::Bf16TwoPlane4Bit,
                planes_buf,
                planes_dmabuf: parsed.planes_dmabuf,
                plane_b_host,
                plane_b_rel_off: 0,
                plane_b_byte_len: parsed.plane_b_byte_len,
                mc_plan_buf: None,
                tile_dir_buf: None,
                sign_mask_buf: None,
                h64_scratch: Mutex::new(None),
                scale_buf: None,
                qzeros_buf: None,
                g_idx_buf: None,
                csr_ro_buf: None,
                csr_col_buf: None,
                csr_val_buf: None,
                bias_buf,
                bias_dtype,
                native_dtype: d,
                tensor_scale_secondary: aux.tensor_scale_secondary,
                post_scale_f32: aux.post_scale_f32,
                m: m as u32,
                k: k as u32,
                scale_cfg: parsed.scale_cfg,
                group_size_pk: parsed.group_size_pk,
                scale_cols: aux.scale_cols as u32,
                sign_seed_u64: 0,
                transform_kind: 0,
                any_h64_swiz: false,
                has_h64_csr: false,
                gidx_g16: false,
                use_u128_companion: false,
                eff_is_strict,
                torch_stage_rne: false,
                supports_bf16_plane_a_draft: false,
                can_uni_split15_fast: false,
                can_uni_shifted_2bit_fast: false,
                can_uni_int8_funnel_n1: false,
                uni_tapered_subfmt: 0,
                fp16_inline_pc: None,
                tile_packed_csr: false,
                bf16_two_plane: Some(bf16_two_plane),
                bf16_two_plane_cast_scratch: Mutex::new(None),
                bf16_two_plane_embed_scratch: Mutex::new(None),
                _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
            }));
        }

        let mc_plan_buf =
            Some(vk.create_ro_bytes_padded("vk_mc_plan", bytemuck::cast_slice(&parsed.mc_words))?);

        let all_csr_bf16_exact = parsed.csr_outliers.iter().all(|&(_, _, v)| {
            let vb = v.to_bits();
            (vb & 0xFFFF) == 0 && ((vb >> 23) & 0xFF) <= 246
        });
        let allow_bf16_strict_fast = can_allow_vulkan_bf16_strict_fast(
            d,
            csr_ro_buf.is_some(),
            total_tiles,
            all_csr_bf16_exact,
        );
        let family = select_v3_vulkan_linear_family(
            d,
            eff_is_strict,
            allow_bf16_strict_fast,
            parsed.has_block64_a,
            parsed.has_plane_b,
            parsed.any_h64,
            parsed.has_h64_csr,
            parsed.all_bf16_fast,
            parsed.all_fp16_fast,
            parsed.all_swiz_int_unpack,
        );

        let any_h64_swiz =
            matches!(family, VulkanLinearFamily::PrequantInt) && parsed.any_h64;
        let sign_mask_buf = if any_h64_swiz {
            if let Some(ref sm) = parsed.sign_mask_bytes {
                Some(vk.create_ro_bytes_padded("vk_lin_sign_mask", sm)?)
            } else {
                None
            }
        } else {
            None
        };

        let torch_stage_rne = ((sibling_tag & LSI4_SIBLING_TAG_TORCH_STAGE_RNE) != 0
            && matches!(family, VulkanLinearFamily::Bf16Fast)
            && parsed.parsed_swiz.iter().all(|&(_, shdr)| {
                matches!(
                    shdr.subfmt,
                    0 | 21
                        | 22
                        | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_SPLIT8_6P5
                        | TILE_SUBFMT_BF16_TAPERED10
                        | TILE_SUBFMT_BF16_TAPERED9
                        | TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT
                ) && matches!(shdr.scale_fmt, 0 | 5)
            })
            && all_csr_bf16_exact)
            || (matches!(family, VulkanLinearFamily::Fp16Fast) && all_f16_exact_csr);
        let supports_bf16_plane_a_draft = (matches!(family, VulkanLinearFamily::Bf16Fast)
            && !parsed.parsed_swiz.is_empty()
            && parsed.parsed_swiz.iter().all(|&(_, shdr)| {
                matches!(
                    shdr.subfmt,
                    0 | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_SPLIT8_6P5
                ) && matches!(shdr.scale_fmt, 0 | TILE_SCALE_EXP8_16)
            }))
            || (d == LSI4_DTYPE_BF16
                && matches!(family, VulkanLinearFamily::PrequantInt)
                && !parsed.parsed_swiz.is_empty()
                && csr_ro_buf.is_none()
                && !parsed.has_h64_csr
                && !parsed.has_plane_b
                && scale_buf.is_none()
                && qzeros_buf.is_none()
                && g_idx_buf.is_none());
        let can_uni_split15_fast = matches!(family, VulkanLinearFamily::Bf16Fast)
            && tile_dir_buf.is_none()
            && csr_ro_buf.is_none()
            && !parsed.has_h64_csr
            && (k % 64) == 0
            && parsed.parsed_swiz.len() == 1
            && {
                let (e0, s0) = parsed.parsed_swiz[0];
                s0.subfmt == TILE_SUBFMT_BF16_SPLIT15_6P6
                    && s0.scale_fmt == TILE_SCALE_EXP8_16
                    && s0.weight_slice_count == 4
                    && s0.aux_stride_64 == 8
                    && ((e0.offset_u32.wrapping_add(s0.weight_slice_offset)
                        | e0.offset_u32.wrapping_add(s0.aux_offset))
                        & 7)
                        == 0
            };
        let can_uni_shifted_2bit_fast = matches!(family, VulkanLinearFamily::Bf16Fast)
            && tile_dir_buf.is_none()
            && csr_ro_buf.is_none()
            && !parsed.has_h64_csr
            && (k % 64) == 0
            && parsed.parsed_swiz.len() == 1
            && {
                let (e0, s0) = parsed.parsed_swiz[0];
                s0.subfmt == TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT
                    && s0.scale_fmt == TILE_SCALE_EXP8_16
                    && s0.weight_slice_count == 5
                    && s0.aux_stride_64 == 0
                    && (e0.offset_u32.wrapping_add(s0.weight_slice_offset) & 7) == 0
                    && (e0.offset_u32.wrapping_add(s0.aux_offset) & 7) == 0
            };
        let can_uni_int8_funnel_n1 = matches!(family, VulkanLinearFamily::PrequantInt)
            && !any_h64_swiz
            && !parsed.has_h64_csr
            && tile_dir_buf.is_none()
            && csr_ro_buf.is_none()
            && scale_buf.is_none()
            && qzeros_buf.is_none()
            && g_idx_buf.is_none()
            && (k % 64) == 0
            && parsed.parsed_swiz.len() == 1
            && {
                let (e0, s0) = parsed.parsed_swiz[0];
                s0.subfmt == 7
                    && s0.scale_fmt == TILE_SCALE_EXP8_16
                    && s0.weight_slice_count == 4
                    && s0.aux_stride_64 == 0
                    && (e0.offset_u32.wrapping_add(s0.weight_slice_offset) & 7) == 0
                    && (e0.offset_u32.wrapping_add(s0.scale_offset) & 3) == 0
            };
        let uni_tapered_subfmt: u8 = if matches!(family, VulkanLinearFamily::Bf16Fast)
            && tile_dir_buf.is_none()
            && csr_ro_buf.is_none()
            && !parsed.has_h64_csr
            && (k % 64) == 0
            && parsed.parsed_swiz.len() == 1
        {
            let (e0, s0) = parsed.parsed_swiz[0];
            let weight_slice_off = e0.offset_u32.wrapping_add(s0.weight_slice_offset);
            let aux_off = e0.offset_u32.wrapping_add(s0.aux_offset);
            if s0.subfmt == TILE_SUBFMT_BF16_TAPERED9
                && s0.scale_fmt == TILE_SCALE_EXP8_16
                && s0.weight_slice_count == 4
                && s0.aux_stride_64 == 2
                && (weight_slice_off & 7) == 0
                && (aux_off & 3) == 0
            {
                TILE_SUBFMT_BF16_TAPERED9
            } else if s0.subfmt == TILE_SUBFMT_BF16_TAPERED10
                && s0.scale_fmt == TILE_SCALE_EXP8_16
                && s0.weight_slice_count == 4
                && s0.aux_stride_64 == 4
                && ((weight_slice_off | aux_off) & 7) == 0
            {
                TILE_SUBFMT_BF16_TAPERED10
            } else {
                0
            }
        } else {
            0
        };
        let fp16_inline_pc = if matches!(family, VulkanLinearFamily::Fp16Fast)
            && (k % 64 == 0)
            && (is_uniform_single || total_tiles <= 65534)
            && !parsed.parsed_swiz.is_empty()
            && parsed.parsed_swiz.len() <= 2
        {
            let (e0, s0) = parsed.parsed_swiz[0];
            let b0_weight_slice_off = e0.offset_u32.wrapping_add(s0.weight_slice_offset);
            let b0_sc_off = e0.offset_u32.wrapping_add(s0.scale_offset);
            let b0_cfg4 = (s0.subfmt as u32)
                | ((s0.scale_fmt as u32) << 8)
                | ((s0.weight_slice_count as u32) << 16)
                | ((s0.aux_stride_64 as u32) << 24);
            let b0_ok = (b0_weight_slice_off & 7) == 0
                && (b0_sc_off & 3) == 0
                && s0.subfmt == 23
                && s0.scale_fmt == 5;
            if !b0_ok {
                None
            } else if is_uniform_single {
                let mut words = [0u32; 13];
                words[0] = b0_cfg4;
                words[1] = b0_weight_slice_off >> 2;
                words[2] = b0_sc_off >> 2;
                words[7..13].fill(0xFFFF_FFFFu32);
                Some((0u32, words))
            } else if parsed.parsed_swiz.len() == 2 {
                let (e1, s1) = parsed.parsed_swiz[1];
                let b1_weight_slice_off = e1.offset_u32.wrapping_add(s1.weight_slice_offset);
                let b1_sc_off = e1.offset_u32.wrapping_add(s1.scale_offset);
                let b1_aux_off = e1.offset_u32.wrapping_add(s1.aux_offset);
                let b1_cfg4 = (s1.subfmt as u32)
                    | ((s1.scale_fmt as u32) << 8)
                    | ((s1.weight_slice_count as u32) << 16)
                    | ((s1.aux_stride_64 as u32) << 24);
                let b1_ok = (b1_weight_slice_off & 7) == 0
                    && (b1_sc_off & 3) == 0
                    && (b1_aux_off & 3) == 0
                    && s1.subfmt != 0;
                if let (true, Some(ref tdir)) = (b1_ok, &parsed.tile_dir_words) {
                    let mut b1_tids: Vec<u16> = Vec::new();
                    let mut valid = true;
                    for tid in 0..total_tiles {
                        let bmeta = tdir[tid * 2 + 1];
                        let b_idx = bmeta & 0xFF;
                        let dir_sub = (bmeta >> 8) & 0xFF;
                        if dir_sub == 0 {
                            valid = false;
                            break;
                        }
                        if b_idx == 1 {
                            if b1_tids.len() >= 12 {
                                valid = false;
                                break;
                            }
                            b1_tids.push(tid as u16);
                        } else if b_idx != 0 {
                            valid = false;
                            break;
                        }
                    }
                    if valid {
                        for tid in 0..total_tiles {
                            let rank = b1_tids.iter().filter(|&&x| (x as usize) < tid).count();
                            let hit = b1_tids.iter().any(|&x| (x as usize) == tid);
                            let (exp_bkt, exp_tidx) = if hit {
                                (1u32, rank as u32)
                            } else {
                                (0u32, (tid - rank) as u32)
                            };
                            if (tdir[tid * 2 + 1] & 0xFF) != exp_bkt || tdir[tid * 2] != exp_tidx {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if valid {
                        let mut slots = [0xFFFFu16; 12];
                        for (j, &t16) in b1_tids.iter().enumerate() {
                            slots[j] = t16;
                        }
                        let mut words = [0u32; 13];
                        words[0] = b0_cfg4;
                        words[1] = b0_weight_slice_off >> 2;
                        words[2] = b0_sc_off >> 2;
                        words[3] = b1_cfg4;
                        words[4] = b1_weight_slice_off >> 2;
                        words[5] = b1_sc_off >> 2;
                        words[6] = b1_aux_off >> 2;
                        for w in 0..6 {
                            words[7 + w] =
                                (slots[2 * w] as u32) | ((slots[2 * w + 1] as u32) << 16);
                        }
                        Some((b1_tids.len() as u32, words))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let exec_ring = vk.create_command_graph_ring(8)?;
        Ok(Some(VulkanLinearPlan {
            exec_ring: Mutex::new(exec_ring),
            captured_nodes: Mutex::new(Vec::new()),
            family,
            planes_buf,
            planes_dmabuf: parsed.planes_dmabuf,
            plane_b_host,
            plane_b_rel_off: 0,
            plane_b_byte_len: parsed.plane_b_byte_len,
            mc_plan_buf,
            tile_dir_buf,
            sign_mask_buf,
            h64_scratch: Mutex::new(None),
            scale_buf,
            qzeros_buf,
            g_idx_buf,
            csr_ro_buf,
            csr_col_buf,
            csr_val_buf,
            bias_buf,
            bias_dtype,
            native_dtype: d,
            tensor_scale_secondary: aux.tensor_scale_secondary,
            post_scale_f32: aux.post_scale_f32,
            m: m as u32,
            k: k as u32,
            scale_cfg: parsed.scale_cfg,
            group_size_pk: parsed.group_size_pk,
            scale_cols: aux.scale_cols as u32,
            sign_seed_u64: parsed.sign_seed_u64,
            transform_kind: parsed.transform_kind,
            any_h64_swiz,
            has_h64_csr: parsed.has_h64_csr,
            gidx_g16: parsed.gidx_per_g16,
            use_u128_companion: parsed.sub64_comp,
            eff_is_strict,
            torch_stage_rne,
            supports_bf16_plane_a_draft,
            can_uni_split15_fast,
            can_uni_shifted_2bit_fast,
            can_uni_int8_funnel_n1,
            uni_tapered_subfmt,
            fp16_inline_pc,
            tile_packed_csr,
            bf16_two_plane: None,
            bf16_two_plane_cast_scratch: Mutex::new(None),
            bf16_two_plane_embed_scratch: Mutex::new(None),
            _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
        }))
    }

    /// Zero-D2H helper for `dequant_desc`: inspect V3 directory + `32 B` `SwizzledTilePlaneHeader`
    /// and bind a uniform `TILE_SUBFMT_BF16_TWO_PLANE_4BIT` (`subfmt 32`) plane in place (`0` bulk D2H).
    #[allow(clippy::type_complexity)]
    pub(super) fn try_bind_vulkan_bf16_two_plane_from_planes(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        vk: &VulkanBackend,
    ) -> Result<
        Option<(
            Option<VulkanDeviceBuffer>,
            Option<Arc<VulkanImportedDmabuf>>,
            Bf16TwoPlaneBuffers,
        )>,
        String,
    > {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        if desc.native_dtype != LSI4_DTYPE_BF16
            || (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0
            || desc.num_experts > 1
            || m == 0
            || k == 0
        {
            return Ok(None);
        }
        let expected_raw = dtype_byte_len(desc.native_dtype, m * k);
        let mut planes_dmabuf: Option<Arc<VulkanImportedDmabuf>> = None;
        let mut host_slice_opt: Option<&[u8]> = None;
        let (hdr, entries) = match planes_loc {
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
                if Self::is_raw_passthrough_bytes(desc, s, expected_raw) {
                    return Ok(None);
                }
                let Ok((h, es)) = parse_v3_payload_directory_slice(s) else {
                    return Ok(None);
                };
                host_slice_opt = Some(s);
                (h, es.to_vec())
            }
            PtrLocation::HipDevice(dp) => {
                let dma = vk.import_hip_device_ptr_fresh(dp as *const c_void, planes_len)?;
                let Some((h, es)) = Self::read_v3_directory_from_dmabuf(vk, &dma, planes_len)? else {
                    return Ok(None);
                };
                if planes_len == expected_raw
                    && ((desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0
                        || (h.num_planes == 0 && ((desc.tier_mask & 1) == 0 || expected_raw > 8)))
                {
                    return Ok(None);
                }
                planes_dmabuf = Some(dma);
                (h, es)
            }
            PtrLocation::Null => return Ok(None),
        };
        if hdr.block_size != 64 {
            return Ok(None);
        }
        let mut swiz_e0: Option<V3PlaneEntry> = None;
        for &e in &entries {
            if e.tier_id == PLANE_ID_GPU_EXEC_META
                || e.tier_id == PLANE_TIER_ROW_ENVELOPE
                || e.tier_id == crate::common::gpu_abi_layout::PLANE_TIER_W_SUM
                || (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
            {
                continue;
            }
            if (e.plane_flags & (PLANE_FLAG_PLANE_B | PLANE_FLAG_CSR_PATCH | PLANE_FLAG_H64)) != 0 {
                return Ok(None);
            }
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                if swiz_e0.is_some() {
                    return Ok(None);
                }
                swiz_e0 = Some(e);
            } else {
                return Ok(None);
            }
        }
        let Some(e0) = swiz_e0 else {
            return Ok(None);
        };
        if (e0.byte_len_u32 as usize) < 32 {
            return Ok(None);
        }
        let mut shdr_bytes = [0u8; 32];
        if let Some(ref dma) = planes_dmabuf {
            vk.read_dmabuf_slice(dma, e0.offset_u32 as usize, &mut shdr_bytes)?;
        } else {
            let hs = host_slice_opt.unwrap();
            let off = e0.offset_u32 as usize;
            if off + 32 > hs.len() {
                return Ok(None);
            }
            shdr_bytes.copy_from_slice(&hs[off..off + 32]);
        }
        let s0 = parse_swizzled_tile_plane_header(&shdr_bytes)?;
        if !is_valid_bf16_two_plane_header(&e0, &s0, m, k) {
            return Ok(None);
        }
        let planes_buf = host_slice_opt
            .map(|s| vk.create_ro_bytes_padded("vk_dq_bf16_two_plane_planes", s))
            .transpose()?;
        let two_plane_bf16 = bind_bf16_two_plane_buffers(
            vk,
            planes_buf.as_ref(),
            planes_dmabuf.as_ref(),
            host_slice_opt,
            &e0,
            &s0,
        )?;
        Ok(Some((planes_buf, planes_dmabuf, two_plane_bf16)))
    }

    /// Validate a Version 0.3 header and plane directory inside `dir_slice` against a physical-tail
    /// `Plane-B` split (`V3TailPartition`) at `plane_b_base_off` with `plane_b_tail_len` host tail bytes,
    /// returning `(entries, plane_b_byte_len)` when every non-`Plane-B` plane lies in `[0..plane_b_base_off]`
    /// and every `Plane-B` plane lies in `[plane_b_base_off .. plane_b_base_off + plane_b_tail_len]`.
    fn parse_v3_split_prefix_directory(
        dir_slice: &[u8],
        plane_b_base_off: usize,
        plane_b_tail_len: usize,
    ) -> Option<(Vec<V3PlaneEntry>, usize)> {
        if dir_slice.len() < size_of::<V3PayloadHeader>() {
            return None;
        }
        let hdr: V3PayloadHeader = bytemuck::pod_read_unaligned(&dir_slice[0..8]);
        let n_planes = hdr.num_planes as usize;
        if hdr.block_size != 64 || n_planes == 0 || n_planes > 256 {
            return None;
        }
        let dir_end = size_of::<V3PayloadHeader>()
            .checked_add(n_planes.checked_mul(size_of::<V3PlaneEntry>())?)?;
        if dir_end > dir_slice.len() || dir_end > plane_b_base_off {
            return None;
        }
        let total_cap = plane_b_base_off.checked_add(plane_b_tail_len)?;
        let mut entries = Vec::with_capacity(n_planes);
        let mut b_max_end = 0usize;
        let mut saw_plane_b = false;
        for i in 0..n_planes {
            let off = size_of::<V3PayloadHeader>() + i * size_of::<V3PlaneEntry>();
            let e: V3PlaneEntry =
                bytemuck::pod_read_unaligned(&dir_slice[off..off + size_of::<V3PlaneEntry>()]);
            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 {
                return None;
            }
            let start = e.offset_u32 as usize;
            let len = e.byte_len_u32 as usize;
            let end = start.checked_add(len)?;
            if (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
                if start < plane_b_base_off || end > total_cap {
                    return None;
                }
                saw_plane_b = true;
                b_max_end = b_max_end.max(end);
            } else {
                if (len > 0 && start < dir_end) || end > plane_b_base_off {
                    return None;
                }
            }
            entries.push(e);
        }
        let b_byte_len = b_max_end.checked_sub(plane_b_base_off)?;
        if !saw_plane_b || b_byte_len == 0 || b_byte_len > plane_b_tail_len {
            return None;
        }
        Some((entries, b_byte_len))
    }

    /// Bind a split-`Plane-B` `V3HipPlan` from compact header and `RowEnvelope` slices when a synthetic
    /// payload omits `PLANE_ID_GPU_EXEC_META`, performing zero `Plane-A` device-to-host downloads.
    #[allow(clippy::too_many_arguments)]
    fn try_bind_split_plane_b_without_exec_meta(
        &self,
        desc: &TensorRuntimeDesc,
        base_dev_addr: u64,
        resident_planes_buf: Option<Arc<HipBuffer<u8>>>,
        init_entries: &[V3PlaneEntry],
        swiz_hdr_bytes: &[u8; 32],
        renv_bytes: &[u8],
        aux: &ResolvedAux,
        hip: &HipBackend,
        split_b: SplitPlaneBSpec<'_>,
    ) -> Result<Option<Arc<V3HipPlan>>, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        let mask = self.effective_mask_for_desc(desc);
        if renv_bytes.len() < m * 16
            || !aux.qzeros_ptr.is_null()
            || !aux.g_idx_ptr.is_null()
            || !matches!(aux.scale_mode, COMP_SCALE_NONE | COMP_SCALE_PER_ROW)
        {
            return Ok(None);
        }
        for e in init_entries {
            if !tier_entry_allowed_under_mask(e, d, mask)
                || e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT
                || (e.plane_flags & (PLANE_FLAG_CSR_PATCH | PLANE_FLAG_H64)) != 0
            {
                return Ok(None);
            }
        }
        let a_entries: Vec<&V3PlaneEntry> = init_entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && e.tier_id > 0
                    && e.tier_id < 0x80
            })
            .collect();
        let b_entries: Vec<&V3PlaneEntry> = init_entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                    && e.tier_id < 0x80
            })
            .collect();
        if a_entries.len() != 1
            || b_entries.len() != 1
            || (a_entries[0].plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0
            || (a_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0
            || (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0
        {
            return Ok(None);
        }
        let pa_ent = a_entries[0];
        let pb_ent = b_entries[0];
        let shdr: SwizzledTilePlaneHeader = bytemuck::pod_read_unaligned(swiz_hdr_bytes);
        let expected_tiles = m.div_ceil(16) * k.div_ceil(64);
        if shdr.magic != V3_TILE_PLANE_MAGIC
            || shdr.subfmt != TILE_SUBFMT_DENSE_INT8
            || shdr.idx_offset != 0
            || (shdr.tile_count as usize) != expected_tiles
            || !swizzled_subfmt_allowed_under_mask(shdr.subfmt, pa_ent.elem_dtype, mask)
        {
            return Ok(None);
        }
        let pb_rel = (pb_ent.offset_u32 as usize).checked_sub(split_b.base_off);
        let funnel_b_plane_b_ok = pb_ent.encoding == ENC_SPLIT3_BF16
            && (pb_ent.byte_len_u32 as usize) >= 16
            && pb_rel.is_some_and(|ro| {
                ro + 16 <= split_b.host_slice.len()
                    && is_split3_plane_b(&split_b.host_slice[ro..])
            });
        let funnel_b_swiz7_ok = pb_ent.encoding == ENC_SWIZZLED_INT8;
        if !funnel_b_plane_b_ok && !funnel_b_swiz7_ok {
            return Ok(None);
        }

        let aux_comp_opt =
            if !aux.scale_ptr.is_null() || (aux.tensor_scale_secondary_f64 - 1.0).abs() > 0.0 {
                Some(AuxCompanionHost::load(
                    aux,
                    k,
                    Some(hip),
                    std::ptr::null_mut(),
                )?)
            } else {
                None
            };
        let mut row_err_f32 = vec![0.0f32; m];
        for (r, slot) in row_err_f32.iter_mut().enumerate() {
            let res_sq = read_f32_le(renv_bytes, r * 4 + 3).max(0.0) as f64;
            if res_sq == 0.0 {
                *slot = 0.0;
                continue;
            }
            let max_sc = match aux_comp_opt.as_ref() {
                Some(ac) => match aux.scale_mode {
                    COMP_SCALE_PER_ROW => ac.scale_at(r, 0, m, k).abs(),
                    _ => aux.tensor_scale_secondary_f64.abs(),
                },
                None => 1.0,
            };
            let prod = res_sq.sqrt() * max_sc;
            *slot = if prod == 0.0 {
                0.0
            } else {
                ((prod as f32).max(0.0)).next_up()
            };
        }
        let all_zero_err = row_err_f32.iter().all(|&v| v == 0.0);
        let row_err_buf = Some(self.upload_plan_slice_from_slab(hip, &row_err_f32)?);

        let mut scale_buf = None;
        let scale_dev_addr: u64 = match aux.scale_loc {
            PtrLocation::Null => 0,
            PtrLocation::HipDevice(dp) => dp as usize as u64,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.scale_ptr as *const u8, aux.scale_len_bytes)
                };
                let b = self.upload_plan_slice_from_slab(hip, s)?;
                let addr = b.as_raw_ptr() as usize as u64;
                scale_buf = Some(b);
                addr
            }
        };
        let has_companion = scale_dev_addr != 0;
        let comp_cfg0: u32 = (aux.scale_dtype as u32) | ((aux.scale_mode & 0xFF) << 16);
        let group_size_packed: u32 = (aux.group_size & 0xFFFF) as u32;

        let mut buckets_words = [0u32; MC_BUCKET_STRIDE_WORDS];
        buckets_words[MC_BUCKET_WORD_PLANE_OFFSET] = pa_ent.offset_u32;
        buckets_words[MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = shdr.weight_slice_offset;
        buckets_words[MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
        buckets_words[MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
        buckets_words[MC_BUCKET_WORD_SUBFMT_CFG] = (shdr.subfmt as u32)
            | ((shdr.scale_fmt as u32) << 8)
            | ((shdr.weight_slice_count as u32) << 16)
            | ((shdr.aux_stride_64 as u32) << 24);
        buckets_words[MC_BUCKET_WORD_ELEM_H64_CFG] = pa_ent.elem_dtype as u32;
        buckets_words[MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;

        let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS];
        mc_words[MC_WORD_SCALE_DEV_LO] = scale_dev_addr as u32;
        mc_words[MC_WORD_SCALE_DEV_HI] = (scale_dev_addr >> 32) as u32;
        mc_words[MC_WORD_PLANES_BYTE_LEN] = split_b.base_off as u32;
        mc_words[MC_WORD_COMPANION_DTYPE_CFG] = comp_cfg0;
        mc_words[MC_WORD_GROUP_SIZE_PACKED] = group_size_packed;
        mc_words[MC_WORD_SCALE_COLS] = aux.scale_cols as u32;
        mc_words[MC_WORD_STATIC_FLAGS] = if has_companion {
            MC_STATIC_FLAG_HAS_COMPANION
        } else {
            0
        };
        mc_words[MC_WORD_NUM_BUCKETS] = 1;
        mc_words[MC_WORD_NATIVE_DTYPE] = d as u32;
        let act_dt = if Self::should_promote_bfp24(desc, false) {
            LSI4_DTYPE_F32
        } else {
            LSI4_DTYPE_BF16
        };
        let prec_tier = RuntimeIntPrecisionTier::select(d, act_dt);
        mc_words[MC_WORD_ACT_PRECISION_CFG] = (act_dt as u32) | ((prec_tier as u32) << 8);
        let master_lut_addr = hip.master_lut_dev_addr();
        mc_words[MC_WORD_MASTER_LUT_LO] = master_lut_addr as u32;
        mc_words[MC_WORD_MASTER_LUT_HI] = (master_lut_addr >> 32) as u32;
        mc_words[MC_PLAN_HEADER_WORDS..].copy_from_slice(&buckets_words);
        let mc_plan_buf = Some(self.upload_plan_slice_from_slab(hip, &mc_words)?);
        let mc_plan_addr = mc_plan_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0);

        let mut emb_bias_buf = None;
        let mut emb_bias_dtype = 0u8;
        if aux.bias_ptr.is_null() {
            if let Some(be) = init_entries.iter().find(|e| e.tier_id == PLANE_TIER_BIAS) {
                let blen = be.byte_len_u32 as usize;
                if blen >= dtype_byte_len(be.elem_dtype, m) {
                    let b_addr = base_dev_addr + (be.offset_u32 as u64);
                    emb_bias_buf = Some(HipBuffer::non_owning_view(
                        &hip.api_arc(),
                        b_addr as usize as *mut c_void,
                        blen,
                        resident_planes_buf.clone(),
                    ));
                    emb_bias_dtype = be.elem_dtype;
                }
            }
        }

        let total_b64 = (m * k).div_ceil(64).max(1) as u32;
        let uni_b_meta = ((pb_ent.encoding as u32) & BLK_META_ENC_MASK)
            | (((pb_ent.elem_dtype as u32) & BLK_META_DTYPE_MASK) << BLK_META_DTYPE_SHIFT);
        let mb_addr = split_b.mapped_buf.dev_ptr() as usize as u64;
        let static_flags = V3_STATIC_FLAG_HAS_PLANE_B
            | if has_companion {
                V3_STATIC_FLAG_HAS_COMPANION
            } else {
                0
            };

        let mut plan_desc = [0u32; V3_HIP_PLAN_DESC_WORDS];
        plan_desc[V3_DESC_SCALE_PTR_LO] = scale_dev_addr as u32;
        plan_desc[V3_DESC_SCALE_PTR_HI] = (scale_dev_addr >> 32) as u32;
        plan_desc[V3_DESC_PLANES_BYTE_LEN] = split_b.base_off as u32;
        plan_desc[V3_DESC_UNI_A_META] = BLK_META_ZERO_SENTINEL;
        plan_desc[V3_DESC_UNI_B_OFF] = pb_ent.offset_u32;
        plan_desc[V3_DESC_UNI_B_META] = uni_b_meta;
        plan_desc[V3_DESC_UNI_B_STRIDE] = pb_ent.byte_len_u32 / total_b64;
        plan_desc[V3_DESC_COMPANION_DTYPE_CFG] = comp_cfg0;
        plan_desc[V3_DESC_GROUP_SIZE_PACKED] = group_size_packed;
        plan_desc[V3_DESC_SCALE_COLS] = aux.scale_cols as u32;
        plan_desc[V3_DESC_STATIC_FLAGS] = static_flags;
        plan_desc[V3_DESC_MC_PLAN_PTR_LO] = mc_plan_addr as u32;
        plan_desc[V3_DESC_MC_PLAN_PTR_HI] = (mc_plan_addr >> 32) as u32;
        plan_desc[V3_DESC_SIGN_SEED_LO] = desc.sign_seed_u64 as u32;
        plan_desc[V3_DESC_SIGN_SEED_HI] = (desc.sign_seed_u64 >> 32) as u32;
        plan_desc[V3_DESC_PLANE_B_PTR_LO] = mb_addr as u32;
        plan_desc[V3_DESC_PLANE_B_PTR_HI] = (mb_addr >> 32) as u32;
        plan_desc[V3_DESC_PLANE_B_BYTE_LEN] = split_b.byte_len as u32;
        plan_desc[V3_DESC_PLANE_B_BASE_OFF] = split_b.base_off as u32;
        let plan_desc_buf = self.upload_plan_slice_from_slab(hip, &plan_desc)?;

        let vram_bytes = resident_planes_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + mc_plan_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + scale_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + row_err_buf.as_ref().map(|b| b.byte_len()).unwrap_or(0)
            + plan_desc_buf.byte_len();
        let downstream_alpha_f32 =
            if desc.downstream_alpha_f32 > 0.0 && desc.downstream_alpha_f32.is_finite() {
                desc.downstream_alpha_f32
            } else {
                1.0
            };

        Ok(Some(Arc::new(V3HipPlan {
            resident_planes_buf,
            _blk_dir_a_buf: None,
            _blk_dir_b_buf: None,
            _tile_dir_buf: None,
            mc_plan_buf,
            sign_mask_buf: None,
            _scale_buf: scale_buf,
            _qzeros_buf: None,
            _g_idx_buf: None,
            perm_k_buf: None,
            _mapped_plane_b: Some(split_b.mapped_buf),
            plan_desc_buf,
            row_err_buf,
            all_zero_err,
            has_plane_b: true,
            any_h64: false,
            needs_nat: true,
            needs_h64: false,
            nat_views: ACT_VIEW_IU8,
            h64_views: ACT_VIEW_NONE,
            needs_x_h64_f32: false,
            can_run_mc_gemm: false,
            mc_fam_flags: mc_family_bit_for_bucket(shdr.subfmt, shdr.weight_slice_count, false),
            fused_gemv_mode: None,
            can_run_funnel_mc: hip.has_matrix_core_kernels(),
            funnel_plane_a_int8_only: true,
            funnel_uses_int8_plane_a: true,
            funnel_b_is_plane_b: funnel_b_plane_b_ok
                && matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32),
            is_strict: self.effective_is_strict(desc),
            downstream_alpha_f32,
            can_run_embed_gpu: false,
            csr_ro_buf: None,
            csr_ck_buf: None,
            csr_v_buf: None,
            _h64_csr_ro_buf: None,
            _h64_csr_ck_buf: None,
            _h64_csr_v_buf: None,
            emb_bias_buf,
            emb_bias_dtype,
            vram_bytes,
        })))
    }

    /// Inspect whether a host V3 `.lsi4_planes` payload satisfies `V3TailPartition` (`[Directory |
    /// Plane-A | RowEnvelope | W_SUM | PLANE_ID_GPU_EXEC_META | Plane-B]`) and is eligible for
    /// zero-VRAM host-mapped `ExactFunnel` `Plane-B` offloading (`hipHostRegisterMapped` on HIP or
    /// `VulkanMappedHostBuffer` on Vulkan `1.3+`), returning `(plane_b_base_off, plane_b_byte_len)`.
    pub fn query_v3_plane_b_split(
        &self,
        desc: &TensorRuntimeDesc,
        planes: &[u8],
    ) -> Option<(usize, usize)> {
        let is_vk = self.active_backend == LSI4_BACKEND_VULKAN;
        let backend_ok = match self.active_backend {
            LSI4_BACKEND_HIP => self
                .hip
                .as_ref()
                .is_some_and(|hip| hsaco_supports_octave8_22_25(hip)),
            LSI4_BACKEND_VULKAN => self
                .vulkan
                .as_ref()
                .is_some_and(|vk| vk.has_v03_linear_shaders()),
            _ => false,
        };
        let role_blocked = matches!(
            desc.role,
            r if r == TensorRole::MoeExpert3D as u8
                || r == TensorRole::MoeRouterGate as u8
        );
        let dtype_ok = if is_vk {
            matches!(
                desc.native_dtype,
                LSI4_DTYPE_BF16
                    | LSI4_DTYPE_F16
                    | LSI4_DTYPE_F32
                    | LSI4_DTYPE_F64
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
            )
        } else {
            matches!(
                desc.native_dtype,
                LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32
            )
        };
        if !backend_ok
            || !dtype_ok
            || (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0
            || (!is_vk && desc.transform_kind != 0)
            || desc.num_experts > 1
            || role_blocked
        {
            return None;
        }
        let (hdr, entries) = parse_v3_payload_directory_slice(planes).ok()?;
        if hdr.block_size != 64
            || (!is_vk
                && entries
                    .iter()
                    .any(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0))
        {
            return None;
        }
        let has_vram_funnel_meta = is_vk
            || entries.iter().any(|e| {
                (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.tier_id == PLANE_TIER_ROW_ENVELOPE || e.tier_id == PLANE_ID_GPU_EXEC_META)
            });
        if !has_vram_funnel_meta {
            return None;
        }
        let a_entries: Vec<&V3PlaneEntry> = entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    && e.tier_id > 0
                    && e.tier_id < 0x80
            })
            .collect();
        let b_entries: Vec<&V3PlaneEntry> = entries
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
            .collect();
        if is_vk {
            if a_entries.is_empty()
                || b_entries.is_empty()
                || b_entries.iter().any(|e| e.encoding != ENC_SPLIT3_BF16)
            {
                return None;
            }
            let is_swizzled_plane_b = a_entries.len() == 1
                && (a_entries[0].plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                && b_entries.len() == 1
                && (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
                && desc.transform_kind == 0
                && !entries
                    .iter()
                    .any(|e| (e.plane_flags & (PLANE_FLAG_CSR_PATCH | PLANE_FLAG_H64)) != 0);
            if is_swizzled_plane_b {
                let has_funnel_meta = entries.iter().any(|e| {
                    (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                        && (e.tier_id == PLANE_TIER_ROW_ENVELOPE
                            || e.tier_id == PLANE_ID_GPU_EXEC_META)
                });
                let pa_slice = v3_plane_slice(planes, a_entries[0]).ok()?;
                let shdr = parse_swizzled_tile_plane_header(pa_slice).ok()?;
                let pb_slice = v3_plane_slice(planes, b_entries[0]).ok()?;
                if !has_funnel_meta
                    || shdr.idx_offset != 0
                    || !is_vulkan_funnel_plane_a_subfmt(shdr.subfmt)
                    || !is_split3_plane_b(pb_slice)
                {
                    return None;
                }
            } else {
                let all_blk64_ok = a_entries.iter().all(|ae| {
                    (ae.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0
                        && is_vulkan_block64_a_enc(ae.encoding)
                });
                if !all_blk64_ok {
                    return None;
                }
            }
        } else {
            for &ae in &a_entries {
                if (ae.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                    let pa_slice = v3_plane_slice(planes, ae).ok()?;
                    let shdr = parse_swizzled_tile_plane_header(pa_slice).ok()?;
                    if shdr.subfmt != TILE_SUBFMT_DENSE_INT8 {
                        return None;
                    }
                }
            }
        }
        let dir_end = size_of::<V3PayloadHeader>() + entries.len() * size_of::<V3PlaneEntry>();
        let min_b_off = entries
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
            .map(|e| e.offset_u32 as usize)
            .min()?;
        let max_b_end = entries
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
            .map(|e| (e.offset_u32 as usize).saturating_add(e.byte_len_u32 as usize))
            .max()?;
        let max_non_b_end = entries
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) == 0)
            .map(|e| (e.offset_u32 as usize).saturating_add(e.byte_len_u32 as usize))
            .max()
            .unwrap_or(0);
        if dir_end > min_b_off
            || max_non_b_end > min_b_off
            || (min_b_off % 4) != 0
            || max_b_end <= min_b_off
            || max_b_end > planes.len()
        {
            return None;
        }
        Some((min_b_off, max_b_end - min_b_off))
    }

    /// Compute the VRAM-resident byte count of a single-chunk or `L3MC` multi-chunk V3 payload by
    /// subtracting any host-mapped `Plane-B` tail bytes (`0` VRAM allocation for `Plane-B`).
    pub fn query_v3_vram_bytes(&self, desc: &TensorRuntimeDesc, planes: &[u8]) -> u64 {
        if let Some((b_off, _)) = self.query_v3_plane_b_split(desc, planes) {
            return b_off as u64;
        }
        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
            if let Ok(chunks) = parse_multi_chunk_dir(planes) {
                let mut total = 0u64;
                for &(rel_off, blen, chunk_rows) in &chunks {
                    if rel_off + blen > planes.len() {
                        return planes.len() as u64;
                    }
                    let mut sub_desc = *desc;
                    sub_desc.m_rows = chunk_rows as u32;
                    sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                    sub_desc.planes_byte_len = blen as u64;
                    let sub_s = &planes[rel_off..rel_off + blen];
                    if let Some((b_off, _)) = self.query_v3_plane_b_split(&sub_desc, sub_s) {
                        total = total.saturating_add(b_off as u64);
                    } else {
                        total = total.saturating_add(blen as u64);
                    }
                }
                return total;
            }
        }
        planes.len() as u64
    }

    /// Parse a multi-chunk `L3MC` directory on Vulkan from either host memory or a zero-copy
    /// imported `HipDevice` DMA-BUF (`0` ROCm dependency, `0` bulk `Plane-A` D2H).
    pub(super) fn parse_multi_chunk_dir_vk(
        &self,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        vk: &VulkanBackend,
    ) -> Result<Vec<(usize, usize, usize)>, String> {
        if planes_len < 8 {
            return Err("truncated multi-chunk planes header".to_string());
        }
        match planes_loc {
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
                parse_multi_chunk_dir(s)
            }
            PtrLocation::HipDevice(dp) => {
                let dma = vk.import_hip_device_ptr_fresh(dp as *const c_void, planes_len)?;
                let mut hdr8 = [0u8; 8];
                vk.read_dmabuf_slice(&dma, 0, &mut hdr8)?;
                let magic = read_u32_le(&hdr8, 0);
                if magic != LSI4_MULTI_CHUNK_MAGIC {
                    return Err(format!("invalid MULTI_CHUNK_MAGIC 0x{:08x}", magic));
                }
                let num_chunks = read_u32_le(&hdr8, 1) as usize;
                let dir_bytes = 8usize.saturating_add(num_chunks.saturating_mul(16));
                if dir_bytes > planes_len {
                    return Err("truncated device multi-chunk directory".to_string());
                }
                let mut dir_buf = vec![0u8; dir_bytes];
                vk.read_dmabuf_slice(&dma, 0, &mut dir_buf)?;
                parse_multi_chunk_dir(&dir_buf)
            }
            PtrLocation::Null => Err("null multi-chunk planes".to_string()),
        }
    }

    /// Precompile a zero-parse `Lsi4LinearPlan` with an explicit host `Plane-B` tail buffer
    /// (`[plane_b_base_off..orig_len)`) registered via `hipHostRegisterMapped` when active,
    /// binding `planes_ptr` (`planes_u8[..plane_b_base_off]`) directly in place in GPU VRAM with
    /// zero `Plane-A` device-to-host downloads and zero duplicate `row_err_buf` VRAM copies.
    #[allow(clippy::too_many_arguments)]
    pub fn create_linear_plan_with_plane_b(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        plane_b_tail_ptr: *const c_void,
        plane_b_tail_len: usize,
        plane_b_base_off: usize,
        mem_flags: u32,
        sibling_tag: u32,
    ) -> Result<Lsi4LinearPlan, String> {
        if plane_b_tail_ptr.is_null() || plane_b_tail_len == 0 {
            return self.create_linear_plan(
                desc,
                planes_ptr,
                planes_len,
                aux_opt,
                mem_flags,
                sibling_tag,
            );
        }
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        if m == 0 || k == 0 || planes_ptr.is_null() || plane_b_base_off > planes_len {
            return Err(
                "invalid descriptor or Plane-B bounds in lsi4_linear_plan_create_with_plane_b"
                    .to_string(),
            );
        }
        let resolved_aux =
            self.resolve_aux_bundle(desc, aux_opt, mem_flags, std::ptr::null_mut())?;
        let planes_loc =
            classify_ptr_safe_with_vk(planes_ptr, mem_flags, self.hip.as_ref(), self.vulkan.as_ref());
        if matches!(planes_loc, PtrLocation::Null) {
            return Err("null planes_ptr in lsi4_linear_plan_create_with_plane_b".to_string());
        }
        let plane_b_tail =
            unsafe { std::slice::from_raw_parts(plane_b_tail_ptr as *const u8, plane_b_tail_len) };

        let is_moe_proj_role = matches!(
            desc.role,
            r if r == TensorRole::MoeExpert3D as u8
                || r == TensorRole::MoeRouterGate as u8
        );
        if self.active_backend == LSI4_BACKEND_HIP
            && desc.num_experts <= 1
            && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
            && desc.transform_kind == 0
            && !is_moe_proj_role
            && plane_b_base_off >= size_of::<V3PayloadHeader>() + size_of::<V3PlaneEntry>()
            && (plane_b_base_off % 4) == 0
        {
            if let Some(hip) = self
                .hip
                .as_ref()
                .filter(|h| hsaco_supports_octave8_22_25(h) && h.has_v03_general_kernels())
            {
                let mask = self.effective_mask_for_desc(desc);
                let bound_opt: Option<(*const c_void, Arc<V3HipPlan>)> = match planes_loc {
                    PtrLocation::HipDevice(dp) => {
                        let prefix_len = plane_b_base_off.min(512);
                        let mut hdr_stack = [0u8; 512];
                        hip.download_bytes_async(
                            &mut hdr_stack[..prefix_len],
                            dp as *const c_void,
                            std::ptr::null_mut(),
                        )?;
                        hip.device_synchronize()?;
                        let hdr: V3PayloadHeader = bytemuck::pod_read_unaligned(&hdr_stack[0..8]);
                        let dir_vec;
                        let dir_slice_opt: Option<&[u8]> =
                            if hdr.block_size == 64 && hdr.num_planes > 0 && hdr.num_planes <= 256 {
                                let dir_bytes = size_of::<V3PayloadHeader>()
                                    + (hdr.num_planes as usize) * size_of::<V3PlaneEntry>();
                                if dir_bytes <= prefix_len {
                                    Some(&hdr_stack[..dir_bytes])
                                } else if dir_bytes <= plane_b_base_off {
                                    let mut dv = vec![0u8; dir_bytes];
                                    hip.download_bytes_async(
                                        &mut dv,
                                        dp as *const c_void,
                                        std::ptr::null_mut(),
                                    )?;
                                    hip.device_synchronize()?;
                                    dir_vec = dv;
                                    Some(&dir_vec)
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                        let mut dev_bound = None;
                        if let Some(dir_slice) = dir_slice_opt {
                            if let Some((init_entries, b_byte_len)) =
                                Self::parse_v3_split_prefix_directory(
                                    dir_slice,
                                    plane_b_base_off,
                                    plane_b_tail.len(),
                                )
                            {
                                if let Some(meta_ent) = init_entries
                                    .iter()
                                    .find(|e| e.tier_id == PLANE_ID_GPU_EXEC_META)
                                {
                                    let m_off = meta_ent.offset_u32 as usize;
                                    let m_len = meta_ent.byte_len_u32 as usize;
                                    if m_off % 256 == 0
                                        && m_len >= 256
                                        && m_off.saturating_add(m_len) <= plane_b_base_off
                                    {
                                        let mut meta_bytes = vec![0u8; m_len];
                                        hip.download_bytes_async(
                                            &mut meta_bytes,
                                            unsafe { (dp as *const c_void).byte_add(m_off) },
                                            std::ptr::null_mut(),
                                        )?;
                                        hip.device_synchronize()?;
                                        if let Ok((_, meta_hdr, mslice)) =
                                            parse_gpu_exec_meta_slice(m_off, &meta_bytes)
                                        {
                                            let mapped_b = HipMappedHostBuffer::from_slice_mapped(
                                                &hip.api_arc(),
                                                &plane_b_tail[..b_byte_len],
                                            )?;
                                            if let ExecMetaBindOutcome::Bound(plan) = self
                                                .try_bind_v3_hip_plan_from_exec_meta(
                                                    desc,
                                                    plane_b_base_off,
                                                    dp as usize as u64,
                                                    None,
                                                    &init_entries,
                                                    m_off,
                                                    &meta_hdr,
                                                    mslice,
                                                    mask,
                                                    &resolved_aux,
                                                    hip,
                                                    std::ptr::null_mut(),
                                                    Some(SplitPlaneBSpec {
                                                        mapped_buf: mapped_b,
                                                        base_off: plane_b_base_off,
                                                        byte_len: b_byte_len,
                                                        host_slice: &plane_b_tail[..b_byte_len],
                                                    }),
                                                )?
                                            {
                                                dev_bound = Some((dp as *const c_void, plan));
                                            }
                                        }
                                    }
                                } else if let (Some(pa_ent), Some(renv_ent)) = (
                                    init_entries.iter().find(|e| {
                                        (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                                            && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                                            && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                                    }),
                                    init_entries
                                        .iter()
                                        .find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE),
                                ) {
                                    let pa_off = pa_ent.offset_u32 as usize;
                                    let re_off = renv_ent.offset_u32 as usize;
                                    let re_len = renv_ent.byte_len_u32 as usize;
                                    if pa_off.saturating_add(32) <= plane_b_base_off
                                        && re_len >= m * 16
                                        && re_off.saturating_add(re_len) <= plane_b_base_off
                                    {
                                        let mut swiz_hdr_bytes = [0u8; 32];
                                        let mut renv_bytes = vec![0u8; re_len];
                                        hip.download_bytes_async(
                                            &mut swiz_hdr_bytes,
                                            unsafe { (dp as *const c_void).byte_add(pa_off) },
                                            std::ptr::null_mut(),
                                        )?;
                                        hip.download_bytes_async(
                                            &mut renv_bytes,
                                            unsafe { (dp as *const c_void).byte_add(re_off) },
                                            std::ptr::null_mut(),
                                        )?;
                                        hip.device_synchronize()?;
                                        let mapped_b = HipMappedHostBuffer::from_slice_mapped(
                                            &hip.api_arc(),
                                            &plane_b_tail[..b_byte_len],
                                        )?;
                                        if let Some(plan) = self
                                            .try_bind_split_plane_b_without_exec_meta(
                                                desc,
                                                dp as usize as u64,
                                                None,
                                                &init_entries,
                                                &swiz_hdr_bytes,
                                                &renv_bytes,
                                                &resolved_aux,
                                                hip,
                                                SplitPlaneBSpec {
                                                    mapped_buf: mapped_b,
                                                    base_off: plane_b_base_off,
                                                    byte_len: b_byte_len,
                                                    host_slice: &plane_b_tail[..b_byte_len],
                                                },
                                            )?
                                        {
                                            dev_bound = Some((dp as *const c_void, plan));
                                        }
                                    }
                                }
                            }
                        }
                        dev_bound
                    }
                    PtrLocation::Host => {
                        let host_prefix = unsafe {
                            std::slice::from_raw_parts(planes_ptr as *const u8, plane_b_base_off)
                        };
                        let mut host_bound = None;
                        if let Some((init_entries, b_byte_len)) =
                            Self::parse_v3_split_prefix_directory(
                                host_prefix,
                                plane_b_base_off,
                                plane_b_tail.len(),
                            )
                        {
                            if let Ok(Some((m_off, meta_hdr, mslice))) =
                                parse_gpu_exec_meta_from_payload(host_prefix)
                            {
                                let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), host_prefix)?;
                                let arc_wb = Arc::new(wb);
                                let p_dev = arc_wb.as_raw_ptr() as *const c_void;
                                let mapped_b = HipMappedHostBuffer::from_slice_mapped(
                                    &hip.api_arc(),
                                    &plane_b_tail[..b_byte_len],
                                )?;
                                if let ExecMetaBindOutcome::Bound(plan) = self
                                    .try_bind_v3_hip_plan_from_exec_meta(
                                        desc,
                                        plane_b_base_off,
                                        p_dev as usize as u64,
                                        Some(arc_wb),
                                        &init_entries,
                                        m_off,
                                        &meta_hdr,
                                        mslice,
                                        mask,
                                        &resolved_aux,
                                        hip,
                                        std::ptr::null_mut(),
                                        Some(SplitPlaneBSpec {
                                            mapped_buf: mapped_b,
                                            base_off: plane_b_base_off,
                                            byte_len: b_byte_len,
                                            host_slice: &plane_b_tail[..b_byte_len],
                                        }),
                                    )?
                                {
                                    host_bound = Some((p_dev, plan));
                                }
                            } else if let (Some(pa_ent), Some(renv_ent)) = (
                                init_entries.iter().find(|e| {
                                    (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                                        && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                                        && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                                }),
                                init_entries
                                    .iter()
                                    .find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE),
                            ) {
                                let pa_off = pa_ent.offset_u32 as usize;
                                let re_off = renv_ent.offset_u32 as usize;
                                let re_len = renv_ent.byte_len_u32 as usize;
                                if pa_off.saturating_add(32) <= host_prefix.len()
                                    && re_len >= m * 16
                                    && re_off.saturating_add(re_len) <= host_prefix.len()
                                {
                                    let mut swiz_hdr_bytes = [0u8; 32];
                                    swiz_hdr_bytes
                                        .copy_from_slice(&host_prefix[pa_off..pa_off + 32]);
                                    let (wb, _) =
                                        HipBuffer::upload_raw(&hip.api_arc(), host_prefix)?;
                                    let arc_wb = Arc::new(wb);
                                    let p_dev = arc_wb.as_raw_ptr() as *const c_void;
                                    let mapped_b = HipMappedHostBuffer::from_slice_mapped(
                                        &hip.api_arc(),
                                        &plane_b_tail[..b_byte_len],
                                    )?;
                                    if let Some(plan) = self
                                        .try_bind_split_plane_b_without_exec_meta(
                                            desc,
                                            p_dev as usize as u64,
                                            Some(arc_wb),
                                            &init_entries,
                                            &swiz_hdr_bytes,
                                            &host_prefix[re_off..re_off + re_len],
                                            &resolved_aux,
                                            hip,
                                            SplitPlaneBSpec {
                                                mapped_buf: mapped_b,
                                                base_off: plane_b_base_off,
                                                byte_len: b_byte_len,
                                                host_slice: &plane_b_tail[..b_byte_len],
                                            },
                                        )?
                                    {
                                        host_bound = Some((p_dev, plan));
                                    }
                                }
                            }
                        }
                        host_bound
                    }
                    PtrLocation::Null => None,
                };

                if let Some((p_dev, v3_plan)) = bound_opt {
                    if v3_plan.row_err_buf.is_some()
                        && v3_plan.has_plane_b
                        && v3_plan.csr_ro_buf.is_none()
                        && (!v3_plan.funnel_b_is_plane_b || v3_plan.can_run_funnel_mc)
                    {
                        if hip.has_rdna4_n1_funnel() {
                            hip.with_stream_workspace(std::ptr::null_mut(), |ws| {
                                ws.ensure_funnel_n1_wg_ws(hip, std::ptr::null_mut())
                                    .map(|_| ())
                            })?;
                        }
                        let (mut bias_dev, mut bias_dtype, keep_bias) = match resolved_aux.bias_loc
                        {
                            PtrLocation::HipDevice(dp) => {
                                (dp as *const c_void, resolved_aux.bias_dtype, None)
                            }
                            PtrLocation::Host => {
                                let s = unsafe {
                                    std::slice::from_raw_parts(
                                        resolved_aux.bias_ptr as *const u8,
                                        resolved_aux.bias_len_bytes,
                                    )
                                };
                                let (b, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                let p = b.as_raw_ptr() as *const c_void;
                                (p, resolved_aux.bias_dtype, Some(b))
                            }
                            PtrLocation::Null => (std::ptr::null(), 0, None),
                        };
                        if bias_dev.is_null() {
                            if let Some(ref eb) = v3_plan.emb_bias_buf {
                                bias_dev = eb.as_raw_ptr() as *const c_void;
                                bias_dtype = v3_plan.emb_bias_dtype;
                            }
                        }
                        return Ok(Lsi4LinearPlan {
                            desc: *desc,
                            planes_ptr,
                            planes_len,
                            aux_copy: aux_opt.copied(),
                            resolved_aux,
                            host_funnel: None,
                            mem_flags,
                            sibling_tag,
                            fast: PrecompiledLinearFast::ExactFunnelHip {
                                chunks: vec![(0, m, p_dev, None, v3_plan)],
                                bias_dev,
                                bias_dtype,
                                m_total: m,
                                k,
                                _keep_bias: keep_bias,
                            },
                            hip_api: Some(hip.api_arc()),
                            gpu_launched: std::sync::atomic::AtomicBool::new(false),
                            _keepalive: None,
                            _resident_guards: hip
                                .acquire_resident_weight_region(
                                    p_dev as usize as u64,
                                    plane_b_base_off,
                                )
                                .into_iter()
                                .collect(),
                        });
                    }
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_VULKAN
            && desc.num_experts <= 1
            && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
            && !matches!(
                desc.role,
                r if r == TensorRole::MoeExpert3D as u8
                    || r == TensorRole::MoeRouterGate as u8
            )
            && plane_b_base_off >= size_of::<V3PayloadHeader>() + size_of::<V3PlaneEntry>()
            && (plane_b_base_off % 4) == 0
        {
            if let Some(vk) = self.vulkan.as_ref().filter(|v| v.has_v03_linear_shaders()) {
                if desc.transform_kind == 0 {
                    if let Some(vk_funnel) = self.try_build_vulkan_funnel_plan_split(
                        desc,
                        planes_ptr,
                        plane_b_base_off,
                        planes_loc,
                        plane_b_tail,
                        &resolved_aux,
                        vk,
                    )? {
                        return Ok(Lsi4LinearPlan {
                            desc: *desc,
                            planes_ptr,
                            planes_len,
                            aux_copy: aux_opt.copied(),
                            resolved_aux,
                            host_funnel: None,
                            mem_flags,
                            sibling_tag,
                            fast: PrecompiledLinearFast::ExactFunnelVulkan(Arc::new(vk_funnel)),
                            hip_api: self.hip.as_ref().map(|h| h.api_arc()),
                            gpu_launched: std::sync::atomic::AtomicBool::new(false),
                            _keepalive: None,
                            _resident_guards: Vec::new(),
                        });
                    }
                }
                if let Some(vk_lin) = self.try_build_vulkan_linear_plan_ex(
                    desc,
                    planes_ptr,
                    plane_b_base_off,
                    planes_loc,
                    Some((plane_b_tail, plane_b_base_off)),
                    &resolved_aux,
                    sibling_tag,
                    vk,
                )? {
                    return Ok(Lsi4LinearPlan {
                        desc: *desc,
                        planes_ptr,
                        planes_len,
                        aux_copy: aux_opt.copied(),
                        resolved_aux,
                        host_funnel: None,
                        mem_flags,
                        sibling_tag,
                        fast: PrecompiledLinearFast::VulkanLinear(Arc::new(vk_lin)),
                        hip_api: self.hip.as_ref().map(|h| h.api_arc()),
                        gpu_launched: std::sync::atomic::AtomicBool::new(false),
                        _keepalive: None,
                        _resident_guards: Vec::new(),
                    });
                }
            }
        }

        if matches!(planes_loc, PtrLocation::HipDevice(_)) {
            return Err(
                "lsi4_linear_plan_create_with_plane_b refuses bulk Plane-A D2H download on VRAM planes_ptr; \
                 payload must satisfy physical-tail V3TailPartition on an active RDNA 4 HIP or Vulkan 1.3+ backend"
                    .to_string(),
            );
        }

        let host_prefix =
            unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, plane_b_base_off) };
        let mut full_planes = Vec::with_capacity(plane_b_base_off + plane_b_tail_len);
        full_planes.extend_from_slice(host_prefix);
        full_planes.extend_from_slice(plane_b_tail);
        let full_keep = Arc::new(full_planes);
        let mut full_desc = *desc;
        full_desc.planes_byte_len = full_keep.len() as u64;
        let mut plan = self.create_linear_plan(
            &full_desc,
            full_keep.as_ptr() as *const c_void,
            full_keep.len(),
            aux_opt,
            crate::common::gpu_abi_layout::LSI4_MEM_ALL_HOST,
            sibling_tag,
        )?;
        plan._keepalive = Some(full_keep);
        Ok(plan)
    }

    /// Precompile a zero-parse `Lsi4EmbedPlan` for repeated per-step `exec_embed_plan` dispatches.
    ///
    /// Resolves companion scales once at load time and pre-binds compressed `V3HipPlan` or raw
    /// passthrough device buffers so steady-state token gathering performs zero header parsing,
    /// zero companion resolution, zero `hipPointerGetAttributes` calls, zero `hipMalloc` calls,
    /// and zero host synchronizations.
    ///
    /// Used by: `lsi4_embed_plan_create`, `Lsi4ModelHandle`, and Rust integration tests.
    /// Calls: `resolve_aux_bundle`, `classify_ptr_safe`, `try_unwrap_direct_passthrough`,
    /// `try_get_or_build_v3_hip_plan`, `parse_multi_chunk_dir_any_loc`.
    pub fn create_embed_plan(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        mem_flags: u32,
    ) -> Result<Lsi4EmbedPlan, String> {
        let v_rows = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        if v_rows == 0 || k == 0 || planes_ptr.is_null() {
            return Err(
                "invalid descriptor or null planes_ptr in lsi4_embed_plan_create".to_string(),
            );
        }

        let resolved_aux =
            self.resolve_aux_bundle(desc, aux_opt, mem_flags, std::ptr::null_mut())?;
        let hip_ref = self.hip.as_ref();
        let planes_loc =
            classify_ptr_safe_with_vk(planes_ptr, mem_flags, hip_ref, self.vulkan.as_ref());
        let hip_api = hip_ref.map(|h| h.api_arc());

        let mut fast = PrecompiledEmbedFast::Fallback;
        if self.active_backend == LSI4_BACKEND_HIP
            && k >= 64
            && (k % 64) == 0
            && !resolved_aux.gptq_k_major
        {
            if let Some(hip) = hip_ref {
                if hip.has_matrix_core_kernels() {
                    let aux = &resolved_aux;
                    if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0 {
                        let passthrough_unwrapped = self.try_unwrap_direct_passthrough(
                            desc,
                            planes_ptr,
                            planes_len,
                            planes_loc,
                            false,
                            Some(hip),
                            std::ptr::null_mut(),
                        )?;
                        if let Some((raw_ptr, raw_len, raw_loc)) = passthrough_unwrapped {
                            if desc.transform_kind == 0
                                && aux.scale_ptr.is_null()
                                && aux.qzeros_ptr.is_null()
                                && aux.g_idx_ptr.is_null()
                            {
                                let mut keep_w: Option<HipBuffer<u8>> = None;
                                let raw_dev: *const c_void = match raw_loc {
                                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                                    PtrLocation::Host
                                        if (raw_len as u64) <= (self.vram_budget_bytes / 2) =>
                                    {
                                        let s = unsafe {
                                            std::slice::from_raw_parts(
                                                raw_ptr as *const u8,
                                                raw_len,
                                            )
                                        };
                                        let (wb, _) = HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                        let p = wb.as_raw_ptr() as *const c_void;
                                        keep_w = Some(wb);
                                        p
                                    }
                                    _ => std::ptr::null(),
                                };
                                if !raw_dev.is_null() {
                                    fast = PrecompiledEmbedFast::RawPassthroughHip {
                                        raw_dev,
                                        v_rows: v_rows as u32,
                                        k: k as u32,
                                        native_dtype: desc.native_dtype,
                                        sign_seed_u64: desc.sign_seed_u64,
                                        tensor_scale_secondary: aux.tensor_scale_secondary,
                                        post_scale_f32: aux.post_scale_f32,
                                        _keep_w: keep_w,
                                    };
                                }
                            }
                        } else if let Some(plan) = self.try_get_or_build_v3_hip_plan_inner(
                            desc,
                            planes_ptr,
                            planes_len,
                            planes_loc,
                            aux,
                            hip,
                            std::ptr::null_mut(),
                            true,
                        )? {
                            if plan.can_run_embed_gpu {
                                let mut keep_w: Option<HipBuffer<u8>> = None;
                                let p_dev: *const c_void =
                                    if let Some(ref b) = plan.resident_planes_buf {
                                        b.as_raw_ptr() as *const c_void
                                    } else {
                                        match planes_loc {
                                            PtrLocation::HipDevice(dp) => dp as *const c_void,
                                            PtrLocation::Host => {
                                                if (planes_len as u64)
                                                    <= (self.vram_budget_bytes / 2)
                                                {
                                                    let s = unsafe {
                                                        std::slice::from_raw_parts(
                                                            planes_ptr as *const u8,
                                                            planes_len,
                                                        )
                                                    };
                                                    let (wb, _) =
                                                        HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                                    let p = wb.as_raw_ptr() as *const c_void;
                                                    keep_w = Some(wb);
                                                    p
                                                } else {
                                                    std::ptr::null()
                                                }
                                            }
                                            PtrLocation::Null => std::ptr::null(),
                                        }
                                    };
                                if !p_dev.is_null() {
                                    let sm_dev = plan
                                        .sign_mask_buf
                                        .as_ref()
                                        .map(|b| b.as_raw_ptr() as *const c_void)
                                        .unwrap_or(std::ptr::null());
                                    let plan_desc_dev =
                                        plan.plan_desc_buf.as_raw_ptr() as *const c_void;
                                    fast = PrecompiledEmbedFast::V3CompressedSingleHip {
                                        planes_dev: p_dev,
                                        plan_desc_dev,
                                        sign_mask_dev: sm_dev,
                                        v_rows: v_rows as u32,
                                        k: k as u32,
                                        native_dtype: desc.native_dtype,
                                        sign_seed_u64: desc.sign_seed_u64,
                                        tensor_scale_secondary: aux.tensor_scale_secondary,
                                        post_scale_f32: aux.post_scale_f32,
                                        _keep_v3: plan,
                                        _keep_w: keep_w,
                                    };
                                }
                            }
                        }
                    } else if (planes_len as u64) <= (self.vram_budget_bytes / 2) {
                        if let Ok(chunks) = self.parse_multi_chunk_dir_any_loc(
                            planes_ptr,
                            planes_len,
                            planes_loc,
                            hip,
                            std::ptr::null_mut(),
                        ) {
                            let mut chunk_items: Vec<(
                                usize,
                                usize,
                                *const c_void,
                                Option<HipBuffer<u8>>,
                                Arc<V3HipPlan>,
                            )> = Vec::with_capacity(chunks.len());
                            let mut row_cursor = 0usize;
                            let mut all_ok = !chunks.is_empty();
                            for (rel_off, blen, chunk_rows) in chunks {
                                if chunk_rows == 0
                                    || row_cursor + chunk_rows > v_rows
                                    || rel_off + blen > planes_len
                                {
                                    all_ok = false;
                                    break;
                                }
                                let Some(sub_aux) =
                                    slice_aux_for_row_chunk(aux, row_cursor, chunk_rows, k)
                                else {
                                    all_ok = false;
                                    break;
                                };
                                let mut sub_desc = *desc;
                                sub_desc.m_rows = chunk_rows as u32;
                                sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                                sub_desc.planes_byte_len = blen as u64;
                                let (sub_ptr, sub_loc) =
                                    offset_ptr_loc(planes_ptr, planes_loc, rel_off);
                                let Some(plan) = self.try_get_or_build_v3_hip_plan_inner(
                                    &sub_desc,
                                    sub_ptr,
                                    blen,
                                    sub_loc,
                                    &sub_aux,
                                    hip,
                                    std::ptr::null_mut(),
                                    true,
                                )?
                                else {
                                    all_ok = false;
                                    break;
                                };
                                if !plan.can_run_embed_gpu {
                                    all_ok = false;
                                    break;
                                }
                                let (dev_p, keep_c) =
                                    if let Some(ref b) = plan.resident_planes_buf {
                                        (b.as_raw_ptr() as *const c_void, None)
                                    } else {
                                        match sub_loc {
                                            PtrLocation::HipDevice(dp) => {
                                                (dp as *const c_void, None)
                                            }
                                            PtrLocation::Host => {
                                                let s = unsafe {
                                                    std::slice::from_raw_parts(
                                                        sub_ptr as *const u8,
                                                        blen,
                                                    )
                                                };
                                                let (wb, _) =
                                                    HipBuffer::upload_raw(&hip.api_arc(), s)?;
                                                let p = wb.as_raw_ptr() as *const c_void;
                                                (p, Some(wb))
                                            }
                                            PtrLocation::Null => {
                                                all_ok = false;
                                                break;
                                            }
                                        }
                                    };
                                chunk_items.push((row_cursor, chunk_rows, dev_p, keep_c, plan));
                                row_cursor += chunk_rows;
                            }
                            if all_ok && row_cursor == v_rows {
                                fast = PrecompiledEmbedFast::V3CompressedMultiChunkHip {
                                    chunks: chunk_items,
                                    k,
                                    native_dtype: desc.native_dtype,
                                    sign_seed_u64: desc.sign_seed_u64,
                                    tensor_scale_secondary: aux.tensor_scale_secondary,
                                    post_scale_f32: aux.post_scale_f32,
                                };
                            }
                        }
                    }
                }
            }
        } else if self.active_backend == LSI4_BACKEND_VULKAN && !resolved_aux.gptq_k_major {
            if let Some(vk) = self.vulkan.as_ref().filter(|v| v.has_v03_linear_shaders()) {
                if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0 {
                    if let Some(vk_embed) = self.try_build_vulkan_embed_plan(
                        desc,
                        planes_ptr,
                        planes_len,
                        planes_loc,
                        &resolved_aux,
                        vk,
                    )? {
                        fast = PrecompiledEmbedFast::VulkanEmbed(Arc::new(vk_embed));
                    }
                } else if let Ok(chunks) =
                    self.parse_multi_chunk_dir_vk(planes_ptr, planes_len, planes_loc, vk)
                {
                    if let Some(merged_embed) = self.try_merge_bf16_two_plane_embed_chunks_host(
                        desc,
                        planes_ptr,
                        planes_len,
                        planes_loc,
                        &chunks,
                        &resolved_aux,
                        vk,
                    )? {
                        let exec_ring = vk.create_command_graph_ring(8)?;
                        fast = PrecompiledEmbedFast::VulkanMultiChunkEmbed(Arc::new(
                            VulkanMultiChunkEmbedPlan {
                                exec_ring: Mutex::new(exec_ring),
                                captured_nodes: Mutex::new(Vec::new()),
                                chunks: Vec::new(),
                                merged_bf16_two_plane_embed: Some(Arc::new(merged_embed)),
                                total_v_rows: v_rows as u32,
                                k: k as u32,
                                _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
                            },
                        ));
                    } else {
                        let mut chunk_items: Vec<(u32, Arc<VulkanEmbedPlan>)> =
                            Vec::with_capacity(chunks.len());
                        let mut row_cursor = 0usize;
                        let mut all_ok = !chunks.is_empty();
                        for &(rel_off, blen, chunk_rows) in &chunks {
                            if chunk_rows == 0
                                || row_cursor + chunk_rows > v_rows
                                || rel_off + blen > planes_len
                            {
                                all_ok = false;
                                break;
                            }
                            let Some(sub_aux) =
                                slice_aux_for_row_chunk(&resolved_aux, row_cursor, chunk_rows, k)
                            else {
                                all_ok = false;
                                break;
                            };
                            let mut sub_desc = *desc;
                            sub_desc.m_rows = chunk_rows as u32;
                            sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                            sub_desc.planes_byte_len = blen as u64;
                            let (sub_ptr, sub_loc) =
                                offset_ptr_loc(planes_ptr, planes_loc, rel_off);
                            if matches!(sub_loc, PtrLocation::Host) && sub_desc.sign_seed_u64 == 0
                            {
                                let s = unsafe {
                                    std::slice::from_raw_parts(sub_ptr as *const u8, blen)
                                };
                                sub_desc.sign_seed_u64 =
                                    effective_v3_sign_seed(desc.sign_seed_u64, s);
                            }
                            let Some(vk_embed) = self.try_build_vulkan_embed_plan(
                                &sub_desc,
                                sub_ptr,
                                blen,
                                sub_loc,
                                &sub_aux,
                                vk,
                            )?
                            else {
                                all_ok = false;
                                break;
                            };
                            chunk_items.push((row_cursor as u32, Arc::new(vk_embed)));
                            row_cursor += chunk_rows;
                        }
                        if all_ok && row_cursor == v_rows {
                            let exec_ring = vk.create_command_graph_ring(8)?;
                            fast = PrecompiledEmbedFast::VulkanMultiChunkEmbed(Arc::new(
                                VulkanMultiChunkEmbedPlan {
                                    exec_ring: Mutex::new(exec_ring),
                                    captured_nodes: Mutex::new(Vec::new()),
                                    chunks: chunk_items,
                                    merged_bf16_two_plane_embed: None,
                                    total_v_rows: v_rows as u32,
                                    k: k as u32,
                                    _dmabuf_cache_guard: ClearDmabufCacheOnDrop(
                                        vk.dmabuf_cache_arc(),
                                    ),
                                },
                            ));
                        }
                    }
                }
            }
        }

        Ok(Lsi4EmbedPlan {
            desc: *desc,
            planes_ptr,
            planes_len,
            aux_copy: aux_opt.copied(),
            resolved_aux,
            mem_flags,
            fast,
            hip_api,
            gpu_launched: std::sync::atomic::AtomicBool::new(false),
            _keepalive: None,
        })
    }

    /// Merge `L3MC` host-resident `subfmt 32` (`TILE_SUBFMT_BF16_TWO_PLANE_4BIT`) embedding chunks into
    /// a single `VulkanEmbedPlan` (`embed_gather_bf16_two_plane` writes `0` on out-of-range rows, so GPU
    /// token buffers cannot run multiple chunks sequentially into the same output buffer).
    #[allow(clippy::too_many_arguments)]
    fn try_merge_bf16_two_plane_embed_chunks_host(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        chunks: &[(usize, usize, usize)],
        resolved_aux: &ResolvedAux,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanEmbedPlan>, String> {
        let v_rows = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        if chunks.len() <= 1
            || desc.native_dtype != LSI4_DTYPE_BF16
            || !matches!(planes_loc, PtrLocation::Host)
            || planes_ptr.is_null()
            || planes_len == 0
            || v_rows == 0
            || k == 0
        {
            return Ok(None);
        }
        let planes_slice = unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
        let mut row_cursor = 0usize;
        struct ChunkRef<'a> {
            chunk_bytes: &'a [u8],
            pslice: &'a [u8],
            hdr: SwizzledTilePlaneHeader,
            chunk_rows: usize,
        }
        let mut parsed_chunks: Vec<ChunkRef<'_>> = Vec::with_capacity(chunks.len());
        for &(rel_off, blen, chunk_rows) in chunks {
            if chunk_rows == 0 || row_cursor + chunk_rows > v_rows || rel_off + blen > planes_len {
                return Ok(None);
            }
            row_cursor += chunk_rows;
            let chunk_bytes = &planes_slice[rel_off..rel_off + blen];
            let Ok((_, entries)) = parse_v3_payload_directory_slice(chunk_bytes) else {
                return Ok(None);
            };
            let mut sw_plane: Option<(&[u8], SwizzledTilePlaneHeader)> = None;
            for e in entries {
                if (e.plane_flags & (PLANE_FLAG_H64 | PLANE_FLAG_PLANE_B)) != 0 {
                    return Ok(None);
                }
                if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                    if sw_plane.is_some() {
                        return Ok(None);
                    }
                    let Ok(pslice) = v3_plane_slice(chunk_bytes, e) else {
                        return Ok(None);
                    };
                    let Ok(hdr) = parse_swizzled_tile_plane_header(pslice) else {
                        return Ok(None);
                    };
                    if hdr.subfmt != TILE_SUBFMT_BF16_TWO_PLANE_4BIT {
                        return Ok(None);
                    }
                    sw_plane = Some((pslice, hdr));
                } else if e.tier_id < 0x80 && (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0 {
                    return Ok(None);
                }
            }
            let Some((pslice, hdr)) = sw_plane else {
                return Ok(None);
            };
            parsed_chunks.push(ChunkRef {
                chunk_bytes,
                pslice,
                hdr,
                chunk_rows,
            });
        }
        if row_cursor != v_rows {
            return Ok(None);
        }

        let tiles_m_tot = v_rows.div_ceil(16);
        let blocks_per_row = k.div_ceil(64);
        let total_tiles_tot = tiles_m_tot * blocks_per_row;
        let fast_concat_ok = parsed_chunks[..parsed_chunks.len() - 1]
            .iter()
            .all(|c| (c.chunk_rows % 16) == 0);

        let pdata = if fast_concat_ok {
            let m_pad16_tot = tiles_m_tot * 16;
            let num_chunks_64k = k.div_ceil(65_536);
            let weight_slice_offset = 256usize;
            let tiles_bytes = total_tiles_tot * BF16_TWO_PLANE_4BIT_TILE_BYTES;
            let aux_offset = (weight_slice_offset + tiles_bytes + 255) & !255;
            let row_offs_words_tot = num_chunks_64k * m_pad16_tot + 1;
            let scale_offset = (aux_offset + row_offs_words_tot * 4 + 255) & !255;

            let read_u32_at_byte = |slice: &[u8], byte_off: usize| -> u32 {
                u32::from_le_bytes([
                    slice[byte_off],
                    slice[byte_off + 1],
                    slice[byte_off + 2],
                    slice[byte_off + 3],
                ])
            };
            let mut total_csr_nnz = 0usize;
            for c in &parsed_chunks {
                let m_pad16_c = c.chunk_rows.div_ceil(16) * 16;
                let end_bo = (c.hdr.aux_offset as usize) + (num_chunks_64k * m_pad16_c) * 4;
                if end_bo + 4 > c.pslice.len() {
                    return Ok(None);
                }
                total_csr_nnz += read_u32_at_byte(c.pslice, end_bo) as usize;
            }
            let csr_bytes_padded = ((total_csr_nnz * 4).max(16) + 15) & !15;
            let mut merged_pdata = vec![0u8; scale_offset + csr_bytes_padded];
            let merged_hdr = SwizzledTilePlaneHeader {
                magic: V3_TILE_PLANE_MAGIC,
                subfmt: TILE_SUBFMT_BF16_TWO_PLANE_4BIT,
                scale_fmt: TILE_SCALE_EXP8_16,
                weight_slice_count: 4,
                aux_stride_64: 0,
                tile_count: total_tiles_tot as u32,
                blocks_per_row: blocks_per_row as u32,
                weight_slice_offset: weight_slice_offset as u32,
                scale_offset: scale_offset as u32,
                aux_offset: aux_offset as u32,
                idx_offset: 0,
            };
            merged_pdata[..32].copy_from_slice(bytemuck::bytes_of(&merged_hdr));
            write_swizzled_plane_logical_dims(&mut merged_pdata, v_rows as u32, k as u32);

            let mut tile_cursor = 0usize;
            for c in &parsed_chunks {
                let tiles_c = c.chunk_rows.div_ceil(16) * blocks_per_row;
                let src_beg = c.hdr.weight_slice_offset as usize;
                let src_end = src_beg + tiles_c * BF16_TWO_PLANE_4BIT_TILE_BYTES;
                if src_end > c.pslice.len() {
                    return Ok(None);
                }
                let dst_beg = weight_slice_offset + tile_cursor * BF16_TWO_PLANE_4BIT_TILE_BYTES;
                merged_pdata[dst_beg..dst_beg + tiles_c * BF16_TWO_PLANE_4BIT_TILE_BYTES]
                    .copy_from_slice(&c.pslice[src_beg..src_end]);
                tile_cursor += tiles_c;
            }

            let mut csr_cursor = 0u32;
            for ch in 0..num_chunks_64k {
                let mut ch_row_cursor = 0usize;
                for (c_idx, c) in parsed_chunks.iter().enumerate() {
                    let m_pad16_c = c.chunk_rows.div_ceil(16) * 16;
                    let ch_beg_bo = (c.hdr.aux_offset as usize) + (ch * m_pad16_c) * 4;
                    let ch_end_bo = (c.hdr.aux_offset as usize) + ((ch + 1) * m_pad16_c) * 4;
                    if ch_end_bo + 4 > c.pslice.len() {
                        return Ok(None);
                    }
                    let beg_c_ch = read_u32_at_byte(c.pslice, ch_beg_bo);
                    let end_c_ch = read_u32_at_byte(c.pslice, ch_end_bo);
                    let nnz_c_ch = end_c_ch.saturating_sub(beg_c_ch) as usize;
                    let rows_copy_c = if c_idx + 1 == parsed_chunks.len() {
                        m_pad16_c
                    } else {
                        c.chunk_rows
                    };
                    for r in 0..rows_copy_c {
                        let ro_c = read_u32_at_byte(
                            c.pslice,
                            (c.hdr.aux_offset as usize) + (ch * m_pad16_c + r) * 4,
                        );
                        let ro_merged = (ro_c.saturating_sub(beg_c_ch)).saturating_add(csr_cursor);
                        let dst = aux_offset + (ch * m_pad16_tot + ch_row_cursor + r) * 4;
                        merged_pdata[dst..dst + 4].copy_from_slice(&ro_merged.to_le_bytes());
                    }
                    if nnz_c_ch > 0 {
                        let csr_src_beg = (c.hdr.scale_offset as usize) + (beg_c_ch as usize) * 4;
                        let csr_src_end = csr_src_beg + nnz_c_ch * 4;
                        let csr_dst_beg = scale_offset + (csr_cursor as usize) * 4;
                        if csr_src_end > c.pslice.len()
                            || csr_dst_beg + nnz_c_ch * 4 > merged_pdata.len()
                        {
                            return Ok(None);
                        }
                        merged_pdata[csr_dst_beg..csr_dst_beg + nnz_c_ch * 4]
                            .copy_from_slice(&c.pslice[csr_src_beg..csr_src_end]);
                    }
                    csr_cursor = csr_cursor.saturating_add(nnz_c_ch as u32);
                    ch_row_cursor += c.chunk_rows;
                }
            }
            let final_bo = aux_offset + (num_chunks_64k * m_pad16_tot) * 4;
            merged_pdata[final_bo..final_bo + 4].copy_from_slice(&csr_cursor.to_le_bytes());
            merged_pdata
        } else {
            let mut raw_merged = Vec::with_capacity(v_rows * k * 2);
            let mut sub_raw = Vec::new();
            for c in &parsed_chunks {
                let mut sub_desc = *desc;
                sub_desc.m_rows = c.chunk_rows as u32;
                sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                sub_desc.planes_byte_len = c.chunk_bytes.len() as u64;
                decode_bitlock_v3(&sub_desc, c.chunk_bytes, &mut sub_raw)?;
                raw_merged.extend_from_slice(&sub_raw);
            }
            let strict = (desc.flags & DESC_FLAG_STRICT) != 0;
            encode_matrix_bf16_two_plane_4bit(&raw_merged, v_rows, k, strict, false).0
        };

        let plane = PlaneBuild {
            tier_id: QuantTierV3::T4H64DualInt4Or8Bit as u8,
            plane_flags: PLANE_FLAG_SWIZZLED_EVEN_ODD,
            elem_dtype: crate::common::dtypes::DtypeCode::I8 as u8,
            encoding: ENC_SWIZZLED_INT8,
            elem_count: (total_tiles_tot * 1024) as u32,
            data: pdata,
        };
        let tag_fmt = (QuantTierV3::T4H64DualInt4Or8Bit as u16) << 4;
        let merged_payload = assemble_v3_payload(64, tag_fmt, vec![plane]);
        let mut merged_desc = *desc;
        merged_desc.m_rows = v_rows as u32;
        merged_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
        merged_desc.planes_byte_len = merged_payload.len() as u64;
        self.try_build_vulkan_embed_plan(
            &merged_desc,
            merged_payload.as_ptr() as *const c_void,
            merged_payload.len(),
            PtrLocation::Host,
            resolved_aux,
            vk,
        )
    }

    /// Precompile a zero-parse `VulkanFunnelPlan` from a split `[planes_prefix | plane_b_tail]`
    /// two-plane `subfmt 7` + `Plane-B` `ExactFunnel` payload with **`0` bulk `Plane-A` D2H downloads**
    /// and `Plane-B` bound strictly in `VulkanMappedHostBuffer` (`0` VRAM copies).
    #[allow(clippy::too_many_arguments)]
    fn try_build_vulkan_funnel_plan_split(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        plane_b_base_off: usize,
        planes_loc: PtrLocation,
        plane_b_tail: &[u8],
        aux: &ResolvedAux,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanFunnelPlan>, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        if m == 0
            || k == 0
            || !matches!(
                d,
                LSI4_DTYPE_BF16
                    | LSI4_DTYPE_F16
                    | LSI4_DTYPE_F32
                    | LSI4_DTYPE_F64
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
            )
            || aux.gptq_k_major
            || !aux.qzeros_ptr.is_null()
            || !(aux.post_scale_f32 > 0.0
                && aux.post_scale_f32.is_finite()
                && aux.tensor_scale_secondary.is_finite()
                && aux.tensor_scale_secondary != 0.0)
        {
            return Ok(None);
        }

        // Step 1: Acquire prefix backing (zero-copy DMA-BUF on HipDevice or single upload on Host)
        // and read ONLY the small directory + SwizzledTilePlaneHeader + ExecMeta / RowEnvelope.
        let mut planes_buf: Option<VulkanDeviceBuffer> = None;
        let mut planes_dmabuf: Option<Arc<VulkanImportedDmabuf>> = None;
        let dir_bytes_vec: Vec<u8>;
        match planes_loc {
            PtrLocation::HipDevice(dp) => {
                let dma = vk.import_hip_device_ptr_fresh(dp, plane_b_base_off)?;
                let prefix_len = plane_b_base_off.min(512);
                let mut hdr_stack = [0u8; 512];
                vk.read_dmabuf_slice(&dma, 0, &mut hdr_stack[..prefix_len])?;
                let hdr: V3PayloadHeader = bytemuck::pod_read_unaligned(&hdr_stack[0..8]);
                if hdr.block_size != 64 || hdr.num_planes == 0 || hdr.num_planes > 256 {
                    return Ok(None);
                }
                let dir_bytes = size_of::<V3PayloadHeader>()
                    + (hdr.num_planes as usize) * size_of::<V3PlaneEntry>();
                if dir_bytes > plane_b_base_off {
                    return Ok(None);
                }
                if dir_bytes <= prefix_len {
                    dir_bytes_vec = hdr_stack[..dir_bytes].to_vec();
                } else {
                    let mut dv = vec![0u8; dir_bytes];
                    vk.read_dmabuf_slice(&dma, 0, &mut dv)?;
                    dir_bytes_vec = dv;
                }
                planes_dmabuf = Some(dma);
            }
            PtrLocation::Host => {
                let host_prefix = unsafe {
                    std::slice::from_raw_parts(planes_ptr as *const u8, plane_b_base_off)
                };
                if host_prefix.len() < size_of::<V3PayloadHeader>() {
                    return Ok(None);
                }
                let hdr: V3PayloadHeader = bytemuck::pod_read_unaligned(&host_prefix[0..8]);
                if hdr.block_size != 64 || hdr.num_planes == 0 || hdr.num_planes > 256 {
                    return Ok(None);
                }
                let dir_bytes = size_of::<V3PayloadHeader>()
                    + (hdr.num_planes as usize) * size_of::<V3PlaneEntry>();
                if dir_bytes > plane_b_base_off {
                    return Ok(None);
                }
                dir_bytes_vec = host_prefix[..dir_bytes].to_vec();
                planes_buf = Some(vk.create_ro_bytes_padded("vk_funnel_planes_a", host_prefix)?);
            }
            PtrLocation::Null => return Ok(None),
        }

        let Some((init_entries, b_byte_len)) = Self::parse_v3_split_prefix_directory(
            &dir_bytes_vec,
            plane_b_base_off,
            plane_b_tail.len(),
        ) else {
            return Ok(None);
        };
        if init_entries
            .iter()
            .any(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 || (e.plane_flags & PLANE_FLAG_H64) != 0)
        {
            return Ok(None);
        }
        let a_entries: Vec<&V3PlaneEntry> = init_entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
            })
            .collect();
        let b_entries: Vec<&V3PlaneEntry> = init_entries
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
            .collect();
        if a_entries.len() != 1
            || b_entries.len() != 1
            || (b_entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0
        {
            return Ok(None);
        }
        let pa_ent = a_entries[0];
        let pb_ent = b_entries[0];
        let Some(pb_rel) = (pb_ent.offset_u32 as usize).checked_sub(plane_b_base_off) else {
            return Ok(None);
        };
        if pb_ent.encoding != ENC_SPLIT3_BF16
            || (pb_ent.byte_len_u32 as usize) < 16
            || pb_rel + 16 > b_byte_len
            || !is_split3_plane_b(&plane_b_tail[pb_rel..])
        {
            return Ok(None);
        }

        // Helper to read small metadata slices from prefix without ever downloading bulk Plane-A.
        let read_prefix_meta = |off: usize, len: usize| -> Result<Vec<u8>, String> {
            let end = off
                .checked_add(len)
                .ok_or_else(|| "prefix metadata offset overflow".to_string())?;
            if end > plane_b_base_off {
                return Err("prefix metadata slice exceeds plane_b_base_off".to_string());
            }
            if let Some(ref dma) = planes_dmabuf {
                let mut out = vec![0u8; len];
                vk.read_dmabuf_slice(dma, off, &mut out)?;
                Ok(out)
            } else {
                let host_prefix = unsafe {
                    std::slice::from_raw_parts(planes_ptr as *const u8, plane_b_base_off)
                };
                Ok(host_prefix[off..end].to_vec())
            }
        };

        let swiz_hdr_bytes = read_prefix_meta(pa_ent.offset_u32 as usize, 32)?;
        let shdr: SwizzledTilePlaneHeader = bytemuck::pod_read_unaligned(&swiz_hdr_bytes[..32]);
        let expected_tiles = m.div_ceil(16) * k.div_ceil(64);
        let mask = self.effective_mask_for_desc(desc);
        if shdr.magic != V3_TILE_PLANE_MAGIC
            || !is_vulkan_funnel_plane_a_subfmt(shdr.subfmt)
            || !swizzled_subfmt_allowed_under_mask(shdr.subfmt, pa_ent.elem_dtype, mask)
            || shdr.idx_offset != 0
            || (shdr.tile_count as usize) != expected_tiles
        {
            return Ok(None);
        }

        // Step 2: Resolve certified `row_err[M]` (preferring in-place GPU ExecMeta when unscaled
        // and aligned -> 0 duplicate VRAM copies; otherwise compute from ExecMeta or RowEnvelope).
        let needs_row_err_scaling =
            !aux.scale_ptr.is_null() || (aux.tensor_scale_secondary_f64 - 1.0).abs() > 0.0;
        let min_ssbo_align = vk.caps().min_storage_buffer_offset_alignment.max(4);
        let base_planes_off = planes_dmabuf.as_ref().map(|d| d.byte_offset()).unwrap_or(0);

        let mut row_err_buf: Option<VulkanDeviceBuffer> = None;
        let mut row_err_in_planes_off: Option<u64> = None;

        if let Some(meta_ent) = init_entries.iter().find(|e| e.tier_id == PLANE_ID_GPU_EXEC_META) {
            let m_off = meta_ent.offset_u32 as usize;
            let m_len = meta_ent.byte_len_u32 as usize;
            if m_off % 256 == 0 && m_len >= 256 && m_off.saturating_add(m_len) <= plane_b_base_off {
                let meta_hdr_bytes = read_prefix_meta(m_off, size_of::<Lsi4GpuExecMeta>())?;
                let meta_hdr: Lsi4GpuExecMeta = bytemuck::pod_read_unaligned(&meta_hdr_bytes);
                let re_rel = meta_hdr.row_err_off_u32 as usize;
                let re_cnt = meta_hdr.row_err_count_u32 as usize;
                if re_rel != 0 && re_cnt >= m && re_rel.saturating_add(m * 4) <= m_len {
                    let abs_re_off = (m_off + re_rel) as u64;
                    if !needs_row_err_scaling && ((base_planes_off + abs_re_off) % min_ssbo_align) == 0 {
                        row_err_in_planes_off = Some(abs_re_off);
                    } else {
                        let raw_re = read_prefix_meta(m_off + re_rel, m * 4)?;
                        let aux_comp = if needs_row_err_scaling {
                            Some(AuxCompanionHost::load_with_vk(
                                aux,
                                k,
                                self.hip.as_ref(),
                                Some(vk),
                                std::ptr::null_mut(),
                            )?)
                        } else {
                            None
                        };
                        let mut re_f32 = vec![0.0f32; m];
                        for (r, slot) in re_f32.iter_mut().enumerate() {
                            let base_err = read_f32_le(&raw_re, r).max(0.0) as f64;
                            let max_sc = match aux_comp.as_ref() {
                                Some(ac) => match aux.scale_mode {
                                    COMP_SCALE_PER_ROW => ac.scale_at(r, 0, m, k).abs(),
                                    _ => aux.tensor_scale_secondary_f64.abs(),
                                },
                                None => 1.0,
                            };
                            let prod = base_err * max_sc;
                            *slot = if prod == 0.0 {
                                0.0
                            } else {
                                ((prod as f32).max(0.0)).next_up()
                            };
                        }
                        row_err_buf = Some(vk.create_ro_bytes_padded(
                            "vk_funnel_row_err",
                            bytemuck::cast_slice(&re_f32),
                        )?);
                    }
                }
            }
        }
        if row_err_buf.is_none() && row_err_in_planes_off.is_none() {
            let Some(renv_ent) = init_entries.iter().find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE)
            else {
                return Ok(None);
            };
            let re_off = renv_ent.offset_u32 as usize;
            let re_len = renv_ent.byte_len_u32 as usize;
            if re_len < m * 16 || re_off.saturating_add(re_len) > plane_b_base_off {
                return Ok(None);
            }
            let renv_bytes = read_prefix_meta(re_off, m * 16)?;
            let aux_comp = if needs_row_err_scaling {
                Some(AuxCompanionHost::load_with_vk(
                    aux,
                    k,
                    self.hip.as_ref(),
                    Some(vk),
                    std::ptr::null_mut(),
                )?)
            } else {
                None
            };
            let mut re_f32 = vec![0.0f32; m];
            for (r, slot) in re_f32.iter_mut().enumerate() {
                let res_sq = read_f32_le(&renv_bytes, r * 4 + 3).max(0.0) as f64;
                if res_sq == 0.0 {
                    *slot = 0.0;
                    continue;
                }
                let max_sc = match aux_comp.as_ref() {
                    Some(ac) => match aux.scale_mode {
                        COMP_SCALE_PER_ROW => ac.scale_at(r, 0, m, k).abs(),
                        _ => aux.tensor_scale_secondary_f64.abs(),
                    },
                    None => 1.0,
                };
                let prod = res_sq.sqrt() * max_sc;
                *slot = if prod == 0.0 {
                    0.0
                } else {
                    ((prod as f32).max(0.0)).next_up()
                };
            }
            row_err_buf = Some(vk.create_ro_bytes_padded(
                "vk_funnel_row_err",
                bytemuck::cast_slice(&re_f32),
            )?);
        }

        // Step 3: Build compact single-bucket `mc_plan` metadata for `subfmt 7` `Plane-A`.
        let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS];
        mc_words[MC_WORD_PLANES_BYTE_LEN] = plane_b_base_off as u32;
        mc_words[MC_WORD_NUM_BUCKETS] = 1;
        mc_words[MC_WORD_NATIVE_DTYPE] = d as u32;
        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_PLANE_OFFSET] = pa_ent.offset_u32;
        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = shdr.weight_slice_offset;
        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG] = (shdr.subfmt as u32)
            | ((shdr.scale_fmt as u32) << 8)
            | ((shdr.weight_slice_count as u32) << 16)
            | ((shdr.aux_stride_64 as u32) << 24);
        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG] = pa_ent.elem_dtype as u32;
        mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
        let mc_plan_buf = vk.create_ro_bytes_padded("vk_funnel_mc_plan", bytemuck::cast_slice(&mc_words))?;

        // Step 4: Bind optional per-row companion scale and bias.
        let mut row_scale_buf = None;
        let mut row_scale_dtype = 0u8;
        if !aux.scale_ptr.is_null() && aux.scale_mode == COMP_SCALE_PER_ROW {
            let bytes = read_ptr_to_host_with_vk(
                aux.scale_ptr,
                aux.scale_len_bytes,
                aux.scale_loc,
                self.hip.as_ref(),
                Some(vk),
                std::ptr::null_mut(),
            )?;
            row_scale_buf = Some(vk.create_ro_bytes_padded("vk_funnel_row_sc", &bytes)?);
            row_scale_dtype = aux.scale_dtype;
        }
        let mut bias_buf = None;
        let mut bias_dtype = 0u8;
        if !aux.bias_ptr.is_null() && aux.bias_dtype != 0 {
            let bytes = read_ptr_to_host_with_vk(
                aux.bias_ptr,
                aux.bias_len_bytes,
                aux.bias_loc,
                self.hip.as_ref(),
                Some(vk),
                std::ptr::null_mut(),
            )?;
            bias_buf = Some(vk.create_ro_bytes_padded("vk_funnel_bias", &bytes)?);
            bias_dtype = aux.bias_dtype;
        } else if let Some(be) = init_entries.iter().find(|e| e.tier_id == PLANE_TIER_BIAS) {
            let blen = be.byte_len_u32 as usize;
            if blen >= dtype_byte_len(be.elem_dtype, m) {
                let bbytes = read_prefix_meta(be.offset_u32 as usize, blen)?;
                bias_buf = Some(vk.create_ro_bytes_padded("vk_funnel_emb_bias", &bbytes)?);
                bias_dtype = be.elem_dtype;
            }
        }

        // Step 5: Place `Plane-B` `Plane-B` in GDDR6 VRAM whenever `planes_loc` is host-staged and
        // `Plane-B` fits in `vram_budget_bytes` (keeping total VRAM strictly `<` native while
        // running `Pass-3` at `550 GB/s`), reserving persistent `VulkanMappedHostBuffer` for
        // `PtrLocation::HipDevice` zero-copy DMA-BUF or tight-VRAM budget fallback.
        let is_vocab_head = desc.role == TensorRole::EmbedOrTiedLmHead as u8;
        let pb_slice = &plane_b_tail[pb_rel..b_byte_len];
        let want_pb_vram = !is_vocab_head || matches!(planes_loc, PtrLocation::Host);
        let (plane_b_vram, plane_b_host) = if want_pb_vram
            && vk
                .allocator()
                .vram_allocated_bytes()
                .saturating_add(pb_slice.len() as u64)
                <= self.vram_budget_bytes
        {
            match vk.create_ro_bytes_padded("vk_funnel_plane_b_vram", pb_slice) {
                Ok(vb) => (Some(vb), None),
                Err(_) => (None, Some(vk.create_mapped_host_buffer(pb_slice)?)),
            }
        } else {
            (None, Some(vk.create_mapped_host_buffer(pb_slice)?))
        };
        let surv_cap = (m as u32).min(4096).max(64);
        let init_scratch = if is_vocab_head {
            VulkanFunnelScratch::allocate(vk, m as u32, 16, surv_cap)?
        } else {
            VulkanFunnelScratch::allocate(vk, 16, 1, 64)?
        };
        let (s2_sig32, s2_exp_flags) =
            crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32(
                aux.tensor_scale_secondary,
                1.0,
            );
        let (tot_sig32, tot_exp_flags) =
            crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32(
                aux.tensor_scale_secondary,
                aux.post_scale_f32,
            );
        let bias_inv_ps_bits = if aux.post_scale_f32.is_finite() && aux.post_scale_f32 != 0.0 {
            (1.0f64 / (aux.post_scale_f32 as f64)) as f32
        } else {
            0.0f32
        }
        .to_bits();
        let use_fp32_u128 = matches!(d, LSI4_DTYPE_F32 | LSI4_DTYPE_F64);
        let is_unit_scale = aux.tensor_scale_secondary.to_bits() == 0x3F80_0000
            && aux.post_scale_f32.to_bits() == 0x3F80_0000;
        let weight_slice_abs_off = (pa_ent.offset_u32 as u64).saturating_add(shdr.weight_slice_offset as u64);
        let sc_abs_off = (pa_ent.offset_u32 as u64).saturating_add(shdr.scale_offset as u64);
        let int8_p1_n1_ok = is_vocab_head
            && vk.can_use_int8_funnel_n1_fast()
            && shdr.subfmt == 7
            && shdr.scale_fmt == 5
            && (m % 2) == 0
            && (k % 64) == 0
            && (weight_slice_abs_off % 8) == 0
            && (sc_abs_off % 4) == 0
            && (base_planes_off % 8) == 0
            && is_unit_scale
            && row_scale_buf.is_none()
            && bias_buf.is_none();
        let int8_p1_batch_ok = is_vocab_head
            && shdr.subfmt == 7
            && shdr.scale_fmt == 5
            && matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && (m % 2) == 0
            && (k % 64) == 0
            && (weight_slice_abs_off % 8) == 0
            && (sc_abs_off % 4) == 0
            && (base_planes_off % 8) == 0
            && is_unit_scale
            && row_scale_buf.is_none()
            && bias_buf.is_none();
        let int8_p3_w16_ok = vk.can_use_int8_funnel_p3_w16()
            && shdr.subfmt == 7
            && shdr.scale_fmt == 5
            && matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && is_unit_scale
            && row_scale_buf.is_none()
            && bias_buf.is_none();
        let pipe_p1_int8_n1 = if int8_p1_n1_ok {
            Some(vk.load_linear_pipeline_no_telemetry("funnel_pass1_int8_funnel_n1_tier_b", 5, 16, None)?)
        } else {
            None
        };
        let pipe_p1_int8_batch_tier_a = if int8_p1_batch_ok && vk.can_use_tier_a_int8() {
            Some(vk.load_linear_pipeline_no_telemetry(
                "funnel_pass1_int8_funnel_batch_tier_a",
                5,
                20,
                vk.profile().coop_int8_shape,
            )?)
        } else {
            None
        };
        let pipe_p1_int8_batch = if int8_p1_batch_ok {
            let ep = if vk.use_int_dot_decode() {
                "funnel_pass1_int8_funnel_batch_tier_b"
            } else {
                "funnel_pass1_int8_funnel_batch_tier_c"
            };
            Some(vk.load_linear_pipeline_no_telemetry(ep, 5, 20, None)?)
        } else {
            None
        };
        let pipe_p1_n1 = if is_vocab_head {
            let p1_ep = if vk.use_int_dot_decode() {
                "funnel_pass1_n1_tier_b"
            } else {
                "funnel_pass1_n1_tier_c"
            };
            Some(vk.load_linear_pipeline_no_telemetry(p1_ep, 7, 44, None)?)
        } else {
            None
        };
        let pipe_p2_norm_max = if is_vocab_head {
            Some(vk.load_linear_pipeline_no_telemetry("funnel_pass2_norm_max", 8, 20, None)?)
        } else {
            None
        };
        let pipe_p2_mark_surv = if is_vocab_head {
            Some(vk.load_linear_pipeline_no_telemetry("funnel_pass2_mark_surv", 6, 12, None)?)
        } else {
            None
        };
        let pipe_p3_int8_w16 = if int8_p3_w16_ok {
            Some(vk.load_linear_pipeline_no_telemetry("funnel_pass3_int8_funnel_w16_i64", 7, 32, None)?)
        } else {
            None
        };
        let p3_ep = if use_fp32_u128 {
            "funnel_pass3_fp32_u128"
        } else {
            "funnel_pass3_i64"
        };
        let pipe_p3_generic = vk.load_linear_pipeline_no_telemetry(p3_ep, 9, 40, None)?;
        let exec_ring = vk.create_command_graph_ring(8)?;

        Ok(Some(VulkanFunnelPlan {
            exec_ring: Mutex::new(exec_ring),
            captured_nodes: Mutex::new(Vec::new()),
            init_scratch: Some(init_scratch),
            overflow_scratch: Mutex::new(None),
            planes_buf,
            planes_dmabuf,
            plane_b_vram,
            plane_b_host,
            plane_b_rel_off: 0,
            plane_b_byte_len: pb_slice.len() as u32,
            mc_plan_buf: Some(mc_plan_buf),
            row_err_buf,
            row_err_in_planes_off,
            row_scale_buf,
            row_scale_dtype,
            bias_buf,
            bias_dtype,
            native_dtype: d,
            tensor_scale_secondary: aux.tensor_scale_secondary,
            post_scale_f32: aux.post_scale_f32,
            s2_sig32,
            s2_exp_flags,
            tot_sig32,
            tot_exp_flags,
            bias_inv_ps_bits,
            use_fp32_u128,
            int8_p1_n1_ok,
            int8_p1_batch_ok,
            int8_p3_w16_ok,
            m: m as u32,
            k: k as u32,
            is_vocab_head,
            pipe_p1_int8_n1,
            pipe_p1_int8_batch_tier_a,
            pipe_p1_int8_batch,
            pipe_p1_n1,
            pipe_p2_norm_max,
            pipe_p2_mark_surv,
            pipe_p3_int8_w16,
            pipe_p3_generic: Some(pipe_p3_generic),
            bf16_two_plane: None,
            bf16_two_plane_cast_scratch: Mutex::new(None),
            bf16_two_plane_embed_scratch: Mutex::new(None),
            _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
        }))
    }

    /// Precompile a zero-D2H `VulkanFunnelPlan` in `Bf16TwoPlane4Bit` mode for a single-chunk uniform
    /// `TILE_SUBFMT_BF16_TWO_PLANE_4BIT` (`subfmt 32`) tensor carrying `LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP`
    /// (`meta.row_err_count_u32 >= m_rows`, unit post-scale, `0` `Plane-B`, `0` bulk D2H).
    #[allow(clippy::too_many_arguments)]
    fn try_build_vulkan_funnel_plan_bf16_two_plane(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanFunnelPlan>, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        if desc.native_dtype != LSI4_DTYPE_BF16
            || m == 0
            || k == 0
            || (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0
            || desc.transform_kind != 0
            || desc.num_experts > 1
            || matches!(
                desc.role,
                r if r == TensorRole::MoeExpert3D as u8
                    || r == TensorRole::MoeRouterGate as u8
            )
            || aux.gptq_k_major
            || !aux.scale_ptr.is_null()
            || !aux.qzeros_ptr.is_null()
            || aux.tensor_scale_secondary != 1.0f32
            || aux.post_scale_f32 != 1.0f32
        {
            return Ok(None);
        }
        let expected_raw = dtype_byte_len(LSI4_DTYPE_BF16, m * k);
        let mut planes_dmabuf: Option<Arc<VulkanImportedDmabuf>> = None;
        let mut host_slice_opt: Option<&[u8]> = None;
        let (hdr, entries): (V3PayloadHeader, Vec<V3PlaneEntry>) = match planes_loc {
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
                if Self::is_raw_passthrough_bytes(desc, s, expected_raw) {
                    return Ok(None);
                }
                let Ok((h, es)) = parse_v3_payload_directory_slice(s) else {
                    return Ok(None);
                };
                host_slice_opt = Some(s);
                (h, es.to_vec())
            }
            PtrLocation::HipDevice(dp) => {
                let dma = vk.import_hip_device_ptr_fresh(dp as *const c_void, planes_len)?;
                let Some((h, es)) = Self::read_v3_directory_from_dmabuf(vk, &dma, planes_len)?
                else {
                    return Ok(None);
                };
                if planes_len == expected_raw
                    && ((desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0
                        || (h.num_planes == 0 && ((desc.tier_mask & 1) == 0 || expected_raw > 8))
                        || (h.num_planes > 0 && !matches!(h.block_size, 16 | 64)))
                {
                    return Ok(None);
                }
                planes_dmabuf = Some(dma);
                (h, es)
            }
            PtrLocation::Null => return Ok(None),
        };
        if hdr.block_size != 64 {
            return Ok(None);
        }
        let mut swiz_entries: Vec<V3PlaneEntry> = Vec::new();
        let mut meta_entry: Option<V3PlaneEntry> = None;
        let mut bias_entry: Option<V3PlaneEntry> = None;
        for &e in &entries {
            if e.tier_id == PLANE_ID_GPU_EXEC_META {
                meta_entry = Some(e);
                continue;
            }
            if e.tier_id == PLANE_TIER_BIAS {
                bias_entry = Some(e);
                continue;
            }
            if e.tier_id == PLANE_TIER_ROW_ENVELOPE
                || e.tier_id == crate::common::gpu_abi_layout::PLANE_TIER_W_SUM
                || (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
            {
                continue;
            }
            if (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                || (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
                || (e.plane_flags & PLANE_FLAG_H64) != 0
                || (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0
            {
                return Ok(None);
            }
            swiz_entries.push(e);
        }
        if swiz_entries.len() != 1 {
            return Ok(None);
        }
        let e0 = swiz_entries[0];
        let Some(meta_ent) = meta_entry else {
            return Ok(None);
        };
        if (e0.offset_u32 as usize).saturating_add(e0.byte_len_u32 as usize) > planes_len
            || (e0.byte_len_u32 as usize) < 32
        {
            return Ok(None);
        }
        let m_off = meta_ent.offset_u32 as usize;
        let m_len = meta_ent.byte_len_u32 as usize;
        if (m_off % 256) != 0
            || m_len < LSI4_GPU_EXEC_META_HEADER_BYTES
            || m_off.saturating_add(m_len) > planes_len
        {
            return Ok(None);
        }

        let read_small_meta = |off: usize, len: usize| -> Result<Vec<u8>, String> {
            let end = off
                .checked_add(len)
                .ok_or_else(|| "bf16_two_plane funnel meta offset overflow".to_string())?;
            if end > planes_len {
                return Err("bf16_two_plane funnel meta slice out of bounds".to_string());
            }
            if let Some(ref dma) = planes_dmabuf {
                let mut out = vec![0u8; len];
                vk.read_dmabuf_slice(dma, off, &mut out)?;
                Ok(out)
            } else {
                Ok(host_slice_opt.unwrap()[off..end].to_vec())
            }
        };

        let shdr_bytes = read_small_meta(e0.offset_u32 as usize, 32)?;
        let s0: SwizzledTilePlaneHeader = bytemuck::pod_read_unaligned(&shdr_bytes[..32]);
        let mask = self.effective_mask_for_desc(desc);
        if s0.magic != V3_TILE_PLANE_MAGIC
            || !is_valid_bf16_two_plane_header(&e0, &s0, m, k)
            || !swizzled_subfmt_allowed_under_mask(s0.subfmt, e0.elem_dtype, mask)
        {
            return Ok(None);
        }

        let meta_hdr_bytes = read_small_meta(m_off, LSI4_GPU_EXEC_META_HEADER_BYTES)?;
        let meta_hdr: Lsi4GpuExecMeta = bytemuck::pod_read_unaligned(&meta_hdr_bytes);
        if meta_hdr.magic_u32 != LSI4_GPU_EXEC_META_MAGIC
            || meta_hdr.version_u16 != LSI4_GPU_EXEC_META_VERSION
            || meta_hdr.header_bytes_u16 != LSI4_GPU_EXEC_META_HEADER_BYTES as u16
            || (meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP) == 0
        {
            return Ok(None);
        }
        let re_rel = meta_hdr.row_err_off_u32 as usize;
        let re_cnt = meta_hdr.row_err_count_u32 as usize;
        if re_rel == 0 || re_cnt < m || re_rel.saturating_add(m * 4) > m_len {
            return Ok(None);
        }

        let planes_buf = host_slice_opt
            .map(|hs| vk.create_ro_bytes_padded("vk_bf16_two_plane_funnel_planes", hs))
            .transpose()?;
        let bf16_two_plane = bind_bf16_two_plane_buffers(
            vk,
            planes_buf.as_ref(),
            planes_dmabuf.as_ref(),
            host_slice_opt,
            &e0,
            &s0,
        )?;

        let min_ssbo_align = vk.caps().min_storage_buffer_offset_alignment.max(4);
        let base_planes_off = planes_dmabuf.as_ref().map(|d| d.byte_offset()).unwrap_or(0);
        let abs_re_off = (m_off + re_rel) as u64;
        let (row_err_buf, row_err_in_planes_off) =
            if ((base_planes_off + abs_re_off) % min_ssbo_align) == 0 {
                (None, Some(abs_re_off))
            } else {
                let raw_re = read_small_meta(m_off + re_rel, m * 4)?;
                (
                    Some(vk.create_ro_bytes_padded("vk_bf16_two_plane_funnel_row_err", &raw_re)?),
                    None,
                )
            };

        let mut bias_buf = None;
        let mut bias_dtype = 0u8;
        if !aux.bias_ptr.is_null() && aux.bias_dtype != 0 {
            let bytes = read_ptr_to_host_with_vk(
                aux.bias_ptr,
                aux.bias_len_bytes,
                aux.bias_loc,
                self.hip.as_ref(),
                Some(vk),
                std::ptr::null_mut(),
            )?;
            bias_buf = Some(vk.create_ro_bytes_padded("vk_bf16_two_plane_funnel_bias", &bytes)?);
            bias_dtype = aux.bias_dtype;
        } else if let Some(be) = bias_entry {
            let blen = be.byte_len_u32 as usize;
            if blen >= dtype_byte_len(be.elem_dtype, m) {
                let bbytes = read_small_meta(be.offset_u32 as usize, blen)?;
                bias_buf = Some(vk.create_ro_bytes_padded("vk_bf16_two_plane_funnel_emb_bias", &bbytes)?);
                bias_dtype = be.elem_dtype;
            }
        }

        let exec_ring = vk.create_command_graph_ring(8)?;
        Ok(Some(VulkanFunnelPlan {
            exec_ring: Mutex::new(exec_ring),
            captured_nodes: Mutex::new(Vec::new()),
            init_scratch: None,
            overflow_scratch: Mutex::new(None),
            planes_buf,
            planes_dmabuf,
            plane_b_vram: None,
            plane_b_host: None,
            plane_b_rel_off: 0,
            plane_b_byte_len: 0,
            mc_plan_buf: None,
            row_err_buf,
            row_err_in_planes_off,
            row_scale_buf: None,
            row_scale_dtype: 0,
            bias_buf,
            bias_dtype,
            native_dtype: LSI4_DTYPE_BF16,
            tensor_scale_secondary: aux.tensor_scale_secondary,
            post_scale_f32: aux.post_scale_f32,
            s2_sig32: 0x8000_0000,
            s2_exp_flags: 0,
            tot_sig32: 0x8000_0000,
            tot_exp_flags: 0,
            bias_inv_ps_bits: 0x3F80_0000,
            use_fp32_u128: false,
            int8_p1_n1_ok: false,
            int8_p1_batch_ok: false,
            int8_p3_w16_ok: false,
            m: m as u32,
            k: k as u32,
            is_vocab_head: desc.role == TensorRole::EmbedOrTiedLmHead as u8,
            pipe_p1_int8_n1: None,
            pipe_p1_int8_batch_tier_a: None,
            pipe_p1_int8_batch: None,
            pipe_p1_n1: None,
            pipe_p2_norm_max: None,
            pipe_p2_mark_surv: None,
            pipe_p3_int8_w16: None,
            pipe_p3_generic: None,
            bf16_two_plane: Some(bf16_two_plane),
            bf16_two_plane_cast_scratch: Mutex::new(None),
            bf16_two_plane_embed_scratch: Mutex::new(None),
            _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
        }))
    }

    /// Precompile a `VulkanFunnelPlan` from a full (unsplit) two-plane `subfmt 7` + `Plane-B` payload
    /// (on either `PtrLocation::Host` or `PtrLocation::HipDevice` tied `lm_head` buffers) by reading
    /// only the tiny V3 directory + physical tail `Plane-B` (`0` `Plane-A` D2H downloads) and peeling
    /// `Plane-B` into `VulkanMappedHostBuffer` (`0` VRAM cost).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_build_vulkan_funnel_plan_full(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanFunnelPlan>, String> {
        if let Some(bf16_two_plane_funnel) = self.try_build_vulkan_funnel_plan_bf16_two_plane(
            desc, planes_ptr, planes_len, planes_loc, aux, vk,
        )? {
            return Ok(Some(bf16_two_plane_funnel));
        }
        if !matches!(
            desc.native_dtype,
            LSI4_DTYPE_BF16
                | LSI4_DTYPE_F16
                | LSI4_DTYPE_F32
                | LSI4_DTYPE_F64
                | LSI4_DTYPE_F8_E4M3
                | LSI4_DTYPE_F8_E5M2
        ) || (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0
            || desc.transform_kind != 0
            || desc.num_experts > 1
            || matches!(
                desc.role,
                r if r == TensorRole::MoeExpert3D as u8
                    || r == TensorRole::MoeRouterGate as u8
            )
        {
            return Ok(None);
        }
        match planes_loc {
            PtrLocation::Host => {
                let planes_host: &[u8] = unsafe {
                    std::slice::from_raw_parts(planes_ptr as *const u8, planes_len)
                };
                let Some((b_off, b_len)) = self.query_v3_plane_b_split(desc, planes_host) else {
                    return Ok(None);
                };
                self.try_build_vulkan_funnel_plan_split(
                    desc,
                    planes_ptr,
                    b_off,
                    PtrLocation::Host,
                    &planes_host[b_off..b_off + b_len],
                    aux,
                    vk,
                )
            }
            PtrLocation::HipDevice(dp) => {
                let full_dma = vk.import_hip_device_ptr_fresh(dp as *const c_void, planes_len)?;
                let Some((hdr, entries)) =
                    Self::read_v3_directory_from_dmabuf(vk, &full_dma, planes_len)?
                else {
                    return Ok(None);
                };
                if hdr.block_size != 64
                    || entries
                        .iter()
                        .any(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0)
                {
                    return Ok(None);
                }
                let has_vram_funnel_meta = entries.iter().any(|e| {
                    (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                        && (e.tier_id == PLANE_TIER_ROW_ENVELOPE
                            || e.tier_id == PLANE_ID_GPU_EXEC_META)
                });
                if !has_vram_funnel_meta {
                    return Ok(None);
                }
                let dir_end =
                    size_of::<V3PayloadHeader>() + entries.len() * size_of::<V3PlaneEntry>();
                let Some(min_b_off) = entries
                    .iter()
                    .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
                    .map(|e| e.offset_u32 as usize)
                    .min()
                else {
                    return Ok(None);
                };
                let Some(max_b_end) = entries
                    .iter()
                    .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
                    .map(|e| (e.offset_u32 as usize).saturating_add(e.byte_len_u32 as usize))
                    .max()
                else {
                    return Ok(None);
                };
                let max_non_b_end = entries
                    .iter()
                    .filter(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) == 0)
                    .map(|e| (e.offset_u32 as usize).saturating_add(e.byte_len_u32 as usize))
                    .max()
                    .unwrap_or(0);
                if dir_end > min_b_off
                    || max_non_b_end > min_b_off
                    || (min_b_off % 4) != 0
                    || max_b_end <= min_b_off
                    || max_b_end > planes_len
                {
                    return Ok(None);
                }
                let b_off = min_b_off;
                let b_len = max_b_end - min_b_off;
                let mut pb_tail = vec![0u8; b_len];
                vk.read_dmabuf_slice(&full_dma, b_off, &mut pb_tail)?;
                drop(full_dma);
                self.try_build_vulkan_funnel_plan_split(
                    desc,
                    planes_ptr,
                    b_off,
                    PtrLocation::HipDevice(dp),
                    &pb_tail,
                    aux,
                    vk,
                )
            }
            PtrLocation::Null => Ok(None),
        }
    }

    /// Precompile a zero-parse `VulkanEmbedPlan` for `O(1)` GPU vocabulary embedding lookup
    /// (`RawPassthrough` or compressed Version 0.3 swizzled + optional `Plane-B` `Plane-B`, `CSR`,
    /// `H_64`/`K_16`, companions, and bias).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_build_vulkan_embed_plan(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        vk: &VulkanBackend,
    ) -> Result<Option<VulkanEmbedPlan>, String> {
        let v_rows = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        if v_rows == 0 || k == 0 || aux.gptq_k_major {
            return Ok(None);
        }
        let hip_ref = self.hip.as_ref();
        let upload_opt_aux = |ptr: *const c_void,
                              len: usize,
                              loc: PtrLocation,
                              label: &str|
         -> Result<Option<VulkanDeviceBuffer>, String> {
            if ptr.is_null() || len == 0 {
                return Ok(None);
            }
            let bytes =
                read_ptr_to_host_with_vk(ptr, len, loc, hip_ref, Some(vk), std::ptr::null_mut())?;
            Ok(Some(vk.create_ro_bytes_padded(label, &bytes)?))
        };
        let eff_zero_dtype = if matches!(aux.zero_dtype, LSI4_DTYPE_I32 | LSI4_DTYPE_U32)
            && (v_rows % 8 == 0)
        {
            LSI4_DTYPE_U4_PACKED
        } else {
            aux.zero_dtype
        };
        let scale_cfg: u32 = (aux.scale_dtype as u32)
            | ((eff_zero_dtype as u32) << 8)
            | ((aux.scale_mode & 0xFF) << 16)
            | (if aux.gptq_v1_plus_one { 1u32 << 24 } else { 0 });
        let group_size_pk: u32 = ((aux.group_size & 0xFFFF) as u32)
            | (((aux.block_n.max(aux.group_size) & 0xFFFF) as u32) << 16);
        let gidx_g16 = aux.g_idx_len_bytes > 0
            && aux.g_idx_len_bytes < k * 4
            && aux.g_idx_len_bytes >= k.div_ceil(16) * 4;

        // 1. Direct RawPassthrough embedding table.
        if let Some((raw_ptr, raw_len, raw_loc)) = self.try_unwrap_direct_passthrough(
            desc,
            planes_ptr,
            planes_len,
            planes_loc,
            false,
            hip_ref,
            std::ptr::null_mut(),
        )? {
            let mut planes_buf = None;
            let mut planes_dmabuf = None;
            match raw_loc {
                PtrLocation::HipDevice(dp) => {
                    planes_dmabuf = Some(vk.import_hip_device_ptr_fresh(dp, raw_len)?);
                }
                PtrLocation::Host => {
                    let s = unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                    planes_buf = Some(vk.create_ro_bytes_padded("vk_embed_raw_w", s)?);
                }
                PtrLocation::Null => return Ok(None),
            }
            let scale_buf =
                upload_opt_aux(aux.scale_ptr, aux.scale_len_bytes, aux.scale_loc, "vk_emb_sc")?;
            let qzeros_buf = upload_opt_aux(
                aux.qzeros_ptr,
                aux.qzeros_len_bytes,
                aux.qzeros_loc,
                "vk_emb_qz",
            )?;
            let g_idx_buf =
                upload_opt_aux(aux.g_idx_ptr, aux.g_idx_len_bytes, aux.g_idx_loc, "vk_emb_gi")?;
            let bias_buf =
                upload_opt_aux(aux.bias_ptr, aux.bias_len_bytes, aux.bias_loc, "vk_emb_bias")?;
            let (tot_sig32, tot_exp_flags) =
                crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32(
                    aux.tensor_scale_secondary,
                    aux.post_scale_f32,
                );
            let pipe_raw =
                Some(vk.load_linear_pipeline_no_telemetry("embed_gather_raw", 7, 52, None)?);
            let exec_ring = vk.create_command_graph_ring(8)?;
            return Ok(Some(VulkanEmbedPlan {
                exec_ring: Mutex::new(exec_ring),
                captured_nodes: Mutex::new(Vec::new()),
                is_raw_passthrough: true,
                can_blk64_fast: false,
                is_bf16_two_plane: false,
                bf16_two_plane: None,
                bf16_two_plane_scratch: Mutex::new(None),
                planes_buf,
                planes_dmabuf,
                mc_plan_buf: None,
                tile_dir_buf: None,
                plane_b_host: None,
                plane_b_rel_off: 0,
                plane_b_byte_len: 0,
                scale_buf,
                qzeros_buf,
                g_idx_buf,
                csr_ro_buf: None,
                csr_col_buf: None,
                csr_val_buf: None,
                bias_buf,
                bias_dtype: aux.bias_dtype,
                native_dtype: d,
                tot_sig32,
                tot_exp_flags,
                v_rows: v_rows as u32,
                k: k as u32,
                gidx_g16,
                scale_cfg,
                group_size_pk,
                scale_cols: aux.scale_cols as u32,
                transform_kind: 0,
                sign_seed_u64: 0,
                pipe_raw,
                pipe_blk64_fast: None,
                pipe_v3: None,
                _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
            }));
        }

        // 2. Compressed Version 0.3 swizzled Wave32 tile / block64 / Plane-B or two-plane
        // ENC_SPLIT3_BF16 / H_64 / CSR (`0` CPU re-encode, `0` bulk Plane-A D2H via shared
        // `Self::parse_vulkan_v3_proj_meta_ex` `Core Rule 2`).
        let Some(parsed) = self.parse_vulkan_v3_proj_meta_ex(
            desc, v_rows, k, planes_ptr, planes_len, planes_loc, None, true, true, true, aux, vk,
        )?
        else {
            return Ok(None);
        };

        let (csr_ro_buf, csr_col_buf, csr_val_buf) = if !parsed.csr_outliers.is_empty() {
            let ro = parsed.csr_ro.as_ref().unwrap();
            let ck = parsed.csr_col.as_ref().unwrap();
            let cv = parsed.csr_val.as_ref().unwrap();
            (
                Some(vk.create_ro_bytes_padded("vk_emb_csr_ro", bytemuck::cast_slice(ro))?),
                Some(vk.create_ro_bytes_padded("vk_emb_csr_ck", bytemuck::cast_slice(ck))?),
                Some(vk.create_ro_bytes_padded("vk_emb_csr_cv", bytemuck::cast_slice(cv))?),
            )
        } else {
            (None, None, None)
        };

        let (bias_buf, bias_dtype) = if !aux.bias_ptr.is_null() && aux.bias_len_bytes > 0 {
            (
                upload_opt_aux(aux.bias_ptr, aux.bias_len_bytes, aux.bias_loc, "vk_emb_bias")?,
                aux.bias_dtype,
            )
        } else if let Some((ref bvec, bdt)) = parsed.embedded_bias {
            (
                Some(vk.create_ro_bytes_padded("vk_emb_inline_bias", bvec)?),
                bdt,
            )
        } else {
            (None, 0)
        };

        let planes_host_slice_opt = if parsed.planes_dmabuf.is_some() {
            None
        } else {
            Some(unsafe {
                std::slice::from_raw_parts(planes_ptr as *const u8, parsed.planes_byte_len)
            })
        };
        let planes_buf = planes_host_slice_opt
            .map(|s| vk.create_ro_bytes_padded("vk_emb_planes", s))
            .transpose()?;
        let plane_b_host = if let Some(ref pbs) = parsed.plane_b_tail_bytes {
            Some(vk.create_mapped_host_buffer(pbs)?)
        } else {
            None
        };
        let can_uni_bf16_two_plane = d == LSI4_DTYPE_BF16
            && !parsed.has_block64_a
            && !parsed.has_plane_b
            && !parsed.any_h64
            && !parsed.has_h64_csr
            && parsed.csr_outliers.is_empty()
            && aux.scale_ptr.is_null()
            && aux.qzeros_ptr.is_null()
            && aux.g_idx_ptr.is_null()
            && aux.tensor_scale_secondary == 1.0f32
            && aux.post_scale_f32 == 1.0f32
            && parsed.tile_dir_words.is_none()
            && parsed.parsed_swiz.len() == 1
            && is_valid_bf16_two_plane_header(
                &parsed.parsed_swiz[0].0,
                &parsed.parsed_swiz[0].1,
                v_rows,
                k,
            );
        if can_uni_bf16_two_plane {
            let (e0, s0) = parsed.parsed_swiz[0];
            let bf16_two_plane = bind_bf16_two_plane_buffers(
                vk,
                planes_buf.as_ref(),
                parsed.planes_dmabuf.as_ref(),
                planes_host_slice_opt,
                &e0,
                &s0,
            )?;
            let _ = vk.load_linear_pipeline_no_telemetry("embed_gather_bf16_two_plane", 5, 16, None)?;
            let exec_ring = vk.create_command_graph_ring(8)?;
            return Ok(Some(VulkanEmbedPlan {
                exec_ring: Mutex::new(exec_ring),
                captured_nodes: Mutex::new(Vec::new()),
                is_raw_passthrough: false,
                can_blk64_fast: false,
                is_bf16_two_plane: true,
                bf16_two_plane: Some(bf16_two_plane),
                bf16_two_plane_scratch: Mutex::new(None),
                planes_buf,
                planes_dmabuf: parsed.planes_dmabuf,
                mc_plan_buf: None,
                tile_dir_buf: None,
                plane_b_host,
                plane_b_rel_off: 0,
                plane_b_byte_len: parsed.plane_b_byte_len,
                scale_buf: None,
                qzeros_buf: None,
                g_idx_buf: None,
                csr_ro_buf: None,
                csr_col_buf: None,
                csr_val_buf: None,
                bias_buf,
                bias_dtype,
                native_dtype: d,
                tot_sig32: 0x8000_0000,
                tot_exp_flags: 0,
                v_rows: v_rows as u32,
                k: k as u32,
                gidx_g16: false,
                scale_cfg: parsed.scale_cfg,
                group_size_pk: parsed.group_size_pk,
                scale_cols: 0,
                transform_kind: 0,
                sign_seed_u64: 0,
                pipe_raw: None,
                pipe_blk64_fast: None,
                pipe_v3: None,
                _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
            }));
        }
        let mc_plan_buf =
            Some(vk.create_ro_bytes_padded("vk_emb_mc_plan", bytemuck::cast_slice(&parsed.mc_words))?);
        let tile_dir_buf = if let Some(ref tdir) = parsed.tile_dir_words {
            Some(vk.create_ro_bytes_padded(
                "vk_emb_tile_dir",
                bytemuck::cast_slice(tdir),
            )?)
        } else {
            None
        };
        let scale_buf =
            upload_opt_aux(aux.scale_ptr, aux.scale_len_bytes, aux.scale_loc, "vk_emb_sc")?;
        let qzeros_buf =
            upload_opt_aux(aux.qzeros_ptr, aux.qzeros_len_bytes, aux.qzeros_loc, "vk_emb_qz")?;
        let g_idx_buf = if let Some(ref gb) = parsed.gidx_bytes {
            Some(vk.create_ro_bytes_padded("vk_emb_gi", gb)?)
        } else {
            None
        };
        let (tot_sig32, tot_exp_flags) =
            crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32(
                aux.tensor_scale_secondary,
                aux.post_scale_f32,
            );
        let can_blk64_fast = parsed.pure_blk64_clz_fast_ok
            && aux.tensor_scale_secondary.to_bits() == 0x3F80_0000
            && aux.post_scale_f32.to_bits() == 0x3F80_0000
            && bias_buf.is_none()
            && scale_buf.is_none()
            && qzeros_buf.is_none()
            && g_idx_buf.is_none();
        let pipe_blk64_fast = if can_blk64_fast {
            Some(vk.load_linear_pipeline_no_telemetry(
                "embed_gather_block64_fast",
                4,
                28,
                None,
            )?)
        } else {
            None
        };
        let pipe_v3 = Some(vk.load_linear_pipeline_no_telemetry(
            "embed_gather_v3",
            13,
            68,
            None,
        )?);
        let exec_ring = vk.create_command_graph_ring(8)?;

        Ok(Some(VulkanEmbedPlan {
            exec_ring: Mutex::new(exec_ring),
            captured_nodes: Mutex::new(Vec::new()),
            is_raw_passthrough: false,
            can_blk64_fast,
            is_bf16_two_plane: false,
            bf16_two_plane: None,
            bf16_two_plane_scratch: Mutex::new(None),
            planes_buf,
            planes_dmabuf: parsed.planes_dmabuf,
            mc_plan_buf,
            tile_dir_buf,
            plane_b_host,
            plane_b_rel_off: 0,
            plane_b_byte_len: parsed.plane_b_byte_len,
            scale_buf,
            qzeros_buf,
            g_idx_buf,
            csr_ro_buf,
            csr_col_buf,
            csr_val_buf,
            bias_buf,
            bias_dtype,
            native_dtype: d,
            tot_sig32,
            tot_exp_flags,
            v_rows: v_rows as u32,
            k: k as u32,
            gidx_g16: parsed.gidx_per_g16,
            scale_cfg: parsed.scale_cfg,
            group_size_pk: parsed.group_size_pk,
            scale_cols: aux.scale_cols as u32,
            transform_kind: parsed.transform_kind,
            sign_seed_u64: parsed.sign_seed_u64,
            pipe_raw: None,
            pipe_blk64_fast,
            pipe_v3,
            _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
        }))
    }
}

#[cfg(test)]
mod bf16_strict_fast_routing_tests {
    use super::*;

    #[test]
    fn strict_bf16_fast_allows_ge64_tile_exact_csr_and_keeps_lt64_on_strict_fallback() {
        // Zero-CSR strict BF16/FP16 is always permitted on fast paths.
        for tiles in [1usize, 6, 63, 64, 128, 256] {
            assert!(can_allow_vulkan_bf16_strict_fast(LSI4_DTYPE_BF16, false, tiles, true));
            assert!(can_allow_vulkan_bf16_strict_fast(LSI4_DTYPE_F16, false, tiles, false));
        }

        // Small (< 64-tile) strict CSR matrices stay on StrictBf16Fp16.
        for tiles in [1usize, 6, 32, 63] {
            let allow = can_allow_vulkan_bf16_strict_fast(LSI4_DTYPE_BF16, true, tiles, true);
            assert!(!allow);
            assert_eq!(
                select_v3_vulkan_linear_family(
                    LSI4_DTYPE_BF16,
                    true,
                    allow,
                    false,
                    false,
                    false,
                    false,
                    true,
                    false,
                    false,
                ),
                VulkanLinearFamily::StrictBf16Fp16
            );
        }

        // 64..=128-tile BF16 projections (including OLMoE [64, 2048] 128-tile mlp.gate) route to
        // Bf16Fast iff all CSR outliers are exact BF16, and reject non-BF16 FP32 CSR outliers.
        for tiles in [64usize, 96, 128] {
            let allow_exact = can_allow_vulkan_bf16_strict_fast(LSI4_DTYPE_BF16, true, tiles, true);
            assert!(allow_exact);
            assert_eq!(
                select_v3_vulkan_linear_family(
                    LSI4_DTYPE_BF16,
                    true,
                    allow_exact,
                    false,
                    false,
                    false,
                    false,
                    true,
                    false,
                    false,
                ),
                VulkanLinearFamily::Bf16Fast
            );
            let allow_non_bf16 =
                can_allow_vulkan_bf16_strict_fast(LSI4_DTYPE_BF16, true, tiles, false);
            assert!(!allow_non_bf16);
            assert_eq!(
                select_v3_vulkan_linear_family(
                    LSI4_DTYPE_BF16,
                    true,
                    allow_non_bf16,
                    false,
                    false,
                    false,
                    false,
                    true,
                    false,
                    false,
                ),
                VulkanLinearFamily::StrictBf16Fp16
            );
            assert!(!can_allow_vulkan_bf16_strict_fast(LSI4_DTYPE_F16, true, tiles, true));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::swizzled_matrix_tiles::encode_matrix_bf16_two_plane_4bit;
    use crate::codec::{encode_bitlock_v3, AccuracyMode, BitLockV3EncodeSpec};
    use crate::common::dtypes::{DtypeCode, LSI4_DTYPE_I64};
    use crate::common::gpu_abi_layout::{
        pack_multi_chunk_v3, LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST,
    };
    use std::sync::atomic::Ordering;

    #[derive(Clone, Copy)]
    struct KulischExact640 {
        neg: bool,
        limbs: [u64; 10],
    }

    impl KulischExact640 {
        fn zero() -> Self {
            Self {
                neg: false,
                limbs: [0u64; 10],
            }
        }

        fn is_zero(&self) -> bool {
            self.limbs.iter().all(|&w| w == 0)
        }

        fn add_term(&mut self, term_neg: bool, sig_mag: u64, exp2: i32) {
            if sig_mag == 0 {
                return;
            }
            let shift_i = exp2 + 282;
            debug_assert!((0..600).contains(&shift_i));
            let shift = shift_i as usize;
            let w_idx = shift >> 6;
            let b_off = shift & 63;
            let mut t_limbs = [0u64; 10];
            let shifted = (sig_mag as u128) << b_off;
            t_limbs[w_idx] = shifted as u64;
            let hi = (shifted >> 64) as u64;
            if hi != 0 && w_idx + 1 < 10 {
                t_limbs[w_idx + 1] = hi;
            }

            if self.is_zero() {
                self.neg = term_neg;
                self.limbs = t_limbs;
                return;
            }
            if self.neg == term_neg {
                let mut carry = 0u128;
                for i in 0..10 {
                    let s = (self.limbs[i] as u128) + (t_limbs[i] as u128) + carry;
                    self.limbs[i] = s as u64;
                    carry = s >> 64;
                }
            } else {
                let mut cmp = 0i8;
                for i in (0..10).rev() {
                    if self.limbs[i] != t_limbs[i] {
                        cmp = if self.limbs[i] > t_limbs[i] { 1 } else { -1 };
                        break;
                    }
                }
                if cmp == 0 {
                    self.neg = false;
                    self.limbs = [0u64; 10];
                } else if cmp > 0 {
                    let mut borrow = 0i128;
                    for i in 0..10 {
                        let d = (self.limbs[i] as i128) - (t_limbs[i] as i128) - borrow;
                        if d < 0 {
                            self.limbs[i] = (d + (1i128 << 64)) as u64;
                            borrow = 1;
                        } else {
                            self.limbs[i] = d as u64;
                            borrow = 0;
                        }
                    }
                } else {
                    let mut borrow = 0i128;
                    for i in 0..10 {
                        let d = (t_limbs[i] as i128) - (self.limbs[i] as i128) - borrow;
                        if d < 0 {
                            self.limbs[i] = (d + (1i128 << 64)) as u64;
                            borrow = 1;
                        } else {
                            self.limbs[i] = d as u64;
                            borrow = 0;
                        }
                    }
                    self.neg = term_neg;
                }
            }
        }

        fn msb(&self) -> Option<usize> {
            for i in (0..10).rev() {
                if self.limbs[i] != 0 {
                    return Some(i * 64 + (63 - self.limbs[i].leading_zeros() as usize));
                }
            }
            None
        }

        fn bit_at(&self, idx: usize) -> bool {
            let w = idx >> 6;
            let b = idx & 63;
            w < 10 && ((self.limbs[w] >> b) & 1) != 0
        }

        fn any_bit_below(&self, idx: usize) -> bool {
            let w_lim = idx >> 6;
            let b_lim = idx & 63;
            for w in 0..w_lim.min(10) {
                if self.limbs[w] != 0 {
                    return true;
                }
            }
            if w_lim < 10 && b_lim > 0 {
                let mask = (1u64 << b_lim) - 1;
                if (self.limbs[w_lim] & mask) != 0 {
                    return true;
                }
            }
            false
        }

        fn extract_u16_shr(&self, shr: usize) -> u16 {
            let w = shr >> 6;
            let b = shr & 63;
            if w >= 10 {
                return 0;
            }
            let lo = self.limbs[w] >> b;
            let hi = if b > 0 && w + 1 < 10 {
                self.limbs[w + 1] << (64 - b)
            } else {
                0
            };
            (lo | hi) as u16
        }

        fn to_bf16_rne(&self, nonfin: u8) -> u16 {
            if nonfin == 1 {
                return 0x7F80;
            }
            if nonfin == 2 {
                return 0xFF80;
            }
            if nonfin == 3 {
                return 0x7FC0;
            }
            let Some(msb) = self.msb() else {
                return 0x0000;
            };
            let sign16: u16 = if self.neg { 0x8000 } else { 0x0000 };
            let e_biased = (msb as i32) - 155;
            if e_biased >= 255 {
                return sign16 | 0x7F80;
            }
            if e_biased >= 1 {
                let q = if msb <= 7 {
                    self.limbs[0] << (7 - msb)
                } else {
                    let shr = msb - 7;
                    let q0 = self.extract_u16_shr(shr) as u64;
                    let half = self.bit_at(shr - 1);
                    let sticky = self.any_bit_below(shr - 1);
                    let inc = u64::from(half && (sticky || (q0 & 1) != 0));
                    q0 + inc
                };
                let comb = ((e_biased - 1) as u32) * 128 + (q as u32);
                return sign16 | if comb >= 0x7F80 { 0x7F80 } else { comb as u16 };
            }
            let shr = 149usize;
            let q0 = self.extract_u16_shr(shr) as u64;
            let half = self.bit_at(shr - 1);
            let sticky = self.any_bit_below(shr - 1);
            let inc = u64::from(half && (sticky || (q0 & 1) != 0));
            sign16 | ((q0 + inc) as u16)
        }
    }

    fn bf16_two_plane_oracle_bf16_dyadic(raw16: u16) -> Option<(bool, u64, i32)> {
        if (raw16 & 0x7FFF) == 0 {
            return None;
        }
        let neg = (raw16 >> 15) != 0;
        let exp8 = ((raw16 >> 7) & 0xFF) as i32;
        let mant7 = (raw16 & 0x7F) as u64;
        if exp8 == 0 {
            Some((neg, mant7, -133))
        } else {
            Some((neg, 0x80 | mant7, exp8 - 134))
        }
    }

    fn bf16_two_plane_oracle_f32_dyadic(raw32: u32) -> Option<(bool, u64, i32)> {
        if (raw32 & 0x7FFF_FFFF) == 0 {
            return None;
        }
        let neg = (raw32 >> 31) != 0;
        let exp8 = ((raw32 >> 23) & 0xFF) as i32;
        let mant23 = (raw32 & 0x7F_FFFF) as u64;
        if exp8 == 0 {
            Some((neg, mant23, -149))
        } else {
            Some((neg, (1u64 << 23) | mant23, exp8 - 150))
        }
    }

    fn bf16_two_plane_oracle_nonfin_add(a: u8, b: u8) -> u8 {
        if a == 0 {
            b
        } else if b == 0 {
            a
        } else if a == 1 && b == 1 {
            1
        } else if a == 2 && b == 2 {
            2
        } else {
            3
        }
    }

    fn bf16_two_plane_oracle_prod_nonfin(w16: u16, x16: u16) -> u8 {
        let sw = (w16 >> 15) & 1;
        let ew = (w16 >> 7) & 0xFF;
        let mw = w16 & 0x7F;
        let sx = (x16 >> 15) & 1;
        let ex = (x16 >> 7) & 0xFF;
        let mx = x16 & 0x7F;
        let w_nan = ew == 255 && mw != 0;
        let x_nan = ex == 255 && mx != 0;
        let w_inf = ew == 255 && mw == 0;
        let x_inf = ex == 255 && mx == 0;
        let w_zero = ew == 0 && mw == 0;
        let x_zero = ex == 0 && mx == 0;
        if w_nan || x_nan || (w_inf && x_zero) || (x_inf && w_zero) {
            3
        } else if w_inf || x_inf {
            if sw == sx { 1 } else { 2 }
        } else {
            0
        }
    }

    fn bf16_two_plane_oracle_dot_bf16(w_row: &[u16], x_row: &[u16]) -> u16 {
        let mut acc = KulischExact640::zero();
        let mut nf = 0u8;
        for (&w16, &x16) in w_row.iter().zip(x_row.iter()) {
            let pnf = bf16_two_plane_oracle_prod_nonfin(w16, x16);
            nf = bf16_two_plane_oracle_nonfin_add(nf, pnf);
            if nf == 0 {
                if let (Some((wn, ws, we)), Some((xn, xs, xe))) =
                    (bf16_two_plane_oracle_bf16_dyadic(w16), bf16_two_plane_oracle_bf16_dyadic(x16))
                {
                    acc.add_term(wn ^ xn, ws * xs, we + xe);
                }
            }
        }
        acc.to_bf16_rne(nf)
    }

    fn bf16_two_plane_oracle_add_bias_bf16(dot_bf16: u16, bias_bits: u32, bias_dtype: u8) -> u16 {
        let mut acc = KulischExact640::zero();
        let mut nf = 0u8;
        let dot_ew = (dot_bf16 >> 7) & 0xFF;
        let dot_mw = dot_bf16 & 0x7F;
        if dot_ew == 255 {
            nf = if dot_mw != 0 {
                3
            } else if (dot_bf16 >> 15) == 0 {
                1
            } else {
                2
            };
        } else if let Some((dn, ds, de)) = bf16_two_plane_oracle_bf16_dyadic(dot_bf16) {
            acc.add_term(dn, ds, de);
        }

        let (b_nf, b_term, b_neg_zero) = if bias_dtype == LSI4_DTYPE_BF16 {
            let b16 = bias_bits as u16;
            let ew = (b16 >> 7) & 0xFF;
            let mw = b16 & 0x7F;
            let bnf = if ew == 255 {
                if mw != 0 {
                    3
                } else if (b16 >> 15) == 0 {
                    1
                } else {
                    2
                }
            } else {
                0
            };
            (bnf, bf16_two_plane_oracle_bf16_dyadic(b16), b16 == 0x8000)
        } else {
            let ew = (bias_bits >> 23) & 0xFF;
            let mw = bias_bits & 0x7F_FFFF;
            let bnf = if ew == 255 {
                if mw != 0 {
                    3
                } else if (bias_bits >> 31) == 0 {
                    1
                } else {
                    2
                }
            } else {
                0
            };
            (bnf, bf16_two_plane_oracle_f32_dyadic(bias_bits), bias_bits == 0x8000_0000)
        };
        nf = bf16_two_plane_oracle_nonfin_add(nf, b_nf);
        if nf == 0 {
            if let Some((bn, bs, be)) = b_term {
                acc.add_term(bn, bs, be);
            }
            if acc.is_zero() && dot_bf16 == 0x8000 && b_neg_zero {
                return 0x8000;
            }
        }
        acc.to_bf16_rne(nf)
    }

    fn eval_linear_bf16_row_exact(w_row: &[u16], x_row: &[u16], bias_bf16: Option<u16>) -> u16 {
        let dot_bf16 = bf16_two_plane_oracle_dot_bf16(w_row, x_row);
        match bias_bf16 {
            Some(b16) => bf16_two_plane_oracle_add_bias_bf16(dot_bf16, b16 as u32, LSI4_DTYPE_BF16),
            None => dot_bf16,
        }
    }

    fn make_synthetic_bf16_matrix_u16(m: usize, k: usize, seed_base: u64, with_specials: bool) -> Vec<u16> {
        let mut out = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let idx = r * k + c;
                let mut h = (seed_base ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h ^= h >> 30;
                let u: u16 = if with_specials && c == k - 1 && (r % 5) == 1 {
                    // > 7-octave escape into Row-CSR
                    let sign = ((r & 1) as u16) << 15;
                    sign | (112u16 << 7) | ((h as u16) & 0x7F)
                } else if with_specials && c == 0 && (r % 7) == 3 {
                    // subnormal
                    (((r as u16) & 1) << 15) | ((h as u16) & 0x3F).max(1)
                } else if (h & 0x1F) == 0 {
                    0x0000
                } else {
                    let sign = ((h & 1) as u16) << 15;
                    let de = ((h >> 1) % 6) as u16;
                    sign | ((127u16 - de) << 7) | (((h >> 5) & 0x7F) as u16)
                };
                out[idx] = u;
            }
        }
        out
    }

    #[test]
    fn test_plan_binder_bf16_two_plane_zero_d2h_linear_embed_dequant_and_passthrough() {
        let mut opts = Lsi4RuntimeOpts::default();
        opts.backend_pref = LSI4_BACKEND_VULKAN;
        let rt = Lsi4Runtime::new(Some(&opts)).expect("Lsi4Runtime Vulkan init");
        let vk = rt.vulkan.as_ref().expect("VulkanBackend required");

        // 1. Subfmt 32 Linear: M=63, K=255 (odd dimensions + Row-CSR escapes + subnormals, >=16 tiles) at N=1 (SDot) and N=8 (CoopMat),
        //    with and without 1D BF16 .bias, plus optional HipDevice zero-D2H DMA-BUF check.
        let (m1, k1) = (63usize, 255usize);
        let w1_u16 = make_synthetic_bf16_matrix_u16(m1, k1, 0x1122_3344, true);
        let w1_bytes: &[u8] = bytemuck::cast_slice(&w1_u16);
        let enc1 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::LinearWeight2D,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: m1 as u32,
                k_cols: k1 as u32,
                ..Default::default()
            },
            w1_bytes,
        )
        .unwrap();
        assert!(!enc1.passthrough_preferred);
        let (_, ents1) = parse_v3_payload_directory_slice(&enc1.payload).unwrap();
        let sw1 = ents1
            .iter()
            .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
            .unwrap();
        let sh1 = parse_swizzled_tile_plane_header(v3_plane_slice(&enc1.payload, sw1).unwrap()).unwrap();
        assert_eq!(sh1.subfmt, TILE_SUBFMT_BF16_TWO_PLANE_4BIT);

        let bias1_u16 = make_synthetic_bf16_matrix_u16(1, m1, 0xCAFE_BABE, false);
        let bias1_bytes: &[u8] = bytemuck::cast_slice(&bias1_u16);

        vk.reset_dmabuf_d2h_bytes();
        let plan1_nobias = rt
            .create_linear_plan(
                &enc1.desc,
                enc1.payload.as_ptr() as *const c_void,
                enc1.payload.len(),
                None,
                LSI4_MEM_ALL_HOST,
                0,
            )
            .unwrap();
        assert_eq!(vk.dmabuf_d2h_bytes(), 0);
        match plan1_nobias.fast {
            PrecompiledLinearFast::VulkanLinear(ref vkl) => {
                assert_eq!(vkl.family, VulkanLinearFamily::Bf16TwoPlane4Bit);
            }
            _ => panic!("expected VulkanLinear Bf16TwoPlane4Bit"),
        }

        let mut desc1_bias = enc1.desc;
        desc1_bias.flags |= crate::common::gpu_abi_layout::DESC_FLAG_HAS_BIAS;
        let aux1_bias = Lsi4AuxTensors {
            bias_ptr: bias1_bytes.as_ptr() as *const c_void,
            bias_dtype: LSI4_DTYPE_BF16,
            ..Default::default()
        };
        let plan1_bias = rt
            .create_linear_plan(
                &desc1_bias,
                enc1.payload.as_ptr() as *const c_void,
                enc1.payload.len(),
                Some(&aux1_bias),
                LSI4_MEM_ALL_HOST,
                0,
            )
            .unwrap();
        assert_eq!(vk.dmabuf_d2h_bytes(), 0);

        for &n_tok in &[1usize, 8] {
            let x_u16 = make_synthetic_bf16_matrix_u16(n_tok, k1, 0x5566_7788 + (n_tok as u64), false);
            let mut y_got = vec![0u16; n_tok * m1];

            plan1_nobias.gpu_launched.store(false, Ordering::Relaxed);
            vk.reset_dmabuf_d2h_bytes();
            rt.exec_linear_plan(
                &plan1_nobias,
                x_u16.as_ptr() as *const c_void,
                y_got.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert!(plan1_nobias.gpu_launched.load(Ordering::Relaxed));
            assert_eq!(vk.dmabuf_d2h_bytes(), 0);
            for t in 0..n_tok {
                for r in 0..m1 {
                    let exp = eval_linear_bf16_row_exact(
                        &w1_u16[r * k1..(r + 1) * k1],
                        &x_u16[t * k1..(t + 1) * k1],
                        None,
                    );
                    assert_eq!(
                        y_got[t * m1 + r],
                        exp,
                        "two_plane_4bit linear mismatch (no bias) N={n_tok} tok={t} row={r}"
                    );
                }
            }

            plan1_bias.gpu_launched.store(false, Ordering::Relaxed);
            vk.reset_dmabuf_d2h_bytes();
            rt.exec_linear_plan(
                &plan1_bias,
                x_u16.as_ptr() as *const c_void,
                y_got.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert!(plan1_bias.gpu_launched.load(Ordering::Relaxed));
            assert_eq!(vk.dmabuf_d2h_bytes(), 0);
            for t in 0..n_tok {
                for r in 0..m1 {
                    let exp = eval_linear_bf16_row_exact(
                        &w1_u16[r * k1..(r + 1) * k1],
                        &x_u16[t * k1..(t + 1) * k1],
                        Some(bias1_u16[r]),
                    );
                    assert_eq!(
                        y_got[t * m1 + r],
                        exp,
                        "two_plane_4bit linear mismatch (with bias) N={n_tok} tok={t} row={r}"
                    );
                }
            }
        }

        // Zero-D2H HipDevice DMA-BUF verification when HIP is present on this host.
        if let Ok(hip) = HipBackend::new() {
            let api = hip.api_arc();
            let (d_planes, _) = HipBuffer::upload_raw(&api, &enc1.payload).unwrap();
            vk.reset_dmabuf_d2h_bytes();
            let plan1_dev = rt
                .create_linear_plan(
                    &enc1.desc,
                    d_planes.as_raw_ptr() as *const c_void,
                    enc1.payload.len(),
                    None,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    0,
                )
                .unwrap();
            let bind_d2h = vk.dmabuf_d2h_bytes();
            assert!(
                bind_d2h <= 1024 && bind_d2h < enc1.payload.len() as u64,
                "HipDevice bind must read only compact directory+hdr ({bind_d2h} vs payload={})",
                enc1.payload.len()
            );
            let x_u16 = make_synthetic_bf16_matrix_u16(4, k1, 0xABCD_1234, false);
            let (d_x, _) = HipBuffer::upload_raw(&api, bytemuck::cast_slice::<u16, u8>(&x_u16)).unwrap();
            let d_y = HipBuffer::<u8>::alloc(&hip, (4 * m1 * 2).max(16)).unwrap();
            plan1_dev.gpu_launched.store(false, Ordering::Relaxed);
            vk.reset_dmabuf_d2h_bytes();
            rt.exec_linear_plan(
                &plan1_dev,
                d_x.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                4,
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();
            assert!(plan1_dev.gpu_launched.load(Ordering::Relaxed));
            assert_eq!(vk.dmabuf_d2h_bytes(), 0, "exec_linear_plan must perform 0 D2H");
            let mut y_dev_h = vec![0u16; 4 * m1];
            hip.download_bytes_async(bytemuck::cast_slice_mut(&mut y_dev_h), d_y.as_raw_ptr(), std::ptr::null_mut()).unwrap();
            hip.device_synchronize().unwrap();
            for t in 0..4usize {
                for r in 0..m1 {
                    let exp = eval_linear_bf16_row_exact(
                        &w1_u16[r * k1..(r + 1) * k1],
                        &x_u16[t * k1..(t + 1) * k1],
                        None,
                    );
                    assert_eq!(y_dev_h[t * m1 + r], exp, "HipDevice two_plane_4bit mismatch t={t} r={r}");
                }
            }
        }

        // 2. L3MC 2-chunk VulkanMultiChunkLinearPlan on subfmt 32 at N=1 and N=5.
        let (mc_m0, mc_m1, mc_k) = (61usize, 63usize, 255usize);
        let mc_m_tot = mc_m0 + mc_m1;
        let w_mc_u16 = make_synthetic_bf16_matrix_u16(mc_m_tot, mc_k, 0x2468_1357, true);
        let enc_c0 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::LinearWeight2D,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: mc_m0 as u32,
                k_cols: mc_k as u32,
                ..Default::default()
            },
            bytemuck::cast_slice(&w_mc_u16[..mc_m0 * mc_k]),
        )
        .unwrap();
        let enc_c1 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::LinearWeight2D,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: mc_m1 as u32,
                k_cols: mc_k as u32,
                ..Default::default()
            },
            bytemuck::cast_slice(&w_mc_u16[mc_m0 * mc_k..]),
        )
        .unwrap();
        assert!(!enc_c0.passthrough_preferred);
        assert!(!enc_c1.passthrough_preferred);
        let l3mc_lin_bytes = pack_multi_chunk_v3(vec![
            (mc_m0 as u32, enc_c0.payload.clone()),
            (mc_m1 as u32, enc_c1.payload.clone()),
        ]);
        let mut l3mc_lin_desc = enc_c0.desc;
        l3mc_lin_desc.m_rows = mc_m_tot as u32;
        l3mc_lin_desc.flags |= DESC_FLAG_IS_MULTI_CHUNK_PLANES;
        l3mc_lin_desc.planes_byte_len = l3mc_lin_bytes.len() as u64;
        let plan_l3mc = rt
            .create_linear_plan(
                &l3mc_lin_desc,
                l3mc_lin_bytes.as_ptr() as *const c_void,
                l3mc_lin_bytes.len(),
                None,
                LSI4_MEM_ALL_HOST,
                0,
            )
            .unwrap();
        assert!(matches!(plan_l3mc.fast, PrecompiledLinearFast::VulkanMultiChunk(_)));
        for &n_tok in &[1usize, 5] {
            let x_mc = make_synthetic_bf16_matrix_u16(n_tok, mc_k, 0x9988_7766 + (n_tok as u64), false);
            let mut y_mc = vec![0u16; n_tok * mc_m_tot];
            plan_l3mc.gpu_launched.store(false, Ordering::Relaxed);
            vk.reset_dmabuf_d2h_bytes();
            rt.exec_linear_plan(
                &plan_l3mc,
                x_mc.as_ptr() as *const c_void,
                y_mc.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert!(plan_l3mc.gpu_launched.load(Ordering::Relaxed));
            assert_eq!(vk.dmabuf_d2h_bytes(), 0);
            for t in 0..n_tok {
                for r in 0..mc_m_tot {
                    let exp = eval_linear_bf16_row_exact(
                        &w_mc_u16[r * mc_k..(r + 1) * mc_k],
                        &x_mc[t * mc_k..(t + 1) * mc_k],
                        None,
                    );
                    assert_eq!(y_mc[t * mc_m_tot + r], exp, "L3MC two_plane_4bit mismatch N={n_tok} t={t} r={r}");
                }
            }
        }

        // 3. BitLock BF16 ENC_PASSTHROUGH (RawPassthrough -> record_gemv_gemm_bf16_passthrough_bf16_two_plane) at N=1 and N=8.
        let mut raw_desc = enc1.desc;
        raw_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        raw_desc.planes_byte_len = w1_bytes.len() as u64;
        let plan_raw = rt
            .create_linear_plan(
                &raw_desc,
                w1_bytes.as_ptr() as *const c_void,
                w1_bytes.len(),
                None,
                LSI4_MEM_ALL_HOST,
                0,
            )
            .unwrap();
        match plan_raw.fast {
            PrecompiledLinearFast::VulkanLinear(ref vkl) => {
                assert_eq!(vkl.family, VulkanLinearFamily::RawPassthrough);
            }
            _ => panic!("expected VulkanLinear RawPassthrough"),
        }
        for &n_tok in &[1usize, 8] {
            let x_u16 = make_synthetic_bf16_matrix_u16(n_tok, k1, 0xDEAD_BEEF + (n_tok as u64), false);
            let mut y_raw = vec![0u16; n_tok * m1];
            plan_raw.gpu_launched.store(false, Ordering::Relaxed);
            vk.reset_dmabuf_d2h_bytes();
            rt.exec_linear_plan(
                &plan_raw,
                x_u16.as_ptr() as *const c_void,
                y_raw.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert!(plan_raw.gpu_launched.load(Ordering::Relaxed));
            assert_eq!(vk.dmabuf_d2h_bytes(), 0);
            for t in 0..n_tok {
                for r in 0..m1 {
                    let exp = eval_linear_bf16_row_exact(
                        &w1_u16[r * k1..(r + 1) * k1],
                        &x_u16[t * k1..(t + 1) * k1],
                        None,
                    );
                    assert_eq!(y_raw[t * m1 + r], exp, "RawPassthrough BF16 mismatch N={n_tok} t={t} r={r}");
                }
            }
        }

        // 4. Subfmt 32 Embed (single-chunk across I32, U32, I64) and L3MC 2-chunk VulkanMultiChunkEmbedPlan (I32 & I64).
        let enc_emb = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::EmbedOrTiedLmHead,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: m1 as u32,
                k_cols: k1 as u32,
                ..Default::default()
            },
            w1_bytes,
        )
        .unwrap();
        assert!(!enc_emb.passthrough_preferred);
        let emb_plan = rt
            .create_embed_plan(
                &enc_emb.desc,
                enc_emb.payload.as_ptr() as *const c_void,
                enc_emb.payload.len(),
                None,
                LSI4_MEM_ALL_HOST,
            )
            .unwrap();
        match emb_plan.fast {
            PrecompiledEmbedFast::VulkanEmbed(ref vke) => {
                assert!(vke.is_bf16_two_plane);
            }
            _ => panic!("expected VulkanEmbed subfmt 32"),
        }
        let ids_sample = [0usize, 1, 16, 17, 36];
        let ids_i32: Vec<i32> = ids_sample.iter().map(|&v| v as i32).collect();
        let ids_u32: Vec<u32> = ids_sample.iter().map(|&v| v as u32).collect();
        let ids_i64: Vec<i64> = ids_sample.iter().map(|&v| v as i64).collect();
        for &(id_dt, ptr) in &[
            (LSI4_DTYPE_I32, ids_i32.as_ptr() as *const c_void),
            (LSI4_DTYPE_U32, ids_u32.as_ptr() as *const c_void),
            (LSI4_DTYPE_I64, ids_i64.as_ptr() as *const c_void),
        ] {
            let mut y_emb = vec![0u16; ids_sample.len() * k1];
            emb_plan.gpu_launched.store(false, Ordering::Relaxed);
            vk.reset_dmabuf_d2h_bytes();
            rt.exec_embed_plan(
                &emb_plan,
                ptr,
                id_dt,
                y_emb.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                ids_sample.len() as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert!(emb_plan.gpu_launched.load(Ordering::Relaxed));
            assert_eq!(vk.dmabuf_d2h_bytes(), 0);
            for (ti, &row_id) in ids_sample.iter().enumerate() {
                assert_eq!(
                    &y_emb[ti * k1..(ti + 1) * k1],
                    &w1_u16[row_id * k1..(row_id + 1) * k1],
                    "single-chunk embed mismatch id_dt={id_dt} ti={ti}"
                );
            }
        }

        // L3MC 2-chunk Embed (V_total = 124 = 61 + 63, K = 255) across I32 and I64 spanning both chunks.
        let enc_ec0 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::EmbedOrTiedLmHead,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: mc_m0 as u32,
                k_cols: mc_k as u32,
                ..Default::default()
            },
            bytemuck::cast_slice(&w_mc_u16[..mc_m0 * mc_k]),
        )
        .unwrap();
        let enc_ec1 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::EmbedOrTiedLmHead,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: mc_m1 as u32,
                k_cols: mc_k as u32,
                ..Default::default()
            },
            bytemuck::cast_slice(&w_mc_u16[mc_m0 * mc_k..]),
        )
        .unwrap();
        assert!(!enc_ec0.passthrough_preferred);
        assert!(!enc_ec1.passthrough_preferred);
        let l3mc_emb_bytes = pack_multi_chunk_v3(vec![
            (mc_m0 as u32, enc_ec0.payload),
            (mc_m1 as u32, enc_ec1.payload),
        ]);
        let mut l3mc_emb_desc = enc_ec0.desc;
        l3mc_emb_desc.m_rows = mc_m_tot as u32;
        l3mc_emb_desc.flags |= DESC_FLAG_IS_MULTI_CHUNK_PLANES;
        l3mc_emb_desc.planes_byte_len = l3mc_emb_bytes.len() as u64;
        let mc_emb_plan = rt
            .create_embed_plan(
                &l3mc_emb_desc,
                l3mc_emb_bytes.as_ptr() as *const c_void,
                l3mc_emb_bytes.len(),
                None,
                LSI4_MEM_ALL_HOST,
            )
            .unwrap();
        assert!(matches!(mc_emb_plan.fast, PrecompiledEmbedFast::VulkanMultiChunkEmbed(_)));
        let mc_ids = [0usize, 60, 61, 123, 5];
        let mc_ids_i32: Vec<i32> = mc_ids.iter().map(|&v| v as i32).collect();
        let mc_ids_i64: Vec<i64> = mc_ids.iter().map(|&v| v as i64).collect();
        for &(id_dt, ptr) in &[
            (LSI4_DTYPE_I32, mc_ids_i32.as_ptr() as *const c_void),
            (LSI4_DTYPE_I64, mc_ids_i64.as_ptr() as *const c_void),
        ] {
            let mut y_mc_emb = vec![0u16; mc_ids.len() * mc_k];
            mc_emb_plan.gpu_launched.store(false, Ordering::Relaxed);
            vk.reset_dmabuf_d2h_bytes();
            rt.exec_embed_plan(
                &mc_emb_plan,
                ptr,
                id_dt,
                y_mc_emb.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                mc_ids.len() as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert!(mc_emb_plan.gpu_launched.load(Ordering::Relaxed));
            assert_eq!(vk.dmabuf_d2h_bytes(), 0);
            for (ti, &row_id) in mc_ids.iter().enumerate() {
                assert_eq!(
                    &y_mc_emb[ti * mc_k..(ti + 1) * mc_k],
                    &w_mc_u16[row_id * mc_k..(row_id + 1) * mc_k],
                    "L3MC embed mismatch id_dt={id_dt} ti={ti}"
                );
            }
        }

        // L3MC 16-row-aligned 2-chunk Embed (`fast_concat_ok == true` with CSR outliers in both chunks).
        let aligned_m0 = 64usize;
        let aligned_m1 = 64usize;
        let aligned_m_tot = aligned_m0 + aligned_m1;
        let aligned_k = 256usize;
        let w_aligned_u16 = make_synthetic_bf16_matrix_u16(aligned_m_tot, aligned_k, 0xA116_0001, true);
        let enc_al0 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::EmbedOrTiedLmHead,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: aligned_m0 as u32,
                k_cols: aligned_k as u32,
                ..Default::default()
            },
            bytemuck::cast_slice(&w_aligned_u16[..aligned_m0 * aligned_k]),
        )
        .unwrap();
        let enc_al1 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::EmbedOrTiedLmHead,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: aligned_m1 as u32,
                k_cols: aligned_k as u32,
                ..Default::default()
            },
            bytemuck::cast_slice(&w_aligned_u16[aligned_m0 * aligned_k..]),
        )
        .unwrap();
        assert!(!enc_al0.passthrough_preferred);
        assert!(!enc_al1.passthrough_preferred);
        let l3mc_al_bytes = pack_multi_chunk_v3(vec![
            (aligned_m0 as u32, enc_al0.payload),
            (aligned_m1 as u32, enc_al1.payload),
        ]);
        let mut l3mc_al_desc = enc_al0.desc;
        l3mc_al_desc.m_rows = aligned_m_tot as u32;
        l3mc_al_desc.flags |= DESC_FLAG_IS_MULTI_CHUNK_PLANES;
        l3mc_al_desc.planes_byte_len = l3mc_al_bytes.len() as u64;
        let al_emb_plan = rt
            .create_embed_plan(
                &l3mc_al_desc,
                l3mc_al_bytes.as_ptr() as *const c_void,
                l3mc_al_bytes.len(),
                None,
                LSI4_MEM_ALL_HOST,
            )
            .unwrap();
        assert!(matches!(al_emb_plan.fast, PrecompiledEmbedFast::VulkanMultiChunkEmbed(_)));
        let al_ids = [0usize, 1, 63, 64, 65, 127];
        let al_ids_i32: Vec<i32> = al_ids.iter().map(|&v| v as i32).collect();
        let mut y_al_emb = vec![0u16; al_ids.len() * aligned_k];
        rt.exec_embed_plan(
            &al_emb_plan,
            al_ids_i32.as_ptr() as *const c_void,
            LSI4_DTYPE_I32,
            y_al_emb.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            al_ids.len() as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
        for (ti, &row_id) in al_ids.iter().enumerate() {
            assert_eq!(
                &y_al_emb[ti * aligned_k..(ti + 1) * aligned_k],
                &w_aligned_u16[row_id * aligned_k..(row_id + 1) * aligned_k],
                "L3MC 16-row-aligned embed CSR mismatch ti={ti} row_id={row_id}"
            );
        }

        // 5. dequant_desc on subfmt 32 (including Inf/NaN/-0.0 + Row-CSR escapes) verifying 0 bit mismatches.
        let mut dq_u16 = make_synthetic_bf16_matrix_u16(m1, k1, 0xFACE_0001, true);
        dq_u16[0] = 0x8000; // -0.0
        dq_u16[1] = 0x7F80; // +Inf
        dq_u16[2] = 0xFF80; // -Inf
        dq_u16[3] = 0x7FC0; // NaN
        let (pdata_dq, _, _) = encode_matrix_bf16_two_plane_4bit(
            bytemuck::cast_slice(&dq_u16),
            m1,
            k1,
            false,
            false,
        );
        let dq_payload = assemble_v3_payload(
            64,
            0,
            vec![PlaneBuild {
                tier_id: 4,
                plane_flags: PLANE_FLAG_SWIZZLED_EVEN_ODD,
                elem_dtype: DtypeCode::I8 as u8,
                encoding: ENC_SWIZZLED_INT8,
                elem_count: (m1 * k1) as u32,
                data: pdata_dq,
            }],
        );
        let mut dq_desc = enc1.desc;
        dq_desc.planes_byte_len = dq_payload.len() as u64;
        let mut dq_out = vec![0u16; m1 * k1];
        vk.reset_dmabuf_d2h_bytes();
        rt.dequant_desc(
            &dq_desc,
            dq_payload.as_ptr() as *const c_void,
            dq_payload.len(),
            None,
            dq_out.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
        assert_eq!(vk.dmabuf_d2h_bytes(), 0);
        assert_eq!(dq_out, dq_u16, "dequant_desc subfmt 32 must be 100% bit-exact");
    }

    fn bf16_two_plane_oracle_bf16_signed_order_key(raw16: u16) -> i32 {
        if (raw16 & 0x7FFF) == 0 {
            0
        } else if (raw16 & 0x8000) != 0 {
            -((raw16 & 0x7FFF) as i32)
        } else {
            (raw16 & 0x7FFF) as i32
        }
    }

    fn bf16_two_plane_oracle_f32_to_bf16_rne(bits: u32) -> u16 {
        let abs = bits & 0x7FFF_FFFF;
        if abs > 0x7F80_0000 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        (rounded >> 16) as u16
    }

    fn bf16_two_plane_oracle_silu_mul_bf16(g16: u16, u16_val: u16) -> u16 {
        let g_f = f32::from_bits((g16 as u32) << 16);
        let u_f = f32::from_bits((u16_val as u32) << 16);
        let silu_f = g_f / (1.0f32 + (-g_f).exp());
        let silu_bf16 = bf16_two_plane_oracle_f32_to_bf16_rne(silu_f.to_bits());
        let silu_q = f32::from_bits((silu_bf16 as u32) << 16);
        bf16_two_plane_oracle_f32_to_bf16_rne((silu_q * u_f).to_bits())
    }

    fn bf16_two_plane_oracle_moe_combine_bf16(
        w_tok: &[u16],
        eids_tok: &[u32],
        eo_tok: &[Vec<u16>],
        col: usize,
    ) -> u16 {
        let mut acc = KulischExact640::zero();
        let mut nf = 0u8;
        for (slot, &eid) in eids_tok.iter().enumerate() {
            let gw16 = w_tok[slot];
            let eo16 = eo_tok[eid as usize][col];
            let pnf = bf16_two_plane_oracle_prod_nonfin(gw16, eo16);
            nf = bf16_two_plane_oracle_nonfin_add(nf, pnf);
            if nf == 0 {
                if let (Some((wn, ws, we)), Some((en, es, ee))) =
                    (bf16_two_plane_oracle_bf16_dyadic(gw16), bf16_two_plane_oracle_bf16_dyadic(eo16))
                {
                    acc.add_term(wn ^ en, ws * es, we + ee);
                }
            }
        }
        acc.to_bf16_rne(nf)
    }

    #[allow(clippy::too_many_arguments)]
    fn bf16_two_plane_oracle_conv2d_bf16(
        x_nchw: &[u16],
        w_oc_k: &[u16],
        b_cnt: usize,
        c_in: usize,
        c_out: usize,
        groups: usize,
        h_in: usize,
        w_in: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        pad: usize,
    ) -> Vec<u16> {
        let h_out = (h_in + 2 * pad - kh) / stride + 1;
        let w_out = (w_in + 2 * pad - kw) / stride + 1;
        let c_in_g = c_in / groups;
        let m_g = c_out / groups;
        let k_patch = c_in_g * kh * kw;
        let mut out = vec![0u16; b_cnt * c_out * h_out * w_out];
        let mut patch = vec![0u16; k_patch];
        for b in 0..b_cnt {
            for grp in 0..groups {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let mut p_idx = 0usize;
                        for icg in 0..c_in_g {
                            let ic = grp * c_in_g + icg;
                            for r in 0..kh {
                                let ih_i = (oh * stride + r) as isize - pad as isize;
                                for s in 0..kw {
                                    let iw_i = (ow * stride + s) as isize - pad as isize;
                                    patch[p_idx] = if ih_i >= 0
                                        && (ih_i as usize) < h_in
                                        && iw_i >= 0
                                        && (iw_i as usize) < w_in
                                    {
                                        x_nchw[((b * c_in + ic) * h_in + (ih_i as usize)) * w_in
                                            + (iw_i as usize)]
                                    } else {
                                        0u16
                                    };
                                    p_idx += 1;
                                }
                            }
                        }
                        for mg in 0..m_g {
                            let oc = grp * m_g + mg;
                            let w_row = &w_oc_k[oc * k_patch..(oc + 1) * k_patch];
                            let v = bf16_two_plane_oracle_dot_bf16(w_row, &patch);
                            out[((b * c_out + oc) * h_out + oh) * w_out + ow] = v;
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn test_runtime_executors_bf16_two_plane_funnel_conv_moe_and_graph_replay_synthetic() {
        let mut opts = Lsi4RuntimeOpts::default();
        opts.backend_pref = LSI4_BACKEND_VULKAN;
        let rt = Lsi4Runtime::new(Some(&opts)).expect("Lsi4Runtime Vulkan init");
        let vk = rt.vulkan.as_ref().expect("VulkanBackend required");

        // 1. ExactFunnel [1024, 128] BF16 (prefer_bf16_two_plane_funnel=true, enable_exact_funnel=true)
        //    + N=1 & N=6 exec_lm_head_funnel_plan + 4-iter reusable VulkanCommandGraph replay
        //    + tied VkEmbedOp::BitLockTied (Bf16TwoPlaneEmbedScratch::record_gather) against shared VRAM.
        let (m_lm, k_lm) = (1024usize, 128usize);
        let mut w_lm_u16 = make_synthetic_bf16_matrix_u16(m_lm, k_lm, 0x7788_99AA, true);
        // Scale down background rows and boost a few dominant rows so Cauchy-Schwarz prunes > 50%.
        for r in 0..m_lm {
            for c in 0..k_lm {
                let v = w_lm_u16[r * k_lm + c];
                if (v & 0x7FFF) != 0 && ((v >> 7) & 0xFF) > 120 {
                    w_lm_u16[r * k_lm + c] = (v & 0x8000) | (121u16 << 7) | (v & 0x7F);
                }
            }
        }
        for c in 0..k_lm {
            w_lm_u16[37 * k_lm + c] = 0x4100 | ((c as u16) & 0x1F); // ~+8.x
            w_lm_u16[911 * k_lm + c] = 0x40C0 | ((c as u16) & 0x1F); // ~+6.x
        }
        let w_lm_bytes: &[u8] = bytemuck::cast_slice(&w_lm_u16);
        let enc_lm = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::EmbedOrTiedLmHead,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: m_lm as u32,
                k_cols: k_lm as u32,
                enable_exact_funnel: true,
                prefer_bf16_two_plane_funnel: true,
                ..Default::default()
            },
            w_lm_bytes,
        )
        .unwrap();
        assert!(!enc_lm.passthrough_preferred);
        let (_, lm_ents) = parse_v3_payload_directory_slice(&enc_lm.payload).unwrap();
        assert!(lm_ents.iter().all(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) == 0));

        vk.reset_dmabuf_d2h_bytes();
        let lm_plan = rt
            .create_linear_plan(
                &enc_lm.desc,
                enc_lm.payload.as_ptr() as *const c_void,
                enc_lm.payload.len(),
                None,
                LSI4_MEM_ALL_HOST,
                0,
            )
            .unwrap();
        assert_eq!(vk.dmabuf_d2h_bytes(), 0);
        let vkf = match lm_plan.fast {
            PrecompiledLinearFast::ExactFunnelVulkan(ref f) => {
                assert!(f.bf16_two_plane.is_some(), "expected Bf16TwoPlane4Bit ExactFunnelVulkan");
                Arc::clone(f)
            }
            _ => panic!("expected PrecompiledLinearFast::ExactFunnelVulkan"),
        };

        let check_funnel_outputs = |x_u16: &[u16], y_got: &[u16], n_tok: usize, tag: &str| {
            for t in 0..n_tok {
                let mut best_exp_key = i32::MIN;
                let mut best_exp_row = 0usize;
                let mut best_exp_u16 = 0u16;
                let mut best_got_key = i32::MIN;
                let mut best_got_row = 0usize;
                for r in 0..m_lm {
                    let exp = eval_linear_bf16_row_exact(
                        &w_lm_u16[r * k_lm..(r + 1) * k_lm],
                        &x_u16[t * k_lm..(t + 1) * k_lm],
                        None,
                    );
                    let ek = bf16_two_plane_oracle_bf16_signed_order_key(exp);
                    if ek > best_exp_key {
                        best_exp_key = ek;
                        best_exp_row = r;
                        best_exp_u16 = exp;
                    }
                    let got = y_got[t * m_lm + r];
                    if got != 0xFF80 {
                        assert_eq!(got, exp, "{tag}: surviving row mismatch t={t} r={r}");
                        let gk = bf16_two_plane_oracle_bf16_signed_order_key(got);
                        if gk > best_got_key {
                            best_got_key = gk;
                            best_got_row = r;
                        }
                    }
                }
                assert_eq!(best_got_row, best_exp_row, "{tag}: argmax mismatch t={t}");
                assert_eq!(
                    y_got[t * m_lm + best_got_row],
                    best_exp_u16,
                    "{tag}: top value mismatch t={t}"
                );
            }
        };

        for &n_tok in &[1usize, 6] {
            let mut x_u16 = vec![0x3F80u16; n_tok * k_lm];
            for t in 0..n_tok {
                for c in 0..k_lm {
                    x_u16[t * k_lm + c] = 0x3F00 | (((t * 17 + c) as u16) & 0x7F);
                }
            }
            let mut y_got = vec![0u16; n_tok * m_lm];
            let mut n_surv = 0u64;
            lm_plan.gpu_launched.store(false, Ordering::Relaxed);
            rt.exec_lm_head_funnel_plan(
                &lm_plan,
                x_u16.as_ptr() as *const c_void,
                y_got.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                std::ptr::null_mut(),
                Some(&mut n_surv),
            )
            .unwrap();
            assert!(lm_plan.gpu_launched.load(Ordering::Relaxed));
            assert!(
                n_surv >= 1 && n_surv < (m_lm as u64),
                "expected ExactFunnel pruning (n_surv={n_surv} vs M={m_lm}) at N={n_tok}"
            );
            check_funnel_outputs(&x_u16, &y_got, n_tok, &format!("funnel_N{n_tok}"));
        }

        // 4-iteration reusable VulkanCommandGraph replay on ExactFunnelVulkan
        {
            let n_rep = 4usize;
            let init_x = vec![0x3F80u16; n_rep * k_lm];
            let mut x_buf = vk
                .create_host_visible_ro_bytes_padded(
                    "vk_test_funnel_rep_x",
                    bytemuck::cast_slice(&init_x),
                )
                .unwrap();
            let y_buf = vk.create_rw_zero_buf("vk_test_funnel_rep_y", n_rep * m_lm * 2).unwrap();
            let mut rep_graph = vk.create_reusable_graph().unwrap();
            rep_graph.begin(true).unwrap();
            vkf.record_into_graph(
                vk,
                &mut rep_graph,
                VulkanBackend::buf_binding(&x_buf),
                VulkanBackend::buf_binding(&y_buf),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_rep as u32,
            )
            .unwrap();
            rep_graph.cmd_barrier_compute_rw();
            rep_graph.end().unwrap();

            for iter in 0..4usize {
                let mut x_iter = vec![0u16; n_rep * k_lm];
                for (i, slot) in x_iter.iter_mut().enumerate() {
                    *slot = 0x3E80 | (((iter * 31 + i * 7) as u16) & 0x7F);
                }
                x_buf.write_host_bytes(bytemuck::cast_slice(&x_iter)).unwrap();
                let _ = vk.submit_graph_and_wait(&rep_graph).unwrap();
                let mut y_iter = vec![0u16; n_rep * m_lm];
                vk.readback_into(&y_buf, &mut y_iter).unwrap();
                check_funnel_outputs(&x_iter, &y_iter, n_rep, &format!("funnel_replay_{iter}"));
            }
        }

        // Tied VkEmbedOp::BitLockTied against the same ExactFunnelVulkan plan (I32 & I64 IDs).
        {
            let ids_sample = [0usize, 37, 511, 911, 1023];
            let ids_i32: Vec<i32> = ids_sample.iter().map(|&v| v as i32).collect();
            let ids_i64: Vec<i64> = ids_sample.iter().map(|&v| v as i64).collect();
            let two_plane_bf16_lm = vkf.bf16_two_plane.as_ref().unwrap();
            for &(id_dt, id_bytes) in &[
                (LSI4_DTYPE_I32, bytemuck::cast_slice::<i32, u8>(&ids_i32)),
                (LSI4_DTYPE_I64, bytemuck::cast_slice::<i64, u8>(&ids_i64)),
            ] {
                let id_buf = vk.create_ro_bytes_padded("vk_test_tied_ids", id_bytes).unwrap();
                let y_buf = vk
                    .create_rw_zero_buf("vk_test_tied_y", ids_sample.len() * k_lm * 2)
                    .unwrap();
                let mut g = vk.create_reusable_graph().unwrap();
                g.begin(false).unwrap();
                Bf16TwoPlaneEmbedScratch::record_gather(
                    &vkf.bf16_two_plane_embed_scratch,
                    vk,
                    &mut g,
                    vkf.planes_binding(),
                    two_plane_bf16_lm,
                    vkf.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                    vkf.bias_dtype,
                    VulkanBackend::buf_binding(&id_buf),
                    id_dt,
                    VulkanBackend::buf_binding(&y_buf),
                    LSI4_DTYPE_BF16,
                    vkf.m,
                    vkf.k,
                    ids_sample.len() as u32,
                    1.0,
                )
                .unwrap();
                g.cmd_barrier_compute_rw();
                g.end().unwrap();
                let _ = vk.submit_graph_and_wait(&g).unwrap();
                let mut y_emb = vec![0u16; ids_sample.len() * k_lm];
                vk.readback_into(&y_buf, &mut y_emb).unwrap();
                for (ti, &rid) in ids_sample.iter().enumerate() {
                    assert_eq!(
                        &y_emb[ti * k_lm..(ti + 1) * k_lm],
                        &w_lm_u16[rid * k_lm..(rid + 1) * k_lm],
                        "tied embed mismatch id_dt={id_dt} ti={ti}"
                    );
                }
            }
        }

        // 2. Clean-Room subfmt 32 BF16 Conv2d (groups = 1 and groups = 2, B = 2) vs KulischExact640.
        for &groups in &[1usize, 2usize] {
            let (b_cnt, c_in, c_out, h_in, w_in, kh, kw, stride, pad) =
                (2usize, 64usize, 64usize, 6usize, 6usize, 3usize, 3usize, 1usize, 1usize);
            let k_patch = (c_in / groups) * kh * kw;
            let w_conv_u16 = make_synthetic_bf16_matrix_u16(
                c_out,
                k_patch,
                0xC001_0000 + (groups as u64),
                true,
            );
            let enc_conv = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::Conv1dWeight,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    m_rows: c_out as u32,
                    k_cols: k_patch as u32,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_conv_u16),
            )
            .unwrap();
            assert!(!enc_conv.passthrough_preferred);
            let shape = crate::runtime_exec::Lsi4Conv3dShapeC {
                batch_size: b_cnt as u32,
                in_channels: c_in as u32,
                out_channels: c_out as u32,
                groups: groups as u32,
                d_in: 1,
                h_in: h_in as u32,
                w_in: w_in as u32,
                k_d: 1,
                k_h: kh as u32,
                k_w: kw as u32,
                stride_d: 1,
                stride_h: stride as u32,
                stride_w: stride as u32,
                pad_d: 0,
                pad_h: pad as u32,
                pad_w: pad as u32,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: 0,
            };
            let conv_plan = rt
                .create_conv_plan(
                    &enc_conv.desc,
                    enc_conv.payload.as_ptr() as *const c_void,
                    enc_conv.payload.len(),
                    None,
                    &shape,
                    LSI4_MEM_ALL_HOST,
                )
                .unwrap();
            let x_conv_u16 = make_synthetic_bf16_matrix_u16(
                b_cnt * c_in,
                h_in * w_in,
                0xA1B2_C3D4 + (groups as u64),
                false,
            );
            let exp_conv = bf16_two_plane_oracle_conv2d_bf16(
                &x_conv_u16,
                &w_conv_u16,
                b_cnt,
                c_in,
                c_out,
                groups,
                h_in,
                w_in,
                kh,
                kw,
                stride,
                pad,
            );
            let mut got_conv = vec![0u16; exp_conv.len()];
            rt.exec_conv_plan(
                &conv_plan,
                x_conv_u16.as_ptr() as *const c_void,
                got_conv.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                b_cnt as u32,
                1,
                h_in as u32,
                w_in as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert_eq!(got_conv, exp_conv, "two_plane_4bit Conv2d mismatch groups={groups}");
        }

        // 3. Clean-Room subfmt 32 BF16 MoE across 2D per-expert, 3D stacked separate,
        //    3D stacked fused gate_up (odd inter_dim=19, hidden_dim=37!), and 4-iter graph replay.
        let eval_moe_oracle = |gates: &[Vec<u16>],
                               ups: &[Vec<u16>],
                               downs: &[Vec<u16>],
                               x_u16: &[u16],
                               eids: &[u32],
                               ew_f32: Option<&[f32]>,
                               n_tok: usize,
                               top_k: usize,
                               inter_d: usize,
                               hid_d: usize|
         -> Vec<u16> {
            let n_exp = gates.len();
            let mut out = vec![0u16; n_tok * hid_d];
            for tok in 0..n_tok {
                let x_row = &x_u16[tok * hid_d..(tok + 1) * hid_d];
                let mut eo_tok = Vec::with_capacity(n_exp);
                for eid in 0..n_exp {
                    let mut inter_v = vec![0u16; inter_d];
                    for j in 0..inter_d {
                        let g16 = bf16_two_plane_oracle_dot_bf16(&gates[eid][j * hid_d..(j + 1) * hid_d], x_row);
                        let u16_v = bf16_two_plane_oracle_dot_bf16(&ups[eid][j * hid_d..(j + 1) * hid_d], x_row);
                        inter_v[j] = bf16_two_plane_oracle_silu_mul_bf16(g16, u16_v);
                    }
                    let mut dn_v = vec![0u16; hid_d];
                    for c in 0..hid_d {
                        dn_v[c] = bf16_two_plane_oracle_dot_bf16(
                            &downs[eid][c * inter_d..(c + 1) * inter_d],
                            &inter_v,
                        );
                    }
                    eo_tok.push(dn_v);
                }
                let w_tok: Vec<u16> = match ew_f32 {
                    Some(ws) => (0..top_k)
                        .map(|s| bf16_two_plane_oracle_f32_to_bf16_rne(ws[tok * top_k + s].to_bits()))
                        .collect(),
                    None => vec![0x3F80u16; top_k],
                };
                let eids_tok = &eids[tok * top_k..(tok + 1) * top_k];
                for c in 0..hid_d {
                    out[tok * hid_d + c] = bf16_two_plane_oracle_moe_combine_bf16(&w_tok, eids_tok, &eo_tok, c);
                }
            }
            out
        };

        let make_moe_weights = |n_exp: usize, inter_d: usize, hid_d: usize, seed: u64| {
            let mut gs = Vec::with_capacity(n_exp);
            let mut us = Vec::with_capacity(n_exp);
            let mut ds = Vec::with_capacity(n_exp);
            for eid in 0..n_exp {
                // Use strictly >= 24.0 (even rows) / <= -90.0 (odd rows) gate pre-activations
                // so `silu(g)` is exact (`g` or `0.0`) with zero hardware `exp`/`rcp` ULP variance
                // while retaining subnormals and `Row-CSR` escapes.
                let mut g_mat = make_synthetic_bf16_matrix_u16(
                    inter_d,
                    hid_d,
                    seed + (eid as u64) * 101 + 1,
                    true,
                );
                for r in 0..inter_d {
                    let sign_bit: u16 = if (r & 1) == 0 { 0 } else { 0x8000 };
                    let exp_bits: u16 = if (r & 1) == 0 { 128u16 << 7 } else { 130u16 << 7 };
                    for c in 0..hid_d {
                        if !((c == hid_d - 1 && (r % 5) == 1) || (c == 0 && (r % 7) == 3)) {
                            let mant = g_mat[r * hid_d + c] & 0x7F;
                            g_mat[r * hid_d + c] = sign_bit | exp_bits | mant;
                        }
                    }
                }
                gs.push(g_mat);
                us.push(make_synthetic_bf16_matrix_u16(
                    inter_d,
                    hid_d,
                    seed + (eid as u64) * 101 + 2,
                    true,
                ));
                ds.push(make_synthetic_bf16_matrix_u16(
                    hid_d,
                    inter_d,
                    seed + (eid as u64) * 101 + 3,
                    true,
                ));
            }
            (gs, us, ds)
        };

        let make_moe_pos_x = |n_tok: usize, hid_d: usize, seed: u64| -> Vec<u16> {
            let mut out = vec![0u16; n_tok * hid_d];
            for (i, slot) in out.iter_mut().enumerate() {
                let h = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                *slot = 0x3F00 | ((h as u16) & 0x7F); // [0.5, ~1.0)
            }
            out
        };

        let run_moe_checks = |plan: &crate::runtime::moe_executor::Lsi4MoeExpertsPlan,
                              gs: &[Vec<u16>],
                              us: &[Vec<u16>],
                              ds: &[Vec<u16>],
                              inter_d: usize,
                              hid_d: usize,
                              tag: &str| {
            assert!(plan.has_vulkan_plan());
            assert!(
                plan.vk_plan.as_ref().is_some_and(|vp| vp.bf16_two_plane_plan.is_some()),
                "{tag}: expected clean-room VulkanBf16TwoPlaneMoeExpertsPlan"
            );
            let n_exp = gs.len();
            let top_k = 2usize;
            for &n_tok in &[1usize, 5, 8, 16] {
                let x_u16 = make_moe_pos_x(n_tok, hid_d, 0x5151_0000 + (n_tok as u64));
                let mut eids = Vec::with_capacity(n_tok * top_k);
                let mut ew = Vec::with_capacity(n_tok * top_k);
                for t in 0..n_tok {
                    let e0 = ((t * 3) % n_exp) as u32;
                    let e1 = ((e0 as usize + 1) % n_exp) as u32;
                    eids.push(e0);
                    eids.push(e1);
                    ew.push(0.625f32 + (t as f32) * 0.0625);
                    ew.push(0.375f32 - (t as f32) * 0.03125);
                }
                let mut y_got = vec![0u16; n_tok * hid_d];
                rt.exec_moe_experts_plan(
                    plan,
                    x_u16.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    ew.as_ptr() as *const c_void,
                    y_got.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let exp_w = eval_moe_oracle(
                    gs,
                    us,
                    ds,
                    &x_u16,
                    &eids,
                    Some(&ew),
                    n_tok,
                    top_k,
                    inter_d,
                    hid_d,
                );
                assert_eq!(y_got, exp_w, "{tag}: weighted MoE mismatch N={n_tok}");

                // Also test top_w == None -> 1.0 BF16 (0x3F80) unit combine weights.
                rt.exec_moe_experts_plan(
                    plan,
                    x_u16.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    std::ptr::null(),
                    y_got.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let exp_unit = eval_moe_oracle(
                    gs,
                    us,
                    ds,
                    &x_u16,
                    &eids,
                    None,
                    n_tok,
                    top_k,
                    inter_d,
                    hid_d,
                );
                assert_eq!(y_got, exp_unit, "{tag}: unit-weight MoE mismatch N={n_tok}");
            }
        };

        // 3a. 2D per-expert MoE (E=4, inter=128, hid=128)
        let (gs_2d, us_2d, ds_2d) = make_moe_weights(4, 128, 128, 0x2D00_0000);
        let mut enc_g_2d = Vec::with_capacity(4);
        let mut enc_u_2d = Vec::with_capacity(4);
        let mut enc_d_2d = Vec::with_capacity(4);
        for e in 0..4usize {
            let g_enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::LinearWeight2D,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    m_rows: 128,
                    k_cols: 128,
                    ..Default::default()
                },
                bytemuck::cast_slice(&gs_2d[e]),
            )
            .unwrap();
            assert!(!g_enc.passthrough_preferred);
            enc_g_2d.push(g_enc);
            let u_enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::LinearWeight2D,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    m_rows: 128,
                    k_cols: 128,
                    ..Default::default()
                },
                bytemuck::cast_slice(&us_2d[e]),
            )
            .unwrap();
            assert!(!u_enc.passthrough_preferred);
            enc_u_2d.push(u_enc);
            let d_enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::LinearWeight2D,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    m_rows: 128,
                    k_cols: 128,
                    ..Default::default()
                },
                bytemuck::cast_slice(&ds_2d[e]),
            )
            .unwrap();
            assert!(!d_enc.passthrough_preferred);
            enc_d_2d.push(d_enc);
        }
        let triplets_2d: Vec<crate::runtime::moe_executor::Lsi4MoeExpertTriplet<'_>> = (0..4usize)
            .map(|e| crate::runtime::moe_executor::Lsi4MoeExpertTriplet {
                gate: crate::runtime::moe_executor::Lsi4MoeProjInput {
                    desc: &enc_g_2d[e].desc,
                    planes_ptr: enc_g_2d[e].payload.as_ptr() as *const c_void,
                    planes_len: enc_g_2d[e].payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                up: crate::runtime::moe_executor::Lsi4MoeProjInput {
                    desc: &enc_u_2d[e].desc,
                    planes_ptr: enc_u_2d[e].payload.as_ptr() as *const c_void,
                    planes_len: enc_u_2d[e].payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                down: crate::runtime::moe_executor::Lsi4MoeProjInput {
                    desc: &enc_d_2d[e].desc,
                    planes_ptr: enc_d_2d[e].payload.as_ptr() as *const c_void,
                    planes_len: enc_d_2d[e].payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
            })
            .collect();
        let moe_2d_plan = rt.create_moe_experts_plan_per_expert(&triplets_2d).unwrap();
        run_moe_checks(&moe_2d_plan, &gs_2d, &us_2d, &ds_2d, 128, 128, "moe_2d");

        // 3b. 3D stacked separate MoE (E=4, inter=128, hid=128) + 4-iteration graph replay
        let flat_concat = |slices: &[Vec<u16>]| -> Vec<u16> {
            let mut out = Vec::new();
            for s in slices {
                out.extend_from_slice(s);
            }
            out
        };
        let g_stk_u16 = flat_concat(&gs_2d);
        let u_stk_u16 = flat_concat(&us_2d);
        let d_stk_u16 = flat_concat(&ds_2d);
        let mut enc_gs = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::MoeExpert3D,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: (4 * 128) as u32,
                k_cols: 128,
                ..Default::default()
            },
            bytemuck::cast_slice(&g_stk_u16),
        )
        .unwrap();
        assert!(!enc_gs.passthrough_preferred);
        enc_gs.desc.num_experts = 4;
        enc_gs.desc.m_rows = 128;
        let mut enc_us = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::MoeExpert3D,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: (4 * 128) as u32,
                k_cols: 128,
                ..Default::default()
            },
            bytemuck::cast_slice(&u_stk_u16),
        )
        .unwrap();
        assert!(!enc_us.passthrough_preferred);
        enc_us.desc.num_experts = 4;
        enc_us.desc.m_rows = 128;
        let mut enc_ds = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::MoeExpert3D,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: (4 * 128) as u32,
                k_cols: 128,
                ..Default::default()
            },
            bytemuck::cast_slice(&d_stk_u16),
        )
        .unwrap();
        assert!(!enc_ds.passthrough_preferred);
        enc_ds.desc.num_experts = 4;
        enc_ds.desc.m_rows = 128;
        let moe_stk_plan = rt
            .create_moe_experts_plan_stacked(
                crate::runtime::moe_executor::Lsi4MoeProjInput {
                    desc: &enc_gs.desc,
                    planes_ptr: enc_gs.payload.as_ptr() as *const c_void,
                    planes_len: enc_gs.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                crate::runtime::moe_executor::Lsi4MoeProjInput {
                    desc: &enc_us.desc,
                    planes_ptr: enc_us.payload.as_ptr() as *const c_void,
                    planes_len: enc_us.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                crate::runtime::moe_executor::Lsi4MoeProjInput {
                    desc: &enc_ds.desc,
                    planes_ptr: enc_ds.payload.as_ptr() as *const c_void,
                    planes_len: enc_ds.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
            )
            .unwrap();
        assert_eq!(moe_stk_plan.vulkan_unique_plane_uploads(), 3);
        run_moe_checks(&moe_stk_plan, &gs_2d, &us_2d, &ds_2d, 128, 128, "moe_3d_sep");

        // 4-iteration reusable VulkanCommandGraph replay on MoE
        {
            let vkm = moe_stk_plan.vk_plan.as_ref().unwrap();
            let (n_rep, top_k, inter_d, hid_d) = (3usize, 2usize, 128usize, 128usize);
            let mut x_buf = vk
                .create_host_visible_ro_bytes_padded(
                    "vk_test_moe_rep_x",
                    &vec![0u8; n_rep * hid_d * 2],
                )
                .unwrap();
            let mut eids_buf = vk
                .create_host_visible_ro_bytes_padded(
                    "vk_test_moe_rep_eids",
                    &vec![0u8; n_rep * top_k * 4],
                )
                .unwrap();
            let mut ew_buf = vk
                .create_host_visible_ro_bytes_padded(
                    "vk_test_moe_rep_ew",
                    &vec![0u8; n_rep * top_k * 4],
                )
                .unwrap();
            let y_buf = vk
                .create_rw_zero_buf("vk_test_moe_rep_y", n_rep * hid_d * 2)
                .unwrap();
            let mut rep_graph = vk.create_reusable_graph().unwrap();
            rep_graph.begin(true).unwrap();
            vkm.record_into_graph(
                vk,
                &mut rep_graph,
                VulkanBackend::buf_binding(&x_buf),
                VulkanBackend::buf_binding(&eids_buf),
                Some(VulkanBackend::buf_binding(&ew_buf)),
                VulkanBackend::buf_binding(&y_buf),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_rep as u32,
                top_k as u32,
                false,
            )
            .unwrap();
            rep_graph.cmd_barrier_compute_rw();
            rep_graph.end().unwrap();

            for iter in 0..4usize {
                let x_iter = make_moe_pos_x(n_rep, hid_d, 0x8877_0000 + (iter as u64));
                let mut eids_iter = Vec::with_capacity(n_rep * top_k);
                let mut ew_iter = Vec::with_capacity(n_rep * top_k);
                for t in 0..n_rep {
                    let e0 = ((iter + t) % 4) as u32;
                    let e1 = ((e0 + 2) % 4) as u32;
                    eids_iter.push(e0);
                    eids_iter.push(e1);
                    ew_iter.push(0.75f32 - (iter as f32) * 0.0625);
                    ew_iter.push(0.25f32 + (iter as f32) * 0.0625);
                }
                x_buf.write_host_bytes(bytemuck::cast_slice(&x_iter)).unwrap();
                eids_buf
                    .write_host_bytes(bytemuck::cast_slice(&eids_iter))
                    .unwrap();
                ew_buf.write_host_bytes(bytemuck::cast_slice(&ew_iter)).unwrap();
                let _ = vk.submit_graph_and_wait(&rep_graph).unwrap();
                let mut y_got = vec![0u16; n_rep * hid_d];
                vk.readback_into(&y_buf, &mut y_got).unwrap();
                let exp = eval_moe_oracle(
                    &gs_2d,
                    &us_2d,
                    &ds_2d,
                    &x_iter,
                    &eids_iter,
                    Some(&ew_iter),
                    n_rep,
                    top_k,
                    inter_d,
                    hid_d,
                );
                assert_eq!(y_got, exp, "MoE 4-iter graph replay mismatch iter={iter}");
            }
        }

        // 3c. 3D stacked fused gate_up MoE with odd dims (E=4, inter=61, hid=125)
        let (gs_odd, us_odd, ds_odd) = make_moe_weights(4, 61, 125, 0x3D0F_0000);
        let mut gu_fused_u16 = Vec::with_capacity(4 * 2 * 61 * 125);
        for e in 0..4usize {
            gu_fused_u16.extend_from_slice(&gs_odd[e]);
            gu_fused_u16.extend_from_slice(&us_odd[e]);
        }
        let dn_odd_u16 = flat_concat(&ds_odd);
        let mut enc_gu_fused = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::MoeExpert3D,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: (4 * 2 * 61) as u32,
                k_cols: 125,
                ..Default::default()
            },
            bytemuck::cast_slice(&gu_fused_u16),
        )
        .unwrap();
        assert!(!enc_gu_fused.passthrough_preferred);
        enc_gu_fused.desc.num_experts = 4;
        enc_gu_fused.desc.m_rows = 2 * 61;
        let mut enc_dn_odd = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::MoeExpert3D,
                accuracy_mode: AccuracyMode::OutputReferred,
                m_rows: (4 * 125) as u32,
                k_cols: 61,
                ..Default::default()
            },
            bytemuck::cast_slice(&dn_odd_u16),
        )
        .unwrap();
        assert!(!enc_dn_odd.passthrough_preferred);
        enc_dn_odd.desc.num_experts = 4;
        enc_dn_odd.desc.m_rows = 125;
        let gu_in = crate::runtime::moe_executor::Lsi4MoeProjInput {
            desc: &enc_gu_fused.desc,
            planes_ptr: enc_gu_fused.payload.as_ptr() as *const c_void,
            planes_len: enc_gu_fused.payload.len(),
            aux: None,
            mem_flags: LSI4_MEM_ALL_HOST,
        };
        let dn_in = crate::runtime::moe_executor::Lsi4MoeProjInput {
            desc: &enc_dn_odd.desc,
            planes_ptr: enc_dn_odd.payload.as_ptr() as *const c_void,
            planes_len: enc_dn_odd.payload.len(),
            aux: None,
            mem_flags: LSI4_MEM_ALL_HOST,
        };
        let moe_fused_plan = rt
            .create_moe_experts_plan_stacked(gu_in, gu_in, dn_in)
            .unwrap();
        assert_eq!(moe_fused_plan.vulkan_unique_plane_uploads(), 2);
        run_moe_checks(
            &moe_fused_plan,
            &gs_odd,
            &us_odd,
            &ds_odd,
            61,
            125,
            "moe_3d_fused_odd",
        );

        // 3d. Segment 11 OLMoE-shaped (E=64, top_k=8, inter=64, hid=64) 0-D2H parallel active-only
        //     indirect dispatch: N=1 direct_eo_write + 4-iter reusable graph replay switching
        //     disjoint 8-expert active subsets on GPU, plus N=5 CoopMat indirect + batched copy.
        {
            let (n_e, top_k, inter_d, hid_d) = (64usize, 8usize, 64usize, 64usize);
            let (gs_64, us_64, ds_64) = make_moe_weights(n_e, inter_d, hid_d, 0x010E_6400);
            let g64_flat = flat_concat(&gs_64);
            let u64_flat = flat_concat(&us_64);
            let d64_flat = flat_concat(&ds_64);
            let mut enc_g64 = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::MoeExpert3D,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    m_rows: (n_e * inter_d) as u32,
                    k_cols: hid_d as u32,
                    ..Default::default()
                },
                bytemuck::cast_slice(&g64_flat),
            )
            .unwrap();
            enc_g64.desc.num_experts = n_e as u32;
            enc_g64.desc.m_rows = inter_d as u32;
            let mut enc_u64 = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::MoeExpert3D,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    m_rows: (n_e * inter_d) as u32,
                    k_cols: hid_d as u32,
                    ..Default::default()
                },
                bytemuck::cast_slice(&u64_flat),
            )
            .unwrap();
            enc_u64.desc.num_experts = n_e as u32;
            enc_u64.desc.m_rows = inter_d as u32;
            let mut enc_d64 = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::MoeExpert3D,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    m_rows: (n_e * hid_d) as u32,
                    k_cols: inter_d as u32,
                    ..Default::default()
                },
                bytemuck::cast_slice(&d64_flat),
            )
            .unwrap();
            enc_d64.desc.num_experts = n_e as u32;
            enc_d64.desc.m_rows = hid_d as u32;
            let olmoe_plan = rt
                .create_moe_experts_plan_stacked(
                    crate::runtime::moe_executor::Lsi4MoeProjInput {
                        desc: &enc_g64.desc,
                        planes_ptr: enc_g64.payload.as_ptr() as *const c_void,
                        planes_len: enc_g64.payload.len(),
                        aux: None,
                        mem_flags: LSI4_MEM_ALL_HOST,
                    },
                    crate::runtime::moe_executor::Lsi4MoeProjInput {
                        desc: &enc_u64.desc,
                        planes_ptr: enc_u64.payload.as_ptr() as *const c_void,
                        planes_len: enc_u64.payload.len(),
                        aux: None,
                        mem_flags: LSI4_MEM_ALL_HOST,
                    },
                    crate::runtime::moe_executor::Lsi4MoeProjInput {
                        desc: &enc_d64.desc,
                        planes_ptr: enc_d64.payload.as_ptr() as *const c_void,
                        planes_len: enc_d64.payload.len(),
                        aux: None,
                        mem_flags: LSI4_MEM_ALL_HOST,
                    },
                )
                .unwrap();

            // N = 1 reusable graph replay across 4 disjoint/duplicate 8-of-64 active expert subsets
            let vkm = olmoe_plan.vk_plan.as_ref().unwrap();
            let mut x_buf = vk
                .create_host_visible_ro_bytes_padded("vk_test_olmoe_x", &vec![0u8; hid_d * 2])
                .unwrap();
            let mut eids_buf = vk
                .create_host_visible_ro_bytes_padded("vk_test_olmoe_eids", &vec![0u8; top_k * 4])
                .unwrap();
            let mut ew_buf = vk
                .create_host_visible_ro_bytes_padded("vk_test_olmoe_ew", &vec![0u8; top_k * 4])
                .unwrap();
            let y_buf = vk
                .create_rw_zero_buf("vk_test_olmoe_y", hid_d * 2)
                .unwrap();
            let mut rep_graph = vk.create_reusable_graph().unwrap();
            rep_graph.begin(true).unwrap();
            vkm.record_into_graph(
                vk,
                &mut rep_graph,
                VulkanBackend::buf_binding(&x_buf),
                VulkanBackend::buf_binding(&eids_buf),
                Some(VulkanBackend::buf_binding(&ew_buf)),
                VulkanBackend::buf_binding(&y_buf),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                top_k as u32,
                false,
            )
            .unwrap();
            rep_graph.cmd_barrier_compute_rw();
            rep_graph.end().unwrap();

            let route_sets: [[u32; 8]; 4] = [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [24, 25, 26, 27, 28, 29, 30, 31],
                [56, 57, 58, 59, 60, 61, 62, 63],
                [7, 7, 13, 13, 40, 41, 62, 63],
            ];
            for (iter, eids_arr) in route_sets.iter().enumerate() {
                let x_iter = make_moe_pos_x(1, hid_d, 0x010E_1111 + (iter as u64));
                let ew_iter: Vec<f32> = (0..top_k)
                    .map(|s| 0.0625f32 + ((s + iter) as f32) * 0.03125f32)
                    .collect();
                x_buf.write_host_bytes(bytemuck::cast_slice(&x_iter)).unwrap();
                eids_buf
                    .write_host_bytes(bytemuck::cast_slice(eids_arr))
                    .unwrap();
                ew_buf
                    .write_host_bytes(bytemuck::cast_slice(&ew_iter))
                    .unwrap();
                let _ = vk.submit_graph_and_wait(&rep_graph).unwrap();
                let mut y_got = vec![0u16; hid_d];
                vk.readback_into(&y_buf, &mut y_got).unwrap();
                let exp = eval_moe_oracle(
                    &gs_64,
                    &us_64,
                    &ds_64,
                    &x_iter,
                    eids_arr,
                    Some(&ew_iter),
                    1,
                    top_k,
                    inter_d,
                    hid_d,
                );
                assert_eq!(y_got, exp, "OLMoE 64E top_k=8 N=1 replay mismatch iter={iter}");
            }

            // N = 5 CoopMat indirect + batched eo_bind scatter across sparse active experts
            let n_tok = 5usize;
            let x5 = make_moe_pos_x(n_tok, hid_d, 0x010E_5555);
            let mut eids5 = Vec::with_capacity(n_tok * top_k);
            let mut ew5 = Vec::with_capacity(n_tok * top_k);
            for t in 0..n_tok {
                for s in 0..top_k {
                    eids5.push(((t * 11 + s * 5) % n_e) as u32);
                    ew5.push(0.125f32 + ((t + s) as f32) * 0.015625f32);
                }
            }
            let mut y5_got = vec![0u16; n_tok * hid_d];
            rt.exec_moe_experts_plan(
                &olmoe_plan,
                x5.as_ptr() as *const c_void,
                eids5.as_ptr() as *const c_void,
                ew5.as_ptr() as *const c_void,
                y5_got.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            let exp5 = eval_moe_oracle(
                &gs_64,
                &us_64,
                &ds_64,
                &x5,
                &eids5,
                Some(&ew5),
                n_tok,
                top_k,
                inter_d,
                hid_d,
            );
            assert_eq!(y5_got, exp5, "OLMoE 64E top_k=8 N=5 CoopMat indirect mismatch");

            // Segment 20: Grouped-route Tier A CoopMat MoE (`can_slab_grouped_coop`, `N > BF16_TWO_PLANE_FUSED_MAX_N`):
            //   (a) N in {7, 16, 33, 128} with skewed hot experts (> 32 routes/expert, multi-tile worklist)
            //       + empty experts + duplicate expert IDs, and non-power-of-two `top_k = 6`.
            for &(n_tok, tk_case, skewed) in &[(7usize, 8usize, false), (16, 8, true), (20, 6, true), (33, 8, true), (128, 8, true)] {
                let x_c = make_moe_pos_x(n_tok, hid_d, 0x20C0_0000 + (n_tok as u64) * 17 + (tk_case as u64));
                let mut eids_c = Vec::with_capacity(n_tok * tk_case);
                let mut ew_c = Vec::with_capacity(n_tok * tk_case);
                for t in 0..n_tok {
                    for s in 0..tk_case {
                        // When skewed, concentrate routes onto a small hot subset + leave experts 32..63 empty
                        // so hot experts span multiple 16-route worklist tiles (`> 32` routes/expert).
                        let eid = if skewed {
                            if (t & 3) == 0 {
                                (s % 4) as u32 // intentional duplicates & > 32 routes on experts 0..3
                            } else {
                                ((t * 7 + s * 3) % 32) as u32
                            }
                        } else {
                            ((t * 11 + s * 5) % n_e) as u32
                        };
                        eids_c.push(eid);
                        ew_c.push(0.0625f32 + (((t + s) & 7) as f32) * 0.03125f32);
                    }
                }
                let mut y_got = vec![0u16; n_tok * hid_d];
                rt.exec_moe_experts_plan(
                    &olmoe_plan,
                    x_c.as_ptr() as *const c_void,
                    eids_c.as_ptr() as *const c_void,
                    ew_c.as_ptr() as *const c_void,
                    y_got.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    tk_case as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let exp_c = eval_moe_oracle(
                    &gs_64,
                    &us_64,
                    &ds_64,
                    &x_c,
                    &eids_c,
                    Some(&ew_c),
                    n_tok,
                    tk_case,
                    inter_d,
                    hid_d,
                );
                assert_eq!(
                    y_got, exp_c,
                    "Segment 20 grouped-route CoopMat MoE mismatch N={n_tok} top_k={tk_case} skewed={skewed}"
                );
            }

            //   (b) Forced `cold_cnt > 0` (`+Inf` in x triggering `x_nonfin[tok] == 1` -> `bf16_two_plane_cold_moe_uvec2`):
            {
                let n_tok = 8usize;
                let mut x_nf = make_moe_pos_x(n_tok, hid_d, 0x20CF_0001);
                x_nf[2 * hid_d + 5] = 0x7F80; // +Inf on tok 2
                x_nf[6 * hid_d + 13] = 0xFF80; // -Inf on tok 6
                let mut eids_nf = Vec::with_capacity(n_tok * top_k);
                let mut ew_nf = Vec::with_capacity(n_tok * top_k);
                for t in 0..n_tok {
                    for s in 0..top_k {
                        eids_nf.push(((t * 5 + s) % n_e) as u32);
                        ew_nf.push(0.125f32);
                    }
                }
                let mut y_nf = vec![0u16; n_tok * hid_d];
                rt.exec_moe_experts_plan(
                    &olmoe_plan,
                    x_nf.as_ptr() as *const c_void,
                    eids_nf.as_ptr() as *const c_void,
                    ew_nf.as_ptr() as *const c_void,
                    y_nf.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                // Clean tokens (0,1,3,4,5,7) must match exact oracle bit-for-bit; non-finite tokens (2,6)
                // must have non-finite outputs (no silent drop/zeroing when routed via bf16_two_plane_cold_moe_uvec2).
                let exp_nf = eval_moe_oracle(
                    &gs_64,
                    &us_64,
                    &ds_64,
                    &x_nf,
                    &eids_nf,
                    Some(&ew_nf),
                    n_tok,
                    top_k,
                    inter_d,
                    hid_d,
                );
                for t in 0..n_tok {
                    if t == 2 || t == 6 {
                        assert!(
                            y_nf[t * hid_d..(t + 1) * hid_d]
                                .iter()
                                .all(|&b| ((b >> 7) & 0xFF) == 0xFF),
                            "Segment 20 cold_moe nonfin tok={t} produced finite output"
                        );
                    } else {
                        assert_eq!(
                            &y_nf[t * hid_d..(t + 1) * hid_d],
                            &exp_nf[t * hid_d..(t + 1) * hid_d],
                            "Segment 20 cold_moe clean tok={t} mismatch"
                        );
                    }
                }
            }

            //   (c) 4-iteration disjoint-route reusable-graph replay at N=16, top_k=8 (`can_slab_grouped_coop`):
            {
                let n_rep = 16usize;
                let mut x_buf = vk
                    .create_host_visible_ro_bytes_padded("vk_test_olmoe_coop_x", &vec![0u8; n_rep * hid_d * 2])
                    .unwrap();
                let mut eids_buf = vk
                    .create_host_visible_ro_bytes_padded("vk_test_olmoe_coop_eids", &vec![0u8; n_rep * top_k * 4])
                    .unwrap();
                let mut ew_buf = vk
                    .create_host_visible_ro_bytes_padded("vk_test_olmoe_coop_ew", &vec![0u8; n_rep * top_k * 4])
                    .unwrap();
                let y_buf = vk
                    .create_rw_zero_buf("vk_test_olmoe_coop_y", n_rep * hid_d * 2)
                    .unwrap();
                let mut rep_graph = vk.create_reusable_graph().unwrap();
                rep_graph.begin(true).unwrap();
                vkm.record_into_graph(
                    vk,
                    &mut rep_graph,
                    VulkanBackend::buf_binding(&x_buf),
                    VulkanBackend::buf_binding(&eids_buf),
                    Some(VulkanBackend::buf_binding(&ew_buf)),
                    VulkanBackend::buf_binding(&y_buf),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_rep as u32,
                    top_k as u32,
                    false,
                )
                .unwrap();
                rep_graph.cmd_barrier_compute_rw();
                rep_graph.end().unwrap();

                for iter in 0..4usize {
                    let x_iter = make_moe_pos_x(n_rep, hid_d, 0x20CE_0000 + (iter as u64) * 31);
                    let mut eids_iter = Vec::with_capacity(n_rep * top_k);
                    let mut ew_iter = Vec::with_capacity(n_rep * top_k);
                    let base_e = (iter * 16) % n_e;
                    for t in 0..n_rep {
                        for s in 0..top_k {
                            // Completely disjoint 16-expert bands across iterations 0..3
                            eids_iter.push((base_e + ((t * 3 + s) % 16)) as u32);
                            ew_iter.push(0.0625f32 + (((iter + s) & 7) as f32) * 0.03125f32);
                        }
                    }
                    x_buf.write_host_bytes(bytemuck::cast_slice(&x_iter)).unwrap();
                    eids_buf.write_host_bytes(bytemuck::cast_slice(&eids_iter)).unwrap();
                    ew_buf.write_host_bytes(bytemuck::cast_slice(&ew_iter)).unwrap();
                    let _ = vk.submit_graph_and_wait(&rep_graph).unwrap();
                    let mut y_got = vec![0u16; n_rep * hid_d];
                    vk.readback_into(&y_buf, &mut y_got).unwrap();
                    let exp = eval_moe_oracle(
                        &gs_64,
                        &us_64,
                        &ds_64,
                        &x_iter,
                        &eids_iter,
                        Some(&ew_iter),
                        n_rep,
                        top_k,
                        inter_d,
                        hid_d,
                    );
                    assert_eq!(
                        y_got, exp,
                        "Segment 20 grouped-route CoopMat 4-iter graph replay mismatch iter={iter}"
                    );
                }
            }
        }
    }
}
