// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_GPU_VULKAN_COMMON_TYPES_GLSL
#define BITLOCK_GPU_VULKAN_COMMON_TYPES_GLSL

// gpu_vulkan/include/common_types.glsl — Shared Cross-Vendor Vulkan 1.3+ / SPIR-V 1.6
// Binary ABI Constants, Specialization Constant IDs, Pure-Integer Bit/DivMod Helpers,
// Emulated uvec2 64-Bit Arithmetic (Profile_Core13), and Native int64_t Abstraction (Profile_Full).
//
// What this module defines:
//   Single canonical GLSL mirror of include/bitlock_gpu_abi.h (subformats 0..25, scale formats 0..5,
//   dtype codes 0..22, transform flags, 112-word activation tile record layout, MC plan words,
//   V3 plan descriptor words, outlier strip bitfields, MoE & Conv constants), specialization
//   constant IDs matching engine/src/backends/vulkan/{pipeline_cache, device_caps}.rs, exact
//   pure-integer 32-bit bit/divmod primitives (including Lean-proved umulExtended one-step divmod),
//   and bit-exact 64-bit / 128-bit integer helpers backed by either native int64_t/uint64_t
//   (Profile_Full) or carry-chain uvec2 (Profile_Core13, matching VulkanPortableRuntime.lean::
//   vulkan_uvec2_emulated_i64_sticky_exact).
//
// Used by:
//   - All 8 sibling headers in gpu_vulkan/include/ (the SOLE include of sticky_int{32,64,128}_accumulator.glsl)
//   - All 6 helper headers in gpu_vulkan/common/ and all compute shaders under gpu_vulkan/
//
// Calls: None (root GLSL header).

#ifndef BITLOCK_VK_PROFILE_FULL
#define BITLOCK_VK_PROFILE_FULL 0
#endif

#ifndef BITLOCK_VK_USE_INT64
#define BITLOCK_VK_USE_INT64 BITLOCK_VK_PROFILE_FULL
#endif

#ifndef BITLOCK_VK_USE_8BIT_STORAGE
#define BITLOCK_VK_USE_8BIT_STORAGE BITLOCK_VK_PROFILE_FULL
#endif

#ifndef BITLOCK_VK_USE_16BIT_STORAGE
#define BITLOCK_VK_USE_16BIT_STORAGE BITLOCK_VK_PROFILE_FULL
#endif

#ifndef BITLOCK_VK_USE_BDA
#define BITLOCK_VK_USE_BDA 0
#endif

#ifndef BITLOCK_VK_DEFAULT_LOCAL_SIZE_X
#if (BITLOCK_VK_PROFILE_FULL == 1) || (BITLOCK_VK_USE_INT64 == 1)
#define BITLOCK_VK_DEFAULT_LOCAL_SIZE_X 256
#else
#define BITLOCK_VK_DEFAULT_LOCAL_SIZE_X 128
#endif
#endif

// ============================================================================
// 1. Specialization Constant IDs, Canonical Spec Constants & Storage Bitmask
//    Matches engine/src/backends/vulkan/{pipeline_cache, device_caps}.rs bit-for-bit.
// ============================================================================

const uint BITLOCK_VK_SPEC_ID_CM_M          = 0u;
const uint BITLOCK_VK_SPEC_ID_CM_N          = 1u;
const uint BITLOCK_VK_SPEC_ID_CM_K          = 2u;
const uint BITLOCK_VK_SPEC_ID_SUBGROUP_SIZE = 3u;
const uint BITLOCK_VK_SPEC_ID_STORAGE_FLAGS = 4u;
const uint BITLOCK_VK_SPEC_ID_LOCAL_SIZE_X  = 5u;

layout(constant_id = 3) const uint BITLOCK_VK_SPEC_SUBGROUP_SIZE = 32u;
layout(constant_id = 4) const uint BITLOCK_VK_SPEC_STORAGE_FLAGS = 0u;
layout(constant_id = 5) const uint BITLOCK_VK_SPEC_LOCAL_SIZE_X  = uint(BITLOCK_VK_DEFAULT_LOCAL_SIZE_X);

const bool BITLOCK_VK_SPEC_IS_SG32       = (BITLOCK_VK_SPEC_SUBGROUP_SIZE == 32u);
const uint BITLOCK_VK_SPEC_NUM_SUBGROUPS = BITLOCK_VK_SPEC_LOCAL_SIZE_X / BITLOCK_VK_SPEC_SUBGROUP_SIZE;
const uint BITLOCK_VK_SPEC_K_SPLITS      = BITLOCK_VK_SPEC_LOCAL_SIZE_X >> 5u;
const uint BITLOCK_VK_SPEC_SG_RED_SLOTS  =
    (BITLOCK_VK_SPEC_SUBGROUP_SIZE < 8u)
        ? BITLOCK_VK_SPEC_NUM_SUBGROUPS
        : (BITLOCK_VK_SPEC_LOCAL_SIZE_X >> 3u);

#define BITLOCK_VK_DECLARE_LOCAL_SIZE_1D() layout(local_size_x = BITLOCK_VK_DEFAULT_LOCAL_SIZE_X, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
#define BITLOCK_VK_DECLARE_FIXED_LOCAL_SIZE_1D(FIXED_X) layout(local_size_x = FIXED_X, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;

const uint BITLOCK_VK_STORAGE_FLAG_8BIT     = (1u << 0u);
const uint BITLOCK_VK_STORAGE_FLAG_16BIT    = (1u << 1u);
const uint BITLOCK_VK_STORAGE_FLAG_INT64    = (1u << 2u);
const uint BITLOCK_VK_STORAGE_FLAG_BDA      = (1u << 3u);
const uint BITLOCK_VK_STORAGE_FLAG_FLOAT16  = (1u << 4u);
const uint BITLOCK_VK_STORAGE_FLAG_BFLOAT16 = (1u << 5u);

// ============================================================================
// 2. Container Magic Words, Tile Dimensions & Alignment Strides
//    Matches include/bitlock_gpu_abi.h bit-for-bit.
// ============================================================================

const uint BITLOCK_GPU_DESC_MAGIC_V3          = 0x334B4C42u;
const uint BITLOCK_GPU_MC_PLANES_MAGIC_V3     = 0x434D4B42u;
const uint BITLOCK_GPU_V3_TILE_PLANE_MAGIC    = 0x544C3356u;
const uint BITLOCK_GPU_EXEC_META_MAGIC        = 0x4D474B42u;
const uint BITLOCK_GPU_CANONICAL_2OF4_LUT     = 0x00ED9C84u;
const uint BITLOCK_GPU_TILE_M_ROWS            = 16u;
const uint BITLOCK_GPU_TILE_K_COLS            = 64u;
const uint BITLOCK_GPU_SUBBLOCK_K16           = 16u;
const uint BITLOCK_GPU_SUBBLOCK_K32           = 32u;
const uint BITLOCK_GPU_WEIGHT_SLICE_BYTES         = 256u;
const uint BITLOCK_GPU_AUX_UNIT_BYTES         = 64u;
const uint BITLOCK_GPU_ACT_TILE_U32_STRIDE    = 112u;

// ============================================================================
// 3. Canonical Data-Type Codes (BitLockGpuDtypeCode 0..22)
// ============================================================================

const uint BITLOCK_GPU_DTYPE_AUTO      = 0u;
const uint BITLOCK_GPU_DTYPE_F8_E5M2   = 1u;
const uint BITLOCK_GPU_DTYPE_F8_E4M3   = 2u;
const uint BITLOCK_GPU_DTYPE_BF16      = 3u;
const uint BITLOCK_GPU_DTYPE_F16       = 4u;
const uint BITLOCK_GPU_DTYPE_F32       = 5u;
const uint BITLOCK_GPU_DTYPE_F64       = 6u;
const uint BITLOCK_GPU_DTYPE_I8        = 7u;
const uint BITLOCK_GPU_DTYPE_U8        = 8u;
const uint BITLOCK_GPU_DTYPE_I4_PACKED = 9u;
const uint BITLOCK_GPU_DTYPE_NVFP4     = 10u;
const uint BITLOCK_GPU_DTYPE_U4_PACKED = 11u;
const uint BITLOCK_GPU_DTYPE_NF4       = 12u;
const uint BITLOCK_GPU_DTYPE_I32       = 13u;
const uint BITLOCK_GPU_DTYPE_I64       = 14u;
const uint BITLOCK_GPU_DTYPE_U16       = 15u;
const uint BITLOCK_GPU_DTYPE_I16       = 16u;
const uint BITLOCK_GPU_DTYPE_U32       = 17u;
const uint BITLOCK_GPU_DTYPE_U64       = 18u;
const uint BITLOCK_GPU_DTYPE_BOOL      = 19u;
const uint BITLOCK_GPU_DTYPE_OTHER     = 20u;
const uint BITLOCK_GPU_DTYPE_UE4M3     = 21u;
const uint BITLOCK_GPU_DTYPE_E8M0      = 22u;

// ============================================================================
// 4. Orthogonal Transform Codes & Activation View Bitfields
// ============================================================================

const uint BITLOCK_GPU_TRANSFORM_NONE             = 0u;
const uint BITLOCK_GPU_TRANSFORM_WHT64_DYADIC     = 1u;
const uint BITLOCK_GPU_TRANSFORM_KRONECKER16_C4X4 = 2u;
const uint BITLOCK_GPU_TRANSFORM_LITTLEWOOD_WHT64 = 3u;
const uint BITLOCK_GPU_TRANSFORM_KIND_MASK        = 0xFFu;
const uint BITLOCK_GPU_ACT_VIEW_IU8               = 1u;
const uint BITLOCK_GPU_ACT_VIEW_IU4               = 2u;
const uint BITLOCK_GPU_ACT_VIEW_BOTH              = 3u;

// ============================================================================
// 5. Block-64 Encoding Identifiers & Swizzled Tile Subformats / Scale Formats
// ============================================================================

const uint BITLOCK_GPU_ENC_RAW_LINEAR         = 0u;
const uint BITLOCK_GPU_ENC_MIXED_S4_U4        = 1u;
const uint BITLOCK_GPU_ENC_BALANCED_DUAL_S4   = 2u;
const uint BITLOCK_GPU_ENC_UNSIGNED_MID_RISER = 3u;
const uint BITLOCK_GPU_ENC_ASYM_AFFINE_INT4   = 4u;
const uint BITLOCK_GPU_ENC_E2M1_PAIR_SPLIT    = 5u;
const uint BITLOCK_GPU_ENC_NF4_LUT_Q16        = 6u;
const uint BITLOCK_GPU_ENC_FP8_POS_COMPACT_5B = 7u;
const uint BITLOCK_GPU_ENC_FP8_POS_COMPACT_6B = 8u;
const uint BITLOCK_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ     = 9u;
const uint BITLOCK_GPU_ENC_SPARSE_2OF4        = 10u;
const uint BITLOCK_GPU_ENC_BLOCK_CSR_PATCH    = 11u;
const uint BITLOCK_GPU_ENC_BLOCK_TAGS         = 12u;
const uint BITLOCK_GPU_ENC_BLOCK_SCALES       = 13u;
const uint BITLOCK_GPU_ENC_STATIC_W_SUM       = 14u;
const uint BITLOCK_GPU_ENC_SIGN_MASK          = 15u;
const uint BITLOCK_GPU_ENC_SIMHASH_20B        = 16u;
const uint BITLOCK_GPU_ENC_ROW_ENVELOPE       = 17u;
const uint BITLOCK_GPU_ENC_SPLIT3_BF16        = 18u;
const uint BITLOCK_GPU_ENC_COMPACT_DELTA_INT8 = 19u;
const uint BITLOCK_GPU_ENC_FINE_SLICE_2OF4    = 20u;
const uint BITLOCK_GPU_ENC_DIRECT_NVFP4       = 21u;
const uint BITLOCK_GPU_ENC_PACKED_INT4        = 22u;
const uint BITLOCK_GPU_ENC_PASSTHROUGH        = 23u;
const uint BITLOCK_GPU_ENC_H64_SLICE1_INT4    = 24u;
const uint BITLOCK_GPU_ENC_INT8_SCALED        = 25u;
const uint BITLOCK_GPU_ENC_FP8_CAST           = 26u;
const uint BITLOCK_GPU_ENC_BF16_CAST          = 27u;
const uint BITLOCK_GPU_ENC_F16_CAST           = 28u;
const uint BITLOCK_GPU_ENC_F32_CAST           = 29u;
const uint BITLOCK_GPU_ENC_LEGACY_V2_COMPAT   = 30u;
const uint BITLOCK_GPU_ENC_MULTI_SLICE_INT4   = 31u;
const uint BITLOCK_GPU_ENC_SWIZZLED_INT8      = 32u;
const uint BITLOCK_GPU_ENC_GPU_EXEC_META      = 36u;
const uint BITLOCK_GPU_ENC_ZERO_SENTINEL      = 63u;

const uint BITLOCK_GPU_BLK_META_ENC_MASK      = 0x3Fu;
const uint BITLOCK_GPU_BLK_META_DTYPE_SHIFT   = 6u;
const uint BITLOCK_GPU_BLK_META_DTYPE_MASK    = 0x1Fu;
const uint BITLOCK_GPU_BLK_META_H64_BIT       = (1u << 11u);

const uint BITLOCK_GPU_TILE_SUBFMT_ZERO                 = 0u;
const uint BITLOCK_GPU_TILE_SUBFMT_SPARSE_INT4_2OF4      = 1u;
const uint BITLOCK_GPU_TILE_SUBFMT_DENSE_INT4_WMMA       = 2u;
const uint BITLOCK_GPU_TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE    = 3u;
const uint BITLOCK_GPU_TILE_SUBFMT_SPARSE_FINE_INT4      = 4u;
const uint BITLOCK_GPU_TILE_SUBFMT_SPARSE_INT8_2OF4      = 5u;
const uint BITLOCK_GPU_TILE_SUBFMT_DUAL_S4U4_INT8     = 6u;
const uint BITLOCK_GPU_TILE_SUBFMT_DENSE_INT8       = 7u;
const uint BITLOCK_GPU_TILE_SUBFMT_NVFP4_E2M1_INT8       = 8u;
const uint BITLOCK_GPU_TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4   = 9u;
const uint BITLOCK_GPU_TILE_SUBFMT_HYBRID_12B_INT8_DENSE4   = 10u;
const uint BITLOCK_GPU_TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8   = 11u;
const uint BITLOCK_GPU_TILE_SUBFMT_DUAL_16B_INT8         = 12u;
const uint BITLOCK_GPU_TILE_SUBFMT_SPLIT3_24B_INT8       = 13u;
const uint BITLOCK_GPU_TILE_SUBFMT_ASYM_AFFINE_INT4      = 14u;
const uint BITLOCK_GPU_TILE_SUBFMT_SPLIT4_28B_INT8_INT4   = 15u;
const uint BITLOCK_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8  = 16u;
const uint BITLOCK_GPU_TILE_SUBFMT_SPLIT4_32B_INT8       = 17u;
const uint BITLOCK_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14   = 18u;
const uint BITLOCK_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7    = 19u;
const uint BITLOCK_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4 = 20u;
const uint BITLOCK_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4     = 21u;
const uint BITLOCK_GPU_TILE_SUBFMT_OCTAVE8_BF16_11B        = 22u;
const uint BITLOCK_GPU_TILE_SUBFMT_OCTAVE8_FP16_14B        = 23u;
const uint BITLOCK_GPU_TILE_SUBFMT_OCTAVE8_FP32_27B        = 24u;
const uint BITLOCK_GPU_TILE_SUBFMT_OCTAVE8_FP8_7B          = 25u;
const uint BITLOCK_GPU_TILE_SUBFMT_BF16_SPLIT15_6P6        = 26u;
const uint BITLOCK_GPU_TILE_SUBFMT_BF16_SPLIT8_6P5         = 27u;
const uint BITLOCK_GPU_TILE_SUBFMT_BF16_TAPERED10          = 28u;
const uint BITLOCK_GPU_TILE_SUBFMT_BF16_TAPERED9           = 29u;
const uint BITLOCK_GPU_TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT          = 30u;
// 31u retired (legacy subfmt 31 removed; superseded by BF16 two-plane (subfmt 32) = 32u)
const uint BITLOCK_GPU_TILE_SUBFMT_FALLBACK_BLOCK64        = 0xFFu;

const uint BITLOCK_GPU_TILE_SCALE_NONE          = 0u;
const uint BITLOCK_GPU_TILE_SCALE_BF16_16       = 1u;
const uint BITLOCK_GPU_TILE_SCALE_F32_16        = 2u;
const uint BITLOCK_GPU_TILE_SCALE_BF16_PAIR_16  = 3u;
const uint BITLOCK_GPU_TILE_SCALE_F32_AFFINE_16 = 4u;
const uint BITLOCK_GPU_TILE_SCALE_EXP8_16       = 5u;

const uint BITLOCK_GPU_PREC_W8A8_I32_I64      = 0u;
const uint BITLOCK_GPU_PREC_BFP16_STICKY_I64  = 1u;
const uint BITLOCK_GPU_PREC_BFP24_STICKY_I128 = 2u;

const uint BITLOCK_GPU_COMP_SCALE_NONE           = 0u;
const uint BITLOCK_GPU_COMP_SCALE_PER_ROW        = 2u;
const uint BITLOCK_GPU_COMP_SCALE_PER_BLK16      = 3u;
const uint BITLOCK_GPU_COMP_SCALE_PER_BLK16_ALT4 = 4u;
const uint BITLOCK_GPU_COMP_SCALE_PER_BLK16_ALT5 = 5u;
const uint BITLOCK_GPU_COMP_SCALE_BLOCK2D_INV    = 8u;
const uint BITLOCK_GPU_COMP_SCALE_GROUP_ROWMAJ   = 9u;
const uint BITLOCK_GPU_COMP_SCALE_GROUP_KMAJ     = 10u;

// ============================================================================
// 6. Plan Words, Activation Tile Offsets, Call Flags, Funnel & Outlier Bitfields
// ============================================================================

const uint BITLOCK_MC_WORD_TILE_DIR_PTR_LO        = 0u;
const uint BITLOCK_MC_WORD_SCALE_PTR_LO           = 2u;
const uint BITLOCK_MC_WORD_QZEROS_PTR_LO          = 4u;
const uint BITLOCK_MC_WORD_G_IDX_PTR_LO           = 6u;
const uint BITLOCK_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO = 8u;
const uint BITLOCK_MC_WORD_NAT_CSR_COL_IDX_PTR_LO = 10u;
const uint BITLOCK_MC_WORD_NAT_CSR_VALS_PTR_LO    = 12u;
const uint BITLOCK_MC_WORD_H64_CSR_ROW_OFF_PTR_LO = 14u;
const uint BITLOCK_MC_WORD_H64_CSR_COL_IDX_PTR_LO = 16u;
const uint BITLOCK_MC_WORD_H64_CSR_VALS_PTR_LO    = 18u;
const uint BITLOCK_MC_WORD_MASTER_LUT_PTR_LO      = 20u;
const uint BITLOCK_MC_WORD_PLANES_BYTE_LEN        = 22u;
const uint BITLOCK_MC_WORD_COMPANION_DTYPE_CFG              = 23u;
const uint BITLOCK_MC_WORD_GROUP_SIZE_PACKED      = 24u;
const uint BITLOCK_MC_WORD_SCALE_COLS             = 25u;
const uint BITLOCK_MC_WORD_STATIC_FLAGS           = 26u;
const uint BITLOCK_MC_WORD_BUCKET_COUNT           = 27u;
const uint BITLOCK_MC_WORD_NATIVE_DTYPE           = 28u;
const uint BITLOCK_MC_WORD_ACT_PRECISION_CFG      = 29u;
const uint BITLOCK_MC_HEADER_WORDS                = 32u;
const uint BITLOCK_MC_BUCKET_WORDS                = 8u;

const uint BITLOCK_MC_BUCKET_PLANE_OFF               = 0u;
const uint BITLOCK_MC_BUCKET_WEIGHT_SLICE_REL_OFF              = 1u;
const uint BITLOCK_MC_BUCKET_SCALE_REL_OFF           = 2u;
const uint BITLOCK_MC_BUCKET_AUX_REL_OFF             = 3u;
const uint BITLOCK_MC_BUCKET_TILE_FORMAT_CFG                    = 4u;
const uint BITLOCK_MC_BUCKET_SUBFMT_CFG              = 4u;
const uint BITLOCK_MC_BUCKET_ELEM_BASIS_CFG                    = 5u;
const uint BITLOCK_MC_BUCKET_TILE_COUNT              = 6u;
const uint BITLOCK_MC_BUCKET_RESERVED                = 7u;

const uint BITLOCK_MC_STATIC_HAS_COMPANION        = (1u << 0u);
const uint BITLOCK_MC_STATIC_HAS_NAT_CSR          = (1u << 1u);
const uint BITLOCK_MC_STATIC_HAS_H64_CSR          = (1u << 2u);
const uint BITLOCK_MC_STATIC_RAW_MODE             = (1u << 3u);
const uint BITLOCK_MC_STATIC_GPTQ_K_MAJOR         = (1u << 4u);
const uint BITLOCK_MC_STATIC_COMP_K16             = (1u << 5u);
const uint BITLOCK_MC_STATIC_GIDX_PER_G16         = (1u << 6u);
const uint BITLOCK_MC_STATIC_NONTEMPORAL_WEIGHTS  = (1u << 7u);

const uint BITLOCK_ACT_IU8_B2_OFF   = 0u;
const uint BITLOCK_ACT_IU8_B1_OFF   = 16u;
const uint BITLOCK_ACT_IU8_B0_OFF   = 32u;
const uint BITLOCK_ACT_IU4_N5_OFF   = 48u;
const uint BITLOCK_ACT_IU4_N4_OFF   = 56u;
const uint BITLOCK_ACT_IU4_N3_OFF   = 64u;
const uint BITLOCK_ACT_IU4_N2_OFF   = 72u;
const uint BITLOCK_ACT_IU4_N1_OFF   = 80u;
const uint BITLOCK_ACT_IU4_N0_OFF   = 88u;
const uint BITLOCK_ACT_SCALE_X24_WORD    = 96u;
const uint BITLOCK_ACT_SCALE_X16_WORD    = 97u;
const uint BITLOCK_ACT_MAX_ABS_BITS_WORD = 98u;
const uint BITLOCK_ACT_FLAGS_WORD   = 99u;
const uint BITLOCK_ACT_SUM16_OFF    = 100u;
const uint BITLOCK_ACT_GROUP_SCALE_X24_OFF   = 104u;
const uint BITLOCK_ACT_GROUP_SCALE_X16_OFF   = 108u;

const uint BITLOCK_MC_CALL_ACCUMULATE           = (1u << 0u);
const uint BITLOCK_MC_CALL_WRITE_ROWMAJOR_TYPED = (1u << 1u);
const uint BITLOCK_MC_CALL_INLINE_CSR           = (1u << 2u);
const uint BITLOCK_MC_CALL_FAST_F32_ACCUM       = (1u << 3u);
const uint BITLOCK_MC_CALL_WRITE_SPLITK_PART    = (1u << 4u);
const uint BITLOCK_MC_CALL_SPLITK_U128          = (1u << 5u);
const uint BITLOCK_MC_CALL_NONTEMPORAL_WEIGHTS  = (1u << 6u);
const uint BITLOCK_MC_CALL_TORCH_STAGE_RNE      = (1u << 7u);
const uint BITLOCK_MC_CALL_PLANE_A_DRAFT        = (1u << 30u);

const uint BITLOCK_POST_SCALE_FLAG_ZERO     = (1u << 0u);
const uint BITLOCK_POST_SCALE_FLAG_NEGATIVE = (1u << 1u);
const uint BITLOCK_POST_SCALE_FLAG_POW2     = (1u << 2u);
const uint BITLOCK_POST_SCALE_RT_FLAG_INF   = (1u << 8u);
const uint BITLOCK_POST_SCALE_RT_FLAG_NAN   = (1u << 9u);

const uint BITLOCK_OUTLIER_WORD_ACTIVE_BIT  = 0x80000000u;
const uint BITLOCK_OUTLIER_WORD_SIGN_SHIFT  = 30u;
const uint BITLOCK_OUTLIER_WORD_ROW_SHIFT   = 26u;
const uint BITLOCK_OUTLIER_WORD_ROW_MASK    = 0xFu;
const uint BITLOCK_OUTLIER_WORD_COL_SHIFT   = 20u;
const uint BITLOCK_OUTLIER_WORD_COL_MASK    = 0x3Fu;
const uint BITLOCK_OUTLIER_WORD_EXP8_SHIFT  = 12u;
const uint BITLOCK_OUTLIER_WORD_EXP8_MASK   = 0xFFu;
const uint BITLOCK_OUTLIER_WORD_MANT12_MASK = 0xFFFu;

const uint BITLOCK_FUNNEL_PLANE_B_RESIDUAL_MAGIC     = 0x3742504Cu;
const uint BITLOCK_FUNNEL_PLANE_B_HEADER_BYTES    = 16u;
const uint BITLOCK_FUNNEL_PASS2_N1_ROWS_PER_WG = 1024u;
const uint BITLOCK_FUNNEL_PASS2_N1_MAX_WGS     = 64u;
const uint BITLOCK_FUNNEL_PASS3_N1_MAX_GRID_Y  = 512u;

// ============================================================================
// 7. Pure-Integer 32-Bit Bit, Packing & Division Primitives (0 Float Ops)
// ============================================================================

uint clz32_u32(uint x) {
    return (x == 0u) ? 32u : uint(31 - findMSB(x));
}

uint ctz32_u32(uint x) {
    return (x == 0u) ? 32u : uint(findLSB(x));
}

int shl_i32_safe(int x, uint sh) {
    return int(uint(x) << sh);
}

uint u32_abs_i32(int x) {
    return (x < 0) ? (0u - uint(x)) : uint(x);
}

uint pack_u16_lo_i16_hi(uint lo16, int s16) {
    return (lo16 & 0xFFFFu) | ((uint(s16) & 0xFFFFu) << 16u);
}

int unpack_i16_from_hi16(uint word) {
    return int(word) >> 16;
}

int unpack_i16_from_lo16(uint word) {
    return int(word << 16u) >> 16;
}

uint pack_u16_pair(uint lo16, uint hi16) {
    return (lo16 & 0xFFFFu) | ((hi16 & 0xFFFFu) << 16u);
}

uint tile_scale_byte_stride(uint scale_fmt) {
    return (scale_fmt < 6u) ? (((0x184420u >> (scale_fmt * 4u)) & 0xFu) << 4u) : 0u;
}

// Exact Lean Theorem 5 (vulkan_umulextended_divmod_exact): branchless 1-step reciprocal divmod.
uint divmod_u32_mul_hi_one_step(uint x, uint d, uint recip_m, out uint rem_out) {
    uint q0;
    uint lo;
    umulExtended(x, recip_m, q0, lo);
    uint r0 = x - q0 * d;
    uint adj = uint(r0 >= d);
    rem_out = r0 - adj * d;
    return q0 + adj;
}

// Pure-integer unsigned 32-bit restoring divmod with power-of-2 fast path (0 float ops).
uint divmod_u32_pure_int(uint num, uint den, out uint rem_out) {
    if (den <= 1u) {
        rem_out = 0u;
        return (den == 0u) ? 0u : num;
    }
    if ((den & (den - 1u)) == 0u) {
        uint sh = 31u - clz32_u32(den);
        rem_out = num & (den - 1u);
        return num >> sh;
    }
    if (num < den) {
        rem_out = num;
        return 0u;
    }
    uint q = 0u;
    uint rem = 0u;
    for (uint step = 32u; step > 0u; --step) {
        uint b = step - 1u;
        rem = (rem << 1u) | ((num >> b) & 1u);
        if (rem >= den) {
            rem -= den;
            q |= (1u << b);
        }
    }
    rem_out = rem;
    return q;
}

uint div_u32_pure_int(uint num, uint den) {
    uint unused_rem = 0u;
    return divmod_u32_pure_int(num, den, unused_rem);
}

// ============================================================================
// 8. Exact Emulated uvec2 (lo, hi) 64-Bit & 128-Bit Carry-Chain Arithmetic
//    Matches VulkanPortableRuntime.lean::vulkan_uvec2_emulated_i64_sticky_exact.
// ============================================================================

uvec2 uvec2_add(uvec2 a, uvec2 b) {
    uint carry;
    uint lo = uaddCarry(a.x, b.x, carry);
    uint hi = a.y + b.y + carry;
    return uvec2(lo, hi);
}

uvec2 uvec2_sub(uvec2 a, uvec2 b) {
    uint borrow;
    uint lo = usubBorrow(a.x, b.x, borrow);
    uint hi = a.y - b.y - borrow;
    return uvec2(lo, hi);
}

uvec2 uvec2_neg(uvec2 a) {
    return uvec2_sub(uvec2(0u, 0u), a);
}

bool uvec2_is_zero(uvec2 a) {
    return (a.x | a.y) == 0u;
}

bool uvec2_is_neg(uvec2 a) {
    return (a.y & 0x80000000u) != 0u;
}

bool uvec2_ge_u(uvec2 a, uvec2 b) {
    return (a.y > b.y) || ((a.y == b.y) && (a.x >= b.x));
}

bool uvec2_gt_u(uvec2 a, uvec2 b) {
    return (a.y > b.y) || ((a.y == b.y) && (a.x > b.x));
}

uvec2 uvec2_abs_i64(uvec2 a) {
    return uvec2_is_neg(a) ? uvec2_neg(a) : a;
}

uvec2 uvec2_from_i32(int x) {
    return uvec2(uint(x), (x < 0) ? 0xFFFFFFFFu : 0u);
}

uint uvec2_clz(uvec2 a) {
    if ((a.x | a.y) == 0u) {
        return 64u;
    }
    return (a.y != 0u) ? clz32_u32(a.y) : (32u + clz32_u32(a.x));
}

uint uvec2_ctz(uvec2 a) {
    if ((a.x | a.y) == 0u) {
        return 64u;
    }
    return (a.x != 0u) ? ctz32_u32(a.x) : (32u + ctz32_u32(a.y));
}

uvec2 uvec2_shl(uvec2 a, uint s) {
    if (s == 0u) {
        return a;
    }
    if (s < 32u) {
        return uvec2(a.x << s, (a.y << s) | (a.x >> (32u - s)));
    }
    if (s == 32u) {
        return uvec2(0u, a.x);
    }
    if (s < 64u) {
        return uvec2(0u, a.x << (s - 32u));
    }
    return uvec2(0u, 0u);
}

uvec2 uvec2_shr(uvec2 a, uint s) {
    if (s == 0u) {
        return a;
    }
    if (s < 32u) {
        return uvec2((a.x >> s) | (a.y << (32u - s)), a.y >> s);
    }
    if (s == 32u) {
        return uvec2(a.y, 0u);
    }
    if (s < 64u) {
        return uvec2(a.y >> (s - 32u), 0u);
    }
    return uvec2(0u, 0u);
}

uvec2 uvec2_asr(uvec2 a, uint s) {
    uint sign_fill = uvec2_is_neg(a) ? 0xFFFFFFFFu : 0u;
    if (s == 0u) {
        return a;
    }
    if (s < 32u) {
        return uvec2((a.x >> s) | (a.y << (32u - s)), uint(int(a.y) >> int(s)));
    }
    if (s == 32u) {
        return uvec2(a.y, sign_fill);
    }
    if (s < 64u) {
        return uvec2(uint(int(a.y) >> int(s - 32u)), sign_fill);
    }
    return uvec2(sign_fill, sign_fill);
}

uvec2 uvec2_mul_u32_u32(uint a, uint b) {
    uint hi, lo;
    umulExtended(a, b, hi, lo);
    return uvec2(lo, hi);
}

uvec2 uvec2_mul_i32_i32(int a, int b) {
    int hi, lo;
    imulExtended(a, b, hi, lo);
    return uvec2(uint(lo), uint(hi));
}

void uvec2_mul_u64_u32_to_u128(uvec2 a, uint b, out uvec2 hi64, out uvec2 lo64) {
    uint p0_hi, p0_lo;
    uint p1_hi, p1_lo;
    umulExtended(a.x, b, p0_hi, p0_lo);
    umulExtended(a.y, b, p1_hi, p1_lo);
    uint c0;
    uint mid_lo = uaddCarry(p0_hi, p1_lo, c0);
    lo64 = uvec2(p0_lo, mid_lo);
    hi64 = uvec2(p1_hi + c0, 0u);
}

void uvec2_mul_u64_u64_to_u128(uvec2 a, uvec2 b, out uvec2 hi64, out uvec2 lo64) {
    uint p00_hi, p00_lo;
    uint p01_hi, p01_lo;
    uint p10_hi, p10_lo;
    uint p11_hi, p11_lo;
    umulExtended(a.x, b.x, p00_hi, p00_lo);
    umulExtended(a.x, b.y, p01_hi, p01_lo);
    umulExtended(a.y, b.x, p10_hi, p10_lo);
    umulExtended(a.y, b.y, p11_hi, p11_lo);

    uint c1a, c1b;
    uint w1 = uaddCarry(p00_hi, p01_lo, c1a);
    w1 = uaddCarry(w1, p10_lo, c1b);

    uint c2a, c2b, c2c;
    uint w2 = uaddCarry(p11_lo, p01_hi, c2a);
    w2 = uaddCarry(w2, p10_hi, c2b);
    w2 = uaddCarry(w2, c1a + c1b, c2c);

    uint w3 = p11_hi + c2a + c2b + c2c;
    lo64 = uvec2(p00_lo, w1);
    hi64 = uvec2(w2, w3);
}

void uvec2_add_u128(
    uvec2 a_hi,
    uvec2 a_lo,
    uvec2 b_hi,
    uvec2 b_lo,
    out uvec2 out_hi,
    out uvec2 out_lo
) {
    uint c0, c1, c2;
    uint r0 = uaddCarry(a_lo.x, b_lo.x, c0);
    uint r1a = uaddCarry(a_lo.y, b_lo.y, c1);
    uint c1b;
    uint r1 = uaddCarry(r1a, c0, c1b);
    uint carry_lo = c1 + c1b;
    uint r2a = uaddCarry(a_hi.x, b_hi.x, c2);
    uint c2b;
    uint r2 = uaddCarry(r2a, carry_lo, c2b);
    uint r3 = a_hi.y + b_hi.y + c2 + c2b;
    out_lo = uvec2(r0, r1);
    out_hi = uvec2(r2, r3);
}

void uvec2_sub_u128(
    uvec2 a_hi,
    uvec2 a_lo,
    uvec2 b_hi,
    uvec2 b_lo,
    out uvec2 out_hi,
    out uvec2 out_lo
) {
    uint b0, b1, b1b, b2, b2b;
    uint r0 = usubBorrow(a_lo.x, b_lo.x, b0);
    uint r1a = usubBorrow(a_lo.y, b_lo.y, b1);
    uint r1 = usubBorrow(r1a, b0, b1b);
    uint borrow_lo = b1 + b1b;
    uint r2a = usubBorrow(a_hi.x, b_hi.x, b2);
    uint r2 = usubBorrow(r2a, borrow_lo, b2b);
    uint r3 = a_hi.y - b_hi.y - (b2 + b2b);
    out_lo = uvec2(r0, r1);
    out_hi = uvec2(r2, r3);
}

// ============================================================================
// 9. Unified BitLockU64 / BitLockI64 Layer (Native int64_t on Profile_Full vs uvec2 on Core13)
// ============================================================================

#if BITLOCK_VK_USE_INT64 == 1
#define BitLockU64 uint64_t
#define BitLockI64 int64_t

BitLockU64 bitlock_u64_from_uvec2(uvec2 v) { return packUint2x32(v); }
uvec2 bitlock_u64_to_uvec2(BitLockU64 v) { return unpackUint2x32(v); }
BitLockI64 bitlock_i64_from_uvec2(uvec2 v) { return int64_t(packUint2x32(v)); }
uvec2 bitlock_i64_to_uvec2(BitLockI64 v) { return unpackUint2x32(uint64_t(v)); }
BitLockU64 bitlock_u64_from_u32(uint v) { return uint64_t(v); }
BitLockI64 bitlock_i64_from_i32(int v) { return int64_t(v); }
BitLockI64 bitlock_i64_zero() { return int64_t(0); }
BitLockU64 bitlock_u64_zero() { return uint64_t(0); }
BitLockU64 bitlock_u64_one() { return uint64_t(1); }
uint bitlock_u64_lo32(BitLockU64 v) { return uint(v); }
uint bitlock_u64_hi32(BitLockU64 v) { return uint(v >> 32u); }
bool bitlock_u64_is_zero(BitLockU64 v) { return v == uint64_t(0); }
bool bitlock_i64_is_zero(BitLockI64 v) { return v == int64_t(0); }
bool bitlock_i64_is_neg(BitLockI64 v) { return v < int64_t(0); }
bool bitlock_i64_is_pos(BitLockI64 v) { return v > int64_t(0); }
BitLockU64 bitlock_u64_abs_i64(BitLockI64 v) {
    uint64_t uv = uint64_t(v);
    return (v < int64_t(0)) ? (uint64_t(0) - uv) : uv;
}
BitLockI64 bitlock_i64_from_sign_mag(bool neg, BitLockU64 mag) {
    return neg ? int64_t(uint64_t(0) - mag) : int64_t(mag);
}
BitLockI64 bitlock_i64_neg(BitLockI64 v) { return int64_t(uint64_t(0) - uint64_t(v)); }
BitLockI64 bitlock_i64_add(BitLockI64 a, BitLockI64 b) { return a + b; }
BitLockU64 bitlock_u64_add(BitLockU64 a, BitLockU64 b) { return a + b; }
BitLockU64 bitlock_u64_sub(BitLockU64 a, BitLockU64 b) { return a - b; }
BitLockU64 bitlock_u64_or(BitLockU64 a, BitLockU64 b) { return a | b; }
BitLockU64 bitlock_u64_and(BitLockU64 a, BitLockU64 b) { return a & b; }
BitLockU64 bitlock_u64_shl(BitLockU64 a, uint s) { return (s >= 64u) ? uint64_t(0) : (a << s); }
BitLockU64 bitlock_u64_shr(BitLockU64 a, uint s) { return (s >= 64u) ? uint64_t(0) : (a >> s); }
BitLockI64 bitlock_i64_shl_safe(BitLockI64 a, uint s) { return int64_t((s >= 64u) ? uint64_t(0) : (uint64_t(a) << s)); }
BitLockI64 bitlock_i64_asr(BitLockI64 a, uint s) { return (s >= 64u) ? ((a < int64_t(0)) ? int64_t(-1) : int64_t(0)) : (a >> s); }
bool bitlock_u64_ge(BitLockU64 a, BitLockU64 b) { return a >= b; }
bool bitlock_u64_gt(BitLockU64 a, BitLockU64 b) { return a > b; }
bool bitlock_u64_eq(BitLockU64 a, BitLockU64 b) { return a == b; }
uint bitlock_clz64(BitLockU64 x) {
    if (x == uint64_t(0)) return 64u;
    uint hi = uint(x >> 32u);
    uint lo = uint(x);
    return (hi != 0u) ? clz32_u32(hi) : (32u + clz32_u32(lo));
}
uint bitlock_ctz64(BitLockU64 x) {
    if (x == uint64_t(0)) return 64u;
    uint lo = uint(x);
    uint hi = uint(x >> 32u);
    return (lo != 0u) ? ctz32_u32(lo) : (32u + ctz32_u32(hi));
}
BitLockU64 bitlock_u64_mul_u32_u32(uint a, uint b) { return uint64_t(a) * uint64_t(b); }
BitLockI64 bitlock_i64_mul_i32_i32(int a, int b) { return int64_t(a) * int64_t(b); }
BitLockU64 bitlock_u64_mul_lo(BitLockU64 a, BitLockU64 b) { return a * b; }
void bitlock_mul_u64_u32_to_u128(BitLockU64 a, uint b, out BitLockU64 hi64, out BitLockU64 lo64) {
    uint64_t a_lo = a & uint64_t(0xFFFFFFFFu);
    uint64_t a_hi = a >> 32u;
    uint64_t p0 = a_lo * uint64_t(b);
    uint64_t p1 = a_hi * uint64_t(b);
    uint64_t mid = (p0 >> 32u) + (p1 & uint64_t(0xFFFFFFFFu));
    lo64 = (p0 & uint64_t(0xFFFFFFFFu)) | (mid << 32u);
    hi64 = (p1 >> 32u) + (mid >> 32u);
}
void bitlock_mul_u64_u64_to_u128(BitLockU64 a, BitLockU64 b, out BitLockU64 hi64, out BitLockU64 lo64) {
    uint64_t a0 = a & uint64_t(0xFFFFFFFFu);
    uint64_t a1 = a >> 32u;
    uint64_t b0 = b & uint64_t(0xFFFFFFFFu);
    uint64_t b1 = b >> 32u;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid_lo = (p00 >> 32u) + (p01 & uint64_t(0xFFFFFFFFu)) + (p10 & uint64_t(0xFFFFFFFFu));
    lo64 = (p00 & uint64_t(0xFFFFFFFFu)) | (mid_lo << 32u);
    hi64 = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid_lo >> 32u);
}
void bitlock_add_u128_pair(
    BitLockU64 a_hi, BitLockU64 a_lo,
    BitLockU64 b_hi, BitLockU64 b_lo,
    out BitLockU64 out_hi, out BitLockU64 out_lo
) {
    uint64_t s_lo = a_lo + b_lo;
    uint64_t carry = (s_lo < a_lo) ? uint64_t(1) : uint64_t(0);
    out_lo = s_lo;
    out_hi = a_hi + b_hi + carry;
}
void bitlock_sub_u128_pair(
    BitLockU64 a_hi, BitLockU64 a_lo,
    BitLockU64 b_hi, BitLockU64 b_lo,
    out BitLockU64 out_hi, out BitLockU64 out_lo
) {
    uint64_t borrow = (a_lo < b_lo) ? uint64_t(1) : uint64_t(0);
    out_lo = a_lo - b_lo;
    out_hi = a_hi - b_hi - borrow;
}
#else
#define BitLockU64 uvec2
#define BitLockI64 uvec2

BitLockU64 bitlock_u64_from_uvec2(uvec2 v) { return v; }
uvec2 bitlock_u64_to_uvec2(BitLockU64 v) { return v; }
BitLockI64 bitlock_i64_from_uvec2(uvec2 v) { return v; }
uvec2 bitlock_i64_to_uvec2(BitLockI64 v) { return v; }
BitLockU64 bitlock_u64_from_u32(uint v) { return uvec2(v, 0u); }
BitLockI64 bitlock_i64_from_i32(int v) { return uvec2_from_i32(v); }
BitLockI64 bitlock_i64_zero() { return uvec2(0u, 0u); }
BitLockU64 bitlock_u64_zero() { return uvec2(0u, 0u); }
BitLockU64 bitlock_u64_one() { return uvec2(1u, 0u); }
uint bitlock_u64_lo32(BitLockU64 v) { return v.x; }
uint bitlock_u64_hi32(BitLockU64 v) { return v.y; }
bool bitlock_u64_is_zero(BitLockU64 v) { return uvec2_is_zero(v); }
bool bitlock_i64_is_zero(BitLockI64 v) { return uvec2_is_zero(v); }
bool bitlock_i64_is_neg(BitLockI64 v) { return uvec2_is_neg(v); }
bool bitlock_i64_is_pos(BitLockI64 v) { return !uvec2_is_zero(v) && !uvec2_is_neg(v); }
BitLockU64 bitlock_u64_abs_i64(BitLockI64 v) { return uvec2_abs_i64(v); }
BitLockI64 bitlock_i64_from_sign_mag(bool neg, BitLockU64 mag) { return neg ? uvec2_neg(mag) : mag; }
BitLockI64 bitlock_i64_neg(BitLockI64 v) { return uvec2_neg(v); }
BitLockI64 bitlock_i64_add(BitLockI64 a, BitLockI64 b) { return uvec2_add(a, b); }
BitLockU64 bitlock_u64_add(BitLockU64 a, BitLockU64 b) { return uvec2_add(a, b); }
BitLockU64 bitlock_u64_sub(BitLockU64 a, BitLockU64 b) { return uvec2_sub(a, b); }
BitLockU64 bitlock_u64_or(BitLockU64 a, BitLockU64 b) { return uvec2(a.x | b.x, a.y | b.y); }
BitLockU64 bitlock_u64_and(BitLockU64 a, BitLockU64 b) { return uvec2(a.x & b.x, a.y & b.y); }
BitLockU64 bitlock_u64_shl(BitLockU64 a, uint s) { return uvec2_shl(a, s); }
BitLockU64 bitlock_u64_shr(BitLockU64 a, uint s) { return uvec2_shr(a, s); }
BitLockI64 bitlock_i64_shl_safe(BitLockI64 a, uint s) { return uvec2_shl(a, s); }
BitLockI64 bitlock_i64_asr(BitLockI64 a, uint s) { return uvec2_asr(a, s); }
bool bitlock_u64_ge(BitLockU64 a, BitLockU64 b) { return uvec2_ge_u(a, b); }
bool bitlock_u64_gt(BitLockU64 a, BitLockU64 b) { return uvec2_gt_u(a, b); }
bool bitlock_u64_eq(BitLockU64 a, BitLockU64 b) { return (a.x == b.x) && (a.y == b.y); }
uint bitlock_clz64(BitLockU64 x) { return uvec2_clz(x); }
uint bitlock_ctz64(BitLockU64 x) { return uvec2_ctz(x); }
BitLockU64 bitlock_u64_mul_u32_u32(uint a, uint b) { return uvec2_mul_u32_u32(a, b); }
BitLockI64 bitlock_i64_mul_i32_i32(int a, int b) { return uvec2_mul_i32_i32(a, b); }
BitLockU64 bitlock_u64_mul_lo(BitLockU64 a, BitLockU64 b) {
    uvec2 hi, lo;
    uvec2_mul_u64_u64_to_u128(a, b, hi, lo);
    return lo;
}
void bitlock_mul_u64_u32_to_u128(BitLockU64 a, uint b, out BitLockU64 hi64, out BitLockU64 lo64) {
    uvec2_mul_u64_u32_to_u128(a, b, hi64, lo64);
}
void bitlock_mul_u64_u64_to_u128(BitLockU64 a, BitLockU64 b, out BitLockU64 hi64, out BitLockU64 lo64) {
    uvec2_mul_u64_u64_to_u128(a, b, hi64, lo64);
}
void bitlock_add_u128_pair(
    BitLockU64 a_hi, BitLockU64 a_lo,
    BitLockU64 b_hi, BitLockU64 b_lo,
    out BitLockU64 out_hi, out BitLockU64 out_lo
) {
    uvec2_add_u128(a_hi, a_lo, b_hi, b_lo, out_hi, out_lo);
}
void bitlock_sub_u128_pair(
    BitLockU64 a_hi, BitLockU64 a_lo,
    BitLockU64 b_hi, BitLockU64 b_lo,
    out BitLockU64 out_hi, out BitLockU64 out_lo
) {
    uvec2_sub_u128(a_hi, a_lo, b_hi, b_lo, out_hi, out_lo);
}
#endif

// ============================================================================
// 10. Pure-Integer 56-Bit Post-Scale Combiner (Matches gpu_amd/include/common_types.hpp)
// ============================================================================

void combine_post_sig32_and_row_sc_int(
    uint ps_sig32,
    uint ps_exp_flags,
    bool has_row_sc,
    uint row_sc_f32_bits,
    out BitLockU64 comb_sig56_out,
    out int comb_exp_out,
    out uint neg_scale_out,
    out uint is_zero_scale_out,
    out uint nonfin_scale_bits_out
) {
    uint ps_flags = ps_exp_flags >> 16u;
    int ps_exp2 = unpack_i16_from_lo16(ps_exp_flags);
    uint ps_neg = ((ps_flags & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
    bool ps_nan = (ps_flags & BITLOCK_POST_SCALE_RT_FLAG_NAN) != 0u;
    bool ps_inf = (ps_flags & BITLOCK_POST_SCALE_RT_FLAG_INF) != 0u;
    bool ps_zero = ((ps_flags & BITLOCK_POST_SCALE_FLAG_ZERO) != 0u)
                || (!ps_nan && !ps_inf && ps_sig32 == 0u);

    uint eff_rb = has_row_sc ? row_sc_f32_bits : 0x3F800000u;
    uint r_mag = eff_rb & 0x7FFFFFFFu;
    uint r_neg = eff_rb >> 31u;
    uint neg = ps_neg ^ r_neg;
    bool r_nan = (r_mag > 0x7F800000u);
    bool r_inf = (r_mag == 0x7F800000u);
    bool r_zero = (r_mag == 0u);
    bool out_nan = ps_nan || r_nan || (ps_inf && r_zero) || (ps_zero && r_inf);
    bool out_inf = !out_nan && (ps_inf || r_inf);
    bool out_zero = !out_nan && !out_inf && (ps_zero || r_zero);
    bool out_fin = !out_nan && !out_inf && !out_zero;

    uint eraw = r_mag >> 23u;
    uint frac = r_mag & 0x007FFFFFu;
    uint lz = (eraw == 0u) ? (clz32_u32(frac | 1u) - 8u) : 0u;
    uint r_sig24 = (eraw == 0u) ? (frac << lz) : (0x00800000u | frac);
    int r_exp2 = (eraw == 0u) ? (-125 - int(lz)) : (int(eraw) - 126);
    BitLockU64 prod56 = out_fin ? bitlock_u64_mul_u32_u32(ps_sig32, r_sig24) : bitlock_u64_zero();
    BitLockU64 bit55 = bitlock_u64_shl(bitlock_u64_one(), 55u);
    bool sh1 = out_fin && !bitlock_u64_ge(prod56, bit55);

    comb_sig56_out = sh1 ? bitlock_u64_shl(prod56, 1u) : prod56;
    comb_exp_out = out_fin ? (ps_exp2 + r_exp2 - (sh1 ? 1 : 0)) : 0;
    neg_scale_out = neg;
    is_zero_scale_out = out_zero ? 1u : 0u;
    nonfin_scale_bits_out = out_nan ? 0x7FC00000u : (out_inf ? ((neg << 31u) | 0x7F800000u) : 0u);
}

#endif // BITLOCK_GPU_VULKAN_COMMON_TYPES_GLSL
