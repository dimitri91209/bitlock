/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 BitLock Maintainers & Contributors
 */
#ifndef LSI4_GPU_ABI_H
#define LSI4_GPU_ABI_H

/*
 * include/lsi4_gpu_abi.h — Shared Host/Device GPU Execution Binary Layout & Subformat Contract
 *
 * What this module defines:
 *   Single canonical definition of all binary constants, data-type codes, orthogonal transform
 *   bitfields, 64-element block encoding identifiers, 32-byte swizzled Matrix-Core tile plane
 *   headers, tile subformat and scale format identifiers, companion scale modes, device-resident
 *   execution descriptor word offsets (mc_plan_u32 and plan_desc_u32), sliced activation tile
 *   record word offsets, kernel call-flag bits, and grouped 1D/2D/3D convolution im2col and
 *   NHWC->NCHW transpose parameter structures (Lsi4Conv3dParams and Lsi4ConvTransposeParams)
 *   shared across Rust host planners and freestanding AMD RDNA 4 (gfx1201, gfx1200) and
 *   AMD Instinct CDNA 3/4 (gfx942, gfx950) GPU kernels.
 *
 * Why its layout is exact:
 *   Compiles cleanly in freestanding AMDGCN C++ (-nogpulib, zero system header dependencies) as
 *   well as standard host C11 and C++17, using compile-time static assertions on all fixed-width
 *   types and header structures so host Rust writers (engine/src/common/gpu_abi_layout.rs,
 *   engine/src/runtime/plan_binder.rs, and engine/src/runtime/conv_executor.rs) and GPU readers
 *   agree on every byte and word index bit-for-bit.
 *
 * Used by:
 *   - gpu_amd/include/common_types.hpp (and transitively every header in gpu_amd/include/,
 *     gpu_amd/rdna4/, gpu_amd/rdna4/conv/conv_im2col_and_transpose.hpp, and gpu_amd/cdna/)
 *   - engine/src/common/gpu_abi_layout.rs, engine/src/runtime/plan_binder.rs, and
 *     engine/src/runtime/conv_executor.rs (offset-checked mirror)
 *
 * Calls: None (pure compile-time binary layout and constant contract).
 */

#if defined(__AMDGCN__)
typedef unsigned char  lsi4_gpu_u8;
typedef unsigned short lsi4_gpu_u16;
typedef short          lsi4_gpu_i16;
typedef unsigned int   lsi4_gpu_u32;
typedef int            lsi4_gpu_i32;
typedef unsigned long  lsi4_gpu_u64;
typedef long           lsi4_gpu_i64;
typedef float          lsi4_gpu_f32;
#define LSI4_GPU_OFFSETOF(type, member) __builtin_offsetof(type, member)
#else
#include <stddef.h>
#include <stdint.h>
typedef uint8_t  lsi4_gpu_u8;
typedef uint16_t lsi4_gpu_u16;
typedef int16_t  lsi4_gpu_i16;
typedef uint32_t lsi4_gpu_u32;
typedef int32_t  lsi4_gpu_i32;
typedef uint64_t lsi4_gpu_u64;
typedef int64_t  lsi4_gpu_i64;
typedef float    lsi4_gpu_f32;
#define LSI4_GPU_OFFSETOF(type, member) offsetof(type, member)
#endif

#if defined(__cplusplus)
static_assert(sizeof(lsi4_gpu_u8)  == 1, "lsi4_gpu_u8 must be 1 byte");
static_assert(sizeof(lsi4_gpu_u16) == 2, "lsi4_gpu_u16 must be 2 bytes");
static_assert(sizeof(lsi4_gpu_i16) == 2, "lsi4_gpu_i16 must be 2 bytes");
static_assert(sizeof(lsi4_gpu_u32) == 4, "lsi4_gpu_u32 must be 4 bytes");
static_assert(sizeof(lsi4_gpu_u64) == 8, "lsi4_gpu_u64 must be 8 bytes");
static_assert(sizeof(lsi4_gpu_f32) == 4, "lsi4_gpu_f32 must be 4 bytes");
#define LSI4_GPU_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define LSI4_GPU_ENUM_U32 : lsi4_gpu_u32
#else
_Static_assert(sizeof(lsi4_gpu_u8)  == 1, "lsi4_gpu_u8 must be 1 byte");
_Static_assert(sizeof(lsi4_gpu_u16) == 2, "lsi4_gpu_u16 must be 2 bytes");
_Static_assert(sizeof(lsi4_gpu_i16) == 2, "lsi4_gpu_i16 must be 2 bytes");
_Static_assert(sizeof(lsi4_gpu_u32) == 4, "lsi4_gpu_u32 must be 4 bytes");
_Static_assert(sizeof(lsi4_gpu_u64) == 8, "lsi4_gpu_u64 must be 8 bytes");
_Static_assert(sizeof(lsi4_gpu_f32) == 4, "lsi4_gpu_f32 must be 4 bytes");
#define LSI4_GPU_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define LSI4_GPU_ENUM_U32
#endif

/* ============================================================================
 * 1. Container Magic Words, Tile Dimensions & Alignment Strides
 *
 * Used by: Swizzled tile plane parsers, activation tile slicers, and Matrix-Core GEMM kernels.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuMagicAndGeometry LSI4_GPU_ENUM_U32 {
    LSI4_GPU_DESC_MAGIC_V3          = 0x3349534Cu, /* Little-endian ASCII "LSI3" 64-byte tensor descriptor magic */
    LSI4_GPU_MC_PLANES_MAGIC_V3     = 0x434D334Cu, /* Little-endian ASCII "L3MC" multi-chunk planes directory magic */
    LSI4_GPU_V3_TILE_PLANE_MAGIC    = 0x544C3356u, /* Little-endian ASCII "V3LT" 32-byte swizzled tile plane magic */
    LSI4_GPU_EXEC_META_MAGIC        = 0x4D47344Cu, /* Little-endian ASCII "L4GM" 256-byte GPU execution metadata magic */
    LSI4_GPU_CANONICAL_2OF4_LUT     = 0x00ED9C84u, /* Canonical 6-entry 4-bit 2-of-4 lane-pair selector table */
    LSI4_GPU_TILE_M_ROWS            = 16u,         /* Output rows per hardware Matrix-Core tile */
    LSI4_GPU_TILE_K_COLS            = 64u,         /* Reduction columns per [16 x 64] swizzled weight tile */
    LSI4_GPU_SUBBLOCK_K16           = 16u,         /* 16-column reduction sub-block for 8-bit Matrix-Core instructions */
    LSI4_GPU_SUBBLOCK_K32           = 32u,         /* 32-column reduction sub-block for dense 4-bit Matrix-Core instructions */
    LSI4_GPU_WEIGHT_SLICE_BYTES     = 256u,        /* Bytes per [16 x 64] weight slice (32 wavefront lanes * 8 bytes) */
    LSI4_GPU_AUX_UNIT_BYTES         = 64u,         /* Byte multiplier for SwizzledTilePlaneHeader.aux_stride_64 */
    LSI4_GPU_RDNA4_ACT_TILE_STRIDE  = 112u,        /* 32-bit words per RDNA 4 Wave32 activation tile record (448 bytes) */
    LSI4_GPU_CDNA_ACT_TILE_STRIDE   = 64u          /* 32-bit words per CDNA Wave64 activation tile record (256 bytes) */
};

/* ============================================================================
 * 2. Canonical Scalar, Sub-Byte & Micro-Scaled Floating-Point Data-Type Codes
 *
 * Matches include/lsi4_runtime.h::Lsi4DtypeCode and engine/src/common/dtypes.rs bit-for-bit.
 * Used by: gpu_amd/include/integer_float_bijections.hpp and all RDNA 4 / CDNA kernels.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuDtypeCode LSI4_GPU_ENUM_U32 {
    LSI4_GPU_DTYPE_AUTO      = 0u,
    LSI4_GPU_DTYPE_F8_E5M2   = 1u,
    LSI4_GPU_DTYPE_F8_E4M3   = 2u,
    LSI4_GPU_DTYPE_BF16      = 3u,
    LSI4_GPU_DTYPE_F16       = 4u,
    LSI4_GPU_DTYPE_F32       = 5u,
    LSI4_GPU_DTYPE_F64       = 6u,
    LSI4_GPU_DTYPE_I8        = 7u,
    LSI4_GPU_DTYPE_U8        = 8u,
    LSI4_GPU_DTYPE_I4_PACKED = 9u,
    LSI4_GPU_DTYPE_NVFP4     = 10u,
    LSI4_GPU_DTYPE_U4_PACKED = 11u,
    LSI4_GPU_DTYPE_NF4       = 12u,
    LSI4_GPU_DTYPE_I32       = 13u,
    LSI4_GPU_DTYPE_I64       = 14u,
    LSI4_GPU_DTYPE_U16       = 15u,
    LSI4_GPU_DTYPE_I16       = 16u,
    LSI4_GPU_DTYPE_U32       = 17u,
    LSI4_GPU_DTYPE_U64       = 18u,
    LSI4_GPU_DTYPE_BOOL      = 19u,
    LSI4_GPU_DTYPE_OTHER     = 20u,
    LSI4_GPU_DTYPE_UE4M3     = 21u,
    LSI4_GPU_DTYPE_E8M0      = 22u
};

/* ============================================================================
 * 3. Orthogonal Transform Codes & Activation Slicer Bitfields
 *
 * Used by: gpu_amd/rdna4/epilogue/activation_integer_slicer.hpp,
 *   gpu_amd/rdna4/funnel/{embed_gather, funnel_pass1_vdot_wmma, funnel_pass2_norm_mark, funnel_pass3_exact}.hpp,
 *   gpu_amd/cdna/activation_integer_slicer.hpp, and gpu_amd/cdna/exact_funnel_and_embed.hpp.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuTransformBits LSI4_GPU_ENUM_U32 {
    LSI4_GPU_TRANSFORM_NONE             = 0u,
    LSI4_GPU_TRANSFORM_WHT64_DYADIC     = 1u,
    LSI4_GPU_TRANSFORM_KRONECKER16_C4X4 = 2u,
    LSI4_GPU_TRANSFORM_LITTLEWOOD_WHT64 = 3u,
    LSI4_GPU_TRANSFORM_KIND_MASK        = 0xFFu,
    LSI4_GPU_ACT_VIEW_IU8               = 1u,
    LSI4_GPU_ACT_VIEW_IU4               = 2u,
    LSI4_GPU_ACT_VIEW_BOTH              = 3u
};

/* ============================================================================
 * 4. Block-64 Plane Encoding Identifiers & Directory Metadata Bitfields
 *
 * Matches engine/src/common/gpu_abi_layout.rs ENC_* constants (0..32, 36, and 63 zero-block sentinel).
 * In block directory word meta (blk_dir[blk64 * 2 + 1]):
 *   - bits [5:0]  = encoding identifier (Lsi4GpuBlockEncoding)
 *   - bits [10:6] = element data-type override (Lsi4GpuDtypeCode, 0 = inherit native_dtype)
 *   - bit  11     = rotated 64-point Walsh-Hadamard domain indicator (1 = rotated, 0 = natural)
 *
 * Used by: decode_v3_block64_lane_f32, decode_embed_block64_lane_f32, lsi4_v3_compressed_gemm_f32,
 *   lsi4_v3_unpack_to_scratch, and lsi4_v3_embed_gather_gpu.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuBlockEncoding LSI4_GPU_ENUM_U32 {
    LSI4_GPU_ENC_RAW_LINEAR         = 0u,
    LSI4_GPU_ENC_MIXED_S4_U4        = 1u,
    LSI4_GPU_ENC_BALANCED_DUAL_S4   = 2u,
    LSI4_GPU_ENC_UNSIGNED_MID_RISER = 3u,
    LSI4_GPU_ENC_ASYM_AFFINE_INT4   = 4u,
    LSI4_GPU_ENC_E2M1_PAIR_SPLIT    = 5u,
    LSI4_GPU_ENC_NF4_LUT_Q16        = 6u,
    LSI4_GPU_ENC_FP8_POS_COMPACT_5B = 7u,
    LSI4_GPU_ENC_FP8_POS_COMPACT_6B = 8u,
    LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ = 9u,
    LSI4_GPU_ENC_SPARSE_2OF4        = 10u,
    LSI4_GPU_ENC_BLOCK_CSR_PATCH    = 11u,
    LSI4_GPU_ENC_BLOCK_TAGS         = 12u,
    LSI4_GPU_ENC_BLOCK_SCALES       = 13u,
    LSI4_GPU_ENC_STATIC_W_SUM       = 14u,
    LSI4_GPU_ENC_SIGN_MASK          = 15u,
    LSI4_GPU_ENC_SIMHASH_20B        = 16u,
    LSI4_GPU_ENC_ROW_ENVELOPE       = 17u,
    LSI4_GPU_ENC_SPLIT3_BF16        = 18u,
    LSI4_GPU_ENC_COMPACT_DELTA_INT8 = 19u,
    LSI4_GPU_ENC_FINE_SLICE_2OF4    = 20u,
    LSI4_GPU_ENC_DIRECT_NVFP4       = 21u,
    LSI4_GPU_ENC_PACKED_INT4        = 22u,
    LSI4_GPU_ENC_PASSTHROUGH        = 23u,
    LSI4_GPU_ENC_H64_SLICE1_INT4    = 24u,
    LSI4_GPU_ENC_INT8_SCALED        = 25u,
    LSI4_GPU_ENC_FP8_CAST           = 26u,
    LSI4_GPU_ENC_BF16_CAST          = 27u,
    LSI4_GPU_ENC_F16_CAST           = 28u,
    LSI4_GPU_ENC_F32_CAST           = 29u,
    LSI4_GPU_ENC_LEGACY_CASCADE_V2_COMPAT = 30u,
    LSI4_GPU_ENC_MULTI_SLICE_INT4   = 31u,
    LSI4_GPU_ENC_SWIZZLED_INT8      = 32u,
    LSI4_GPU_ENC_GPU_EXEC_META      = 36u,
    LSI4_GPU_ENC_ZERO_SENTINEL      = 63u,

    LSI4_GPU_BLK_META_ENC_MASK      = 0x3Fu,
    LSI4_GPU_BLK_META_DTYPE_SHIFT   = 6u,
    LSI4_GPU_BLK_META_DTYPE_MASK    = 0x1Fu,
    LSI4_GPU_BLK_META_H64_BIT       = (1u << 11u)
};

/* ============================================================================
 * 5. Swizzled [16 x 64] Matrix-Core Tile Plane Header, Subformats & Scale Formats
 *
 * Matches engine/src/common/gpu_abi_layout.rs::SwizzledTilePlaneHeader (exact 32 bytes), TILE_SUBFMT_*,
 * and TILE_SCALE_* bit-for-bit.
 *
 * Used by: engine/src/common/gpu_abi_layout.rs, engine/src/codec/swizzled_matrix_tiles.rs,
 *   engine/src/runtime/plan_binder.rs, gpu_amd/rdna4/{gemm,gemv,moe}/ headers,
 *   gpu_amd/cdna/direct_matrix_core_gemm.hpp, gpu_amd/cdna/dyadic_swar_matrix_core_gemm.hpp,
 *   and gpu_amd/cdna/grouped_moe_matrix_core.hpp.
 * Calls: None.
 * ============================================================================ */
typedef struct Lsi4GpuSwizzledTilePlaneHeader {
    lsi4_gpu_u32 magic;         /* +0:  Must equal LSI4_GPU_V3_TILE_PLANE_MAGIC (0x544C3356, "V3LT") */
    lsi4_gpu_u8  subfmt;        /* +4:  Lsi4GpuTileSubformat identifier (1..17, 20..21 persisted on disk) */
    lsi4_gpu_u8  scale_fmt;     /* +5:  Lsi4GpuTileScaleFormat per-row tile scale encoding (0..5) */
    lsi4_gpu_u8  weight_slice_count;  /* +6:  Number of 256-byte Matrix-Core weight slices per [16 x 64] tile */
    lsi4_gpu_u8  aux_stride_64;       /* +7:  Auxiliary selector/sign bytes per tile in 64-byte multiples */
    lsi4_gpu_u32 tile_count;          /* +8:  Number of active [16 x 64] tiles stored in this plane */
    lsi4_gpu_u32 blocks_per_row;      /* +12: Number of 64-column blocks per matrix row (K_in / 64) */
    lsi4_gpu_u32 weight_slice_offset; /* +16: 256-byte-aligned byte offset to the weight-slice array */
    lsi4_gpu_u32 scale_offset;        /* +20: 8-byte-aligned byte offset to the per-tile row-scale array */
    lsi4_gpu_u32 aux_offset;          /* +24: 64-byte-aligned byte offset to the sparse-selector / sign array */
    lsi4_gpu_u32 idx_offset;          /* +28: Byte offset to u32[tile_count] tile indices (0 when dense) */
} Lsi4GpuSwizzledTilePlaneHeader;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4GpuSwizzledTilePlaneHeader) == 32, "Lsi4GpuSwizzledTilePlaneHeader must be 32 bytes");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, magic) == 0, "magic at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, subfmt) == 4, "subfmt at +4");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, scale_fmt) == 5, "scale_fmt at +5");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, weight_slice_count) == 6, "weight_slice_count at +6");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, aux_stride_64) == 7, "aux_stride_64 at +7");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, tile_count) == 8, "tile_count at +8");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, blocks_per_row) == 12, "blocks_per_row at +12");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, weight_slice_offset) == 16, "weight_slice_offset at +16");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, scale_offset) == 20, "scale_offset at +20");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, aux_offset) == 24, "aux_offset at +24");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuSwizzledTilePlaneHeader, idx_offset) == 28, "idx_offset at +28");

enum Lsi4GpuTileSubformat LSI4_GPU_ENUM_U32 {
    LSI4_GPU_TILE_SUBFMT_ZERO                    = 0u,   /* All-zero [16 x 64] tile (0 bytes stored) */
    LSI4_GPU_TILE_SUBFMT_SPARSE_INT4_2OF4        = 1u,   /* 2-of-4 structured sparse 4-bit integer or NVFP4 tile */
    LSI4_GPU_TILE_SUBFMT_DENSE_INT4_WMMA         = 2u,   /* Dense 4-bit signed/unsigned integer tile (16x16x32 iu4) */
    LSI4_GPU_TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE = 3u,/* Even/odd 2-pass dense 4-bit integer tile (16x16x64 iu4) */
    LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4        = 4u,   /* Dense 4-bit coarse slice + 2-of-4 sparse 4-bit fine slice */
    LSI4_GPU_TILE_SUBFMT_SPARSE_INT8_2OF4        = 5u,   /* 2-of-4 structured sparse 8-bit signed integer tile */
    LSI4_GPU_TILE_SUBFMT_DUAL_S4U4_INT8          = 6u,   /* Dual 4-bit (signed high * 16 + unsigned low) 8-bit tile */
    LSI4_GPU_TILE_SUBFMT_DENSE_INT8              = 7u,   /* Dense 8-bit signed integer tile */
    LSI4_GPU_TILE_SUBFMT_NVFP4_E2M1_INT8         = 8u,   /* Packed 4-bit E2M1 float tile unpacked in registers to 2*E2M1 i8 */
    LSI4_GPU_TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4 = 9u,   /* 8-bit signed top byte + 2-of-4 sparse 4-bit fine slice */
    LSI4_GPU_TILE_SUBFMT_HYBRID_12B_INT8_DENSE4  = 10u,  /* 8-bit signed top byte + dense 4-bit unsigned low nibble */
    LSI4_GPU_TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8 = 11u,  /* 8-bit signed top byte + 2-of-4 sparse 8-bit signed fine byte */
    LSI4_GPU_TILE_SUBFMT_DUAL_16B_INT8           = 12u,  /* 16-bit integer split into signed high byte + unsigned low byte */
    LSI4_GPU_TILE_SUBFMT_SPLIT3_24B_INT8         = 13u,  /* 24-bit integer split into 3 byte limbs (signed + 2 unsigned) */
    LSI4_GPU_TILE_SUBFMT_ASYM_AFFINE_INT4        = 14u,  /* Asymmetric affine 4-bit tile with per-row F32 scale and zero-point */
    LSI4_GPU_TILE_SUBFMT_SPLIT4_28B_INT8_INT4    = 15u,  /* 28-bit F32 tile split into 3 byte limbs + 1 unsigned 4-bit nibble */
    LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8    = 16u,  /* Dyadic exponent-delta compressed float tile (6 slices = BF16) */
    LSI4_GPU_TILE_SUBFMT_SPLIT4_32B_INT8         = 17u,  /* 32-bit exact integer split into 4 byte limbs */
    LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14   = 18u,  /* Runtime internal dispatch code for subfmt 16 with weight_slice_count == 14 (F32) */
    LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7    = 19u,  /* Runtime internal dispatch code for subfmt 16 with weight_slice_count == 7 (F16) */
    LSI4_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4 = 20u, /* Direct-load 8-octave BF16 / 5-octave FP16 tile (signed INT8 + dense unsigned INT4 + 2-of-4 sparse unsigned INT4, zero bit-unpacking) */
    LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4  = 21u,  /* Byte-aligned 1,552-byte BF16 memory-saver tile (packed sign+mantissa byte + 4-bit exponent-delta shift nibble) */
    LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT         = 22u,  /* BF16 8-octave 11 b/w (sign_mant8 + delta_exp_lo2 + delta_exp_hi1 + EXP8_16) -> 2x iu8 WMMA */
    LSI4_GPU_TILE_SUBFMT_FP16_8OCT_14BIT         = 23u,  /* FP16 8-octave 14 b/w (sign_mant_hi8 + nib4 + delta_exp_hi2 + EXP8_16) -> 2x iu8 + iu4 WMMA */
    LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT         = 24u,  /* FP32 8-octave 27 b/w (sign_mant_hi8 + mant_mid8 + mant_lo8 + delta_exp_lo2 + delta_exp_hi1 + EXP8_16) -> 4x iu8 WMMA */
    LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT           = 25u,  /* FP8 E4M3 8-octave 7 b/w (sign_mant4 + delta_exp_lo2 + delta_exp_hi1 + EXP8_16) -> iu8 + iu4 WMMA */
    LSI4_GPU_TILE_SUBFMT_BF16_SPLIT15_6P6        = 26u,  /* Separated-mantissa BF16 15-octave 8+4 b/w (Plane-A: shift4 + (sign,mant[6:4]) 1,024B; Plane-B: mant[3:0] 512B; EXP8_16 16B = 1,552B) */
    LSI4_GPU_TILE_SUBFMT_BF16_SPLIT8_6P5         = 27u,  /* Separated-mantissa BF16 8-octave 6+5 b/w (Plane-A: (sign,delta_exp3) + mant[6:5] 768B; Plane-B: mant[4:0] 640B; EXP8_16 16B = 1,424B) */
    LSI4_GPU_TILE_SUBFMT_BF16_TAPERED10          = 28u,  /* Compact outcome-exact post-lift tapered 10-bit BF16 (c9_lo8 1,024B + [sign,c9_hi1] 256B + EXP8_16 16B = 1,296B) */
    LSI4_GPU_TILE_SUBFMT_BF16_TAPERED9           = 29u,  /* Compact outcome-exact post-lift tapered 9-bit BF16 (c8 1,024B + sign 128B + EXP8_16 16B = 1,168B) */
    LSI4_GPU_TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT = 30u, /* Separated-mantissa shifted 2-bit octave + tiered Plane-B exact BF16 (weight_slice_count=5 [sign_mant_hi4 512B | c2 256B | mant_lo4 512B] + var aux_region [tile_off + octad hdrs + s1/s2/s3] + EXP8_16 16B; ~1,413B/tile, 100% 2^16 bit-exact) */
    /* 31u retired (legacy subfmt 31 removed; superseded by BF16_TWO_PLANE_4BIT = 32u) */
    LSI4_GPU_TILE_SUBFMT_BF16_TWO_PLANE_4BIT     = 32u,  /* Universal Vulkan 1.3+ pure-integer BF16 two-plane 4-bit tile (1,424B = 356 x u32: eTop[4] + plane_a_u8[256] + bit-planar mant_lo3[3 x 32] + 64K-chunked Row-CSR; 0 OpTypeFloat, 100% 2^16 bit-exact) */
    LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64        = 0xFFu /* Tile-directory sentinel routing to block-64 fallback decoder */
};

enum Lsi4GpuTileScaleFormat LSI4_GPU_ENUM_U32 {
    LSI4_GPU_TILE_SCALE_NONE          = 0u, /* 0 bytes/tile: implicit unit scale 1.0f */
    LSI4_GPU_TILE_SCALE_BF16_16       = 1u, /* 32 bytes/tile: 16 per-row BF16 scales */
    LSI4_GPU_TILE_SCALE_F32_16        = 2u, /* 64 bytes/tile: 16 per-row FP32 scales */
    LSI4_GPU_TILE_SCALE_BF16_PAIR_16  = 3u, /* 64 bytes/tile: 16 coarse BF16 scales + 16 fine BF16 scales */
    LSI4_GPU_TILE_SCALE_F32_AFFINE_16 = 4u, /* 128 bytes/tile: 16 per-row FP32 scales + 16 per-row FP32 zero-points */
    LSI4_GPU_TILE_SCALE_EXP8_16       = 5u  /* 16 bytes/tile: 16 per-row raw E8M0 biased exponent bytes e_top[r] (0 encodes exact zero row scale 0.0f) */
};

/*
 * Lsi4GpuRuntimePrecisionTier — Input/activation-dtype-matched integer Matrix-Core precision tier
 * selected from (weight_dtype, activation_dtype) so W8A8, W4A16 (NVFP4 + BF16, GPTQ/AWQ + BF16/FP16),
 * BF16, FP16, and FP32 layers size activation slicing and integer accumulation without 128/256-bit overkill.
 *
 * Used by: engine/src/common/gpu_abi_layout.rs::RuntimeIntPrecisionTier, engine/src/runtime/plan_binder.rs,
 *   and gpu_amd/{rdna4,cdna}/ activation slicers and Matrix-Core epilogues.
 * Calls: None.
 */
enum Lsi4GpuRuntimePrecisionTier LSI4_GPU_ENUM_U32 {
    LSI4_GPU_PREC_W8A8_I32_I64      = 0u, /* W8A8 (INT8/FP8 weights + INT8/FP8 activations): direct i8 slicing + i32/i64 accumulation */
    LSI4_GPU_PREC_BFP16_STICKY_I64  = 1u, /* BF16, FP16, W4A16 NVFP4+BF16, GPTQ/AWQ+BF16/FP16: 16-bit BFP16 (2-limb) slicing + 64-bit sticky i64 accumulator */
    LSI4_GPU_PREC_BFP24_STICKY_I128 = 2u  /* FP32 (and FP64) weights: 24-bit BFP24 (3-limb) slicing + 64/128-bit (2 x u64) sticky superaccumulator (zero 256-bit math) */
};

/* ============================================================================
 * 6. Companion Tensor Scale Modes (comp_cfg0 bits [23:16])
 *
 * Used by: apply_companion_scale_zp_v3, gpu_amd/rdna4/gemm/gemm_direct_int_mc.hpp,
 *   gpu_amd/rdna4/gemv/gemv_prequant_vdot.hpp, gpu_amd/rdna4/moe/{moe_int_mc, moe_dyadic_strict_fallback}.hpp,
 *   gpu_amd/cdna/direct_matrix_core_gemm.hpp, gpu_amd/cdna/grouped_moe_matrix_core.hpp, and
 *   engine/src/runtime/pointer_and_aux.rs.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuCompanionScaleMode LSI4_GPU_ENUM_U32 {
    LSI4_GPU_COMP_SCALE_NONE           = 0u,  /* No companion scale lookup */
    LSI4_GPU_COMP_SCALE_PER_ROW        = 2u,  /* Per-output-row scale [M_out] */
    LSI4_GPU_COMP_SCALE_PER_BLK16      = 3u,  /* Per-16-element micro-block scale [M_out, K_in / 16] */
    LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4 = 4u,  /* Legacy per-16-element micro-block alias */
    LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5 = 5u,  /* Legacy per-16-element micro-block alias */
    LSI4_GPU_COMP_SCALE_BLOCK2D_INV    = 8u,  /* 2D block scale [(row / block_n) * scale_cols + (col / block_k)] */
    LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ   = 9u,  /* Row-major group scale [row * scale_cols + group_col] */
    LSI4_GPU_COMP_SCALE_GROUP_KMAJ     = 10u  /* Column-major GPTQ group scale [group_col * M_out + row] */
};

/* ============================================================================
 * 7. Matrix-Core Execution Plan Word Layout (mc_plan_u32 / mc_words)
 *
 * Header consists of 32 u32 words (128 bytes) followed by bucket_count * 8 u32 bucket records.
 * Matches engine/src/common/gpu_abi_layout.rs (MC_WORD_*, MC_BUCKET_WORD_*) and
 * engine/src/runtime/plan_binder.rs bit-for-bit.
 *
 * Used by: gpu_amd/rdna4/{gemm,gemv,moe,funnel,epilogue}/ headers,
 *   gpu_amd/cdna/{direct_matrix_core_gemm, dyadic_swar_matrix_core_gemm, grouped_moe_matrix_core,
 *   exact_funnel_and_embed}.hpp, and gpu_amd/include/splitk_epilogue_common.hpp.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuMcPlanWords LSI4_GPU_ENUM_U32 {
    LSI4_MC_WORD_TILE_DIR_PTR_LO        = 0u,  /* [0..1]: 64-bit pointer to tile_dir_u32[tile_id * 2 + {0,1}] */
    LSI4_MC_WORD_SCALE_PTR_LO           = 2u,  /* [2..3]: 64-bit pointer to companion weight_scale buffer */
    LSI4_MC_WORD_QZEROS_PTR_LO          = 4u,  /* [4..5]: 64-bit pointer to companion qzeros buffer */
    LSI4_MC_WORD_G_IDX_PTR_LO           = 6u,  /* [6..7]: 64-bit pointer to companion g_idx buffer */
    LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO = 8u,  /* [8..9]: 64-bit pointer to natural-domain CSR row_offsets */
    LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO = 10u, /* [10..11]: 64-bit pointer to natural-domain CSR col_k_indices */
    LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO    = 12u, /* [12..13]: 64-bit pointer to natural-domain CSR vals_f32 */
    LSI4_MC_WORD_H64_CSR_ROW_OFF_PTR_LO = 14u, /* [14..15]: 64-bit pointer to rotated H_64 CSR row_offsets */
    LSI4_MC_WORD_H64_CSR_COL_IDX_PTR_LO = 16u, /* [16..17]: 64-bit pointer to rotated H_64 CSR col_k_indices */
    LSI4_MC_WORD_H64_CSR_VALS_PTR_LO    = 18u, /* [18..19]: 64-bit pointer to rotated H_64 CSR vals_f32 */
    LSI4_MC_WORD_MASTER_LUT_PTR_LO      = 20u, /* [20..21]: 64-bit pointer to 16-KB static Infinity-Cache master LUT */
    LSI4_MC_WORD_PLANES_BYTE_LEN        = 22u, /* [22]: Byte length of planes_u32 */
    LSI4_MC_WORD_COMPANION_DTYPE_CFG    = 23u, /* [23]: scale_dtype | (zero_dtype<<8) | (scale_mode<<16) | (gptq_p1<<24) */
    LSI4_MC_WORD_GROUP_SIZE_PACKED      = 24u, /* [24]: group_size_k | (block_size_n << 16) */
    LSI4_MC_WORD_SCALE_COLS             = 25u, /* [25]: Companion scale_cols stride */
    LSI4_MC_WORD_STATIC_FLAGS           = 26u, /* [26]: Bitwise OR of Lsi4GpuMcStaticFlags */
    LSI4_MC_WORD_BUCKET_COUNT           = 27u, /* [27]: Number of 8-word swizzled-tile bucket descriptors */
    LSI4_MC_WORD_NATIVE_DTYPE           = 28u, /* [28]: Lsi4GpuDtypeCode native tensor data type */
    LSI4_MC_WORD_ACT_PRECISION_CFG      = 29u, /* [29]: detected_act_dtype | (Lsi4GpuRuntimePrecisionTier << 8) */
    LSI4_MC_HEADER_WORDS                = 32u, /* Total header u32 words before bucket descriptors */
    LSI4_MC_BUCKET_WORDS                = 8u,  /* u32 words per swizzled-tile bucket descriptor */

    LSI4_MC_BUCKET_PLANE_OFF            = 0u,  /* Bucket +0: Plane base byte offset in planes_u32 */
    LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF = 1u,  /* Bucket +1: Relative byte offset to weight-slice region */
    LSI4_MC_BUCKET_SCALE_REL_OFF        = 2u,  /* Bucket +2: Relative byte offset to scale_region */
    LSI4_MC_BUCKET_AUX_REL_OFF          = 3u,  /* Bucket +3: Relative byte offset to aux_region */
    LSI4_MC_BUCKET_TILE_FORMAT_CFG      = 4u,  /* Bucket +4: subfmt | (scale_fmt<<8) | (weight_slice_count<<16) | (aux_stride_64<<24) */
    LSI4_MC_BUCKET_ELEM_BASIS_CFG       = 5u,  /* Bucket +5: elem_dtype | (is_h64 << 8) */
    LSI4_MC_BUCKET_TILE_COUNT           = 6u,  /* Bucket +6: Active tile count in this plane */
    LSI4_MC_BUCKET_RESERVED             = 7u   /* Bucket +7: Reserved zero padding word */
};

enum Lsi4GpuMcStaticFlags LSI4_GPU_ENUM_U32 {
    LSI4_MC_STATIC_HAS_COMPANION        = (1u << 0u), /* Companion scale / qzeros / g_idx active */
    LSI4_MC_STATIC_HAS_NAT_CSR          = (1u << 1u), /* Natural-domain Compressed Sparse Row outliers active */
    LSI4_MC_STATIC_HAS_H64_CSR          = (1u << 2u), /* Rotated H_64 Compressed Sparse Row outliers active */
    LSI4_MC_STATIC_RAW_MODE             = (1u << 3u), /* Unswizzled raw passthrough weight buffer */
    LSI4_MC_STATIC_GPTQ_K_MAJOR         = (1u << 4u), /* Packed 4-bit GPTQ weights stored K-major [K/8, M] */
    LSI4_MC_STATIC_COMP_K16             = (1u << 5u), /* Companion micro-block scales vary every 16 columns */
    LSI4_MC_STATIC_GIDX_PER_G16         = (1u << 6u), /* Companion g_idx pre-compressed to one entry per 16 columns */
    LSI4_MC_STATIC_NONTEMPORAL_WEIGHTS  = (1u << 7u)  /* Stream compressed weights non-temporally past L1/IC */
};

/* ============================================================================
 * 8. General V3 Tensor Plan Descriptor Word Layout (plan_desc_u32[0..37])
 *
 * Exact 38-word (152-byte) descriptor uploaded once per V3HipPlan in engine/src/runtime/plan_binder.rs.
 *
 * Used by: apply_companion_scale_zp_v3, lsi4_v3_compressed_gemm_f32, lsi4_v3_unpack_to_scratch,
 *   gpu_amd/rdna4/funnel/{embed_gather, funnel_pass1_vdot_wmma, funnel_pass3_exact}.hpp,
 *   and their CDNA counterparts.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuV3PlanDescWords LSI4_GPU_ENUM_U32 {
    LSI4_V3_DESC_BLK_DIR_A_PTR_LO     = 0u,  /* [0..1]: 64-bit pointer to Plane-A block-64 directory */
    LSI4_V3_DESC_BLK_DIR_B_PTR_LO     = 2u,  /* [2..3]: 64-bit pointer to Plane-B block-64 directory */
    LSI4_V3_DESC_SIGN_MASK_PTR_LO     = 4u,  /* [4..5]: 64-bit pointer to explicit Rademacher sign-mask words */
    LSI4_V3_DESC_SCALE_PTR_LO         = 6u,  /* [6..7]: 64-bit pointer to companion weight_scale buffer */
    LSI4_V3_DESC_QZEROS_PTR_LO        = 8u,  /* [8..9]: 64-bit pointer to companion qzeros buffer */
    LSI4_V3_DESC_G_IDX_PTR_LO         = 10u, /* [10..11]: 64-bit pointer to companion g_idx buffer */
    LSI4_V3_DESC_PLANES_BYTE_LEN      = 12u, /* [12]: Total byte length of planes_u32 */
    LSI4_V3_DESC_UNI_A_OFF            = 13u, /* [13]: Uniform Plane-A base byte offset (when directory is null) */
    LSI4_V3_DESC_UNI_A_META           = 14u, /* [14]: Uniform Plane-A block metadata word */
    LSI4_V3_DESC_UNI_A_STRIDE         = 15u, /* [15]: Uniform Plane-A byte stride per 64-element block */
    LSI4_V3_DESC_UNI_B_OFF            = 16u, /* [16]: Uniform Plane-B base byte offset */
    LSI4_V3_DESC_UNI_B_META           = 17u, /* [17]: Uniform Plane-B block metadata word */
    LSI4_V3_DESC_UNI_B_STRIDE         = 18u, /* [18]: Uniform Plane-B byte stride per 64-element block */
    LSI4_V3_DESC_COMPANION_DTYPE_CFG  = 19u, /* [19]: Packed companion dtype/mode word */
    LSI4_V3_DESC_GROUP_SIZE_PACKED    = 20u, /* [20]: Packed companion group_size_k | (block_size_n << 16) */
    LSI4_V3_DESC_SCALE_COLS           = 21u, /* [21]: Companion scale_cols stride */
    LSI4_V3_DESC_STATIC_FLAGS         = 22u, /* [22]: bit0=has_plane_b, bit1=has_companion, bit3=any_h64 */
    LSI4_V3_DESC_CSR_FLAG             = 23u, /* [23]: Nonzero when tensor-level natural CSR patch table is present */
    LSI4_V3_DESC_CSR_ROW_OFF_PTR_LO   = 24u, /* [24..25]: 64-bit pointer to tensor CSR row_offsets */
    LSI4_V3_DESC_CSR_COL_IDX_PTR_LO   = 26u, /* [26..27]: 64-bit pointer to tensor CSR col_k_indices */
    LSI4_V3_DESC_CSR_VALS_PTR_LO      = 28u, /* [28..29]: 64-bit pointer to tensor CSR vals_f32 */
    LSI4_V3_DESC_MC_PLAN_PTR_LO       = 30u, /* [30..31]: 64-bit pointer to Lsi4GpuMcPlanWords buffer */
    LSI4_V3_DESC_SIGN_SEED_LO         = 32u, /* [32..33]: 64-bit deterministic Rademacher SplitMix64 sign seed */
    LSI4_V3_DESC_PLANE_B_PTR_LO       = 34u, /* [34..35]: 64-bit optional mapped/VRAM Plane-B pointer override (0 = same buffer as Plane-A) */
    LSI4_V3_DESC_PLANE_B_BYTE_LEN     = 36u, /* [36]: Byte length of Plane-B override buffer */
    LSI4_V3_DESC_PLANE_B_BASE_OFF     = 37u, /* [37]: Original container byte offset subtracted when indexing Plane-B override */
    LSI4_V3_DESC_TOTAL_WORDS          = 38u  /* Total u32 words in V3HipPlan::plan_desc_buf */
};

/* ============================================================================
 * 9. Sliced Activation Tile Record Offsets & Kernel Call-Flag Bitmasks
 *
 * Used by: pack_act_tile_record_rdna4, pack_act_tile_record_cdna, and Matrix-Core GEMM kernels.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuActTileLayout LSI4_GPU_ENUM_U32 {
    /* RDNA 4 Wave32 112-word (448-byte) activation tile record offsets */
    LSI4_RDNA4_ACT_IU8_B2_OFF   = 0u,   /* [0..15]:  Signed top byte b2 of 24-bit integer activations */
    LSI4_RDNA4_ACT_IU8_B1_OFF   = 16u,  /* [16..31]: Unsigned middle byte b1 */
    LSI4_RDNA4_ACT_IU8_B0_OFF   = 32u,  /* [32..47]: Unsigned low byte b0 */
    LSI4_RDNA4_ACT_IU4_N5_OFF   = 48u,  /* [48..55]: Signed top nibble n5 of 24-bit integer activations */
    LSI4_RDNA4_ACT_IU4_N4_OFF   = 56u,  /* [56..63]: Unsigned nibble n4 */
    LSI4_RDNA4_ACT_IU4_N3_OFF   = 64u,  /* [64..71]: Unsigned nibble n3 */
    LSI4_RDNA4_ACT_IU4_N2_OFF   = 72u,  /* [72..79]: Unsigned nibble n2 */
    LSI4_RDNA4_ACT_IU4_N1_OFF   = 80u,  /* [80..87]: Unsigned nibble n1 */
    LSI4_RDNA4_ACT_IU4_N0_OFF   = 88u,  /* [88..95]: Unsigned least-significant nibble n0 */
    LSI4_RDNA4_ACT_SCALE_X24_WORD     = 96u,  /* [96]:     F32 24-bit block scale s_x24 (K=64 anchor) */
    LSI4_RDNA4_ACT_SCALE_X16_WORD     = 97u,  /* [97]:     F32 16-bit block scale s_x16 = 256 * s_x24 */
    LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD  = 98u,  /* [98]:     Maximum absolute activation IEEE-754 bits in block */
    LSI4_RDNA4_ACT_FLAGS_WORD         = 99u,  /* [99]:     bit0=any_n10, bit1=any_n2, bit2=nonfinite, bits[11:8]=b0_nz[0..3] */
    LSI4_RDNA4_ACT_SUM16_OFF          = 100u, /* [100..103]: Per-16-element activation sums sum_x16[0..3] */
    LSI4_RDNA4_ACT_GROUP_SCALE_X24_OFF = 104u, /* [104..107]: Per-16-element sub-block s_x24[0..3] */
    LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF = 108u, /* [108..111]: Per-16-element sub-block s_x16[0..3] */

    /* CDNA Wave64 64-word (256-byte) activation tile record offsets */
    LSI4_CDNA_ACT_IU8_B2_OFF          = 0u,   /* [0..15]:  Signed top byte b2 */
    LSI4_CDNA_ACT_IU8_B1_OFF          = 16u,  /* [16..31]: Unsigned middle byte b1 */
    LSI4_CDNA_ACT_IU8_B0_OFF          = 32u,  /* [32..47]: Unsigned low byte b0 */
    LSI4_CDNA_ACT_SCALE_X24_WORD      = 48u,  /* [48]:     F32 24-bit block scale s_x24 */
    LSI4_CDNA_ACT_SCALE_X16_WORD      = 49u,  /* [49]:     F32 16-bit block scale s_x16 */
    LSI4_CDNA_ACT_MAX_ABS_BITS_WORD   = 50u,  /* [50]:     Maximum absolute activation IEEE-754 bits */
    LSI4_CDNA_ACT_FLAGS_WORD    = 51u,  /* [51]:     bit0=any_b0, bit2=nonfinite */
    LSI4_CDNA_ACT_SUM16_OFF     = 52u   /* [52..55]: Per-16-element activation sums sum_x16[0..3] */
};

enum Lsi4GpuMcCallFlags LSI4_GPU_ENUM_U32 {
    LSI4_MC_CALL_ACCUMULATE            = (1u << 0u), /* Add onto existing output buffer instead of overwriting */
    LSI4_MC_CALL_WRITE_ROWMAJOR_TYPED  = (1u << 1u), /* Write final [N_tokens, M_out] typed BF16/F16/F32 output + bias */
    LSI4_MC_CALL_INLINE_CSR            = (1u << 2u), /* Apply natural and rotated H_64 CSR outlier strips before rounding */
    LSI4_MC_CALL_FAST_F32_ACCUM        = (1u << 3u), /* Select fast IEEE-754 FP32 accumulation instead of strict StickyAccI64 */
    LSI4_MC_CALL_WRITE_SPLITK_PART     = (1u << 4u), /* Write unscaled sticky Split-K partial record instead of final output */
    LSI4_MC_CALL_SPLITK_U128           = (1u << 5u), /* Select 32-byte StickySplitKPartU128 slots instead of 16-byte StickySplitKPartI64 */
    LSI4_MC_CALL_NONTEMPORAL_WEIGHTS   = (1u << 6u), /* Use non-temporal weight loads when total weight bytes > 64 MiB */
    LSI4_MC_CALL_TORCH_STAGE_RNE       = (1u << 7u), /* Enable OlmoeForCausalLM cyclic StaggerU + pre-WMMA BF16 CSR patch */
    LSI4_MC_CALL_FAM_DIRECT            = (1u << 8u), /* Matrix-Core dispatch family: direct 8/12/16-bit integer tiles */
    LSI4_MC_CALL_FAM_SPARSE            = (1u << 9u), /* Matrix-Core dispatch family: 4-bit 2:4 sparse / dense tiles */
    LSI4_MC_CALL_FAM_SPARSE_INT8       = (1u << 10u),/* Matrix-Core dispatch family: 8-bit sparse / NVFP4 / hybrid tiles */
    LSI4_MC_CALL_FAM_DYADIC            = (1u << 11u),/* Matrix-Core dispatch family: BF16 / FP16 / FP8 dyadic tiles */
    LSI4_MC_CALL_FAM_DIRECT_FP32       = (1u << 12u),/* Matrix-Core dispatch family: FP32 24/28/32-bit direct split tiles */
    LSI4_MC_CALL_FAM_DYADIC_FP32       = (1u << 13u),/* Matrix-Core dispatch family: FP32 dyadic tiles */
    LSI4_MC_CALL_FAM_SUB64_COMP        = (1u << 14u),/* Matrix-Core dispatch family: dense sub-64 companion-scaled tiles */
    LSI4_MC_CALL_FAM_SUB64_CSP         = (1u << 15u),/* Matrix-Core dispatch family: sparse sub-64 companion-scaled tiles */
    LSI4_MC_CALL_FAM_MASK              = 0xFF00u,    /* Mask isolating Matrix-Core dispatch family bits [15:8] */
    LSI4_MC_CALL_SPLITK_SHIFT          = 16u,        /* Bits [29:16] encode Split-K partition factor (or N=1 pad128 when TORCH_STAGE_RNE & sk_ws==null) */
    LSI4_MC_CALL_PLANE_A_DRAFT         = (1u << 30u) /* Read Plane-A only (0 aux_region loads) for fast self-speculative BF16 draft step */
#if defined(__cplusplus)
    , LSI4_MC_CALL_RAW_MODE            = (1u << 31u) /* Host dispatch marker selecting raw Matrix-Core kernel */
#endif
};
#if !defined(__cplusplus)
#define LSI4_MC_CALL_RAW_MODE 0x80000000u
#endif

/* ============================================================================
 * 9B. Canonical 16-KB Infinity-Cache -> LDS Master LUT & MoE Stage-RNE Flag
 *
 * Used by: HipBackend::master_lut_buf (engine/src/common/gpu_abi_layout.rs) and
 *   gpu_amd/rdna4/gemv/{gemv_float_strict_fallback, gemv_prequant_vdot}.hpp.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuMasterLutLayout LSI4_GPU_ENUM_U32 {
    LSI4_LUT_OFF_BF16_DELTA_EXP4_U32  = 0u,     /* [0..8192):     2048 x u32 unsigned BF16 subfmt 16/21/22 mag LUT */
    LSI4_LUT_OFF_FP16_HI_U32          = 8192u,  /* [8192..14336): 1536 x u32 unsigned FP16 subfmt 19/23 high-7b mag */
    LSI4_LUT_OFF_FP16_LO_U32          = 14336u, /* [14336..14720):  96 x u32 unsigned FP16 low-3b mag shift */
    LSI4_LUT_OFF_FP8_RAW_I32          = 14720u, /* [14720..15744): 256 x i32 raw FP8 E4M3 -> z * 2^-9 LUT */
    LSI4_LUT_OFF_FP8_DELTA_EXP3_I32   = 15744u, /* [15744..16256): 128 x i32 subfmt 25 (delta_exp3<<4)|sign_mant4 -> signed mag LUT */
    LSI4_LUT_OFF_NVFP4_E2M1_I32       = 16256u, /* [16256..16320):  16 x i32 E2M1 nib -> 2*val LUT */
    LSI4_MASTER_LUT_TOTAL_BYTES       = 16384u, /* Total static Infinity-Cache master LUT allocation (16 KB) */
    LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE = (1u << 8u),  /* Match PyTorch per-stage BF16/F16 RNE across gate/up/SiLU/combine */
    LSI4_MOE_DTYPE_FLAG_TORCH_N1        = (1u << 10u), /* MoE inter_dtype flag: single-token N=1 MT128 cyclic StaggerU */
    LSI4_MOE_DOWN_TORCH_STAGE_RNE       = (1u << 6u),  /* MoE down_flags bit 6: cyclic StaggerU + pre-WMMA BF16 CSR patch */
    LSI4_MOE_DOWN_TORCH_N1              = (1u << 7u)   /* MoE down_flags bit 7: single-token N=1 MT128 cyclic StaggerU */
};

/* ============================================================================
 * 9C. Single-Token (N = 1) ExactFunnel Self-Resetting Workspace & LPB7 Plane-B Contract
 *
 * Defines the workgroup geometry, self-resetting atomic arrival workspace bounds (0 hipMemsetAsync,
 * HIP-Graph replay safe), and compact row-indexed LPB7 residual Plane-B header shared across
 * multi-workgroup Pass-2 (lsi4_exact_funnel_norm_max_mark_n1_f32, lsi4_exact_funnel_mark_surv_n1_f32)
 * and coalesced K-parallel pure-integer Pass-3 (lsi4_rdna4_funnel_subfmt7_p3_n1_mc for BF16/FP16,
 * lsi4_rdna4_funnel_subfmt7_p3_n1_fp32_mc for FP32, and N > 1 lsi4_rdna4_funnel_subfmt7_p3_{,fp32_}mc).
 *
 * What this layout guarantees:
 *   1. Pass-2 launches G = min(ceil(M / 1024), 64) 256-thread workgroups: wg_partials holds G u32
 *      per-workgroup ordered lower-bound maxima (64 u32 words = 256 bytes max), and wg_done_counter[0]
 *      is a single zero-initialized u32 word whose final arriving workgroup (prev + 1 == G with
 *      ACQ_REL device ordering) writes out_x_norm[0], out_max_lb[0], resets n_surv_out[0] = 0, and
 *      resets wg_done_counter[0] = 0 (RELEASE) prior to Pass-2B Wave32 ballot compaction.
 *   2. LPB7 Plane-B sits at the physical tail of the V3 payload after Plane-A, RowEnvelope, W_SUM,
 *      and PLANE_ID_GPU_EXEC_META so all VRAM-resident planes remain contiguous at [0 .. pb_plane_off)
 *      with zero load-time device-to-host Plane-A downloads. Within LPB7:
 *        - [0 .. 16): Lsi4FunnelLpb7Header ("LPB7" = 0x3742504C, m_rows_u32, blks_per_row_u32, 0)
 *        - [16 .. 16 + 4 * (m_rows + 1)): u32 row_offs[m_rows + 1] byte offsets relative to LPB7[0]
 *        - [16 + 4 * (m_rows + 1) .. + align4(m_rows * blks_per_row)): u8 blk_len_m1 = (bit_bytes - 1)
 *          for each 64-element block (8 <= bit_bytes <= 256 across BF16, FP16, and FP32 -> 7..255 in u8)
 *        - [row_offs[0] .. row_offs[m_rows]): contiguous per-row byte-aligned residual bitstreams.
 *
 * Used by: engine/src/common/gpu_abi_layout.rs, engine/src/codec/exact_funnel_planes.rs,
 *   engine/src/backends/hip/{driver_ffi, stream_workspace, kernel_launchers}.rs,
 *   engine/src/runtime/funnel_executor.rs, and
 *   gpu_amd/rdna4/funnel/{funnel_pass2_norm_mark, funnel_pass3_exact}.hpp.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuExactFunnelAbi LSI4_GPU_ENUM_U32 {
    LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC = 0x3742504Cu, /* Little-endian ASCII "LPB7" compact Plane-B header magic */
    LSI4_FUNNEL_PLANE_B_HEADER_BYTES   = 16u,         /* Exact byte length of Lsi4FunnelPlaneBHeader */
    LSI4_FUNNEL_PASS2_N1_WG_THREADS    = 256u,        /* 8 Wave32 wavefronts per ExactFunnel Pass-2 / Pass-3 workgroup */
    LSI4_FUNNEL_PASS2_N1_ROWS_PER_WG   = 1024u,       /* Vocabulary rows per workgroup pass (256 threads * u32x4) */
    LSI4_FUNNEL_PASS2_N1_MAX_WGS       = 64u,         /* Maximum grid.x workgroups G = min(ceil(M / 1024), 64) */
    LSI4_FUNNEL_PASS3_N1_MAX_GRID_Y    = 512u,        /* Maximum grid.y persistent survivor-row workgroups at N = 1 */
    LSI4_FUNNEL_CALL_INCLUDE_PLANE_B   = (1u << 1u),  /* Pass-3 call_flags bit 1: replay Plane-B residual bits */
    LSI4_FUNNEL_CALL_FILTER_ROW_RANGE  = (1u << 2u)   /* Pass-3 call_flags bit 2: filter surv_indices to [row_offset, +M) */
};

typedef struct Lsi4FunnelPlaneBHeader {
    lsi4_gpu_u32 magic_u32;          /* +0:  Must equal LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC (0x3742504C, "LPB7") */
    lsi4_gpu_u32 m_rows_u32;         /* +4:  Logical vocabulary rows encoded in this Plane-B slice */
    lsi4_gpu_u32 blocks_per_row_u32; /* +8:  Number of 64-column blocks per row (ceil(K_in / 64)) */
    lsi4_gpu_u32 reserved_u32;       /* +12: Reserved zero alignment word */
} Lsi4FunnelPlaneBHeader;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4FunnelPlaneBHeader) == 16, "Lsi4FunnelPlaneBHeader must be 16 bytes");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4FunnelPlaneBHeader, magic_u32) == 0, "magic_u32 at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4FunnelPlaneBHeader, m_rows_u32) == 4, "m_rows_u32 at +4");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4FunnelPlaneBHeader, blocks_per_row_u32) == 8, "blocks_per_row_u32 at +8");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4FunnelPlaneBHeader, reserved_u32) == 12, "reserved_u32 at +12");

/* ============================================================================
 * 10. Offline 256-Byte GPU Execution Metadata Plane (PLANE_ID_GPU_EXEC_META)
 *
 * Pre-built during offline quantization at a 256-byte-aligned offset inside <prefix>.lsi4_planes
 * so model load time binds tile/block directories, 1-byte e_max[16] exponents, exact integer
 * (sig24_u32, exp2_i16) post-scales, upward-rounded (next_up) scale-folded lm_head row_err[row]
 * bounds, and 32-lane 4-byte dyadic integer inline outlier strips directly in place without
 * first-forward full-tensor D2H downloads, hipMalloc storms, or F64 GPU CSR tables.
 *
 * Used by: engine/src/common/gpu_abi_layout.rs, engine/src/codec/gpu_execution_metadata.rs,
 *   engine/src/runtime/plan_binder.rs, and gpu_amd/{include,rdna4,cdna}/ headers.
 * Calls: None.
 * ============================================================================ */
enum Lsi4GpuExecMetaConstants LSI4_GPU_ENUM_U32 {
    LSI4_PLANE_ID_GPU_EXEC_META            = 0x8Bu, /* V3PlaneEntry.tier_id for offline GPU execution metadata */
    LSI4_GPU_EXEC_META_VERSION             = 1u,    /* Wire version stored in Lsi4GpuExecMeta::version_u16 */
    LSI4_GPU_EXEC_META_HEADER_BYTES        = 256u,  /* Exact byte size of Lsi4GpuExecMeta header */
    LSI4_GPU_EXEC_META_ALIGN_BYTES         = 256u,  /* Required payload alignment of PLANE_ID_GPU_EXEC_META */
    LSI4_DYADIC_OUTLIER_STRIP_LANES        = 32u,   /* Lanes per Wave32 4-byte dyadic integer outlier strip */
    LSI4_DYADIC_OUTLIER_STRIP_BYTES        = 128u,  /* Bytes per 32-lane 4-byte dyadic integer outlier strip */

    LSI4_POST_SCALE_FLAG_ZERO              = (1u << 0u), /* Scale is exact 0.0 */
    LSI4_POST_SCALE_FLAG_NEGATIVE          = (1u << 1u), /* Scale sign is negative */
    LSI4_POST_SCALE_FLAG_POW2              = (1u << 2u), /* Scale magnitude is an exact power of 2 (sig24 == 1<<23) */
    LSI4_POST_SCALE_RT_FLAG_INF            = (1u << 8u), /* Runtime post-scale flags_u16 bit 8: scale is IEEE-754 +-Inf */
    LSI4_POST_SCALE_RT_FLAG_NAN            = (1u << 9u), /* Runtime post-scale flags_u16 bit 9: scale is IEEE-754 NaN */

    LSI4_EXEC_META_FLAG_HAS_MC_BUCKETS     = (1u << 0u),
    LSI4_EXEC_META_FLAG_HAS_TILE_DIR       = (1u << 1u),
    LSI4_EXEC_META_FLAG_HAS_BLK_DIR_A      = (1u << 2u),
    LSI4_EXEC_META_FLAG_HAS_BLK_DIR_B      = (1u << 3u),
    LSI4_EXEC_META_FLAG_HAS_SIGN_MASK      = (1u << 4u),
    LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP = (1u << 5u),
    LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS  = (1u << 6u),
    LSI4_EXEC_META_FLAG_HAS_EMAX_EXP8      = (1u << 7u),
    LSI4_EXEC_META_FLAG_HAS_ROW_POST_SCALE = (1u << 8u),
    LSI4_EXEC_META_FLAG_HAS_CANON_COMP     = (1u << 9u),
    LSI4_EXEC_META_FLAG_ZERO_F64_GPU_CSR   = (1u << 10u),
    LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS  = (1u << 11u),

    LSI4_EXEC_META_MC_NEEDS_NAT            = (1u << 0u),
    LSI4_EXEC_META_MC_NEEDS_H64            = (1u << 1u),
    LSI4_EXEC_META_MC_NEEDS_X_H64_F32      = (1u << 2u),
    LSI4_EXEC_META_MC_ALL_SWIZZLED         = (1u << 3u),
    LSI4_EXEC_META_MC_ROW_ERR_NONZERO      = (1u << 4u),
    LSI4_EXEC_META_MC_ANY_ZERO_TILE        = (1u << 5u),

    LSI4_OUTLIER_WORD_SIGN_SHIFT           = 30u,   /* Bit 30 of Lsi4DyadicOutlierStrip32::lanes[j] */
    LSI4_OUTLIER_WORD_ROW_SHIFT            = 26u,   /* Bits [29:26]: row_in_tile (0..15) */
    LSI4_OUTLIER_WORD_ROW_MASK             = 0xFu,
    LSI4_OUTLIER_WORD_COL_SHIFT            = 20u,   /* Bits [25:20]: col_in_tile (0..63) */
    LSI4_OUTLIER_WORD_COL_MASK             = 0x3Fu,
    LSI4_OUTLIER_WORD_EXP8_SHIFT           = 12u,   /* Bits [19:12]: exp_biased_u8 (0..254) */
    LSI4_OUTLIER_WORD_EXP8_MASK            = 0xFFu,
    LSI4_OUTLIER_WORD_MANT12_MASK          = 0xFFFu /* Bits [11:0]:  mant12_u16 */
#if defined(__cplusplus)
    , LSI4_OUTLIER_WORD_ACTIVE_BIT         = (1u << 31u)
#endif
};
#if !defined(__cplusplus)
#define LSI4_OUTLIER_WORD_ACTIVE_BIT 0x80000000u
#endif

/*
 * Exact integer post-scale (8 bytes) matching Lean sticky_i64_dtype_matched_rne_exact:
 *   |scale| == (sig24_u32 / 2^24) * 2^exp2_i16  with  0 <= sig24_u32 < 2^24,
 *   so stickyShr(24, acc * sig24_u32) scales the 62-bit sticky window with zero double rounding.
 *
 * Used by: Lsi4GpuExecMeta, Lsi4MoeProjDesc, gpu_amd/include/sticky_int128_accumulator.hpp,
 *   gpu_amd/include/splitk_epilogue_common.hpp, and engine/src/codec/gpu_execution_metadata.rs.
 * Calls: None.
 */
typedef struct Lsi4IntPostScale {
    lsi4_gpu_u32 sig24_u32; /* +0: 24-bit unsigned significand in [0, 2^24 - 1] (0 when zero) */
    lsi4_gpu_i16 exp2_i16;  /* +4: Unbiased binary exponent for (sig24_u32 / 2^24) * 2^exp2_i16 */
    lsi4_gpu_u16 flags_u16; /* +6: LSI4_POST_SCALE_FLAG_* bitmask */
} Lsi4IntPostScale;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4IntPostScale) == 8, "Lsi4IntPostScale must be 8 bytes");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4IntPostScale, sig24_u32) == 0, "sig24_u32 at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4IntPostScale, exp2_i16) == 4, "exp2_i16 at +4");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4IntPostScale, flags_u16) == 6, "flags_u16 at +6");

/*
 * Per-tile index record (8 bytes) mapping a [16 x 64] tile to its 32-lane 4-byte dyadic integer strip.
 *
 * Used by: gpu_amd/include/inline_outlier_strip.hpp and engine/src/codec/gpu_execution_metadata.rs.
 * Calls: None.
 */
typedef struct Lsi4OutlierTileEntry {
    lsi4_gpu_u32 tile_linear_idx_u32; /* +0: Linear tile index (tm * tiles_k + tk) */
    lsi4_gpu_u16 strip_idx_u16;       /* +4: Base index into Lsi4DyadicOutlierStrip32 array */
    lsi4_gpu_u16 lane_count_u16;      /* +6: Active dyadic lane count (1..32) */
} Lsi4OutlierTileEntry;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4OutlierTileEntry) == 8, "Lsi4OutlierTileEntry must be 8 bytes");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4OutlierTileEntry, tile_linear_idx_u32) == 0, "tile_linear_idx_u32 at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4OutlierTileEntry, strip_idx_u16) == 4, "strip_idx_u16 at +4");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4OutlierTileEntry, lane_count_u16) == 6, "lane_count_u16 at +6");

/*
 * 32-lane 4-byte dyadic integer inline outlier strip (128 bytes = 1 Wave32 cache-line load).
 * Each active 32-bit lane word (bit 31 == 1; 0x00000000 == inactive) encodes an exact dyadic integer:
 *   bit  31     : active (1 = valid entry, 0 = empty lane)
 *   bit  30     : sign (0 = positive, 1 = negative)
 *   bits [29:26]: row_in_tile (0..15)
 *   bits [25:20]: col_in_tile (0..63)
 *   bits [19:12]: exp_biased_u8 (0..254; exact dyadic value = (-1)^sign * mant12 * 2^(exp_biased_u8 - 138))
 *   bits [11:0] : mant12_u16 (12-bit unsigned integer significand)
 *
 * Used by: gpu_amd/include/inline_outlier_strip.hpp and engine/src/codec/gpu_execution_metadata.rs.
 * Calls: None.
 */
typedef struct Lsi4DyadicOutlierStrip32 {
    lsi4_gpu_u32 lanes[32]; /* +0..+128: One 4-byte dyadic integer outlier word per Wave32 lane */
} Lsi4DyadicOutlierStrip32;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4DyadicOutlierStrip32) == 128, "Lsi4DyadicOutlierStrip32 must be 128 bytes");

/*
 * 256-byte offline GPU execution metadata header stored at the start of PLANE_ID_GPU_EXEC_META (0x8B).
 * All *_off_u32 offsets are byte offsets relative to the start of this 256-byte header (0 when absent),
 * except bucket plane offsets inside mc_buckets which remain relative to V3PayloadHeader start.
 *
 * Used by: engine/src/common/gpu_abi_layout.rs, engine/src/codec/gpu_execution_metadata.rs,
 *   engine/src/runtime/plan_binder.rs, and gpu_amd/include/inline_outlier_strip.hpp.
 * Calls: None.
 */
typedef struct Lsi4GpuExecMeta {
    lsi4_gpu_u32     magic_u32;                /* +0:   Must equal LSI4_GPU_EXEC_META_MAGIC (0x4D47344C, "L4GM") */
    lsi4_gpu_u16     version_u16;              /* +4:   Must equal LSI4_GPU_EXEC_META_VERSION (1) */
    lsi4_gpu_u16     header_bytes_u16;         /* +6:   Must equal 256 */
    lsi4_gpu_u32     meta_flags_u32;           /* +8:   Bitwise OR of LSI4_EXEC_META_FLAG_* */
    lsi4_gpu_u32     total_meta_bytes_u32;     /* +12:  Total byte length of PLANE_ID_GPU_EXEC_META plane */
    lsi4_gpu_u32     m_rows_u32;               /* +16:  Logical output rows encoded in this chunk */
    lsi4_gpu_u32     k_cols_u32;               /* +20:  Logical reduction columns K_in */
    lsi4_gpu_u32     tiles_m_u32;              /* +24:  ceil(m_rows_u32 / 16) */
    lsi4_gpu_u32     tiles_k_u32;              /* +28:  ceil(k_cols_u32 / 64) */
    lsi4_gpu_u8      native_dtype_u8;          /* +32:  Lsi4GpuDtypeCode native weight data type */
    lsi4_gpu_u8      act_dtype_u8;             /* +33:  Detected activation Lsi4GpuDtypeCode */
    lsi4_gpu_u8      precision_tier_u8;        /* +34:  Lsi4GpuRuntimePrecisionTier (0..2) */
    lsi4_gpu_u8      transform_kind_u8;        /* +35:  Lsi4GpuTransformBits (0..3) */
    lsi4_gpu_u32     crc32c_u32;               /* +36:  CRC32C over sub-table bytes [256 .. total_meta_bytes_u32) */
    lsi4_gpu_u64     sign_seed_u64;            /* +40:  Deterministic SplitMix64 Rademacher sign seed */
    Lsi4IntPostScale tensor_post_scale;        /* +48:  Exact (sig24_u32, exp2_i16) combined tensor post-scale */
    lsi4_gpu_f32     tensor_scale_secondary_f32; /* +56:  Secondary tensor scale */
    lsi4_gpu_f32     downstream_alpha_f32;     /* +60:  Propagated multi-layer sensitivity attenuation factor */
    lsi4_gpu_u32     mc_buckets_off_u32;       /* +64:  Relative offset to u32[mc_num_buckets_u32 * 8] bucket records */
    lsi4_gpu_u32     mc_num_buckets_u32;       /* +68:  Number of swizzled Matrix-Core bucket records */
    lsi4_gpu_u32     mc_call_flags_u32;        /* +72:  Bitmask of LSI4_EXEC_META_MC_* capability flags */
    lsi4_gpu_u32     tile_dir_off_u32;         /* +76:  Relative offset to u32[tile_dir_count_u32] tile directory */
    lsi4_gpu_u32     tile_dir_count_u32;       /* +80:  Number of u32 words in tile_dir (2 * tiles_m * tiles_k) */
    lsi4_gpu_u32     blk_dir_a_off_u32;        /* +84:  Relative offset to u32[blk_dir_count_u32 * 2] Plane-A directory */
    lsi4_gpu_u32     blk_dir_b_off_u32;        /* +88:  Relative offset to u32[blk_dir_count_u32 * 2] Plane-B directory */
    lsi4_gpu_u32     blk_dir_count_u32;        /* +92:  Number of 64-element blocks in blk_dir_a / blk_dir_b */
    lsi4_gpu_u32     sign_mask_off_u32;        /* +96:  Relative offset to explicit sign-mask bytes */
    lsi4_gpu_u32     sign_mask_bytes_u32;      /* +100: Byte length of sign-mask table */
    lsi4_gpu_u32     row_err_off_u32;          /* +104: Relative offset to next_up scale-folded f32[row_err_count_u32] */
    lsi4_gpu_u32     row_err_count_u32;        /* +108: Number of rows in row_err table */
    lsi4_gpu_u32     outlier_dir_off_u32;      /* +112: Relative offset to Lsi4OutlierTileEntry[outlier_dir_count_u32] */
    lsi4_gpu_u32     outlier_dir_count_u32;    /* +116: Number of tiles with dyadic outlier strips */
    lsi4_gpu_u32     outlier_strips_off_u32;   /* +120: 128-byte-aligned relative offset to Lsi4DyadicOutlierStrip32[] */
    lsi4_gpu_u32     outlier_strips_count_u32; /* +124: Number of 128-byte 32-lane dyadic outlier strips */
    lsi4_gpu_u32     emax_exp8_off_u32;        /* +128: Relative offset to 1-byte e_max[16] per-tile exponent table */
    lsi4_gpu_u32     emax_exp8_bytes_u32;      /* +132: Byte length of e_max[16] table */
    lsi4_gpu_u32     row_post_scales_off_u32;  /* +136: Relative offset to Lsi4IntPostScale[row_post_scales_count_u32] */
    lsi4_gpu_u32     row_post_scales_count_u32;/* +140: Number of per-row integer post-scale entries */
    lsi4_gpu_u32     canon_qzeros_p1_off_u32;  /* +144: Relative offset to pre-unpacked (qzeros + 1) byte table */
    lsi4_gpu_u32     canon_qzeros_p1_bytes_u32;/* +148: Byte length of pre-unpacked (qzeros + 1) table */
    lsi4_gpu_u32     canon_group_size_u32;     /* +152: Canonical 0..K group size when uniform (0 otherwise) */
    lsi4_gpu_u32     plane_a_entries_mask_u32; /* +156: Bitmask of Plane-A V3PlaneEntry indices */
    lsi4_gpu_u32     plane_b_entries_mask_u32; /* +160: Bitmask of Plane-B V3PlaneEntry indices */
    lsi4_gpu_u32     reserved_u32_0;           /* +164: Reserved zero alignment word */
    lsi4_gpu_u64     reserved_u64[11];         /* +168..+256: Reserved zero extension words */
} Lsi4GpuExecMeta;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4GpuExecMeta) == 256, "Lsi4GpuExecMeta must be 256 bytes");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, magic_u32) == 0, "magic_u32 at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, version_u16) == 4, "version_u16 at +4");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, header_bytes_u16) == 6, "header_bytes_u16 at +6");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, meta_flags_u32) == 8, "meta_flags_u32 at +8");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, total_meta_bytes_u32) == 12, "total_meta_bytes_u32 at +12");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, m_rows_u32) == 16, "m_rows_u32 at +16");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, k_cols_u32) == 20, "k_cols_u32 at +20");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, tiles_m_u32) == 24, "tiles_m_u32 at +24");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, tiles_k_u32) == 28, "tiles_k_u32 at +28");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, native_dtype_u8) == 32, "native_dtype_u8 at +32");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, act_dtype_u8) == 33, "act_dtype_u8 at +33");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, precision_tier_u8) == 34, "precision_tier_u8 at +34");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, transform_kind_u8) == 35, "transform_kind_u8 at +35");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, crc32c_u32) == 36, "crc32c_u32 at +36");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, sign_seed_u64) == 40, "sign_seed_u64 at +40");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, tensor_post_scale) == 48, "tensor_post_scale at +48");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, tensor_scale_secondary_f32) == 56, "tensor_scale_secondary_f32 at +56");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, downstream_alpha_f32) == 60, "downstream_alpha_f32 at +60");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, mc_buckets_off_u32) == 64, "mc_buckets_off_u32 at +64");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, mc_num_buckets_u32) == 68, "mc_num_buckets_u32 at +68");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, mc_call_flags_u32) == 72, "mc_call_flags_u32 at +72");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, tile_dir_off_u32) == 76, "tile_dir_off_u32 at +76");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, tile_dir_count_u32) == 80, "tile_dir_count_u32 at +80");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, blk_dir_a_off_u32) == 84, "blk_dir_a_off_u32 at +84");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, blk_dir_b_off_u32) == 88, "blk_dir_b_off_u32 at +88");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, blk_dir_count_u32) == 92, "blk_dir_count_u32 at +92");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, sign_mask_off_u32) == 96, "sign_mask_off_u32 at +96");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, sign_mask_bytes_u32) == 100, "sign_mask_bytes_u32 at +100");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, row_err_off_u32) == 104, "row_err_off_u32 at +104");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, row_err_count_u32) == 108, "row_err_count_u32 at +108");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, outlier_dir_off_u32) == 112, "outlier_dir_off_u32 at +112");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, outlier_dir_count_u32) == 116, "outlier_dir_count_u32 at +116");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, outlier_strips_off_u32) == 120, "outlier_strips_off_u32 at +120");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, outlier_strips_count_u32) == 124, "outlier_strips_count_u32 at +124");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, emax_exp8_off_u32) == 128, "emax_exp8_off_u32 at +128");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, emax_exp8_bytes_u32) == 132, "emax_exp8_bytes_u32 at +132");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, row_post_scales_off_u32) == 136, "row_post_scales_off_u32 at +136");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, row_post_scales_count_u32) == 140, "row_post_scales_count_u32 at +140");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, canon_qzeros_p1_off_u32) == 144, "canon_qzeros_p1_off_u32 at +144");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, canon_qzeros_p1_bytes_u32) == 148, "canon_qzeros_p1_bytes_u32 at +148");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, canon_group_size_u32) == 152, "canon_group_size_u32 at +152");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, plane_a_entries_mask_u32) == 156, "plane_a_entries_mask_u32 at +156");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, plane_b_entries_mask_u32) == 160, "plane_b_entries_mask_u32 at +160");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, reserved_u32_0) == 164, "reserved_u32_0 at +164");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4GpuExecMeta, reserved_u64) == 168, "reserved_u64 at +168");

/*
 * ============================================================================
 * 11. Device-Resident Mixture-of-Experts (MoE) Expert Table & GPU Tile Worklist
 *
 * Used by: engine/src/runtime/moe_executor.rs, gpu_amd/rdna4/moe/ headers,
 *   and gpu_amd/cdna/grouped_moe_matrix_core.hpp.
 * Calls: None.
 * ============================================================================
 */

enum Lsi4MoeExpertFlags LSI4_GPU_ENUM_U32 {
    LSI4_MOE_EXPERT_FLAG_ACTIVE           = (1u << 0u), /* Expert descriptor entry is populated */
    LSI4_MOE_EXPERT_FLAG_HAS_UP_SWIGLU    = (1u << 1u), /* Full gate + up + SwiGLU + down expert */
    LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT = (1u << 2u), /* Native float passthrough routed to hipBLASLt */
    LSI4_MOE_EXPERT_FLAG_GATE_RAW_COMP    = (1u << 3u), /* Gate projection uses raw/companion Matrix-Core path */
    LSI4_MOE_EXPERT_FLAG_UP_RAW_COMP      = (1u << 4u), /* Up projection uses raw/companion Matrix-Core path */
    LSI4_MOE_EXPERT_FLAG_DOWN_RAW_COMP    = (1u << 5u), /* Down projection uses raw/companion Matrix-Core path */
    LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_NAT  = (1u << 6u), /* Down projection consumes natural intermediate tiles */
    LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_H64  = (1u << 7u)  /* Down projection consumes rotated intermediate tiles */
};

enum Lsi4GpuMoeCallAndLayout LSI4_GPU_ENUM_U32 {
    LSI4_MOE_BUCKET_SKIP_NATIVE_HIPBLASLT = (1u << 0u), /* Skip NATIVE_HIPBLASLT experts during GPU route bucketing */
    LSI4_MOE_BUCKET_SLICE_INPUT_ACTS      = (1u << 1u), /* Slice input activations inside Launch 1 */
    LSI4_MOE_DOWN_ACT_INDEXED_BY_TOKEN    = (1u << 0u), /* Index d_act_nat_tiles by original token id instead of route pos */
    LSI4_MOE_DOWN_ACCUMULATE_PARTIAL      = (1u << 1u), /* Merge onto prior sticky route partial instead of overwriting */
    LSI4_MOE_SWIGLU_SAVE_INTER_F32        = (1u << 2u), /* Persist FP32 SwiGLU intermediate values alongside sliced tiles */
    LSI4_MOE_DOWN_PROJ_SEL_SHIFT          = 2u,         /* Bits [3:2] of down_flags select 0=down, 1=gate, 2=up */
    LSI4_MOE_FAST_INLINE_NAT_CSR          = (1u << 4u), /* Accumulate inline natural CSR outliers inside fast MoE down */
    LSI4_MOE_EXP_GATE_BIAS_DTYPE_SHIFT    = 8u,         /* Bits [15:8] of expert_flags_u32 hold gate bias Lsi4GpuDtypeCode */
    LSI4_MOE_EXP_UP_BIAS_DTYPE_SHIFT      = 16u,        /* Bits [23:16] of expert_flags_u32 hold up bias Lsi4GpuDtypeCode */
    LSI4_MOE_EXP_DOWN_BIAS_DTYPE_SHIFT    = 24u,        /* Bits [31:24] of expert_flags_u32 hold down bias Lsi4GpuDtypeCode */

    LSI4_MOE_EXPERT_U32_WORDS             = 32u,        /* 32 u32 words (128 bytes) per Lsi4MoeExpertPtrs record */
    LSI4_MOE_PROJ_U32_WORDS               = 10u,        /* 10 u32 words (40 bytes) per Lsi4MoeProjDesc record */
    LSI4_MOE_PROJ_PLANES_LO               = 0u,         /* +0:  planes_ptr_u64 */
    LSI4_MOE_PROJ_MC_PLAN_LO              = 2u,         /* +8:  mc_plan_ptr_u64 */
    LSI4_MOE_PROJ_BIAS_LO                 = 4u,         /* +16: bias_ptr_u64 */
    LSI4_MOE_PROJ_POST_SCALE_SIG24        = 6u,         /* +24: post_scale.sig24_u32 */
    LSI4_MOE_PROJ_POST_SCALE_EXP_FLAGS    = 7u,         /* +28: post_scale.{exp2_i16, flags_u16} */
    LSI4_MOE_PROJ_ROW_OFFSET              = 8u,         /* +32: row_offset_u32 */
    LSI4_MOE_PROJ_M_TOTAL_ROWS            = 9u,         /* +36: m_total_rows_u32 */
    LSI4_MOE_EXP_INDEX_WORD               = 30u,        /* +120: expert_index_u32 */
    LSI4_MOE_EXP_FLAGS_WORD               = 31u         /* +124: expert_flags_u32 */
};

/*
 * 40-byte device-resident single-projection descriptor inside Lsi4MoeExpertPtrs.
 * Bias dtypes for gate/up/down are packed into Lsi4MoeExpertPtrs::expert_flags_u32:
 *   bits [15:8] : gate_bias_dtype_u8 (Lsi4GpuDtypeCode, 0 when gate.bias_ptr_u64 == 0)
 *   bits [23:16]: up_bias_dtype_u8   (Lsi4GpuDtypeCode, 0 when up.bias_ptr_u64 == 0)
 *   bits [31:24]: down_bias_dtype_u8 (Lsi4GpuDtypeCode, 0 when down.bias_ptr_u64 == 0)
 */
typedef struct Lsi4MoeProjDesc {
    lsi4_gpu_u64     planes_ptr_u64;   /* +0:  Device pointer to V3 payload or raw weight buffer */
    lsi4_gpu_u64     mc_plan_ptr_u64;  /* +8:  Device pointer to mc_plan_u32 header + bucket table */
    lsi4_gpu_u64     bias_ptr_u64;     /* +16: Device pointer to per-expert bias vector (0 if absent) */
    Lsi4IntPostScale post_scale;       /* +24: Exact (sig24_u32, exp2_i16, flags_u16) tensor post-scale */
    lsi4_gpu_u32     row_offset_u32;   /* +32: Starting row offset inside planes_ptr_u64 (eid * m_rows or 0) */
    lsi4_gpu_u32     m_total_rows_u32; /* +36: Total rows M_total encoded inside planes_ptr_u64 */
} Lsi4MoeProjDesc;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4MoeProjDesc) == 40, "Lsi4MoeProjDesc must be 40 bytes");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, planes_ptr_u64) == 0, "planes_ptr_u64 at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, mc_plan_ptr_u64) == 8, "mc_plan_ptr_u64 at +8");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, bias_ptr_u64) == 16, "bias_ptr_u64 at +16");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, post_scale) == 24, "post_scale at +24");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, row_offset_u32) == 32, "row_offset_u32 at +32");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, m_total_rows_u32) == 36, "m_total_rows_u32 at +36");

/*
 * 128-byte (single GPU cache-line) device-resident per-expert pointer record pre-built once at
 * load / plan-bind time for zero-sync 4-launch grouped GPU Mixture-of-Experts execution.
 */
typedef struct Lsi4MoeExpertPtrs {
    Lsi4MoeProjDesc gate;             /* +0:   Gate projection descriptor (zeroed for single-proj MoE) */
    Lsi4MoeProjDesc up;               /* +40:  Up projection descriptor (zeroed for single-proj MoE) */
    Lsi4MoeProjDesc down;             /* +80:  Down (or single-matrix grouped) projection descriptor */
    lsi4_gpu_u32    expert_index_u32; /* +120: Canonical expert index in [0, num_experts) */
    lsi4_gpu_u32    expert_flags_u32; /* +124: Bitwise OR of Lsi4MoeExpertFlags */
} Lsi4MoeExpertPtrs;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4MoeExpertPtrs) == 128, "Lsi4MoeExpertPtrs must be 128 bytes");
LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4MoeExpertPtrs) == LSI4_MOE_EXPERT_U32_WORDS * 4, "LSI4_MOE_EXPERT_U32_WORDS must match sizeof(Lsi4MoeExpertPtrs)");
LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4MoeProjDesc) == LSI4_MOE_PROJ_U32_WORDS * 4, "LSI4_MOE_PROJ_U32_WORDS must match sizeof(Lsi4MoeProjDesc)");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, planes_ptr_u64) == LSI4_MOE_PROJ_PLANES_LO * 4, "LSI4_MOE_PROJ_PLANES_LO at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, mc_plan_ptr_u64) == LSI4_MOE_PROJ_MC_PLAN_LO * 4, "LSI4_MOE_PROJ_MC_PLAN_LO at +8");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, bias_ptr_u64) == LSI4_MOE_PROJ_BIAS_LO * 4, "LSI4_MOE_PROJ_BIAS_LO at +16");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, post_scale) == LSI4_MOE_PROJ_POST_SCALE_SIG24 * 4, "LSI4_MOE_PROJ_POST_SCALE_SIG24 at +24");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, row_offset_u32) == LSI4_MOE_PROJ_ROW_OFFSET * 4, "LSI4_MOE_PROJ_ROW_OFFSET at +32");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeProjDesc, m_total_rows_u32) == LSI4_MOE_PROJ_M_TOTAL_ROWS * 4, "LSI4_MOE_PROJ_M_TOTAL_ROWS at +36");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeExpertPtrs, gate) == 0, "gate at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeExpertPtrs, up) == 40, "up at +40");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeExpertPtrs, down) == 80, "down at +80");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeExpertPtrs, expert_index_u32) == LSI4_MOE_EXP_INDEX_WORD * 4, "expert_index_u32 at +120");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeExpertPtrs, expert_flags_u32) == LSI4_MOE_EXP_FLAGS_WORD * 4, "expert_flags_u32 at +124");

/*
 * 16-byte GPU-bucketed active expert tile work-item emitted deterministically by Launch 1
 * (lsi4_{rdna4,cdna}_moe_bucket_and_slice_act) and consumed by Launch 2 and Launch 3 via blockIdx.z.
 *
 * Used by: gpu_amd/rdna4/moe/ headers and gpu_amd/cdna/grouped_moe_matrix_core.hpp.
 * Calls: None.
 */
typedef struct Lsi4MoeTileWorkItem {
    lsi4_gpu_u32 expert_id_u32;   /* +0:  Active expert index in [0, num_experts) */
    lsi4_gpu_u32 route_start_u32; /* +4:  Base offset in d_sorted_routes[0..total_active_routes) */
    lsi4_gpu_u32 route_count_u32; /* +8:  Active routed tokens in this 16-token tile (1..16) */
    lsi4_gpu_u32 tile_flags_u32;  /* +12: Reserved zero alignment word */
} Lsi4MoeTileWorkItem;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4MoeTileWorkItem) == 16, "Lsi4MoeTileWorkItem must be 16 bytes");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeTileWorkItem, expert_id_u32) == 0, "expert_id_u32 at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeTileWorkItem, route_start_u32) == 4, "route_start_u32 at +4");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeTileWorkItem, route_count_u32) == 8, "route_count_u32 at +8");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4MoeTileWorkItem, tile_flags_u32) == 12, "tile_flags_u32 at +12");

/*
 * ============================================================================
 * 12. Grouped 1D/2D/3D Convolution im2col & NHWC -> NCHW Kernel Parameters
 *
 * Host-precomputed spatial geometry and exact one-step 32-bit multiplicative
 * reciprocals recip_* = min(2^32 / d, 2^32 - 1) (d == 1 ? 0xFFFFFFFFu : (u32)((1ULL << 32) / d))
 * passed by value in kernarg to lsi4_rdna4_conv3d_im2col_{b16,b32} and
 * lsi4_rdna4_conv_nhwc_to_nchw_{b16,b32} (0 hardware division/reciprocal ops,
 * 0 runtime weight repacking, HIP-Graph replay safe).
 *
 * Certified by Lean 4 proofs in proofs/LosslessSparseInt4/Rdna4ConvIm2colEquivalence.lean:
 *   - divmod_u32_mul_hi_one_step_exact & bv32_divmod_mul_hi_one_step_exact
 *   - conv3d_im2col_gemm_transpose_exact_equivalence, conv3d_subsumes_conv1d_exact,
 *     conv3d_subsumes_conv2d_exact, coordInBounds_iff_unsigned_bv32, and
 *     conv3d_patch_embed_non_overlapping_in_bounds.
 *
 * Used by: gpu_amd/rdna4/conv/conv_im2col_and_transpose.hpp,
 *   engine/src/common/gpu_abi_layout.rs, engine/src/backends/hip/kernel_launchers.rs,
 *   and engine/src/runtime/conv_executor.rs.
 * Calls: None.
 * ============================================================================
 */
enum Lsi4GpuConvConstants LSI4_GPU_ENUM_U32 {
    LSI4_CONV3D_PARAMS_WORDS     = 36u,        /* 36 u32 words (144 bytes) in Lsi4Conv3dParams */
    LSI4_CONV3D_PARAMS_BYTES     = 144u,       /* Exact byte size of Lsi4Conv3dParams */
    LSI4_CONV_TRANSPOSE_WORDS    = 4u,         /* 4 u32 words (16 bytes) in Lsi4ConvTransposeParams */
    LSI4_CONV_TRANSPOSE_BYTES    = 16u,        /* Exact byte size of Lsi4ConvTransposeParams */
    LSI4_CONV_IM2COL_TILE_K      = 32u,        /* 32 contiguous k_patch columns per Wave32 */
    LSI4_CONV_IM2COL_ROWS_PER_WG = 8u,         /* 8 (b * s_out) spatial rows per 256-thread workgroup */
    LSI4_CONV_TRANSPOSE_TILE_DIM = 32u,        /* 32 x 32 coalesced LDS transpose tile dimension */
    LSI4_CONV_FLAG_NONE          = 0u,         /* Standard zero-padded Conv1d / Conv2d / Conv3d */
    LSI4_CONV_FLAG_PATCH_EMBED   = (1u << 0u)  /* Non-overlapping patch_embed (pad=0, dil=1, stride=k) */
};

/*
 * 144-byte (36 x u32) parameters for lsi4_rdna4_conv3d_im2col_{b16,b32}.
 * Maps contiguous input X[B, G * C_in_g, D_in, H_in, W_in] into zero-padded grouped patch matrix
 * col[G, B * S_out, K_patch] (where S_out = D_out * H_out * W_out and K_patch = C_in_g * K_d * K_h * K_w).
 * Launch geometry: grid = (ceil(k_patch / 32), ceil((batch_size * s_out) / 8), g),
 * block = (32, 8, 1) (or (256, 1, 1)).
 */
typedef struct Lsi4Conv3dParams {
    lsi4_gpu_u32 batch_size;              /* +0:   Batch dimension B (>= 1) */
    lsi4_gpu_u32 groups;                  /* +4:   Convolution group count G (>= 1) */
    lsi4_gpu_u32 in_channels_per_group;   /* +8:   Input channels per group C_in / G (>= 1) */
    lsi4_gpu_u32 out_channels_per_group;  /* +12:  Output channels per group C_out / G (>= 1) */
    lsi4_gpu_u32 spatial_out_elems;       /* +16:  Flattened output spatial extent D_out * H_out * W_out (>= 1) */
    lsi4_gpu_u32 k_patch;      /* +20:  Flattened patch reduction width C_in_g * K_d * K_h * K_w (>= 1) */
    lsi4_gpu_u32 d_in;         /* +24:  Input depth D_in (1 for Conv1d and Conv2d) */
    lsi4_gpu_u32 h_in;         /* +28:  Input height H_in (1 for Conv1d) */
    lsi4_gpu_u32 w_in;         /* +32:  Input width W_in (>= 1) */
    lsi4_gpu_u32 in_dhw;       /* +36:  Precomputed input channel stride D_in * H_in * W_in */
    lsi4_gpu_u32 in_hw;        /* +40:  Precomputed input depth-slice stride H_in * W_in */
    lsi4_gpu_u32 d_out;        /* +44:  Output depth D_out (1 for Conv1d and Conv2d) */
    lsi4_gpu_u32 h_out;        /* +48:  Output height H_out (1 for Conv1d) */
    lsi4_gpu_u32 w_out;        /* +52:  Output width W_out (>= 1) */
    lsi4_gpu_u32 out_hw;       /* +56:  Precomputed output depth-slice stride H_out * W_out (>= 1) */
    lsi4_gpu_u32 k_d;          /* +60:  Kernel depth K_d (1 for Conv1d and Conv2d) */
    lsi4_gpu_u32 k_h;          /* +64:  Kernel height K_h (1 for Conv1d) */
    lsi4_gpu_u32 k_w;          /* +68:  Kernel width K_w (>= 1) */
    lsi4_gpu_u32 k_dhw;        /* +72:  Precomputed kernel volume per input channel K_d * K_h * K_w (>= 1) */
    lsi4_gpu_u32 k_hw;         /* +76:  Precomputed kernel depth-slice stride K_h * K_w (>= 1) */
    lsi4_gpu_u32 stride_d;     /* +80:  Depth stride (>= 1; 1 for Conv1d and Conv2d) */
    lsi4_gpu_u32 stride_h;     /* +84:  Height stride (>= 1; 1 for Conv1d) */
    lsi4_gpu_u32 stride_w;     /* +88:  Width stride (>= 1) */
    lsi4_gpu_u32 pad_d;        /* +92:  Zero-padding depth (0 for Conv1d and Conv2d) */
    lsi4_gpu_u32 pad_h;        /* +96:  Zero-padding height (0 for Conv1d) */
    lsi4_gpu_u32 pad_w;        /* +100: Zero-padding width */
    lsi4_gpu_u32 dil_d;        /* +104: Depth dilation (>= 1; 1 for Conv1d and Conv2d) */
    lsi4_gpu_u32 dil_h;        /* +108: Height dilation (>= 1; 1 for Conv1d) */
    lsi4_gpu_u32 dil_w;        /* +112: Width dilation (>= 1) */
    lsi4_gpu_u32 recip_s_out;  /* +116: min(2^32 / s_out, 0xFFFFFFFFu) for bs / s_out */
    lsi4_gpu_u32 recip_out_hw; /* +120: min(2^32 / out_hw, 0xFFFFFFFFu) for s / out_hw */
    lsi4_gpu_u32 recip_w_out;  /* +124: min(2^32 / w_out, 0xFFFFFFFFu) for (s % out_hw) / w_out */
    lsi4_gpu_u32 recip_k_dhw;  /* +128: min(2^32 / k_dhw, 0xFFFFFFFFu) for k / k_dhw */
    lsi4_gpu_u32 recip_k_hw;   /* +132: min(2^32 / k_hw, 0xFFFFFFFFu) for (k % k_dhw) / k_hw */
    lsi4_gpu_u32 recip_k_w;    /* +136: min(2^32 / k_w, 0xFFFFFFFFu) for (k % k_hw) / k_w */
    lsi4_gpu_u32 flags;        /* +140: Bitwise OR of LSI4_CONV_FLAG_* (16-byte struct alignment word) */
} Lsi4Conv3dParams;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4Conv3dParams) == 144, "Lsi4Conv3dParams must be 144 bytes");
LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4Conv3dParams) == LSI4_CONV3D_PARAMS_WORDS * 4, "LSI4_CONV3D_PARAMS_WORDS must match sizeof(Lsi4Conv3dParams)");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, batch_size) == 0, "batch_size at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, groups) == 4, "groups at +4");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, in_channels_per_group) == 8, "in_channels_per_group at +8");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, out_channels_per_group) == 12, "out_channels_per_group at +12");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, spatial_out_elems) == 16, "spatial_out_elems at +16");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, k_patch) == 20, "k_patch at +20");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, d_in) == 24, "d_in at +24");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, h_in) == 28, "h_in at +28");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, w_in) == 32, "w_in at +32");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, in_dhw) == 36, "in_dhw at +36");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, in_hw) == 40, "in_hw at +40");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, d_out) == 44, "d_out at +44");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, h_out) == 48, "h_out at +48");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, w_out) == 52, "w_out at +52");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, out_hw) == 56, "out_hw at +56");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, k_d) == 60, "k_d at +60");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, k_h) == 64, "k_h at +64");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, k_w) == 68, "k_w at +68");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, k_dhw) == 72, "k_dhw at +72");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, k_hw) == 76, "k_hw at +76");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, stride_d) == 80, "stride_d at +80");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, stride_h) == 84, "stride_h at +84");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, stride_w) == 88, "stride_w at +88");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, pad_d) == 92, "pad_d at +92");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, pad_h) == 96, "pad_h at +96");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, pad_w) == 100, "pad_w at +100");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, dil_d) == 104, "dil_d at +104");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, dil_h) == 108, "dil_h at +108");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, dil_w) == 112, "dil_w at +112");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, recip_s_out) == 116, "recip_s_out at +116");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, recip_out_hw) == 120, "recip_out_hw at +120");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, recip_w_out) == 124, "recip_w_out at +124");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, recip_k_dhw) == 128, "recip_k_dhw at +128");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, recip_k_hw) == 132, "recip_k_hw at +132");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, recip_k_w) == 136, "recip_k_w at +136");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4Conv3dParams, flags) == 140, "flags at +140");

/*
 * 16-byte (4 x u32) parameters for lsi4_rdna4_conv_nhwc_to_nchw_{b16,b32}.
 * Maps grouped GEMM output src[(g_idx * b * s_out + b_idx * s_out + s_idx) * m_g + mg_idx]
 * of shape [G, B * S_out, M_g] (which equals [B, S_out, C_out] when g == 1 and m_g == C_out)
 * bijectively onto contiguous NCHW output dst[(b_idx * (g * m_g) + g_idx * m_g + mg_idx) * s_out + s_idx]
 * of shape [B, G * M_g, S_out] via a bank-conflict-free 32 x 32 ([32][33] u32) Local Data Share
 * transpose tile (matching nhwcToNchw in Rdna4ConvIm2colEquivalence.lean).
 * Launch geometry: grid = (ceil(m_g / 32), ceil(s_out / 32), b * g),
 * block = (32, 8, 1) (or (256, 1, 1)), where blockIdx.z = g_idx * b + b_idx.
 */
typedef struct Lsi4ConvTransposeParams {
    lsi4_gpu_u32 out_channels_per_group; /* +0:  Output channels per group M_g = C_out / G (or C_out when groups == 1) */
    lsi4_gpu_u32 groups;                 /* +4:  Convolution group count G (>= 1; pass 1 for [B, S_out, C_out] input) */
    lsi4_gpu_u32 spatial_out_elems;      /* +8:  Flattened output spatial positions S_out = D_out * H_out * W_out (>= 1) */
    lsi4_gpu_u32 batch_size;             /* +12: Batch dimension B (>= 1) */
} Lsi4ConvTransposeParams;

LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4ConvTransposeParams) == 16, "Lsi4ConvTransposeParams must be 16 bytes");
LSI4_GPU_STATIC_ASSERT(sizeof(Lsi4ConvTransposeParams) == LSI4_CONV_TRANSPOSE_WORDS * 4, "LSI4_CONV_TRANSPOSE_WORDS must match sizeof(Lsi4ConvTransposeParams)");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4ConvTransposeParams, out_channels_per_group) == 0, "out_channels_per_group at +0");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4ConvTransposeParams, groups) == 4, "groups at +4");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4ConvTransposeParams, spatial_out_elems) == 8, "spatial_out_elems at +8");
LSI4_GPU_STATIC_ASSERT(LSI4_GPU_OFFSETOF(Lsi4ConvTransposeParams, batch_size) == 12, "batch_size at +12");

#undef LSI4_GPU_ENUM_U32
#undef LSI4_GPU_STATIC_ASSERT
#undef LSI4_GPU_OFFSETOF

#endif /* LSI4_GPU_ABI_H */
