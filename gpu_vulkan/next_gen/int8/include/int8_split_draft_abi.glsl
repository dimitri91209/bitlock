// SPDX-License-Identifier: Apache-2.0
// Dedicated Vulkan 1.3+ / SPIR-V 1.6 ABI Header for Format 7 (Int8Centered7BitSwarTile / Split-Draft INT8)
//   Used by: gpu_vulkan/next_gen/int8/{gemv,gemm,epilogue}/*.comp
//   Calls:   common_abi.glsl (shared SpecId 0..5, flags, Stage A offsets, SWAR & Core-1.3 dot helpers)
//   Proofs:  proofs/BitLock/NextGenInt8SplitDraftSpec.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Dedicated 112 B (28 x u32 <= 128 B) Int8SplitDraftPushConstants keeping words
//       0..9, 12..17, 19..22, 24..26 slot-aligned with MatrixPushConstants so shared BF16 Stage A
//       stays 100% compatible while every Format-7 field carries an explicit plain-English name
//       (0 hijacked CSR, scale, split-K, or padding slots).
//     - Buffer 1 (`primary_weight_buf`, binding 0):
//         64 B header (16 u32) + fixed-stride 128 u32 (512 B) per [16 x 64] tile of packed 4-bit
//         Draft nibbles (`half 0`: words 0..63 = row_local * 4 + w4; `half 1`: words 64..127).
//     - Buffer 2 (`secondary_weight_buf`, binding 1):
//         24 B header (6 u32) + `esc_tile_off[num_tiles + 1]` (4-bit nibble offsets) +
//         fixed-stride 96 u32 (384 B) per [16 x 64] tile of 3-bit low planes (`half 0`: 48 u32,
//         `half 1`: 48 u32, `row_local * 3 + plane`) + packed 4-bit escape nibbles (`esc4 in 0..8`).
//     - Per-row BF16 `weight_scale[M]` is bound verbatim at binding 5 (`row_scale_buf`) in Draft/Verify
//       and binding 1 (`row_scale_or_bias_buf`) in Epilogue (`row_scale_word_offset`).
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_ABI_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_ABI_GLSL

#define NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
#include "common_abi.glsl"

// Dedicated 112 B (28 x u32) Push Constants for FormatId::Int8Centered7BitSwarTile (7).
layout(push_constant) uniform Int8SplitDraftPushConstants {
    // +0..+12
    uint M;
    uint N;
    uint K;
    uint num_blk64;
    // +16..+28
    uint flags;
    uint split_k_slices;
    uint split_k_tiles_per_slice;
    uint num_experts_or_survivors;
    // +32..+44
    uint buf1_tile_off_u32;
    uint buf1_tiles_data_u32;
    uint buf2_esc_tile_off_u32;
    uint buf2_esc_data_u32;
    // +48..+60
    uint buf2_tile_off_u32;
    uint buf2_low3_data_u32;
    uint act_b1_or_rem_u32;
    uint act_xT_u32;
    // +64..+76
    uint out_row_stride_u32;
    uint bias_word_offset;
    uint row_scale_word_offset;
    uint moe_expert_desc_u32;
    // +80..+92
    uint num_m_tiles;
    uint recip_num_blk64_mul;
    uint recip_num_blk64_shift;
    uint tensor_scale_exp_bias;
    // +96..+108
    uint funnel_norms_word_off;
    uint aux_word_offset;
    uint token_offset;
    uint group_k_blocks;
} pc;

uint pc_out_dtype()       { return flags_out_dtype(pc.flags); }
uint pc_act_dtype()       { return flags_act_dtype(pc.flags); }
uint pc_format_id()       { return flags_format_id(pc.flags); }
uint pc_act_layout_mode() { return flags_act_layout_mode(pc.flags); }

// Format ID constant for Int8Centered7BitSwarTile
const uint FMT_INT8_SPLIT_DRAFT = 7u;

// Fixed tile word strides for Format 7
const uint INT8_BUF1_TILE_STRIDE_U32 = 128u; // 16 rows x 64 cols x 4 bits = 512 B
const uint INT8_BUF1_HALF_STRIDE_U32 = 64u;  // 16 rows x 32 cols x 4 bits = 256 B
const uint INT8_BUF2_LOW3_STRIDE_U32 = 96u;  // 16 rows x 64 cols x 3 bits = 384 B
const uint INT8_BUF2_LOW3_HALF_U32   = 48u;  // 16 rows x 32 cols x 3 bits = 192 B

// Stage A `act_meta_buf` (binding 3) layout shared with Format 10 BF16 Verify
const uint INT8_ACT_META_BASE_U32         = 64u;
const uint INT8_ACT_META_GROUP_STRIDE_U32 = 32u;

// Per-token `ACT_LAYOUT_MODE_MOE_PER_TOKEN` Stage A record offsets (shared with BF16 Stage A).
const uint SUBTRACTIVE_ACT_OFF_DEEP_PAIR_MASK_U32 = 4u;
const uint SUBTRACTIVE_ACT_OFF_DEEP_ENTRIES_U32   = 8u;
const uint SUBTRACTIVE_ACT_OFF_MOE_A0_HIGH_U32    = 72u;

#endif // NEXTGEN_INT8_SPLIT_DRAFT_ABI_GLSL
