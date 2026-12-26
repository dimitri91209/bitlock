// SPDX-License-Identifier: Apache-2.0
// Dedicated Vulkan 1.3+ / SPIR-V 1.6 ABI Header for Format 12 (Fp8E4M3SevenOctaveSplitDraft)
//   Used by: gpu_vulkan/next_gen/fp8/{stage_a,gemv,gemm}/*.comp
//   Calls:   common_abi.glsl, sticky_i64_uvec2.glsl
//   Proofs:  proofs/BitLock/NextGenFp8SevenOctaveSpec.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Dedicated 112 B (28 x u32 <= 128 B) Fp8SevenOctavePushConstants with explicit plain-English
//       fields (0 hijacked CSR/scale/padding slots, 0 banned shorthand tokens).
//     - Fixed 162-word (648 B = 5.0625 bpw) Buffer 1 tile layout (O(1) direct addressing, 0 tile_off1,
//       0 escapes in Buffer 1).
//     - Exact BF16 scalar weight_scale post-multiply inside 62-bit StickyAccI64 using umulExtended
//       + sticky right-shift by 8 (0 u128 accumulator state, 0 double-rounding).
#ifndef NEXTGEN_FP8_SEVEN_OCTAVE_ABI_GLSL
#define NEXTGEN_FP8_SEVEN_OCTAVE_ABI_GLSL

#define NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
#include "common_abi.glsl"

// Dedicated 112 B (28 x u32) Push Constants for FormatId::Fp8E4M3SevenOctaveSplitDraft (12).
layout(push_constant) uniform Fp8SevenOctavePushConstants {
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
    uint buf1_tiles_data_u32;
    uint buf2_tile_off_u32;
    uint buf2_tiles_data_u32;
    uint weight_scale_bf16_u32;
    // +48..+60
    uint act_sliced_base_u32;
    uint act_raw_bf16_base_u32;
    uint out_row_stride_u32;
    uint bias_word_offset;
    // +64..+76
    uint num_m_tiles;
    uint recip_num_blk64_mul;
    uint recip_num_blk64_shift;
    uint token_offset;
    // +80..+92
    uint aux_word_offset;
    uint moe_expert_desc_u32;
    uint split_k_output_stride_u32;
    uint extra_control_flags;
    // +96..+108
    uint raw_act_token_stride_u32;
    uint sliced_act_token_stride_u32;
    uint layer_debug_tag;
    uint unused_zero_guard;
} pc;

uint pc_out_dtype()       { return flags_out_dtype(pc.flags); }
uint pc_act_dtype()       { return flags_act_dtype(pc.flags); }
uint pc_format_id()       { return flags_format_id(pc.flags); }
uint pc_act_layout_mode() { return flags_act_layout_mode(pc.flags); }

// Format ID constant for Fp8E4M3SevenOctaveSplitDraft
const uint FMT_FP8_E4M3_SEVEN_OCTAVE_SPLIT_DRAFT = 14u;

// Fixed Buffer 1 per-[16 x 64] tile layout (162 u32 = 648 B = 5.0625 bpw):
//   [0..1]     row_anchor_exp_packed (2 u32: 16 rows x 4-bit row_anchor_exp in 0..15)
//   [2..129]   draft_nib4_plane (128 u32: 32 half-rows x 4 u32, each nibble = (exp_code << 1) | m2)
//   [130..161] sign_plane (32 u32: 32 half-rows x 1 u32)
const uint FP8_BUF1_TILE_STRIDE_U32  = 162u;
const uint FP8_BUF1_OFF_ANCHORS_U32  = 0u;
const uint FP8_BUF1_OFF_NIB4_U32     = 2u;
const uint FP8_BUF1_OFF_SIGN_U32     = 130u;

// Buffer 2 per-[16 x 64] tile layout (variable-length, indexed by tile_off2[tile_idx]):
//   [0..63]    mantissa_low_plane (64 u32: 32 half-rows x 2 u32, 2-bit m10 per weight)
//   [64..]     escape_exp_nibbles (ceil(num_escapes / 8) u32: 4-bit raw exp per exp_code==7 lane)
const uint FP8_BUF2_OFF_M10_U32      = 0u;
const uint FP8_BUF2_OFF_ESC_EXP_U32  = 64u;

// Stage A `act_preslice_fp8_bf16_verify` per-(tok, blk64) fixed record (52 u32 = 208 B):
//   [0..15]    x_hi  (16 u32 = 64 x SINT8 in [-127..127], scale 2^(act_max_exp - 133))
//   [16..31]   x_lo  (16 u32 = 64 x SINT8 in [-127..127], scale 2^(act_max_exp - 140))
//   [32..47]   x_lo2 (16 u32 = 64 x SINT8 in [-127..127], scale 2^(act_max_exp - 147), dx in 7..13)
//   [48]       act_max_exp (i32 bits, biased BF16 effective exponent)
//   [49]       x_deep_mask_lo (lanes 0..31 with dx >= 14)
//   [50]       x_deep_mask_hi (lanes 32..63 with dx >= 14)
//   [51]       act_flags (bit0=is_all_zero, bit1=has_x_lo, bit2=has_deep, bit3=has_nonfin, bit4=has_x_lo2)
const uint FP8_ACT_BLK_STRIDE_U32    = 52u;
const uint FP8_ACT_OFF_X_HI_U32      = 0u;
const uint FP8_ACT_OFF_X_LO_U32      = 16u;
const uint FP8_ACT_OFF_X_LO2_U32     = 32u;
const uint FP8_ACT_OFF_MAX_EXP_U32   = 48u;
const uint FP8_ACT_OFF_DEEP_LO_U32   = 49u;
const uint FP8_ACT_OFF_DEEP_HI_U32   = 50u;
const uint FP8_ACT_OFF_FLAGS_U32     = 51u;

const uint FP8_ACT_FLAG_ALL_ZERO     = 1u << 0u;
const uint FP8_ACT_FLAG_HAS_X_LO     = 1u << 1u;
const uint FP8_ACT_FLAG_HAS_DEEP     = 1u << 2u;
const uint FP8_ACT_FLAG_HAS_NONFIN   = 1u << 3u;
const uint FP8_ACT_FLAG_HAS_X_LO2    = 1u << 4u;

// Extract 4-bit row_anchor_exp (0..15) for row_local in 0..15 from (anchor_word0, anchor_word1).
uint fp8_extract_row_anchor_exp(uint anchor_word0, uint anchor_word1, uint row_local) {
    uint word = ((row_local & 8u) != 0u) ? anchor_word1 : anchor_word0;
    return (word >> ((row_local & 7u) << 2u)) & 0xFu;
}

// Extract packed BF16 scalar weight_scale for `expert_id` from a 2xBF16-per-u32 word.
uint fp8_extract_expert_scale_bf16(uint packed_scale_pair, uint expert_id) {
    return (packed_scale_pair >> ((expert_id & 1u) << 4u)) & 0xFFFFu;
}

// Sentinel indicating a 2D tensor with a single scalar weight_scale in `pc.weight_scale_bf16_u32`.
const uint FP8_EXPERT_DESC_ABSENT_U32 = 0xFFFFFFFFu;

// Core-1.3 pure-integer signed 4x8-bit dot product (Tier C fallback, 0 OpSDot required).
int fp8_swar_sdot4_i8(uint w_quad, uint x_quad) {
    int wi = int(w_quad);
    int xi = int(x_quad);
    return bitfieldExtract(wi, 0, 8) * bitfieldExtract(xi, 0, 8)
         + bitfieldExtract(wi, 8, 8) * bitfieldExtract(xi, 8, 8)
         + bitfieldExtract(wi, 16, 8) * bitfieldExtract(xi, 16, 8)
         + bitfieldExtract(wi, 24, 8) * bitfieldExtract(xi, 24, 8);
}

#include "fp8_exact_decode.glsl"

#endif // NEXTGEN_FP8_SEVEN_OCTAVE_ABI_GLSL
