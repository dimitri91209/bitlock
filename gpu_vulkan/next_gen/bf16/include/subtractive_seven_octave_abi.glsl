// SPDX-License-Identifier: Apache-2.0
// Dedicated Vulkan 1.3+ / SPIR-V 1.6 ABI Header for Format 10 (SubtractiveSevenOctave)
//   Used by: gpu_vulkan/next_gen/{embed_funnel,gemm,gemv,moe}/*subtractive_seven_octave*.comp
//   Calls:   common_abi.glsl (shared SpecId 0..5, flags, Stage A offsets, SWAR & Core-1.3 dot helpers)
//   Spec:    subformat-research/strict_3pass_6oct_research/STRICT_3PASS_6OCT_OFFLINE_SPEC.md
//   Architecture (Core Rules 2, 4, 16):
//     - Dedicated 112 B (28 x u32 <= 128 B) SubtractiveSevenOctavePushConstants keeping words
//       0..9, 12..17, 19..22, 24..26 slot-aligned with MatrixPushConstants so shared Stage A and
//       epilogue_subtractive_splitk_rne stay 100% compatible while every Format-10 field carries
//       an explicit plain-English name (0 hijacked CSR, scale, split-K, or padding slots).
//     - Explicit Buffer 1 / Buffer 2 header word-offset constants matching
//       SubtractiveSevenOctaveBuffer1Header and SubtractiveSevenOctaveBuffer2Header word-for-word.
#ifndef NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_ABI_GLSL
#define NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_ABI_GLSL

#define NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
#include "common_abi.glsl"

#ifndef SUBTRACTIVE_CUSTOM_PUSH_CONSTANT_BLOCK
// Dedicated 112 B (28 x u32) Push Constants for FormatId::Bf16SubtractiveSevenOctave (10).
layout(push_constant) uniform SubtractiveSevenOctavePushConstants {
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
    uint deep_output_slice_base;
    uint nonfinite_table_word_off;
    // +48..+60
    uint buf2_tile_off_u32;
    uint buf2_tiles_data_u32;
    uint act_b1_or_rem_u32;
    uint act_xT_u32;
    // +64..+76
    uint out_row_stride_u32;
    uint bias_word_offset;
    uint activation_pair_index;
    uint moe_expert_desc_u32;
    // +80..+92
    uint num_m_tiles;
    uint recip_num_blk64_mul;
    uint recip_num_blk64_shift;
    uint deep_bands_dir_word_off;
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
#endif

// SubtractiveSevenOctaveBuffer1Header (16 x u32 = 64 B) word offsets inside primary_weight_buf
const uint SUBTRACTIVE_BUF1_WORD_NONFINITE_TABLE_OFF     = 9u;
const uint SUBTRACTIVE_BUF1_WORD_NONFINITE_COUNT         = 12u;
const uint SUBTRACTIVE_BUF1_WORD_SUPERBLOCK_MODE_DIR_OFF = 15u;

// SubtractiveSevenOctaveBuffer2Header (6 x u32 = 24 B) word offsets inside secondary_weight_buf
const uint SUBTRACTIVE_BUF2_WORD_DEEP_BANDS_DIR_OFF      = 4u;
const uint SUBTRACTIVE_BUF2_WORD_DEEP_BANDS_GROUPS_OFF   = 5u;

// Deep-activation (pair_idx in 1..=32, 14..461 octaves below block_max_exp) per-(tok, blk64) fields
// stored inside unused words [4..71] of `ACT_BLK_STRIDE_U32 = 196` in `sliced_act_buf` (`0` extra VRAM):
//   word 4: `block_deep_pair_mask` (bit `pair_idx - 1` set for active `pair_idx in 1..=32`, written unconditionally)
//   words 8..71 (`64 x u32`, written ONLY when `block_deep_pair_mask != 0`):
//     `deep_norm_entry = local_mant8 | (local_sign << 8u) | (uint(exp_delta) << 16u)` (0u if lane fits in pair 0)
const uint SUBTRACTIVE_ACT_OFF_DEEP_PAIR_MASK_U32 = 4u;
const uint SUBTRACTIVE_ACT_OFF_DEEP_ENTRIES_U32   = 8u;

// Per-token Stage A layout mode for 3D MoE (`flags[31:30] = 2u`):
// writes pair = 0 A0/A1 high & low SINT8x4 words directly inside each (tok, blk64)'s
// existing 196-word record (`[72..135]`, 0 extra VRAM, 0 cross-token exponent coupling).
const uint PC_ACT_LAYOUT_MODE_MOE_PER_TOKEN    = 2u;
const uint SUBTRACTIVE_ACT_OFF_MOE_A0_HIGH_U32 = 72u;
const uint SUBTRACTIVE_ACT_OFF_MOE_A0_LOW_U32  = 88u;
const uint SUBTRACTIVE_ACT_OFF_MOE_A1_HIGH_U32 = 104u;
const uint SUBTRACTIVE_ACT_OFF_MOE_A1_LOW_U32  = 120u;

// Format 10 standalone non-finite (±Inf / NaN) fixup pass constants & flag bits
// (valid when pc_format_id() == FMT_BF16_SUBTRACTIVE_SEVEN_OCTAVE):
//   - Bit 28: self-reset indirect dispatch slot `[0, 1, 1, 0]` on final completing WG.
//   - Bits [23:20]: concurrent consumer count sharing this indirect slot (`0` or `1` -> 1 consumer = 64 WGs).
const uint SUBTRACTIVE_NONFINITE_INDIRECT_WGS      = 64u;
const uint PC_FLAG_RESET_NONFINITE_INDIRECT        = 1u << 28u;
const uint PC_FLAG_SUBTRACTIVE_KULISCH_SLOT_1      = 1u << 26u; // bit 26 free on Format 10 (bit 29 = HAS_NON_PRIMARY_MODES)
const uint PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT = 20u;

// Spec §4 Stage A -> Verify `act_meta_buf` (binding 3) layout constants:
//   - word 4:    `deep_active_token_tiles` (0 when no deep activation pair is active; set via atomicExchange)
//   - word 8+:   indirect dispatch command slots for deep bands / deep activation pairs
//   - word 64+:  per-(group_idx, token_tile_idx) 32-word (`128 B` cache-line aligned) summary records:
//                  [+0]:       tile_group_deep_pair_mask (bit pair_idx-1 for active pair_idx in 1..32)
//                  [+1]:       tile_group_pair0_a1_mask (bit blk_local if any valid token in tile has A1)
//                  [+2]:       tile_group_pair0_nonzero_mask (bit blk_local if any valid token in tile is pair-0 nonzero)
//                  [+3]:       tile_group_deep_blk_mask (bit blk_local if block has any active deep pair)
//                  [+4..+19]:  smem_tok_exp[0..15] (per-token group block_max_exp, 0 for padded slots)
//                  [+20..+27]: per-half-block (`kh_idx = blk_local * 2 + k_half` in 0..3 for G <= 2)
//                              32-bit `kh_deep_a0_mask` (even) and `kh_deep_a1_mask` (odd)
//                  [+28]:      kh01_deep_tok_mask16 (`kh0_tok16 | (kh1_tok16 << 16u)`)
//                  [+29]:      kh23_deep_tok_mask16 (`kh2_tok16 | (kh3_tok16 << 16u)`)
//                  [+30]:      group_deep_a0_pair_mask (union of active deep A_{2p} pairs across group)
//                  [+31]:      group_deep_a1_pair_mask (union of active deep A_{2p+1} pairs across group)
const uint SUBTRACTIVE_ACT_META_BASE_U32            = 64u;
const uint SUBTRACTIVE_ACT_META_GROUP_STRIDE_U32    = 32u;
const uint SUBTRACTIVE_MAX_ACT_PAIRS                = 33u;

const uint SUBTRACTIVE_ACT_META_OFF_DEEP_PAIR_MASK_U32       = 0u;
const uint SUBTRACTIVE_ACT_META_OFF_PAIR0_A1_MASK_U32        = 1u;
const uint SUBTRACTIVE_ACT_META_OFF_PAIR0_NONZERO_MASK_U32   = 2u;
const uint SUBTRACTIVE_ACT_META_OFF_DEEP_BLK_MASK_U32        = 3u;
const uint SUBTRACTIVE_ACT_META_OFF_TOK_EXP_BASE_U32         = 4u;
const uint SUBTRACTIVE_ACT_META_OFF_KH_DEEP_MASK_BASE_U32    = 20u;
const uint SUBTRACTIVE_ACT_META_OFF_KH0_DEEP_A0_MASK_U32     = 20u;
const uint SUBTRACTIVE_ACT_META_OFF_KH0_DEEP_A1_MASK_U32     = 21u;
const uint SUBTRACTIVE_ACT_META_OFF_KH1_DEEP_A0_MASK_U32     = 22u;
const uint SUBTRACTIVE_ACT_META_OFF_KH1_DEEP_A1_MASK_U32     = 23u;
const uint SUBTRACTIVE_ACT_META_OFF_KH2_DEEP_A0_MASK_U32     = 24u;
const uint SUBTRACTIVE_ACT_META_OFF_KH2_DEEP_A1_MASK_U32     = 25u;
const uint SUBTRACTIVE_ACT_META_OFF_KH3_DEEP_A0_MASK_U32     = 26u;
const uint SUBTRACTIVE_ACT_META_OFF_KH3_DEEP_A1_MASK_U32     = 27u;
const uint SUBTRACTIVE_ACT_META_OFF_KH01_DEEP_TOK_MASK16_U32 = 28u;
const uint SUBTRACTIVE_ACT_META_OFF_KH23_DEEP_TOK_MASK16_U32 = 29u;
const uint SUBTRACTIVE_ACT_META_OFF_GROUP_DEEP_A0_MASK_U32   = 30u;
const uint SUBTRACTIVE_ACT_META_OFF_GROUP_DEEP_A1_MASK_U32   = 31u;
// Read-only per-(group_idx, token_tile_idx) non-finite flag packed into unused bit 31 of word +31
// (GROUP_DEEP_A1_MASK uses only bits 0..17; eliminates sibling Pass-1.5 reset races).
const uint SUBTRACTIVE_ACT_META_FLAG_HAS_NONFINITE           = 1u << 31u;

#endif // NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_ABI_GLSL
