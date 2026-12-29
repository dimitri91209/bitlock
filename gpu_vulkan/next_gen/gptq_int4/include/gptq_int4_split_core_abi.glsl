// SPDX-License-Identifier: Apache-2.0
// Dedicated ABI & Pure-Integer Helpers for FormatId::GptqInt4SplitThreeBitCore
//   - SpecId 0..5 dynamic hardware specialization (Core Rule 16, 0 #ifdef wave/WG variants)
//   - Dedicated 88 B (22 x u32 <= 128 B) GptqInt4PushConstants (0 hijacked fields, Core Rule 4)
//   - Exact FP16 scale & BF16 activation integer unpackers (0 OpTypeFloat, 0 Int64, 0 u128)
//   - Shift-UB-safe 3-bit escape stream reader & q3/esc3 -> q4 bijection
//
// Used by: gpu_vulkan/next_gen/gptq_int4/{stage_a,gemv,gemm}/*.comp
// Calls:   common_abi.glsl (with NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK defined)
#ifndef NEXTGEN_GPTQ_INT4_SPLIT_CORE_ABI_GLSL
#define NEXTGEN_GPTQ_INT4_SPLIT_CORE_ABI_GLSL

#define NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK 1
#include "common_abi.glsl"

// Dedicated 112 B (28 x u32 <= 128 B) push constants for GPTQ INT4 Split 3-Bit Core.
layout(push_constant) uniform GptqInt4PushConstants {
    uint num_rows;                 // M (output rows)
    uint num_tokens;               // N (batch / burst tokens or assignment count)
    uint num_cols;                 // K (input columns)
    uint num_blk64;                // ceil(K / 64)

    uint flags;                    // dtype + GPTQ_PC_FLAG_* bits
    uint group_size;               // GPTQ group size (typically 128)
    uint num_groups;               // K / group_size
    uint num_m_tiles;              // ceil(M / 16)

    uint uniform_zero_point;       // uniform zp in [0..16] when GPTQ_PC_FLAG_UNIFORM_QZEROS is set
    uint core3_tiles_word_off;     // Buffer 1 word offset of [num_experts, num_m_tiles, num_blk64, 96] core3 tiles
    uint scales_fp16_word_off;     // Buffer 1 word offset of [num_experts, num_m_tiles, num_groups, 8] FP16 scales
    uint qzeros_word_off;          // Buffer 1 word offset of per-(expert, m_tile, group) packed qzeros (or ABSENT)

    uint col_perm_word_off;        // Buffer 1 / Aux word offset of u16 col_perm[K] (or ABSENT)
    uint bias_fp16_word_off;       // Buffer 1 word offset of FP16 bias[M] (or ABSENT)
    uint tile_esc_dir_word_off;    // Buffer 2 word offset of [num_experts, num_m_tiles * num_blk64] esc_stream word offsets
    uint esc_stream_word_off;      // Buffer 2 word offset of packed 3-bit escape stream

    uint split_k_slices;           // Split-K slice count (1 when non-Split-K)
    uint split_k_tiles_per_slice;  // 64-col blocks per Split-K slice
    uint in_row_stride_u32;        // input activation stride in u32 words per token
    uint out_row_stride_u32;       // output activation stride in u32 words per token

    uint token_offset;             // starting token / assignment index in input/output buffers
    uint act_block_stride_u32;     // Stage A output stride in u32 words per (tok, blk64)

    uint num_experts_or_groups;    // expert count (direct) or max_groups (cap4 grouped CoopMat)
    uint tiles_per_expert;         // num_m_tiles * num_blk64
    uint scales_per_expert_u32;    // num_m_tiles * num_groups * 8
    uint qzeros_per_expert_u32;    // num_m_tiles * num_groups * 2 (0 when uniform)
    uint esc_dir_per_expert_u32;   // num_m_tiles * num_blk64
    uint aux_word_offset;          // word offset into binding 5 routing buffer for 3D MoE
} gpc;

// Push-constant flag bits (disjoint from dtype bits 0..7)
const uint GPTQ_PC_FLAG_UNIFORM_QZEROS   = 1u << 8u;
const uint GPTQ_PC_FLAG_HAS_NONZERO_BIAS = 1u << 9u;
const uint GPTQ_PC_FLAG_HAS_COL_PERM     = 1u << 10u;
const uint GPTQ_PC_FLAG_QZEROS_PLUS_ONE  = 1u << 11u;
const uint GPTQ_PC_FLAG_IS_SPLIT_K_PASS1 = 1u << 12u;
const uint GPTQ_PC_FLAG_IS_DRAFT_MODE    = 1u << 13u;
const uint GPTQ_PC_FLAG_IS_MOE_3D        = 1u << 14u;
const uint GPTQ_PC_FLAG_KULISCH_SLOT_1   = 1u << 29u;

uint gptq_out_dtype() { return gpc.flags & 0xFu; }
uint gptq_act_dtype() { return (gpc.flags >> 4u) & 0xFu; }

// Stage A Draft block layout (20 u32 = 80 B per (tok, blk64)):
//   [0]      block_max_exp (int, -1000000 when all-zero)
//   [1]      act_sum_i32 (int, sum of 64 x_s8 values)
//   [2]      block_flags (bit 0 = is_all_zero)
//   [3]      reserved_align_zero (0)
//   [4..19]  x_s8[64] packed as 16 u32
const uint GPTQ_DRAFT_ACT_BLK_STRIDE_U32 = 20u;
const uint GPTQ_DRAFT_ACT_OFF_EXP        = 0u;
const uint GPTQ_DRAFT_ACT_OFF_SUM        = 1u;
const uint GPTQ_DRAFT_ACT_OFF_FLAGS      = 2u;
const uint GPTQ_DRAFT_ACT_OFF_X_S8       = 4u;

// Stage A Verify exact block layout (100 u32 = 400 B per (tok, blk64)):
//   [0]      block_max_exp (int, virtual normal BF16 max exp, -1000000 when all-zero)
//   [1]      block_flags (bit 0 = is_all_zero, bit 1 = has_deep_bf16 [delta>=14], bit 2 = has_a23 [delta 7..13])
//   [2]      deep_mask_lo (bits 0..31: columns 0..31 with delta >= 14)
//   [3]      deep_mask_hi (bits 0..31: columns 32..63 with delta >= 14)
//   [4..19]  a0_s8[64] packed as 16 u32 (delta 0..6, top 7 bits in [-127..+127])
//   [20..35] a1_s8[64] packed as 16 u32 (delta 0..6, low 7 bits in [-127..+127])
//   [36..51] a2_s8[64] packed as 16 u32 (delta 7..13, top 7 bits in [-127..+127])
//   [52..67] a3_s8[64] packed as 16 u32 (delta 7..13, low 7 bits in [-127..+127])
//   [68..99] deep_bf16[64] packed as 32 u32 (exact raw16 BF16 for delta >= 14, 0 otherwise)
const uint GPTQ_VERIFY_ACT_BLK_STRIDE_U32 = 100u;
const uint GPTQ_VERIFY_ACT_OFF_EXP        = 0u;
const uint GPTQ_VERIFY_ACT_OFF_FLAGS      = 1u;
const uint GPTQ_VERIFY_ACT_OFF_DEEP_LO    = 2u;
const uint GPTQ_VERIFY_ACT_OFF_DEEP_HI    = 3u;
const uint GPTQ_VERIFY_ACT_OFF_A0_S8      = 4u;
const uint GPTQ_VERIFY_ACT_OFF_A1_S8      = 20u;
const uint GPTQ_VERIFY_ACT_OFF_A2_S8      = 36u;
const uint GPTQ_VERIFY_ACT_OFF_A3_S8      = 52u;
const uint GPTQ_VERIFY_ACT_OFF_DEEP_BF16  = 68u;

const uint GPTQ_ACT_FLAG_ALL_ZERO = 1u << 0u;
const uint GPTQ_ACT_FLAG_HAS_DEEP = 1u << 1u;
const uint GPTQ_ACT_FLAG_HAS_A23  = 1u << 2u;

// Core3 tile stride in Buffer 1: 96 u32 words = 384 B per [16 x 64] tile (3.0 bpw exact).
const uint GPTQ_CORE3_TILE_WORDS_U32 = 96u;
// Per-(m_tile, group) FP16 scales stride: 16 FP16 values = 8 u32 words = 32 B.
const uint GPTQ_SCALE_GROUP_TILE_WORDS_U32 = 8u;
// Per-(m_tile, group) packed 4-bit qzeros stride: 16 nibbles = 2 u32 words = 8 B.
const uint GPTQ_QZERO_GROUP_TILE_WORDS_U32 = 2u;

// Exact integer decode of IEEE-754 FP16 into signed 11-bit mantissa and binary exponent:
//   value = signed_mant11 * 2^exp2  (|signed_mant11| <= 2047)
void decode_fp16_exact(uint raw16, out int signed_mant11, out int exp2) {
    uint sign_bit = (raw16 >> 15u) & 1u;
    uint exp_bits = (raw16 >> 10u) & 0x1Fu;
    uint frac10   = raw16 & 0x3FFu;
    if ((exp_bits | frac10) == 0u || exp_bits == 31u) {
        signed_mant11 = 0;
        exp2 = 0;
        return;
    }
    int mag;
    if (exp_bits == 0u) {
        mag = int(frac10);
        exp2 = -24;
    } else {
        mag = int(1024u + frac10);
        exp2 = int(exp_bits) - 25;
    }
    signed_mant11 = (sign_bit != 0u) ? -mag : mag;
}

// Exact integer virtual-normal decode of finite non-zero BF16:
//   value = (-1)^sign_bit * v_mant8 * 2^(eff_exp - 134), with v_mant8 in [128..255]
//   Normal (exp in 1..254): eff_exp = exp, v_mant8 = 128 + frac7.
//   Subnormal (exp == 0, frac7 != 0): shift left by (7 - findMSB(frac7)) so v_mant8 in [128..255].
void decode_bf16_virtual_normal(uint raw16, out uint sign_bit, out int eff_exp, out uint v_mant8) {
    sign_bit = (raw16 >> 15u) & 1u;
    uint exp_bits = (raw16 >> 7u) & 0xFFu;
    uint frac7    = raw16 & 0x7Fu;
    if (exp_bits == 0u) {
        if (frac7 == 0u) {
            eff_exp = -1000000;
            v_mant8 = 0u;
            return;
        }
        int msb = findMSB(frac7);
        int sh  = 7 - msb;
        v_mant8 = frac7 << uint(sh);
        eff_exp = 1 - sh;
    } else {
        v_mant8 = 128u + frac7;
        eff_exp = int(exp_bits);
    }
}

// Exact integer virtual-normal decode of finite non-zero FP16:
//   value = (-1)^sign_bit * v_mant11 * 2^(eff_exp - 25), with v_mant11 in [1024..2047]
void decode_fp16_virtual_normal(uint raw16, out uint sign_bit, out int eff_exp, out uint v_mant11) {
    sign_bit = (raw16 >> 15u) & 1u;
    uint exp_bits = (raw16 >> 10u) & 0x1Fu;
    uint frac10   = raw16 & 0x3FFu;
    if (exp_bits == 0u) {
        if (frac10 == 0u) {
            eff_exp = -1000000;
            v_mant11 = 0u;
            return;
        }
        int msb = findMSB(frac10);
        int sh  = 10 - msb;
        v_mant11 = frac10 << uint(sh);
        eff_exp  = 1 - sh;
    } else {
        v_mant11 = 1024u + frac10;
        eff_exp  = int(exp_bits);
    }
}

// Exact integer decode of BF16 into signed 8-bit mantissa + binary exponent:
//   value = signed_mant8 * 2^exp2
void decode_bf16_signed_exact(uint raw16, out int signed_mant8, out int exp2) {
    uint sign_bit = (raw16 >> 15u) & 1u;
    uint exp_bits = (raw16 >> 7u) & 0xFFu;
    uint frac7    = raw16 & 0x7Fu;
    if ((exp_bits | frac7) == 0u || exp_bits == 255u) {
        signed_mant8 = 0;
        exp2 = 0;
        return;
    }
    int mag;
    if (exp_bits == 0u) {
        mag = int(frac7);
        exp2 = -133;
    } else {
        mag = int(128u + frac7);
        exp2 = int(exp_bits) - 134;
    }
    signed_mant8 = (sign_bit != 0u) ? -mag : mag;
}

// Unified exact decode of deep_raw16 activation entry (BF16 or FP16).
void decode_act16_signed_exact(uint raw16, bool is_fp16, out int signed_mant, out int exp2) {
    if (is_fp16) {
        decode_fp16_exact(raw16, signed_mant, exp2);
    } else {
        decode_bf16_signed_exact(raw16, signed_mant, exp2);
    }
}

// Reconstruct exact 4-bit unsigned nibble q in [0..15] from core3 in [0..7] and esc3 in [0..4].
uint reconstruct_gptq_nibble(uint core3, uint esc3) {
    if (core3 == 0u) return 4u - esc3;
    if (core3 == 7u) return 11u + esc3;
    return core3 + 4u;
}

// Pure-integer SWAR 4x8 signed dot product (Tier C Core-1.3 fallback, 0 OpSDot).
int swar_dot_4x8_s8(uint a_packed, uint b_packed) {
    int a0 = bitfieldExtract(int(a_packed), 0,  8);
    int b0 = bitfieldExtract(int(b_packed), 0,  8);
    int a1 = bitfieldExtract(int(a_packed), 8,  8);
    int b1 = bitfieldExtract(int(b_packed), 8,  8);
    int a2 = bitfieldExtract(int(a_packed), 16, 8);
    int b2 = bitfieldExtract(int(b_packed), 16, 8);
    int a3 = bitfieldExtract(int(a_packed), 24, 8);
    int b3 = bitfieldExtract(int(b_packed), 24, 8);
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

// Shift-UB-safe 3-bit read from a packed LSB-first u32 stream (0 shift >= 32 UB).
uint read_3bits_from_pair(uint word_lo, uint word_hi, uint bit_in_word) {
    uint shifted = word_lo >> bit_in_word;
    if (bit_in_word > 29u) {
        shifted |= word_hi << (32u - bit_in_word);
    }
    return shifted & 7u;
}

// Convert signed 32-bit integer * signed 32-bit integer via imulExtended into uvec2 (lo, hi)
// in two's-complement 64-bit form (0 shaderInt64).
uvec2 s64_mul_i32_i32(int lhs, int rhs) {
    int hi_signed;
    int lo_signed;
    imulExtended(lhs, rhs, hi_signed, lo_signed);
    return uvec2(uint(lo_signed), uint(hi_signed));
}

#endif // NEXTGEN_GPTQ_INT4_SPLIT_CORE_ABI_GLSL
