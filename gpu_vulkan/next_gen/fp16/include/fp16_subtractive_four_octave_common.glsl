// SPDX-License-Identifier: Apache-2.0
// Format 11 (Fp16SubtractiveFourOctave) Shared Pure-Integer Primitives
//   Used by: gpu_vulkan/next_gen/bf16/fp16/{stage_a,gemv,gemm,embed_funnel,epilogue}/*.comp
//   Calls:   subtractive_radix128_common.glsl (same-sign radix-128 & SWAR helpers)
//   Architecture (Core Rules 2, 4, 14):
//     - 4-octave window (delta in [0..3], upshift = 3 - delta) + full ctz (delta in [4..13],
//       ctz >= delta - 3) maps FP16 11-bit significands into exact 14-bit magnitude [0..16,376] <= 16,383.
//     - Row anchor stored as anchor_u8 = (anchor_exp + 64) in [0..254] (255 = empty row),
//       representing value = (-1)^sign * mag * 2^(int(anchor_u8) - 92).
//     - Activation block_max_exp is normalized FP16 effective_exp in [-9..30] + col_shift,
//       representing value = (-1)^sign * mag * 2^(act_block_exp - 28).
//     - Product base exponent = int(anchor_u8) + act_block_exp - 120.
//     - Buffer 2 per-tile residual: dense 4-bit residual_low_nibble (bits 8..5),
//       dense 2-bit residual_pair43 (bits 4..3), dense 1-bit residual_bit2 (bit 2),
//       and ONLY 2 sparse 1-bit streams: bit1 (eff_q < 16) and bit0 (eff_q < 8).
#ifndef NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_COMMON_GLSL
#define NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_COMMON_GLSL

#include "subtractive_radix128_common.glsl"

const int  FP16_SUBTRACTIVE_ANCHOR_BIAS           = 64;
const int  FP16_SUBTRACTIVE_WEIGHT_EXP_OFFSET     = 92;  // anchor_bias(64) + fp16_bias(15) + mant(10) + upshift(3)
const int  FP16_SUBTRACTIVE_ACT_EXP_OFFSET        = 28;  // fp16_bias(15) + mant(10) + upshift(3)
const int  FP16_SUBTRACTIVE_PRODUCT_EXP_OFFSET    = 120; // 92 + 28
const uint FP16_SUBTRACTIVE_MAX_ACT_PAIRS         = 6u;  // 6 * 8 = 48 octaves >= 40 FP16 octaves (+ col_shift headroom)

// Normalize any finite non-zero FP16 bit pattern (all 63,486 normals + subnormals) into:
//   effective_exp in [-9..30], normalized_mantissa in [1024..2047] (implicit leading 1 restored).
// Caller must ensure raw_fp16 is finite and non-zero ((raw_fp16 & 0x7FFFu) != 0 && exp != 31).
void normalize_finite_nonzero_fp16(uint raw_fp16, out int effective_exp, out uint normalized_mantissa) {
    uint raw_exp  = (raw_fp16 >> 10u) & 0x1Fu;
    uint raw_mant = raw_fp16 & 0x3FFu;
    if (raw_exp == 0u) {
        int msb_bit         = findMSB(raw_mant);
        effective_exp       = msb_bit - 9;
        normalized_mantissa = 0x400u | ((raw_mant << uint(10 - msb_bit)) & 0x3FFu);
    } else {
        effective_exp       = int(raw_exp);
        normalized_mantissa = 0x400u | raw_mant;
    }
}

// Reconstruct exact FP16 bit pattern from (sign_bit, effective_exp in [-9..30], mantissa_10bit in [0..1023]).
uint encode_fp16_from_effective_exp(uint sign_bit, int effective_exp, uint mantissa_10bit) {
    if (effective_exp >= 1) {
        return (sign_bit << 15u) | (uint(effective_exp) << 10u) | (mantissa_10bit & 0x3FFu);
    }
    uint shift_right = uint(1 - effective_exp);
    if (shift_right >= 11u) return sign_bit << 15u;
    uint subnormal_mant = (0x400u | (mantissa_10bit & 0x3FFu)) >> shift_right;
    return (sign_bit << 15u) | (subnormal_mant & 0x3FFu);
}

// Slice one pre-normalized FP16 deep_norm_entry (`mant11 | (sign << 11) | (exp_delta << 16)`, `0u` if inactive)
// into same-sign subtractive radix-128 `(high_limb, low_limb)` for 4-octave window `[win_delta_lo .. win_delta_hi]`
// and deposit the resulting signed bytes into `packed_high` and `packed_low` at `byte_shift` (`0, 8, 16, 24`).
void accumulate_fp16_deep_norm_entry_lane(
    uint deep_entry,
    int  win_delta_lo,
    int  win_delta_hi,
    uint byte_shift,
    inout uint packed_high,
    inout uint packed_low
) {
    uint mant11    = deep_entry & 0x7FFu;
    int  exp_delta = int(deep_entry >> 16u);
    if (mant11 != 0u && exp_delta >= win_delta_lo && exp_delta <= win_delta_hi) {
        uint upshift = uint(win_delta_hi - exp_delta);
        uint mag     = mant11 << upshift;
        uint sign_b  = (deep_entry >> 11u) & 1u;
        int  hi_limb;
        int  lo_limb;
        reconstruct_subtractive_radix128_from_mag_sign(mag, sign_b, hi_limb, lo_limb);
        packed_high |= (uint(hi_limb) & 0xFFu) << byte_shift;
        packed_low  |= (uint(lo_limb) & 0xFFu) << byte_shift;
    }
}

// Combine rounded quotient, signed 4-bit residual nibble, dense pair43 (bits 4..3), dense bit2,
// and sparse bit1/bit0 into exact unsigned 14-bit magnitude in [0, 16376].
uint combine_fp16_subtractive_four_octave_magnitude(
    uint rounded_quotient,
    uint residual_low_nibble,
    uint residual_pair43,
    uint residual_bit2,
    uint residual_bit1,
    uint residual_bit0
) {
    int signed_low_nibble = bitfieldExtract(int(residual_low_nibble), 0, 4);
    return uint((int(rounded_quotient) << 9) + (signed_low_nibble << 5))
         | ((residual_pair43 & 3u) << 3u)
         | ((residual_bit2 & 1u) << 2u)
         | ((residual_bit1 & 1u) << 1u)
         | (residual_bit0 & 1u);
}

// Compute 8-lane FP16 sparse cutoff masks (`bit1`: eff_q < 16, `bit0`: eff_q < 8) and raw 0x11111111u
// escape nibble mask (`q == 15`) in pure borrow-free 8-nibble SWAR (0 escape dependency).
void build_fp16_subtractive_eight_nibble_masks_raw_esc(
    uint quotient_word,
    uint residual_word,
    out uint bit1_mask8,
    out uint bit0_mask8,
    out uint escape_nib_mask
) {
    uint residual_sign_nib = (residual_word >> 3u) & 0x11111111u;
    uint inv_adjusted_q    = ~(quotient_word - residual_sign_nib);
    uint mask_bit1_nib     = (inv_adjusted_q >> 3u) & 0x11111111u;
    uint mask_bit0_nib     = mask_bit1_nib & (inv_adjusted_q >> 2u);
    escape_nib_mask        = quotient_word & (quotient_word >> 1u) & (quotient_word >> 2u)
                           & (quotient_word >> 3u) & 0x11111111u;
    uint s1_b1 = (mask_bit1_nib | (mask_bit1_nib >> 3u)) & 0x03030303u;
    uint s2_b1 = (s1_b1 | (s1_b1 >> 6u)) & 0x000F000Fu;
    bit1_mask8 = (s2_b1 | (s2_b1 >> 12u)) & 0xFFu;
    uint s1_b0 = (mask_bit0_nib | (mask_bit0_nib >> 3u)) & 0x03030303u;
    uint s2_b0 = (s1_b0 | (s1_b0 >> 6u)) & 0x000F000Fu;
    bit0_mask8 = (s2_b0 | (s2_b0 >> 12u)) & 0xFFu;
}

// Spread 4 packed 2-bit values (low 8 bits of `pair43_byte`) into byte positions {0, 8, 16, 24} shifted left by 3
// (bits 4..3 of each byte). Pure 4-op SWAR, 0 branches, 0 popcount.
uint spread_four_pair43_to_bytes_shl3(uint pair43_byte) {
    uint spread_half = (pair43_byte & 0x0Fu) | ((pair43_byte & 0xF0u) << 12u);
    uint spread_byte = (spread_half & 0x00030003u) | ((spread_half & 0x000C000Cu) << 6u);
    return spread_byte << 3u;
}

// Spread 4 packed 1-bit values (low 4 bits of `bit2_nib`) into byte positions {0, 8, 16, 24} shifted left by 2
// (bit 2 of each byte).
uint spread_four_bit2_to_bytes_shl2(uint bit2_nib) {
    return spread_nibble_to_bytes01(bit2_nib) << 2u;
}

#endif // NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_COMMON_GLSL
