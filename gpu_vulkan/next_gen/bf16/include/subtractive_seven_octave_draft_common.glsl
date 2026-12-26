// SPDX-License-Identifier: Apache-2.0
// Canonical Pure-Integer Draft Stage-A & GEMV Helpers for Format 10 (`SubtractiveSevenOctave`)
//   Used by: act_preslice_bf16_draft.comp,
//            gemv_bf16_draft_subtractive_seven_octave.comp,
//            gemv_bf16_draft_subtractive_seven_octave_multimode_ragged.comp,
//            subtractive_seven_octave_draft_tier_bc.glsl
//   Calls:   common_abi.glsl (`swar_borrow_free_neg4`, `expand_bytes01_to_ff`, `spread_nibble_to_bytes01`),
//            subtractive_radix128_common.glsl (`normalize_finite_nonzero_bf16`)
//   Proofs:  proofs/BitLock/NextGenSubtractiveSevenOctaveSpec.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Single canonical pure-integer BF16 -> B0_HI SINT8 quantization (`0 OpTypeFloat`, `0 OpUDiv`,
//       `0 Int64`) matching `act_preslice_bf16.comp` bit-for-bit across normals, subnormals, +/-0.0,
//       Inf/NaN, `+255` guard, and signed 8-bit `column_shift` offsets.
//     - Compact 64B-cache-line-aligned Draft Stage-A output layout inside `sliced_act_buf`:
//         Region 0 `[0 .. N * num_blk64 * 16 - 1]`:
//           Even/Odd nibble-aligned `B0_HI` (`16 x u32 = 64 B` per `(tok, blk64)` at `(tok * num_blk64 + blk) << 4u`):
//             word `2*g + 0` = packed 4x SINT8 `[col 8g+0, col 8g+2, col 8g+4, col 8g+6]`
//             word `2*g + 1` = packed 4x SINT8 `[col 8g+1, col 8g+3, col 8g+5, col 8g+7]`
//         Region 1 `[pc.act_b1_or_rem_u32 .. pc.act_b1_or_rem_u32 + N * num_blk64 - 1]`:
//           `block_max_exp` (`int32`, equal to `SUBTRACTIVE_DRAFT_NEG_INF_EXP` when all 64 lanes are zero/non-finite).
#ifndef NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_DRAFT_COMMON_GLSL
#define NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_DRAFT_COMMON_GLSL

#include "subtractive_radix128_common.glsl"

const int  SUBTRACTIVE_DRAFT_NEG_INF_EXP    = -1000000;
const uint SUBTRACTIVE_DRAFT_B0_HI_WORDS    = 16u;

// Compress even-positioned bits within each byte (`bits 0,2,4,6` of bytes 0..3) into the low 4 bits
// of each byte (`bits 0..3`, `8..11`, `16..19`, `24..27`; upper 4 bits of each byte are masked off
// by `spread_nibble_to_bytes01`). Saves 21 VALU ops/tile vs full 16-bit compaction (`0` new constants).
uint draft_pack_even_bits_per_byte_low4(uint even_bits) {
    uint packed = (even_bits | (even_bits >> 1u)) & 0x33333333u;
    return packed | (packed >> 2u);
}

// Compress 16 even-positioned predicate bits (bits 0, 2, ..., 30) into dense low bits [15:0].
uint draft_pack_even_bits_16(uint even_bits) {
    uint packed = draft_pack_even_bits_per_byte_low4(even_bits) & 0x0F0F0F0Fu;
    packed = (packed | (packed >> 4u)) & 0x00FF00FFu;
    return (packed | (packed >> 8u)) & 0x0000FFFFu;
}

// Sign-apply four already byte-aligned 4-bit unsigned magnitudes (`mag4` in [0..15] per byte,
// e.g. `nib_word & 0x0F0F0F0Fu` for even columns or `(nib_word >> 4u) & 0x0F0F0F0Fu` for odd
// columns) into 4 packed SINT8 bytes using canonical borrow-free `swar_borrow_free_neg4`.
uint pack_signed_aligned_nibble_quad(uint mag4, uint sign_nibble4) {
    return swar_borrow_free_neg4(
        mag4,
        expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_nibble4))
    );
}

// Map `col_in_half in [0..31]` to its word offset `[0..7]` inside the Even/Odd `B0_HI` half-block.
uint draft_even_odd_b0_word_offset(uint col_in_half) {
    return ((col_in_half >> 2u) & 6u) | (col_in_half & 1u);
}

// Map `col_in_half in [0..31]` to its bit shift `{0, 8, 16, 24}` inside the Even/Odd `B0_HI` word.
uint draft_even_odd_b0_byte_shift(uint col_in_half) {
    return (col_in_half & 6u) << 2u;
}

// Unpack two consecutive signed 8-bit column shifts for columns `(2 * lane32, 2 * lane32 + 1)`
// from the packed `u32` word at `(blk_idx << 4u) + (lane32 >> 1u)`.
void unpack_col_shift_pair_for_lane32(
    uint packed_shift_word,
    uint lane32,
    out int shift_even,
    out int shift_odd
) {
    uint half_bit_shift = (lane32 & 1u) << 4u;
    int  shifted_pair   = int(packed_shift_word >> half_bit_shift);
    shift_even          = bitfieldExtract(shifted_pair, 0, 8);
    shift_odd           = bitfieldExtract(shifted_pair, 8, 8);
}

// Decode one raw 16-bit BF16 activation element with its optional signed column shift into
// normalized `(exp_shifted, norm_mant, sign_bit)` and its `block_max_exp` contribution
// (including the exact `+255` guard matching `act_preslice_bf16.comp`).
void decode_raw_bf16_for_draft_b0(
    uint raw_bf16,
    int  col_shift_val,
    out bool is_finite_norm,
    out int  exp_shifted,
    out uint norm_mant,
    out uint sign_bit,
    out int  max_exp_contrib
) {
    uint raw_exp    = (raw_bf16 >> 7u) & 0xFFu;
    uint raw_mant   = raw_bf16 & 0x7Fu;
    sign_bit        = (raw_bf16 >> 15u) & 1u;
    is_finite_norm  = false;
    exp_shifted     = SUBTRACTIVE_DRAFT_NEG_INF_EXP;
    norm_mant       = 0u;
    max_exp_contrib = SUBTRACTIVE_DRAFT_NEG_INF_EXP;
    if (raw_exp != 0xFFu && (raw_exp != 0u || raw_mant != 0u)) {
        int  normalized_exp;
        uint normalized_mant;
        normalize_finite_nonzero_bf16(raw_bf16, normalized_exp, normalized_mant);
        exp_shifted       = normalized_exp + col_shift_val;
        norm_mant         = normalized_mant;
        is_finite_norm    = true;
        int plus255_guard = (sign_bit == 0u && normalized_mant == 0xFFu) ? 1 : 0;
        max_exp_contrib   = exp_shifted + plus255_guard;
    }
}

// Quantize one decoded finite BF16 activation into its exact B0_HI signed 8-bit byte (`[-127..+127]`),
// returning the low 8 bits (`0u` when zero, non-finite, or `exp_delta > 7`), bit-for-bit identical
// to `act_preslice_bf16.comp` (`win_idx == 0`, `win_delta_hi == 7`).
uint quantize_draft_b0_hi_byte(
    bool is_finite_norm,
    int  block_max_exp,
    int  exp_shifted,
    uint norm_mant,
    uint sign_bit
) {
    if (!is_finite_norm) {
        return 0u;
    }
    int exp_delta = block_max_exp - exp_shifted;
    if (exp_delta > 7) {
        return 0u;
    }
    uint upshift    = uint(7 - exp_delta);
    int  mag_val    = int(norm_mant << upshift);
    int  sign_mask  = -int(sign_bit);
    int  signed_val = (mag_val ^ sign_mask) - sign_mask;
    int  b_hi       = (signed_val + 128) >> 8;
    return uint(b_hi) & 0xFFu;
}

#endif // NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_DRAFT_COMMON_GLSL
