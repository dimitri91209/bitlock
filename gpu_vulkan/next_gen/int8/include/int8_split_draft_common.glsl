// SPDX-License-Identifier: Apache-2.0
// Shared Pure-Integer Primitives for Format 7 (Int8Centered7BitSwarTile / Split-Draft INT8)
//   Used by: gpu_vulkan/next_gen/int8/{gemv,gemm,epilogue}/*.comp
//   Calls:   sticky_i64_uvec2.glsl (0 u128, 0 Int64, 0 OpTypeFloat)
//   Proofs:  proofs/BitLock/NextGenInt8SplitDraftSpec.lean
//   Core Rule 2: Define once, import everywhere (zero duplicated unpack or scale helpers).
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_COMMON_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_COMMON_GLSL

// Unpack 4 adjacent 4-bit Draft codes (packed in low 16 bits of `nibble_quad16`) into 4 packed
// signed int8 Draft weights (`w_draft in [-18, +18]`, representing `4 * w_draft`):
//   code4 == 0  -> -18 (mean of negative outliers w in [-128, -57] is -72 = 4 * -18)
//   code4 == 15 -> +18 (mean of positive outliers w in [+56, +127] is +70 ~ 4 * +18)
//   code4 in 1..14 -> 2 * code4 - 15 in {-13, -11, ..., +13} (midpoint of [8*(code4-8), 8*(code4-8)+7])
// 100% branchless, carry-free, borrow-free 4-lane SWAR (0 v_cndmask, 0 branches).
uint unpack_int8_draft_quad_swar(uint nibble_quad16) {
    uint spread_half = (nibble_quad16 & 0x00FFu) | ((nibble_quad16 & 0xFF00u) << 8u);
    uint n4          = (spread_half & 0x000F000Fu) | ((spread_half & 0x00F000F0u) << 4u);
    uint is_zero     = (((n4 | (n4 >> 1u) | (n4 >> 2u) | (n4 >> 3u)) & 0x01010101u) ^ 0x01010101u);
    uint is_fifteen  = (n4 & (n4 >> 1u) & (n4 >> 2u) & (n4 >> 3u)) & 0x01010101u;
    uint shifted     = (n4 << 1u) + 0x11111111u + (is_fifteen * 3u) - (is_zero * 3u);
    return ((shifted | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

// Compute 8-bit escape mask for 8 packed 4-bit codes in `nib_word`:
// bit `i` is 1 iff nibble `i` is `0` (negative escape) or `15` (positive escape).
uint int8_split_escape_mask8(uint nib_word) {
    uint all_ones  = nib_word & (nib_word >> 1u);
    all_ones       = all_ones & (all_ones >> 2u) & 0x11111111u;
    uint any_ones  = nib_word | (nib_word >> 1u);
    any_ones       = (any_ones | (any_ones >> 2u)) & 0x11111111u;
    uint all_zeros = any_ones ^ 0x11111111u;
    uint esc_raw   = all_ones | all_zeros;
    esc_raw        = (esc_raw | (esc_raw >> 3u)) & 0x03030303u;
    esc_raw        = (esc_raw | (esc_raw >> 6u)) & 0x000F000Fu;
    return (esc_raw | (esc_raw >> 12u)) & 0xFFu;
}

#ifdef NEXTGEN_STICKY_I64_UVEC2_GLSL
// Multiply an exact StickyAccI64 by a raw BF16 per-row weight_scale (`scale_bf16` in low 16 bits).
// Uses pure 32-bit `umulExtended` (`62b * 8b < 2^70`, shifted back to `< 2^62` with sticky LSB).
// Exact IEEE-754 non-finite and signed-zero handling; 0 OpTypeFloat, 0 Int64, 0 u128.
StickyAccI64 sticky_i64_mul_bf16_scale(StickyAccI64 acc, uint scale_bf16) {
    uint scale_sign = (scale_bf16 >> 15u) & 1u;
    uint scale_exp  = (scale_bf16 >> 7u) & 0xFFu;
    uint scale_mant = scale_bf16 & 0x7Fu;
    uint acc_sign   = ((acc.flags & STICKY64_FLAG_NEG_INF) != 0u) ? 1u : (acc.flags & STICKY64_FLAG_SIGN);
    uint out_sign   = acc_sign ^ scale_sign;

    bool acc_is_nonfin = (acc.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u;
    if (acc_is_nonfin || scale_exp == 0xFFu) {
        if ((acc.flags & STICKY64_FLAG_NAN) != 0u || (scale_exp == 0xFFu && scale_mant != 0u)) {
            StickyAccI64 nan_acc = sticky_i64_zero();
            nan_acc.flags = STICKY64_FLAG_NAN;
            return nan_acc;
        }
        // Bug S4b: +/-Inf scale * finite DIRTY accumulator must force cold 640-bit Kulisch
        // because the exact pre-rounded sum may be zero (0 * Inf -> NaN) or opposite-signed.
        if (scale_exp == 0xFFu && !acc_is_nonfin && (acc.flags & STICKY64_FLAG_DIRTY) != 0u) {
            StickyAccI64 cold_acc = sticky_i64_zero();
            cold_acc.flags = out_sign | STICKY64_FORCE_COLD_FLAGS;
            return cold_acc;
        }
        bool acc_is_zero   = ((acc.flags & STICKY64_FLAG_NONZERO) == 0u) && !acc_is_nonfin;
        bool scale_is_zero = (scale_exp == 0u && scale_mant == 0u);
        if (acc_is_zero || scale_is_zero) {
            StickyAccI64 nan_acc = sticky_i64_zero();
            nan_acc.flags = STICKY64_FLAG_NAN;
            return nan_acc;
        }
        StickyAccI64 inf_acc = sticky_i64_zero();
        inf_acc.flags = (out_sign != 0u) ? (STICKY64_FLAG_NEG_INF | STICKY64_FLAG_SIGN) : STICKY64_FLAG_POS_INF;
        return inf_acc;
    }

    // Exact +/-0.0 scale * finite accumulator -> clean zero.
    if ((scale_exp | scale_mant) == 0u) {
        StickyAccI64 zero_acc = sticky_i64_zero();
        zero_acc.flags = out_sign;
        return zero_acc;
    }
    // Bug S4a: finite non-zero scale * dirty zero must preserve DIRTY + force-cold flags.
    if ((acc.flags & STICKY64_FLAG_NONZERO) == 0u) {
        StickyAccI64 zero_acc = sticky_i64_zero();
        zero_acc.flags = ((acc.flags & STICKY64_FLAG_DIRTY) != 0u)
            ? (out_sign | STICKY64_FORCE_COLD_FLAGS)
            : out_sign;
        return zero_acc;
    }

    int  eff_exp;
    uint norm_mant;
    if (scale_exp == 0u) {
        int msb_bit = findMSB(scale_mant);
        eff_exp     = msb_bit - 6;
        norm_mant   = 0x80u | ((scale_mant << uint(7 - msb_bit)) & 0x7Fu);
    } else {
        eff_exp   = int(scale_exp);
        norm_mant = 0x80u | scale_mant;
    }

    // 62-bit acc.mag * 8-bit norm_mant -> <= 70-bit unsigned product (top_word:mid_word:low_lo, top_word < 64)
    uint low_hi, low_lo;
    uint high_hi, high_lo;
    umulExtended(acc.mag.x, norm_mant, low_hi, low_lo);
    umulExtended(acc.mag.y, norm_mant, high_hi, high_lo);
    uint carry_mid;
    uint mid_word = uaddCarry(high_lo, low_hi, carry_mid);
    uint top_word = high_hi + carry_mid;

    int  scale_shift_exp = eff_exp - 134;
    int  out_exp2        = acc.exp2 + scale_shift_exp;
    uint old_err_enc     = (acc.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
    uint dirty_flag      = acc.flags & STICKY64_FLAG_DIRTY;
    uint new_err_enc     = (old_err_enc == 0u || old_err_enc == 1023u)
        ? old_err_enc
        : sticky64_encode_exp(sticky64_decode_exp(old_err_enc) + scale_shift_exp + 8);

    uvec2 out_mag;
    bool  dropped_nz = false;
    if (top_word != 0u) {
        uint shift_bits = uint(findMSB(top_word)) + 3u; // top_word in [1..63] -> shift_bits in [3..8]
        uint rem_shift  = 32u - shift_bits;
        uint dropped    = low_lo << rem_shift;
        uint new_lo     = (low_lo >> shift_bits) | (mid_word << rem_shift);
        uint new_hi     = (mid_word >> shift_bits) | (top_word << rem_shift);
        dropped_nz = (dropped != 0u);
        new_lo |= uint(dropped_nz);
        out_mag = uvec2(new_lo, new_hi);
        out_exp2 += int(shift_bits);
    } else {
        out_mag = uvec2(low_lo, mid_word);
        int msb = u64_msb(out_mag);
        if (msb >= 62) {
            uint ovf_shift = uint(msb - 61);
            out_mag = u64_shr_sticky_track(out_mag, ovf_shift, dropped_nz);
            out_exp2 += int(ovf_shift);
        }
    }
    if (dropped_nz) {
        dirty_flag  = STICKY64_FLAG_DIRTY;
        new_err_enc = max(new_err_enc, sticky64_encode_exp(out_exp2));
    }

    StickyAccI64 scaled_acc;
    scaled_acc.mag   = out_mag;
    scaled_acc.exp2  = out_exp2;
    scaled_acc.flags = out_sign | STICKY64_FLAG_NONZERO
                     | dirty_flag
                     | (new_err_enc << STICKY64_ERR_EXP_SHIFT);
    return scaled_acc;
}
#endif // NEXTGEN_STICKY_I64_UVEC2_GLSL

#ifdef NEXTGEN_EXACT_KULISCH_DYNAMIC_GLSL
// Cold-path 8-bit escape mask alias sharing the canonical `int8_split_escape_mask8` primitive.
uint int8_cold_esc_mask8(uint nib_word) {
    return int8_split_escape_mask8(nib_word);
}

// Decode a raw 16-bit BF16 value into exact sign, integer significand, power-of-two exponent,
// and non-finite classification (`0u` = finite, `1u` = +/-Inf, `2u` = NaN).
void int8_decode_bf16_exact(
    uint raw_bf16,
    out uint sign_bit,
    out uint sig_bits,
    out int exp2_val,
    out uint nonfinite_kind
) {
    sign_bit = (raw_bf16 >> 15u) & 1u;
    uint raw_exp  = (raw_bf16 >> 7u) & 0xFFu;
    uint raw_mant = raw_bf16 & 0x7Fu;
    if (raw_exp == 0xFFu) {
        sig_bits       = 0u;
        exp2_val       = 0;
        nonfinite_kind = (raw_mant != 0u) ? 2u : 1u;
    } else if (raw_exp == 0u) {
        sig_bits       = raw_mant;
        exp2_val       = -133;
        nonfinite_kind = 0u;
    } else {
        sig_bits       = 0x80u | raw_mant;
        exp2_val       = int(raw_exp) - 134;
        nonfinite_kind = 0u;
    }
}

// Accumulate exact signed `weight_int8 * act_bf16 * row_scale` into the 640-bit LDS Kulisch
// superaccumulator with exact IEEE-754 non-finite propagation (0 * +/-Inf -> NaN, +/-Inf * finite_nz -> +/-Inf).
void int8_kulisch_add_scaled_bf16(
    int weight_int8,
    uint act_bf16,
    uint scale_sign,
    uint scale_sig,
    int scale_exp2,
    uint scale_nonfinite,
    uint top_word
) {
    uint act_sign, act_sig, act_nonfinite;
    int  act_exp2;
    int8_decode_bf16_exact(act_bf16, act_sign, act_sig, act_exp2, act_nonfinite);
    if (act_nonfinite == 2u || scale_nonfinite == 2u) {
        atomicOr(s_kulisch_nonfin, 4u);
        return;
    }
    if (act_nonfinite == 1u || scale_nonfinite == 1u) {
        if (weight_int8 == 0
            || (act_nonfinite == 0u && act_sig == 0u)
            || (scale_nonfinite == 0u && scale_sig == 0u)) {
            atomicOr(s_kulisch_nonfin, 4u);
        } else {
            uint prod_sign = uint(weight_int8 < 0) ^ act_sign ^ scale_sign;
            atomicOr(s_kulisch_nonfin, (prod_sign != 0u) ? 2u : 1u);
        }
        return;
    }
    if (weight_int8 == 0 || act_sig == 0u || scale_sig == 0u) return;
    int signed_prod = weight_int8 * int(act_sig * scale_sig);
    if ((act_sign ^ scale_sign) != 0u) signed_prod = -signed_prod;
    kulisch_add_i32_exp(signed_prod, act_exp2 + scale_exp2, top_word);
}
#endif // NEXTGEN_EXACT_KULISCH_DYNAMIC_GLSL

#endif // NEXTGEN_INT8_SPLIT_DRAFT_COMMON_GLSL
