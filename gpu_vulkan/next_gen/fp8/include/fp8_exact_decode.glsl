// SPDX-License-Identifier: Apache-2.0
// Shared Pure-Integer Exact F8_E4M3FN & BF16 Decode + Scale Helpers (`fp8_exact_decode.glsl`)
//   Used by: gpu_vulkan/next_gen/fp8/include/fp8_seven_octave_abi.glsl,
//            gpu_vulkan/next_gen/fp8/gemv/gemv_fp8_passthrough.comp,
//            gpu_vulkan/next_gen/fp8/moe/moe_gemm_3d_fp8_passthrough.comp
//   Calls:   sticky_i64_uvec2.glsl (optional, guarded by NEXTGEN_STICKY_I64_UVEC2_GLSL)
//   - 0 OpTypeFloat, 0 OpUDiv, 0 Int64, 0 u128 (Core Rules 2, 4, 14)
#ifndef NEXTGEN_FP8_EXACT_DECODE_GLSL
#define NEXTGEN_FP8_EXACT_DECODE_GLSL

// Decode exact F8_E4M3FN byte (0..255) into sign_bit, 4-bit significand (0..15), binary exponent exp2
// (such that value = (-1)^sign_bit * sig4 * 2^exp2), and is_nan flag (0x7F / 0xFF).
void fp8_decode_e4m3_exact(
    uint raw_byte,
    out uint sign_bit,
    out uint sig4,
    out int  exp2,
    out bool is_nan
) {
    sign_bit = (raw_byte >> 7u) & 1u;
    uint raw_exp  = (raw_byte >> 3u) & 0xFu;
    uint raw_mant = raw_byte & 7u;
    if (raw_exp == 15u && raw_mant == 7u) {
        is_nan = true;
        sig4   = 0u;
        exp2   = 0;
    } else if (raw_exp == 0u) {
        is_nan = false;
        sig4   = raw_mant;
        exp2   = -9;
    } else {
        is_nan = false;
        sig4   = 8u | raw_mant;
        exp2   = int(raw_exp) - 10;
    }
}

// Decode raw BF16 16-bit value into sign_bit, 8-bit significand (0..255), binary exponent exp2,
// and non-finite class (0 = finite, 1 = +/-Inf, 2 = NaN).
void fp8_decode_bf16_exact(
    uint raw16,
    out uint sign_bit,
    out uint sig8,
    out int  exp2,
    out uint nonfin_kind
) {
    sign_bit = (raw16 >> 15u) & 1u;
    uint raw_exp  = (raw16 >> 7u) & 0xFFu;
    uint raw_mant = raw16 & 0x7Fu;
    if (raw_exp == 0xFFu) {
        sig8        = 0u;
        exp2        = 0;
        nonfin_kind = (raw_mant != 0u) ? 2u : 1u;
    } else if (raw_exp == 0u) {
        sig8        = raw_mant;
        exp2        = -133;
        nonfin_kind = 0u;
    } else {
        sig8        = 0x80u | raw_mant;
        exp2        = int(raw_exp) - 134;
        nonfin_kind = 0u;
    }
}

#ifdef NEXTGEN_STICKY_I64_UVEC2_GLSL
// Multiply a 62-bit StickyAccI64 by an exact scalar BF16 weight_scale (0 u128 accumulator state,
// 0 intermediate float rounding, bit-identical to apply_int_post_scale_sig56_sticky_i64).
StickyAccI64 fp8_apply_bf16_weight_scale_sticky_i64(StickyAccI64 acc, uint scale_bf16_u16) {
    if (scale_bf16_u16 == 0x3F80u) {
        return acc; // Exact 1.0f fast path
    }
    uint scale_sign, scale_sig8, scale_nonfin;
    int  scale_exp2;
    fp8_decode_bf16_exact(scale_bf16_u16, scale_sign, scale_sig8, scale_exp2, scale_nonfin);

    if ((acc.flags & STICKY64_FLAG_NAN) != 0u || scale_nonfin == 2u) {
        StickyAccI64 nan_acc = sticky_i64_zero();
        nan_acc.flags = STICKY64_FLAG_NAN;
        return nan_acc;
    }
    bool acc_inf  = ((acc.flags & (STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u);
    bool acc_nz   = ((acc.flags & STICKY64_FLAG_NONZERO) != 0u);
    uint acc_sign = acc_inf ? uint((acc.flags & STICKY64_FLAG_NEG_INF) != 0u) : (acc.flags & STICKY64_FLAG_SIGN);
    uint out_sign = acc_sign ^ scale_sign;
    if (acc_inf || scale_nonfin == 1u) {
        // Bug S4b: +/-Inf scale * finite DIRTY accumulator must force cold 640-bit Kulisch
        // because the exact pre-rounded sum may be zero (0 * Inf -> NaN) or opposite-signed.
        if (scale_nonfin == 1u && !acc_inf && (acc.flags & STICKY64_FLAG_DIRTY) != 0u) {
            StickyAccI64 cold_acc = sticky_i64_zero();
            cold_acc.flags = out_sign | STICKY64_FORCE_COLD_FLAGS;
            return cold_acc;
        }
        StickyAccI64 nonfin_acc = sticky_i64_zero();
        if ((acc_inf && scale_sig8 == 0u && scale_nonfin == 0u) || (scale_nonfin == 1u && !acc_nz && !acc_inf)) {
            nonfin_acc.flags = STICKY64_FLAG_NAN;
        } else {
            nonfin_acc.flags = (out_sign != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        }
        return nonfin_acc;
    }
    // Exact +/-0.0 scale * finite accumulator -> clean zero.
    if (scale_sig8 == 0u) {
        return sticky_i64_zero();
    }
    // Bug S4a: finite non-zero scale * dirty zero must preserve DIRTY + force-cold flags.
    if (!acc_nz) {
        StickyAccI64 zero_acc = sticky_i64_zero();
        zero_acc.flags = ((acc.flags & STICKY64_FLAG_DIRTY) != 0u)
            ? (out_sign | STICKY64_FORCE_COLD_FLAGS)
            : out_sign;
        return zero_acc;
    }

    // Exact 62-bit * 8-bit -> 70-bit transient product via two umulExtended calls.
    // Fast exact case: when product < 2^62 (top_word == 0 && mid_word < 2^30), keep ALL 62 bits with 0 shift.
    // Otherwise (acc.mag >= 2^54), sticky right-shift by 8 bits -> guaranteed < 2^62 with sticky LSB.
    uint prod0_hi, prod0_lo;
    umulExtended(acc.mag.x, scale_sig8, prod0_hi, prod0_lo);
    uint prod1_hi, prod1_lo;
    umulExtended(acc.mag.y, scale_sig8, prod1_hi, prod1_lo);
    uint carry_mid;
    uint mid_word = uaddCarry(prod0_hi, prod1_lo, carry_mid);
    uint top_word = prod1_hi + carry_mid;

    uint old_err_enc = (acc.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
    uint dirty_flag  = acc.flags & STICKY64_FLAG_DIRTY;
    uint new_err_enc = (old_err_enc == 0u || old_err_enc == 1023u)
        ? old_err_enc
        : sticky64_encode_exp(sticky64_decode_exp(old_err_enc) + scale_exp2 + 8);

    StickyAccI64 scaled_acc;
    if (top_word == 0u && mid_word < 0x40000000u) {
        scaled_acc.mag  = uvec2(prod0_lo, mid_word);
        scaled_acc.exp2 = acc.exp2 + scale_exp2;
    } else {
        uint dropped_low8 = prod0_lo & 0xFFu;
        uint out_lo = (prod0_lo >> 8u) | (mid_word << 24u) | uint(dropped_low8 != 0u);
        uint out_hi = (mid_word >> 8u) | (top_word << 24u);
        scaled_acc.mag  = uvec2(out_lo, out_hi);
        scaled_acc.exp2 = acc.exp2 + scale_exp2 + 8;
        if (dropped_low8 != 0u) {
            dirty_flag  = STICKY64_FLAG_DIRTY;
            new_err_enc = max(new_err_enc, sticky64_encode_exp(scaled_acc.exp2));
        }
    }
    scaled_acc.flags = ((acc.flags & STICKY64_FLAG_SIGN) ^ scale_sign) | STICKY64_FLAG_NONZERO
                     | dirty_flag
                     | (new_err_enc << STICKY64_ERR_EXP_SHIFT);
    return scaled_acc;
}

// Merge exact F8_E4M3FN byte * BF16 activation into a StickyAccI64 (0 float ops, exact IEEE-754 nonfin).
void fp8_merge_exact_e4m3_bf16_sticky_i64(inout StickyAccI64 acc, uint fp8_byte, uint bf16_u16) {
    uint ws, wsig, xs, xsig, xnf;
    int  wexp, xexp;
    bool wnan;
    fp8_decode_e4m3_exact(fp8_byte, ws, wsig, wexp, wnan);
    fp8_decode_bf16_exact(bf16_u16, xs, xsig, xexp, xnf);
    if (wnan || xnf == 2u) {
        acc.flags |= STICKY64_FLAG_NAN;
        return;
    }
    if (xnf == 1u) {
        if (wsig == 0u) {
            acc.flags |= STICKY64_FLAG_NAN;
        } else {
            uint ps = ws ^ xs;
            uint inf_flag = (ps != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
            uint opp_flag = (ps != 0u) ? STICKY64_FLAG_POS_INF : STICKY64_FLAG_NEG_INF;
            if ((acc.flags & opp_flag) != 0u) acc.flags |= STICKY64_FLAG_NAN;
            else acc.flags |= inf_flag;
        }
        return;
    }
    if (wsig == 0u || xsig == 0u) return;
    int prod = int(wsig * xsig);
    if ((ws ^ xs) != 0u) prod = -prod;
    acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(prod), wexp + xexp));
}
#endif // NEXTGEN_STICKY_I64_UVEC2_GLSL

#ifdef NEXTGEN_EXACT_KULISCH_DYNAMIC_GLSL
// Accumulate exact (F8_E4M3FN weight * BF16 activation * BF16 weight_scale) into the
// 640-bit LDS Kulisch accumulator (`|w * x * s| <= 15 * 255 * 255 = 975,375 < 2^20`),
// preserving exact IEEE-754 +/-Inf and NaN propagation (including 0 * Inf -> NaN).
// Used by: epilogue_fp8_kulisch_cold_seven_octave_core13.comp,
//          epilogue_fp8_kulisch_cold_seven_octave_moe_core13.comp
void fp8_kulisch_add_scaled_bf16(
    uint fp8_byte,
    uint bf16_bits,
    uint scale_sign,
    uint scale_sig,
    int  scale_exp2,
    uint scale_nonfinite,
    uint top_word
) {
    uint weight_sign, weight_sig, act_sign, act_sig, act_nonfinite;
    int  weight_exp2, act_exp2;
    bool weight_is_nan;
    fp8_decode_e4m3_exact(fp8_byte, weight_sign, weight_sig, weight_exp2, weight_is_nan);
    fp8_decode_bf16_exact(bf16_bits, act_sign, act_sig, act_exp2, act_nonfinite);
    if (weight_is_nan || act_nonfinite == 2u || scale_nonfinite == 2u) {
        atomicOr(s_kulisch_nonfin, 4u);
        return;
    }
    if (act_nonfinite == 1u || scale_nonfinite == 1u) {
        if (weight_sig == 0u || (act_nonfinite == 0u && act_sig == 0u) || (scale_nonfinite == 0u && scale_sig == 0u)) {
            atomicOr(s_kulisch_nonfin, 4u);
        } else {
            uint prod_sign = weight_sign ^ act_sign ^ scale_sign;
            atomicOr(s_kulisch_nonfin, (prod_sign != 0u) ? 2u : 1u);
        }
        return;
    }
    if (weight_sig == 0u || act_sig == 0u || scale_sig == 0u) {
        return;
    }
    int scaled_prod = int(weight_sig * act_sig * scale_sig);
    if ((weight_sign ^ act_sign ^ scale_sign) != 0u) {
        scaled_prod = -scaled_prod;
    }
    kulisch_add_i32_exp(scaled_prod, weight_exp2 + act_exp2 + scale_exp2, top_word);
}
#endif // NEXTGEN_EXACT_KULISCH_DYNAMIC_GLSL

#endif // NEXTGEN_FP8_EXACT_DECODE_GLSL
