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
    uint sc_sign, sc_sig8, sc_nf;
    int  sc_exp2;
    fp8_decode_bf16_exact(scale_bf16_u16, sc_sign, sc_sig8, sc_exp2, sc_nf);

    if ((acc.flags & STICKY64_FLAG_NAN) != 0u || sc_nf == 2u) {
        StickyAccI64 r = sticky_i64_zero();
        r.flags = STICKY64_FLAG_NAN;
        return r;
    }
    bool acc_inf = ((acc.flags & (STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u);
    bool acc_nz  = ((acc.flags & STICKY64_FLAG_NONZERO) != 0u);
    if (acc_inf || sc_nf == 1u) {
        StickyAccI64 r = sticky_i64_zero();
        if ((acc_inf && sc_sig8 == 0u && sc_nf == 0u) || (sc_nf == 1u && !acc_nz && !acc_inf)) {
            r.flags = STICKY64_FLAG_NAN;
        } else {
            uint acc_s = acc_inf ? uint((acc.flags & STICKY64_FLAG_NEG_INF) != 0u) : (acc.flags & STICKY64_FLAG_SIGN);
            r.flags = ((acc_s ^ sc_sign) != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        }
        return r;
    }
    if (!acc_nz || sc_sig8 == 0u) {
        return sticky_i64_zero();
    }

    // Exact 62-bit * 8-bit -> 70-bit transient product via two umulExtended calls.
    // Fast exact case: when product < 2^62 (top == 0 && mid < 2^30), keep ALL 62 bits with 0 shift.
    // Otherwise (acc.mag >= 2^54), sticky right-shift by 8 bits -> guaranteed < 2^62 with sticky LSB.
    uint p0_hi, p0_lo;
    umulExtended(acc.mag.x, sc_sig8, p0_hi, p0_lo);
    uint p1_hi, p1_lo;
    umulExtended(acc.mag.y, sc_sig8, p1_hi, p1_lo);
    uint c_mid;
    uint mid = uaddCarry(p0_hi, p1_lo, c_mid);
    uint top = p1_hi + c_mid;

    StickyAccI64 r;
    if (top == 0u && mid < 0x40000000u) {
        r.mag  = uvec2(p0_lo, mid);
        r.exp2 = acc.exp2 + sc_exp2;
    } else {
        uint dropped_low8 = p0_lo & 0xFFu;
        uint out_lo = (p0_lo >> 8u) | (mid << 24u) | uint(dropped_low8 != 0u);
        uint out_hi = (mid >> 8u) | (top << 24u);
        r.mag  = uvec2(out_lo, out_hi);
        r.exp2 = acc.exp2 + sc_exp2 + 8;
    }
    r.flags = ((acc.flags & STICKY64_FLAG_SIGN) ^ sc_sign) | STICKY64_FLAG_NONZERO;
    return r;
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

#endif // NEXTGEN_FP8_EXACT_DECODE_GLSL
