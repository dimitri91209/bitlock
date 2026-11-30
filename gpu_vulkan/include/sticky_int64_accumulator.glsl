// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_STICKY_INT64_ACCUMULATOR_GLSL
#define LSI4_GPU_VULKAN_STICKY_INT64_ACCUMULATOR_GLSL

// gpu_vulkan/include/sticky_int64_accumulator.glsl — Standalone Pure-Integer 64-Bit Dynamic
// Signed Sticky-LSB Accumulator (StickyAccI64), 16-Byte Split-K Partial Record (StickySplitKPartI64),
// Integer Post-Scales, and Single-Step IEEE-754 RNE Encoders (Native int64_t & Emulated uvec2).
//
// What this module computes:
//   1. Lean-verified 64-bit sticky-LSB right shifts (sticky_shr_u64, sticky_shr_i64) and
//      overflow-free unsigned Lsi4U64 sign-magnitude merge (sticky_acc_i64_merge) isomorphic
//      across native int64_t/uint64_t (Profile_Full) and emulated uvec2 (Profile_Core13),
//      certified in VulkanPortableRuntime.lean::vulkan_uvec2_emulated_i64_sticky_exact,
//      VulkanPortableRuntime.lean::vulkan_sticky_i64_and_u128_merge_no_overflow_exact, and
//      DirectMatrixCoreAndSuperacc.lean::sticky_i64_dtype_matched_rne_exact.
//   2. StickyAccI64 (62-bit signed window + sticky LSB, 38 guard bits above FP32) and
//      16-byte wire-compatible StickySplitKPartI64 { uint acc_lo; uint acc_hi; int exp2; uint nonfin_bits; }.
//   3. Pure-integer 24-bit and 56-bit post-scale multipliers and single-step RNE encoders to
//      BF16, FP16, and FP32 bits.
//
// Used by:
//   - gpu_vulkan/include/{walsh_hadamard_integer, inline_outlier_strip, splitk_epilogue_common}.glsl
//   - Non-FP32 cross-tile K-reductions, Split-K, ExactFunnel, and MoE shaders under gpu_vulkan/.
//
// Calls:
//   - Primitives in gpu_vulkan/include/common_types.glsl ONLY (zero cross-width includes).

#include "common_types.glsl"

// ============================================================================
// 1. Safe 64-Bit Horner Shift & Sticky-LSB Right Shifts
// ============================================================================

Lsi4I64 horner_step_i64_shl(Lsi4I64 acc, uint sh, Lsi4I64 limb) {
    return lsi4_i64_add(lsi4_i64_shl_safe(acc, sh), limb);
}

Lsi4U64 sticky_shr_u64(Lsi4U64 val, uint shift) {
    if (shift == 0u || lsi4_u64_is_zero(val)) {
        return val;
    }
    if (shift >= 64u) {
        return lsi4_u64_one();
    }
    Lsi4U64 q = lsi4_u64_shr(val, shift);
    bool dropped = (lsi4_ctz64(val) < shift);
    return dropped ? lsi4_u64_or(q, lsi4_u64_one()) : q;
}

Lsi4I64 sticky_shr_i64(Lsi4I64 val, uint shift) {
    if (shift == 0u || lsi4_i64_is_zero(val)) {
        return val;
    }
    Lsi4U64 sm = sticky_shr_u64(lsi4_u64_abs_i64(val), shift);
    return lsi4_i64_from_sign_mag(lsi4_i64_is_neg(val), sm);
}

// ============================================================================
// 2. StickyAccI64, 16-Byte StickySplitKPartI64, Canonicalizer & Associative Merge
// ============================================================================

struct StickyAccI64 {
    Lsi4I64 acc;
    int exp2;
};

// Exact 16-byte (4 x u32) Split-K / MoE partial record matching include/lsi4_gpu_abi.h & gpu_amd.
struct StickySplitKPartI64 {
    uint acc_lo;
    uint acc_hi;
    int exp2;
    uint nonfin_bits;
};

StickyAccI64 sticky_acc_i64_zero() {
    return StickyAccI64(lsi4_i64_zero(), 0);
}

StickyAccI64 sticky_acc_i64_from_part(StickySplitKPartI64 p) {
    return StickyAccI64(lsi4_i64_from_uvec2(uvec2(p.acc_lo, p.acc_hi)), p.exp2);
}

StickySplitKPartI64 sticky_part_i64_pack(StickyAccI64 s, uint nonfin_bits) {
    uvec2 u = lsi4_i64_to_uvec2(s.acc);
    return StickySplitKPartI64(u.x, u.y, s.exp2, nonfin_bits);
}

StickyAccI64 sticky_acc_i64_canonicalize(StickyAccI64 v) {
    if (lsi4_i64_is_zero(v.acc)) {
        return sticky_acc_i64_zero();
    }
    uvec2 u = lsi4_i64_to_uvec2(v.acc);
    uint tz = uvec2_ctz(u);
    return StickyAccI64(lsi4_i64_asr(v.acc, tz), v.exp2 + int(tz));
}

StickyAccI64 sticky_acc_i64_from_i64(Lsi4I64 c, int exp2) {
    if (lsi4_i64_is_zero(c)) {
        return sticky_acc_i64_zero();
    }
    Lsi4U64 mag = lsi4_u64_abs_i64(c);
    Lsi4U64 lim61 = lsi4_u64_shl(lsi4_u64_one(), 61u);
    if (lsi4_u64_ge(mag, lim61)) {
        Lsi4U64 lim63 = lsi4_u64_shl(lsi4_u64_one(), 63u);
        Lsi4U64 lim62 = lsi4_u64_shl(lsi4_u64_one(), 62u);
        uint shr = lsi4_u64_ge(mag, lim63) ? 3u : (lsi4_u64_ge(mag, lim62) ? 2u : 1u);
        Lsi4U64 sm = sticky_shr_u64(mag, shr);
        return StickyAccI64(lsi4_i64_from_sign_mag(lsi4_i64_is_neg(c), sm), exp2 + int(shr));
    }
    return StickyAccI64(c, exp2);
}

StickyAccI64 sticky_acc_i64_from_i32(int c, int exp2) {
    return (c == 0) ? sticky_acc_i64_zero() : StickyAccI64(lsi4_i64_from_i32(c), exp2);
}

Lsi4I64 sticky_merge_subwindow_tail_i64(Lsi4I64 acc, Lsi4I64 c_small) {
    Lsi4I64 sh = lsi4_i64_shl_safe(acc, 1u);
    if (lsi4_i64_is_zero(c_small)) {
        return sh;
    }
    if (lsi4_i64_is_pos(c_small)) {
        return lsi4_i64_add(sh, lsi4_i64_from_i32(1));
    }
    return lsi4_i64_add(sh, lsi4_i64_from_i32(-1));
}

StickyAccI64 sticky_acc_i64_merge(StickyAccI64 a, StickyAccI64 b) {
    bool a_zero = lsi4_i64_is_zero(a.acc);
    bool b_zero = lsi4_i64_is_zero(b.acc);
    bool swap = a_zero || (!b_zero && (b.exp2 > a.exp2));
    StickyAccI64 hi = swap ? b : a;
    StickyAccI64 lo = swap ? a : b;

    StickyAccI64 res = hi;
    if (!lsi4_i64_is_zero(lo.acc)) {
        Lsi4U64 mag_hi = lsi4_u64_abs_i64(hi.acc);
        Lsi4U64 mag_lo = lsi4_u64_abs_i64(lo.acc);
        uint msb_hi = 63u - lsi4_clz64(mag_hi);
        uint headroom = (msb_hi < 60u) ? (60u - msb_hi) : 0u;
        uint d = uint(hi.exp2 - lo.exp2);

        bool fits = (d <= headroom);
        uint sh_hi = fits ? d : (headroom + 1u);
        int e_out = fits ? lo.exp2 : (hi.exp2 - int(headroom) - 1);
        Lsi4U64 hi_mag_al = lsi4_u64_shl(mag_hi, sh_hi);
        Lsi4U64 lo_mag_al = fits ? mag_lo : sticky_shr_u64(mag_lo, d - headroom - 1u);

        bool hi_neg = lsi4_i64_is_neg(hi.acc);
        bool lo_neg = lsi4_i64_is_neg(lo.acc);
        bool out_neg = hi_neg;
        Lsi4U64 abs_sum;
        if (hi_neg == lo_neg) {
            abs_sum = lsi4_u64_add(hi_mag_al, lo_mag_al);
        } else if (lsi4_u64_ge(hi_mag_al, lo_mag_al)) {
            abs_sum = lsi4_u64_sub(hi_mag_al, lo_mag_al);
            out_neg = hi_neg;
        } else {
            abs_sum = lsi4_u64_sub(lo_mag_al, hi_mag_al);
            out_neg = lo_neg;
        }

        if (lsi4_u64_is_zero(abs_sum)) {
            res = sticky_acc_i64_zero();
        } else {
            Lsi4U64 lim63 = lsi4_u64_shl(lsi4_u64_one(), 63u);
            Lsi4U64 lim62 = lsi4_u64_shl(lsi4_u64_one(), 62u);
            uint shr_ovf = lsi4_u64_ge(abs_sum, lim63) ? 2u : (lsi4_u64_ge(abs_sum, lim62) ? 1u : 0u);
            Lsi4U64 norm_mag = (shr_ovf != 0u) ? sticky_shr_u64(abs_sum, shr_ovf) : abs_sum;
            res = StickyAccI64(lsi4_i64_from_sign_mag(out_neg, norm_mag), e_out + int(shr_ovf));
        }
    }
    return sticky_acc_i64_canonicalize(res);
}

// ============================================================================
// 3. Pure-Integer Lsi4IntPostScale Multiplication & Single-Step IEEE-754 RNE Encoders
// ============================================================================

StickyAccI64 apply_int_post_scale_sticky_i64(
    StickyAccI64 in_acc,
    uint sig24_u32,
    int post_exp2,
    uint flags_u16
) {
    if (lsi4_i64_is_zero(in_acc.acc) || (flags_u16 & LSI4_POST_SCALE_FLAG_ZERO) != 0u || sig24_u32 == 0u) {
        return sticky_acc_i64_zero();
    }
    uint sign = lsi4_i64_is_neg(in_acc.acc) ? 1u : 0u;
    if ((flags_u16 & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) {
        sign ^= 1u;
    }
    Lsi4U64 mag = lsi4_u64_abs_i64(in_acc.acc);
    uint msb = 63u - lsi4_clz64(mag);
    int norm_exp = in_acc.exp2;
    if (msb > 61u) {
        uint shr = msb - 61u;
        mag = sticky_shr_u64(mag, shr);
        norm_exp += int(shr);
    } else if (msb < 60u) {
        uint shl = 60u - msb;
        mag = lsi4_u64_shl(mag, shl);
        norm_exp -= int(shl);
    }
    Lsi4U64 p_hi;
    Lsi4U64 p_lo;
    lsi4_mul_u64_u32_to_u128(mag, sig24_u32, p_hi, p_lo);
    bool dropped = (lsi4_u64_lo32(p_lo) & 0xFFFFFFu) != 0u;
    Lsi4U64 out_lo = lsi4_u64_or(lsi4_u64_shr(p_lo, 24u), lsi4_u64_shl(p_hi, 40u));
    if (dropped) {
        out_lo = lsi4_u64_or(out_lo, lsi4_u64_one());
    }
    Lsi4I64 signed_out = lsi4_i64_from_sign_mag(sign != 0u, out_lo);
    return sticky_acc_i64_canonicalize(StickyAccI64(signed_out, norm_exp + post_exp2));
}

StickyAccI64 apply_int_post_scale_sig56_sticky_i64(
    StickyAccI64 in_acc,
    Lsi4U64 comb_sig56,
    int comb_exp,
    uint neg_scale
) {
    if (lsi4_i64_is_zero(in_acc.acc) || lsi4_u64_is_zero(comb_sig56)) {
        return sticky_acc_i64_zero();
    }
    Lsi4U64 bit55 = lsi4_u64_shl(lsi4_u64_one(), 55u);
    if (lsi4_u64_eq(comb_sig56, bit55)) {
        Lsi4I64 v = ((neg_scale & 1u) != 0u) ? lsi4_i64_neg(in_acc.acc) : in_acc.acc;
        return StickyAccI64(v, in_acc.exp2 + comb_exp - 1);
    }
    uint sign = (lsi4_i64_is_neg(in_acc.acc) ? 1u : 0u) ^ (neg_scale & 1u);
    Lsi4U64 mag = lsi4_u64_abs_i64(in_acc.acc);
    Lsi4U64 p_hi;
    Lsi4U64 p_lo;
    lsi4_mul_u64_u64_to_u128(mag, comb_sig56, p_hi, p_lo);
    Lsi4U64 out_lo = p_lo;
    int out_exp = in_acc.exp2 + comb_exp - 56;
    Lsi4U64 lim62 = lsi4_u64_shl(lsi4_u64_one(), 62u);
    if (!lsi4_u64_is_zero(p_hi) || lsi4_u64_ge(p_lo, lim62)) {
        Lsi4U64 lim63 = lsi4_u64_shl(lsi4_u64_one(), 63u);
        uint shr = !lsi4_u64_is_zero(p_hi)
            ? (3u + (63u - lsi4_clz64(p_hi)))
            : (lsi4_u64_ge(p_lo, lim63) ? 2u : 1u);
        bool dropped = (!lsi4_u64_is_zero(p_lo) && lsi4_ctz64(p_lo) < shr);
        out_lo = lsi4_u64_or(lsi4_u64_shr(p_lo, shr), lsi4_u64_shl(p_hi, 64u - shr));
        if (dropped) {
            out_lo = lsi4_u64_or(out_lo, lsi4_u64_one());
        }
        out_exp += int(shr);
    }
    Lsi4I64 signed_out = lsi4_i64_from_sign_mag(sign != 0u, out_lo);
    return StickyAccI64(signed_out, out_exp);
}

uint rne_u64_exp2_to_ieee_bits(
    uint sign_bit,
    Lsi4U64 mag,
    int exp2,
    uint e_bits,
    uint p_bits,
    int bias,
    int max_norm_exp
) {
    bool is_zero = lsi4_u64_is_zero(mag);
    Lsi4U64 mag_safe = is_zero ? lsi4_u64_one() : mag;
    uint msb = 63u - lsi4_clz64(mag_safe);
    int e_biased = exp2 + int(msb) + bias;
    int shr_eff = (e_biased >= 1) ? (int(msb) - int(p_bits)) : ((1 - bias - int(p_bits)) - exp2);

    uint q_rne = 0u;
    if (shr_eff <= 0) {
        if (shr_eff > -32) {
            q_rne = lsi4_u64_lo32(lsi4_u64_shl(mag_safe, uint(-shr_eff)));
        }
    } else if (shr_eff < 64) {
        uint s_clamp = uint(shr_eff);
        Lsi4U64 q = lsi4_u64_shr(mag_safe, s_clamp);
        Lsi4U64 rem_mask = lsi4_u64_sub(lsi4_u64_shl(lsi4_u64_one(), s_clamp), lsi4_u64_one());
        Lsi4U64 rem = lsi4_u64_and(mag_safe, rem_mask);
        Lsi4U64 half_v = lsi4_u64_shl(lsi4_u64_one(), s_clamp - 1u);
        bool q_odd = (lsi4_u64_lo32(q) & 1u) != 0u;
        bool inc = lsi4_u64_gt(rem, half_v) || (lsi4_u64_eq(rem, half_v) && q_odd);
        q_rne = lsi4_u64_lo32(q) + (inc ? 1u : 0u);
    } else if (shr_eff == 64) {
        Lsi4U64 half64 = lsi4_u64_shl(lsi4_u64_one(), 63u);
        q_rne = lsi4_u64_gt(mag_safe, half64) ? 1u : 0u;
    }

    uint base_exp = (e_biased >= 1 && e_biased <= max_norm_exp) ? (uint(e_biased - 1) << p_bits) : 0u;
    uint inf_bits = ((1u << e_bits) - 1u) << p_bits;
    uint comb = (e_biased > max_norm_exp) ? inf_bits : (base_exp + q_rne);
    uint clamped = (comb >= inf_bits) ? inf_bits : comb;
    return is_zero ? sign_bit : (sign_bit | clamped);
}

uint rne_sticky_i64_to_bf16_bits(StickyAccI64 a) {
    if (lsi4_i64_is_zero(a.acc)) {
        return 0u;
    }
    uint sign16 = lsi4_i64_is_neg(a.acc) ? 0x8000u : 0u;
    return rne_u64_exp2_to_ieee_bits(sign16, lsi4_u64_abs_i64(a.acc), a.exp2, 8u, 7u, 127, 254);
}

uint rne_sticky_i64_to_f16_bits(StickyAccI64 a) {
    if (lsi4_i64_is_zero(a.acc)) {
        return 0u;
    }
    uint sign16 = lsi4_i64_is_neg(a.acc) ? 0x8000u : 0u;
    return rne_u64_exp2_to_ieee_bits(sign16, lsi4_u64_abs_i64(a.acc), a.exp2, 5u, 10u, 15, 30);
}

uint rne_sticky_i64_to_f32_bits(StickyAccI64 a) {
    if (lsi4_i64_is_zero(a.acc)) {
        return 0u;
    }
    uint sign32 = lsi4_i64_is_neg(a.acc) ? 0x80000000u : 0u;
    return rne_u64_exp2_to_ieee_bits(sign32, lsi4_u64_abs_i64(a.acc), a.exp2, 8u, 23u, 127, 254);
}

StickyAccI64 unpack_ieee_f32_bits_to_sticky_i64(uint bits) {
    uint mag = bits & 0x7FFFFFFFu;
    if (mag == 0u || mag >= 0x7F800000u) {
        return sticky_acc_i64_zero();
    }
    uint sign = bits >> 31u;
    uint exp_raw = (mag >> 23u) & 0xFFu;
    uint frac = mag & 0x007FFFFFu;
    uint sig = (exp_raw == 0u) ? frac : (0x00800000u | frac);
    int exp2 = (exp_raw == 0u) ? -149 : (int(exp_raw) - 150);
    Lsi4I64 signed_sig = lsi4_i64_from_sign_mag(sign != 0u, lsi4_u64_from_u32(sig));
    return StickyAccI64(signed_sig, exp2);
}

#endif // LSI4_GPU_VULKAN_STICKY_INT64_ACCUMULATOR_GLSL
