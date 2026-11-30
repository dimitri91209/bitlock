// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_STICKY_INT32_ACCUMULATOR_GLSL
#define LSI4_GPU_VULKAN_STICKY_INT32_ACCUMULATOR_GLSL

// gpu_vulkan/include/sticky_int32_accumulator.glsl — Standalone Pure-Integer 32-Bit Dynamic
// Signed Sticky-LSB Accumulator (StickyAccI32), 32-Bit Horner Slice Combiners, BF16/FP16
// Unpackers, and Single-Step IEEE-754 Round-to-Nearest-Even Encoders.
//
// What this module computes:
//   1. Safe 32-bit integer Horner shift combiners for INT4/INT8 dot products (0 float ops).
//   2. StickyAccI32 { int acc; int exp2; }: canonical post-normalize invariant |acc| < 2^29
//      (odd |acc| whenever acc != 0), formally proved in Lean 4 Primary Theorem 8
//      (rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact) and Primary Theorem 1
//      (vulkan_subgroup_reduce_agnostic_exact).
//   3. Single-step branchless 32-bit integer RNE encoders to BF16 and FP16 bits.
//
// Used by:
//   - Bounded-span BF16/FP16 MoE combine and INT4/INT8 inner dot combiners under gpu_vulkan/.
//
// Calls:
//   - Primitives in gpu_vulkan/include/common_types.glsl ONLY (zero cross-width includes).

#include "common_types.glsl"

// ============================================================================
// 1. Safe 32-Bit Multi-Slice Integer Horner Shift Combiners
// ============================================================================

int horner_step_iu4_hi_lo(int group_sum, int c_hi, int c_lo) {
    return shl_i32_safe(group_sum, 4u) + shl_i32_safe(c_hi, 4u) + c_lo;
}

int combine_iu4_hi_lo_dot(int c_hi, int c_lo) {
    return shl_i32_safe(c_hi, 4u) + c_lo;
}

int combine_quad_iu4_qhi8_dot(int c_hh, int c_hl, int c_lh, int c_ll) {
    return shl_i32_safe(c_hh, 8u) + shl_i32_safe(c_hl + c_lh, 4u) + c_ll;
}

int combine_radix128_i8_dot(int vc_hi, int vc_lo) {
    return shl_i32_safe(vc_hi, 7u) + vc_lo;
}

int combine_radix256_i8_dot(int c_hi, int c_mid) {
    return shl_i32_safe(c_hi, 8u) + c_mid;
}

// ============================================================================
// 2. StickyAccI32, Sticky Shifts & Canonicalization
// ============================================================================

struct StickyAccI32 {
    int acc;
    int exp2;
};

StickyAccI32 sticky_acc_i32_zero() {
    return StickyAccI32(0, 0);
}

uint sticky_shr_u32(uint v, uint shift) {
    if (shift == 0u) {
        return v;
    }
    if (shift >= 32u) {
        return (v != 0u) ? 1u : 0u;
    }
    uint q = v >> shift;
    uint rem = v & ((1u << shift) - 1u);
    return q | ((rem != 0u) ? 1u : 0u);
}

int sticky_shr_i32(int v, uint shift) {
    if (v == 0 || shift == 0u) {
        return v;
    }
    uint mag = sticky_shr_u32(u32_abs_i32(v), shift);
    return (v < 0) ? -int(mag) : int(mag);
}

StickyAccI32 sticky_acc_i32_canonicalize(StickyAccI32 v) {
    if (v.acc == 0) {
        return sticky_acc_i32_zero();
    }
    uint mag = u32_abs_i32(v.acc);
    uint tz = ctz32_u32(mag);
    uint c_mag = mag >> tz;
    int c_out = (v.acc < 0) ? -int(c_mag) : int(c_mag);
    return StickyAccI32(c_out, v.exp2 + int(tz));
}

StickyAccI32 sticky_acc_i32_from_i64_compact(Lsi4I64 raw_acc, int raw_exp2) {
    if (lsi4_i64_is_zero(raw_acc)) {
        return sticky_acc_i32_zero();
    }
    Lsi4U64 mag = lsi4_u64_abs_i64(raw_acc);
    uint msb = 63u - lsi4_clz64(mag);
    uint shr = (msb >= 29u) ? (msb - 28u) : 0u;
    uint c_mag = 0u;
    if (shr == 0u) {
        c_mag = lsi4_u64_lo32(mag);
    } else if (shr >= 64u) {
        c_mag = 1u;
    } else {
        Lsi4U64 q = lsi4_u64_shr(mag, shr);
        uint rem_nz = (lsi4_ctz64(mag) < shr) ? 1u : 0u;
        c_mag = lsi4_u64_lo32(q) | rem_nz;
    }
    int comp = lsi4_i64_is_neg(raw_acc) ? -int(c_mag) : int(c_mag);
    return sticky_acc_i32_canonicalize(StickyAccI32(comp, raw_exp2 + int(shr)));
}

// ============================================================================
// 3. Overflow-Free Order-Independent Merge & BF16/FP16 Unpackers
// ============================================================================

StickyAccI32 sticky_acc_i32_merge(StickyAccI32 a, StickyAccI32 b) {
    if (a.acc == 0) {
        return sticky_acc_i32_canonicalize(b);
    }
    if (b.acc == 0) {
        return sticky_acc_i32_canonicalize(a);
    }
    bool swap = (b.exp2 > a.exp2);
    StickyAccI32 hi = swap ? b : a;
    StickyAccI32 lo = swap ? a : b;
    uint mag_hi = u32_abs_i32(hi.acc);
    uint msb_hi = 31u - clz32_u32(mag_hi);
    uint headroom = (msb_hi <= 28u) ? (28u - msb_hi) : 0u;
    uint cap = (msb_hi <= 29u) ? (29u - msb_hi) : 0u;
    uint d = uint(hi.exp2 - lo.exp2);
    bool fits = (d <= headroom);
    uint sh_hi = fits ? d : cap;
    int e_out = fits ? lo.exp2 : (hi.exp2 - int(cap));
    int lo_aligned = fits ? lo.acc : sticky_shr_i32(lo.acc, d - cap);
    int hi_aligned = shl_i32_safe(hi.acc, sh_hi);
    int sum = hi_aligned + lo_aligned;
    if (sum == 0) {
        return sticky_acc_i32_zero();
    }
    uint sum_mag = u32_abs_i32(sum);
    uint shr_ovf = (sum_mag >= (1u << 30u)) ? 2u : ((sum_mag >= (1u << 29u)) ? 1u : 0u);
    int norm_sum = sticky_shr_i32(sum, shr_ovf);
    return sticky_acc_i32_canonicalize(StickyAccI32(norm_sum, e_out + int(shr_ovf)));
}

StickyAccI32 unpack_bf16_u16_to_sticky_i32(uint h16) {
    uint mag15 = h16 & 0x7FFFu;
    if (mag15 == 0u || mag15 >= 0x7F80u) {
        return sticky_acc_i32_zero();
    }
    uint sign = (h16 >> 15u) & 1u;
    uint exp_raw = (mag15 >> 7u) & 0xFFu;
    uint frac7 = mag15 & 0x7Fu;
    uint sig8 = (exp_raw == 0u) ? frac7 : (0x80u | frac7);
    int exp2 = (exp_raw == 0u) ? -133 : (int(exp_raw) - 134);
    int signed_sig = (sign != 0u) ? -int(sig8) : int(sig8);
    return sticky_acc_i32_canonicalize(StickyAccI32(signed_sig, exp2));
}

StickyAccI32 unpack_f16_u16_to_sticky_i32(uint h16) {
    uint mag15 = h16 & 0x7FFFu;
    if (mag15 == 0u || mag15 >= 0x7C00u) {
        return sticky_acc_i32_zero();
    }
    uint sign = (h16 >> 15u) & 1u;
    uint exp_raw = (mag15 >> 10u) & 0x1Fu;
    uint frac10 = mag15 & 0x3FFu;
    uint sig11 = (exp_raw == 0u) ? frac10 : (0x400u | frac10);
    int exp2 = (exp_raw == 0u) ? -24 : (int(exp_raw) - 25);
    int signed_sig = (sign != 0u) ? -int(sig11) : int(sig11);
    return sticky_acc_i32_canonicalize(StickyAccI32(signed_sig, exp2));
}

// ============================================================================
// 4. Single-Step Branchless 32-Bit Integer-to-IEEE-754 RNE Output Encoders
// ============================================================================

uint rne_u32_exp2_to_ieee_bits(
    uint sign_bit,
    uint mag,
    int exp2,
    uint e_bits,
    uint p_bits,
    int bias,
    int max_norm_exp
) {
    uint mag_safe = (mag != 0u) ? mag : 1u;
    uint msb = 31u - clz32_u32(mag_safe);
    int e_biased = exp2 + int(msb) + bias;
    int shr_eff = (e_biased >= 1) ? (int(msb) - int(p_bits)) : ((1 - bias - int(p_bits)) - exp2);

    uint lsh = (shr_eff < 0 && shr_eff > -32) ? uint(-shr_eff) : 0u;
    uint s_clamp = (shr_eff >= 1 && shr_eff <= 31) ? uint(shr_eff) : 1u;
    uint q = mag_safe >> s_clamp;
    uint rem = mag_safe & ((1u << s_clamp) - 1u);
    uint half_v = 1u << (s_clamp - 1u);
    uint q_shr = q + ((rem > half_v || (rem == half_v && ((q & 1u) != 0u))) ? 1u : 0u);
    uint q_32 = (mag_safe > 0x80000000u) ? 1u : 0u;
    uint q_rne = (shr_eff <= 0)
        ? ((shr_eff <= -32) ? 0u : (mag_safe << lsh))
        : ((shr_eff >= 33) ? 0u : ((shr_eff == 32) ? q_32 : q_shr));

    uint base_exp = (e_biased >= 1 && e_biased <= max_norm_exp) ? (uint(e_biased - 1) << p_bits) : 0u;
    uint inf_bits = ((1u << e_bits) - 1u) << p_bits;
    uint comb = (e_biased > max_norm_exp) ? inf_bits : (base_exp + q_rne);
    uint clamped = (comb >= inf_bits) ? inf_bits : comb;
    return (mag == 0u) ? sign_bit : (sign_bit | clamped);
}

uint rne_sticky_i32_to_bf16_bits(StickyAccI32 a) {
    if (a.acc == 0) {
        return 0u;
    }
    uint sign16 = (a.acc < 0) ? 0x8000u : 0u;
    return rne_u32_exp2_to_ieee_bits(sign16, u32_abs_i32(a.acc), a.exp2, 8u, 7u, 127, 254);
}

uint rne_sticky_i32_to_f16_bits(StickyAccI32 a) {
    if (a.acc == 0) {
        return 0u;
    }
    uint sign16 = (a.acc < 0) ? 0x8000u : 0u;
    return rne_u32_exp2_to_ieee_bits(sign16, u32_abs_i32(a.acc), a.exp2, 5u, 10u, 15, 30);
}

#endif // LSI4_GPU_VULKAN_STICKY_INT32_ACCUMULATOR_GLSL
