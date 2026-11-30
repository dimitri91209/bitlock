// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_STICKY_INT32_ACCUMULATOR_HPP
#define LSI4_GPU_AMD_STICKY_INT32_ACCUMULATOR_HPP

// gpu_amd/include/sticky_int32_accumulator.hpp — Standalone Pure-Integer 32-Bit Dynamic Signed
// Sticky-LSB Accumulator (StickyAccI32), 32-Bit Horner Slice Combiners, BF16/FP16 Unpackers, and
// Single-Step IEEE-754 Round-to-Nearest-Even Encoders.
//
// What this module computes:
//   1. Safe undefined-behavior-free 32-bit integer Horner shift combiners for INT4 and INT8
//      Matrix-Core and V_DOT partial dot products (zero floating-point ops, zero signed shift UB).
//   2. StickyAccI32 { i32 acc; i32 exp2; }: 32-bit signed dynamic sticky accumulator representing
//      exact dyadic value acc * 2^exp2 with canonical post-normalize invariant |acc| < 2^29 (odd
//      |acc| whenever acc != 0), providing 21 guard bits above 8-bit BF16 significands and 18 guard
//      bits above 11-bit FP16 significands with zero multi-word carry chains on bounded-span combines.
//   3. Unsigned and signed 32-bit sticky right shifts (sticky_shr_u32, sticky_shr_i32), trailing-
//      zero odd-significand canonicalization (sticky_acc_i32_canonicalize), and transient 64-bit
//      product compaction (sticky_acc_i32_from_i64_compact).
//   4. Overflow-free order-independent 32-bit signed dyadic merge (sticky_acc_i32_merge), exact
//      BF16 and FP16 bit unpackers (unpack_bf16_u16_to_sticky_i32, unpack_f16_u16_to_sticky_i32),
//      and branchless single-step 32-bit integer RNE encoders (rne_u32_exp2_to_ieee_bits,
//      rne_sticky_i32_to_{bf16,f16}_bits).
//
// Why its math is exact:
//   Formally proved in Lean 4 Primary Theorem 8
//   (rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact,
//   proofs/LosslessSparseInt4/Rdna4VdotAndFloatTrees.lean:9464):
//   |hi_aligned| < 2^30 and |lo_aligned| < 2^29 guarantee |sum| < 3 * 2^29 < 2^31 (zero signed
//   32-bit overflow across arbitrary binary reduction trees), sticky_shr_i32 preserves both parity
//   and remainder non-zero status across bounded exponent spans (dyadicAbsSumAt eBase < 2^29), and
//   rne_u32_exp2_to_ieee_bits equals exact ties-to-even rounding of the true rational sum with zero
//   intra-step or double rounding.
//
// Used by:
//   - gpu_amd/rdna4/{common/vdot_and_wmma_ops, moe/moe_dyadic_strict_fallback, legacy/legacy_v2_kernels}.hpp
//   - Instinct CDNA headers under gpu_amd/cdna/ (via integer_float_bijections.hpp).
//
// Calls:
//   - Primitives in gpu_amd/include/common_types.hpp ONLY (zero cross-width accumulator includes).

#include "common_types.hpp"

// ============================================================================
// 1. Safe 32-Bit Multi-Slice Integer Horner Shift Combiners (Zero Signed Left-Shift UB)
// ============================================================================

// Advance a radix-16 Horner 32-bit integer accumulator step: 16 * group_sum + 16 * c_hi + c_lo.
static __attribute__((always_inline)) i32 horner_step_iu4_hi_lo(i32 group_sum, i32 c_hi, i32 c_lo) {
    return shl_i32_safe(group_sum, 4u) + shl_i32_safe(c_hi, 4u) + c_lo;
}

// Combine high and low 4-bit Matrix-Core integer dot products: 16 * c_hi + c_lo.
static __attribute__((always_inline)) i32 combine_iu4_hi_lo_dot(i32 c_hi, i32 c_lo) {
    return shl_i32_safe(c_hi, 4u) + c_lo;
}

// Combine four 4-bit Matrix-Core cross-products into one exact 16-bit-by-8-bit integer dot product:
//   256 * c_hh + 16 * (c_hl + c_lh) + c_ll.
static __attribute__((always_inline)) i32 combine_quad_iu4_qhi8_dot(
    i32 c_hh,
    i32 c_hl,
    i32 c_lh,
    i32 c_ll
) {
    return shl_i32_safe(c_hh, 8u) + shl_i32_safe(c_hl + c_lh, 4u) + c_ll;
}

// Combine two radix-128 carry-balanced signed 8-bit Matrix-Core partial dot products:
//   128 * vc_hi + vc_lo.
static __attribute__((always_inline)) i32 combine_radix128_i8_dot(i32 vc_hi, i32 vc_lo) {
    return shl_i32_safe(vc_hi, 7u) + vc_lo;
}

// Combine signed high-byte and unsigned low-byte 8-bit Matrix-Core partial dot products:
//   256 * c_hi + c_mid.
static __attribute__((always_inline)) i32 combine_radix256_i8_dot(i32 c_hi, i32 c_mid) {
    return shl_i32_safe(c_hi, 8u) + c_mid;
}

// ============================================================================
// 2. StickyAccI32, Sticky Shifts & Canonicalization
// ============================================================================

struct StickyAccI32 {
    i32 acc;
    i32 exp2;
};

static __attribute__((always_inline)) StickyAccI32 sticky_acc_i32_zero() {
    return StickyAccI32{0, 0};
}

static __attribute__((always_inline)) u32 u32_abs_i32(i32 x) {
    return (x < 0) ? (0u - (u32)x) : (u32)x;
}

// Unsigned 32-bit sticky right shift matching Rdna4VdotAndFloatTrees.lean::stickyShrU32.
static __attribute__((always_inline)) u32 sticky_shr_u32(u32 v, u32 shift) {
    if (shift == 0u) {
        return v;
    }
    if (shift >= 32u) {
        return (v != 0u) ? 1u : 0u;
    }
    u32 q = v >> shift;
    u32 rem = v & ((1u << shift) - 1u);
    return q | ((rem != 0u) ? 1u : 0u);
}

// Signed 32-bit sticky right shift matching Rdna4VdotAndFloatTrees.lean::stickyShr32.
static __attribute__((always_inline)) i32 sticky_shr_i32(i32 v, u32 shift) {
    if (v == 0 || shift == 0u) {
        return v;
    }
    u32 mag = sticky_shr_u32(u32_abs_i32(v), shift);
    return (v < 0) ? -(i32)mag : (i32)mag;
}

// Strip trailing zero bits from a StickyAccI32 with |v.acc| < 2^29 so every non-zero canonical
// state has odd |acc| (matching Rdna4VdotAndFloatTrees.lean::stickyAccI32Canonicalize).
static __attribute__((always_inline)) StickyAccI32 sticky_acc_i32_canonicalize(StickyAccI32 v) {
    if (v.acc == 0) {
        return sticky_acc_i32_zero();
    }
    u32 mag = u32_abs_i32(v.acc);
    u32 tz = (u32)__builtin_ctz(mag);
    u32 c_mag = mag >> tz;
    i32 c_out = (v.acc < 0) ? -(i32)c_mag : (i32)c_mag;
    return StickyAccI32{c_out, v.exp2 + (i32)tz};
}

// Compact a transient 64-bit signed dyadic product (raw_acc, raw_exp2) into canonical StickyAccI32
// (|acc| < 2^29) with sticky-LSB preservation and zero double rounding for BF16 and FP16 outputs
// (matching Rdna4VdotAndFloatTrees.lean::sticky_acc_i32_from_sig64_compact_bound).
static __attribute__((always_inline)) StickyAccI32 sticky_acc_i32_from_i64_compact(i64 raw_acc, i32 raw_exp2) {
    if (raw_acc == 0LL) {
        return sticky_acc_i32_zero();
    }
    u64 mag = u64_abs_i64(raw_acc);
    u32 msb = 63u - clz64_u64(mag);
    u32 shr = (msb >= 29u) ? (msb - 28u) : 0u;
    u32 c_mag = 0u;
    if (shr == 0u) {
        c_mag = (u32)mag;
    } else if (shr >= 64u) {
        c_mag = 1u;
    } else {
        u64 q = mag >> shr;
        u32 rem_nz = (ctz64_u64(mag) < shr) ? 1u : 0u;
        c_mag = (u32)q | rem_nz;
    }
    i32 comp = (raw_acc < 0LL) ? -(i32)c_mag : (i32)c_mag;
    return sticky_acc_i32_canonicalize(StickyAccI32{comp, raw_exp2 + (i32)shr});
}

// ============================================================================
// 3. Overflow-Free Order-Independent Merge & BF16/FP16 Unpackers
// ============================================================================

// Order-independent overflow-free 32-bit signed merge of two StickyAccI32 values (|hi_aligned| < 2^30,
// |lo_aligned| < 2^29, |sum| < 3 * 2^29 < 2^31), matching Rdna4VdotAndFloatTrees.lean::stickyAccI32Merge.
static __attribute__((always_inline)) StickyAccI32 sticky_acc_i32_merge(StickyAccI32 a, StickyAccI32 b) {
    if (a.acc == 0) {
        return sticky_acc_i32_canonicalize(b);
    }
    if (b.acc == 0) {
        return sticky_acc_i32_canonicalize(a);
    }
    bool swap = (b.exp2 > a.exp2);
    StickyAccI32 hi = swap ? b : a;
    StickyAccI32 lo = swap ? a : b;
    u32 mag_hi = u32_abs_i32(hi.acc);
    u32 msb_hi = 31u - (u32)__builtin_clz(mag_hi);
    u32 headroom = (msb_hi <= 28u) ? (28u - msb_hi) : 0u;
    u32 cap = (msb_hi <= 29u) ? (29u - msb_hi) : 0u;
    u32 d = (u32)(hi.exp2 - lo.exp2);
    bool fits = (d <= headroom);
    u32 sh_hi = fits ? d : cap;
    i32 e_out = fits ? lo.exp2 : (hi.exp2 - (i32)cap);
    i32 lo_aligned = fits ? lo.acc : sticky_shr_i32(lo.acc, d - cap);
    i32 hi_aligned = shl_i32_safe(hi.acc, sh_hi);
    i32 sum = hi_aligned + lo_aligned;
    if (sum == 0) {
        return sticky_acc_i32_zero();
    }
    u32 sum_mag = u32_abs_i32(sum);
    u32 shr_ovf = (sum_mag >= (1u << 30u)) ? 2u : ((sum_mag >= (1u << 29u)) ? 1u : 0u);
    i32 norm_sum = sticky_shr_i32(sum, shr_ovf);
    return sticky_acc_i32_canonicalize(StickyAccI32{norm_sum, e_out + (i32)shr_ovf});
}

// Unpack a finite 16-bit BF16 word into canonical StickyAccI32 (matching unpackBf16U16ToStickyI32).
static __attribute__((always_inline)) StickyAccI32 unpack_bf16_u16_to_sticky_i32(u32 h16) {
    u32 mag15 = h16 & 0x7FFFu;
    if (mag15 == 0u || mag15 >= 0x7F80u) {
        return sticky_acc_i32_zero();
    }
    u32 sign = (h16 >> 15u) & 1u;
    u32 exp_raw = (mag15 >> 7u) & 0xFFu;
    u32 frac7 = mag15 & 0x7Fu;
    u32 sig8 = (exp_raw == 0u) ? frac7 : (0x80u | frac7);
    i32 exp2 = (exp_raw == 0u) ? -133 : ((i32)exp_raw - 134);
    i32 signed_sig = (sign != 0u) ? -(i32)sig8 : (i32)sig8;
    return sticky_acc_i32_canonicalize(StickyAccI32{signed_sig, exp2});
}

// Unpack a finite 16-bit IEEE FP16 word into canonical StickyAccI32 (matching unpackF16U16ToStickyI32).
static __attribute__((always_inline)) StickyAccI32 unpack_f16_u16_to_sticky_i32(u32 h16) {
    u32 mag15 = h16 & 0x7FFFu;
    if (mag15 == 0u || mag15 >= 0x7C00u) {
        return sticky_acc_i32_zero();
    }
    u32 sign = (h16 >> 15u) & 1u;
    u32 exp_raw = (mag15 >> 10u) & 0x1Fu;
    u32 frac10 = mag15 & 0x3FFu;
    u32 sig11 = (exp_raw == 0u) ? frac10 : (0x400u | frac10);
    i32 exp2 = (exp_raw == 0u) ? -24 : ((i32)exp_raw - 25);
    i32 signed_sig = (sign != 0u) ? -(i32)sig11 : (i32)sig11;
    return sticky_acc_i32_canonicalize(StickyAccI32{signed_sig, exp2});
}

// ============================================================================
// 4. Single-Step Branchless 32-Bit Integer-to-IEEE-754 RNE Output Encoders
// ============================================================================

// Single-step branchless 32-bit unsigned integer-to-IEEE-754 RNE encoder matching
// Rdna4VdotAndFloatTrees.lean::rneU32Exp2ToIeeeBits (zero 64-bit shifts, zero float instructions).
static __attribute__((always_inline)) u32 rne_u32_exp2_to_ieee_bits(
    u32 sign_bit,
    u32 mag,
    i32 exp2,
    u32 e_bits,
    u32 p_bits,
    i32 bias,
    i32 max_norm_exp
) {
    u32 mag_safe = (mag != 0u) ? mag : 1u;
    u32 msb = 31u - (u32)__builtin_clz(mag_safe);
    i32 e_biased = exp2 + (i32)msb + bias;
    i32 shr_eff = (e_biased >= 1) ? ((i32)msb - (i32)p_bits) : ((1 - bias - (i32)p_bits) - exp2);

    u32 lsh = (shr_eff < 0 && shr_eff > -32) ? (u32)(-shr_eff) : 0u;
    u32 s_clamp = (shr_eff >= 1 && shr_eff <= 31) ? (u32)shr_eff : 1u;
    u32 q = mag_safe >> s_clamp;
    u32 rem = mag_safe & ((1u << s_clamp) - 1u);
    u32 half = 1u << (s_clamp - 1u);
    u32 q_shr = q + ((rem > half || (rem == half && ((q & 1u) != 0u))) ? 1u : 0u);
    u32 q_32 = (mag_safe > 0x80000000u) ? 1u : 0u;
    u32 q_rne = (shr_eff <= 0)
        ? ((shr_eff <= -32) ? 0u : (mag_safe << lsh))
        : ((shr_eff >= 33) ? 0u : ((shr_eff == 32) ? q_32 : q_shr));

    u32 base_exp = (e_biased >= 1 && e_biased <= max_norm_exp) ? ((u32)(e_biased - 1) << p_bits) : 0u;
    u32 inf_bits = ((1u << e_bits) - 1u) << p_bits;
    u32 comb = (e_biased > max_norm_exp) ? inf_bits : (base_exp + q_rne);
    u32 clamped = (comb >= inf_bits) ? inf_bits : comb;
    return (mag == 0u) ? sign_bit : (sign_bit | clamped);
}

// Single-step pure-integer RNE from StickyAccI32 to 16-bit BF16 bits in [15:0] (+0.0 on exact zero).
static __attribute__((always_inline)) u32 rne_sticky_i32_to_bf16_bits(StickyAccI32 a) {
    if (a.acc == 0) {
        return 0u;
    }
    u32 sign16 = (a.acc < 0) ? 0x8000u : 0u;
    return rne_u32_exp2_to_ieee_bits(sign16, u32_abs_i32(a.acc), a.exp2, 8u, 7u, 127, 254);
}

// Single-step pure-integer RNE from StickyAccI32 to 16-bit IEEE FP16 bits in [15:0] (+0.0 on exact zero).
static __attribute__((always_inline)) u32 rne_sticky_i32_to_f16_bits(StickyAccI32 a) {
    if (a.acc == 0) {
        return 0u;
    }
    u32 sign16 = (a.acc < 0) ? 0x8000u : 0u;
    return rne_u32_exp2_to_ieee_bits(sign16, u32_abs_i32(a.acc), a.exp2, 5u, 10u, 15, 30);
}

#endif // LSI4_GPU_AMD_STICKY_INT32_ACCUMULATOR_HPP
