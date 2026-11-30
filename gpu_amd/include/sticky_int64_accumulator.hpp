// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_STICKY_INT64_ACCUMULATOR_HPP
#define LSI4_GPU_AMD_STICKY_INT64_ACCUMULATOR_HPP

// gpu_amd/include/sticky_int64_accumulator.hpp — Standalone Pure-Integer 64-Bit Dynamic Signed
// Sticky-LSB Accumulator (StickyAccI64), 16-Byte Split-K Partial Record (StickySplitKPartI64),
// 64-Bit Horner Shift Step, Integer Post-Scales, and Single-Step IEEE-754 RNE Encoders.
//
// What this module computes:
//   1. Safe undefined-behavior-free 64-bit Horner shift step (horner_step_i64_shl) for multi-limb
//      integer Matrix-Core dot-product combination.
//   2. Lean-verified 64-bit sticky least-significant-bit right shifts (sticky_shr_u64,
//      sticky_shr_i64) preserving exact IEEE-754 Round-to-Nearest-Even grid equivalence.
//   3. StickyAccI64 { i64 acc; i32 exp2; } and StickySplitKPartI64 { i64 acc; i32 exp2;
//      u32 nonfin_bits; }: 62-bit dynamic signed window (|acc| < 2^62 + sticky LSB) providing
//      54 guard bits above BF16, 51 above FP16, and 38 above 24-bit IEEE-754 FP32 significands.
//   4. Pure-integer Lsi4IntPostScale multiplication (apply_int_post_scale_sticky_i64,
//      apply_int_post_scale_sig56_sticky_i64), FP32 bit unpacking (unpack_ieee_f32_bits_to_sticky_i64),
//      and single-step integer Round-to-Nearest-Even conversion (rne_u64_exp2_to_ieee_bits,
//      rne_sticky_i64_to_{bf16,f16,f32}_bits).
//
// Why its math is exact:
//   Matches proofs/LosslessSparseInt4/DirectMatrixCoreAndSuperacc.lean (sticky_i64_dtype_matched_rne_exact):
//   sticky_shr_i64 preserves both the quotient parity bit and the non-zero remainder indicator
//   across arbitrary window shifts, guaranteeing associative order-independence across waves and
//   Split-K slices and zero double-rounding error at the single final IEEE-754 RNE boundary.
//
// Used by:
//   - gpu_amd/include/{walsh_hadamard_integer, inline_outlier_strip, splitk_epilogue_common}.hpp
//   - RDNA 4 non-FP32 cross-tile K-merges, Split-K, ExactFunnel, and MoE paths under gpu_amd/rdna4/,
//     plus Instinct CDNA headers under gpu_amd/cdna/.
//
// Calls:
//   - Primitives in gpu_amd/include/common_types.hpp ONLY (zero cross-width accumulator includes).

#include "common_types.hpp"

// ============================================================================
// 1. Safe 64-Bit Horner Shift Combiner & 64-Bit Sticky-LSB Right Shifts
// ============================================================================

// Advance a 64-bit integer Horner shift step: (acc << sh) + limb with zero signed left-shift UB.
static __attribute__((always_inline)) i64 horner_step_i64_shl(i64 acc, u32 sh, i64 limb) {
    return shl_i64_safe(acc, sh) + limb;
}

// Unsigned 64-bit right shift jamming any non-zero dropped bits into bit 0 (branchless via ctz64).
static __attribute__((always_inline)) u64 sticky_shr_u64(u64 val, u32 shift) {
    u32 sh_clamp = (shift < 63u) ? shift : 63u;
    u64 q = (shift == 0u) ? val : ((shift >= 64u) ? 0ULL : (val >> sh_clamp));
    u64 st = (val != 0ULL && ctz64_u64(val) < shift) ? 1ULL : 0ULL;
    return (shift == 0u) ? val : (q | st);
}

// Signed 64-bit sticky right shift matching Lean stickyShr across positive, zero, and negative
// values via odd symmetry stickyShr(s, -y) == -stickyShr(s, y).
static __attribute__((always_inline)) i64 sticky_shr_i64(i64 val, u32 shift) {
    u64 sm = sticky_shr_u64(u64_abs_i64(val), shift);
    i64 signed_sm = (val < 0LL) ? (i64)(0ULL - sm) : (i64)sm;
    return (shift == 0u || val == 0LL) ? val : signed_sm;
}

// ============================================================================
// 2. StickyAccI64, StickySplitKPartI64, Canonicalizer & Associative Merge
// ============================================================================

// Dynamic 64-bit signed sticky integer accumulator maintaining |acc| < 2^62 with bit 0 sticky,
// representing acc * 2^exp2 with 38 guard bits above IEEE-754 FP32.
struct StickyAccI64 {
    i64 acc;
    i32 exp2;
};

// 16-byte (4 x u32) Split-K / MoE partial record for non-FP32 cross-tile K-reductions and MoE routes.
struct alignas(16) StickySplitKPartI64 {
    i64 acc;
    i32 exp2;
    u32 nonfin_bits;
};

static_assert(sizeof(StickySplitKPartI64) == 16, "StickySplitKPartI64 must be 16 bytes");

static __attribute__((always_inline)) StickyAccI64 sticky_acc_i64_zero() {
    return StickyAccI64{0LL, 0};
}

// Branchless odd-significand canonicalizer: whenever bit 0 == 0 (guaranteeing zero sticky bits
// were compacted), strips trailing zero bits via arithmetic shift right with zero EXEC branching.
static __attribute__((always_inline)) StickyAccI64 sticky_acc_i64_canonicalize(StickyAccI64 v) {
    u64 u = (u64)v.acc;
    u32 lo = (u32)u;
    u32 hi = (u32)(u >> 32u);
    u32 safe_lo = (lo != 0u) ? lo : 1u;
    u32 safe_hi = (hi != 0u) ? hi : 1u;
    u32 tz_raw = (lo != 0u) ? (u32)__builtin_ctz(safe_lo) : (32u + (u32)__builtin_ctz(safe_hi));
    u32 tz = (u == 0ULL) ? 0u : tz_raw;
    i64 c_out = v.acc >> tz;
    i32 e_out = (u == 0ULL) ? 0 : (v.exp2 + (i32)tz);
    return StickyAccI64{c_out, e_out};
}

// Construct a normalized StickyAccI64 (|acc| < 2^61) from an arbitrary signed 64-bit integer c * 2^exp2.
static __attribute__((always_inline)) StickyAccI64 sticky_acc_i64_from_i64(i64 c, i32 exp2) {
    if (c == 0LL) {
        return StickyAccI64{0LL, 0};
    }
    u64 mag = u64_abs_i64(c);
    if (mag >= (1ULL << 61u)) {
        u32 shr = (mag >= (1ULL << 63u)) ? 3u : ((mag >= (1ULL << 62u)) ? 2u : 1u);
        u64 sm = (mag >> shr) | (((mag & ((1ULL << shr) - 1ULL)) != 0ULL) ? 1ULL : 0ULL);
        return StickyAccI64{(c < 0LL) ? (i64)(0ULL - sm) : (i64)sm, exp2 + (i32)shr};
    }
    return StickyAccI64{c, exp2};
}

// Merge sub-window tail c_small (|c_small| < 2^d, d >= 1) into acc at exponent step 2^(exp - (d - 1)),
// matching Lean mergeSubwindowTail_eq_stickyShr without shifting acc past 64 bits.
static __attribute__((always_inline)) i64 sticky_merge_subwindow_tail_i64(
    i64 acc,
    i64 c_small
) {
    if (c_small == 0LL) {
        return shl_i64_safe(acc, 1u);
    }
    if (c_small > 0LL) {
        return shl_i64_safe(acc, 1u) + 1LL;
    }
    return shl_i64_safe(acc, 1u) - 1LL;
}

// Merge two StickyAccI64 values (a + b) preserving <= 62-bit dynamic window + sticky LSB with
// a single branchless canonicalize exit (guaranteeing associative Split-K == 1..256 bit-identity).
static __attribute__((always_inline)) StickyAccI64 sticky_acc_i64_merge(
    StickyAccI64 a,
    StickyAccI64 b
) {
    bool a_zero = (a.acc == 0LL);
    bool b_zero = (b.acc == 0LL);
    bool swap = a_zero || (!b_zero && (b.exp2 > a.exp2));
    StickyAccI64 hi = swap ? b : a;
    StickyAccI64 lo = swap ? a : b;

    StickyAccI64 res = hi;
    if (lo.acc != 0LL) {
        u64 mag_hi = u64_abs_i64(hi.acc);
        u32 msb_hi = 63u - clz64_u64(mag_hi);
        u32 headroom = (msb_hi < 60u) ? (60u - msb_hi) : 0u;
        u32 d = (u32)(hi.exp2 - lo.exp2);

        bool fits = (d <= headroom);
        u32 sh_hi = fits ? d : (headroom + 1u);
        i32 e_out = fits ? lo.exp2 : (hi.exp2 - (i32)headroom - 1);
        i64 lo_aligned = fits ? lo.acc : sticky_shr_i64(lo.acc, d - headroom - 1u);
        i64 sum = shl_i64_safe(hi.acc, sh_hi) + lo_aligned;
        u64 abs_sum = u64_abs_i64(sum);
        bool ovf = (abs_sum >= (1ULL << 62u));
        u64 ovf_mag = (abs_sum >> 1u) | (abs_sum & 1ULL);
        i64 norm_sum = ovf ? ((sum < 0LL) ? (i64)(0ULL - ovf_mag) : (i64)ovf_mag) : sum;
        i32 norm_exp = (sum == 0LL) ? 0 : (ovf ? (e_out + 1) : e_out);
        res = StickyAccI64{norm_sum, norm_exp};
    }
    return sticky_acc_i64_canonicalize(res);
}

// ============================================================================
// 3. Pure-Integer Lsi4IntPostScale Multiplication & Single-Step IEEE-754 RNE Encoders
// ============================================================================

// Apply an integer post-scale (sig24_u32 * 2^post_exp2, flags_u16) to StickyAccI64 matching
// engine/src/codec/gpu_execution_metadata.rs::apply_int_post_scale_sticky_i64 bit-for-bit.
static __attribute__((always_inline)) StickyAccI64 apply_int_post_scale_sticky_i64(
    StickyAccI64 in_acc,
    u32 sig24_u32,
    i32 post_exp2,
    u32 flags_u16
) {
    if (in_acc.acc == 0LL || (flags_u16 & LSI4_POST_SCALE_FLAG_ZERO) != 0u || sig24_u32 == 0u) {
        return sticky_acc_i64_zero();
    }
    u32 sign = (in_acc.acc < 0LL) ? 1u : 0u;
    if ((flags_u16 & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) {
        sign ^= 1u;
    }
    u64 mag = u64_abs_i64(in_acc.acc);
    u32 msb = 63u - clz64_u64(mag);
    i32 norm_exp = in_acc.exp2;
    if (msb > 61u) {
        u32 shr = msb - 61u;
        mag = sticky_shr_u64(mag, shr);
        norm_exp += (i32)shr;
    } else if (msb < 60u) {
        u32 shl = 60u - msb;
        mag <<= shl;
        norm_exp -= (i32)shl;
    }
    u64 p_hi = 0ULL;
    u64 p_lo = 0ULL;
    mul_u64_u32_to_u128(mag, sig24_u32, p_hi, p_lo);
    u64 out_lo = (p_lo >> 24u) | (p_hi << 40u) | (((p_lo & 0xFFFFFFULL) != 0ULL) ? 1ULL : 0ULL);
    i64 signed_out = (sign != 0u) ? (i64)(0ULL - out_lo) : (i64)out_lo;
    return sticky_acc_i64_canonicalize(StickyAccI64{signed_out, norm_exp + post_exp2});
}

// Branchless single-step 56-bit integer post-scale (comb_sig56 * 2^(comb_exp - 56)) on StickyAccI64:
// since comb_sig56 in [2^55, 2^56), mag * comb_sig56 has >= 56 significant bits with zero pre-clz.
static __attribute__((always_inline)) StickyAccI64 apply_int_post_scale_sig56_sticky_i64(
    StickyAccI64 in_acc,
    u64 comb_sig56,
    i32 comb_exp,
    u32 neg_scale
) {
    if (in_acc.acc == 0LL || comb_sig56 == 0ULL) {
        return sticky_acc_i64_zero();
    }
    if (comb_sig56 == (1ULL << 55u)) {
        i64 v = ((neg_scale & 1u) != 0u) ? -in_acc.acc : in_acc.acc;
        return StickyAccI64{v, in_acc.exp2 + comb_exp - 1};
    }
    u32 sign = ((in_acc.acc < 0LL) ? 1u : 0u) ^ (neg_scale & 1u);
    u64 mag = u64_abs_i64(in_acc.acc);
    u64 p_hi = 0ULL;
    u64 p_lo = 0ULL;
    mul_u64_u64_to_u128(mag, comb_sig56, p_hi, p_lo);
    u64 out_lo = p_lo;
    i32 out_exp = in_acc.exp2 + comb_exp - 56;
    if ((p_hi != 0ULL) || (p_lo >= (1ULL << 62u))) {
        u32 shr = (p_hi != 0ULL) ? (3u + (63u - clz64_u64(p_hi))) : ((p_lo >= (1ULL << 63u)) ? 2u : 1u);
        u64 st = (p_lo != 0ULL && ctz64_u64(p_lo) < shr) ? 1ULL : 0ULL;
        out_lo = (p_lo >> shr) | (p_hi << (64u - shr)) | st;
        out_exp += (i32)shr;
    }
    i64 signed_out = (sign != 0u) ? (i64)(0ULL - out_lo) : (i64)out_lo;
    return StickyAccI64{signed_out, out_exp};
}

// Round non-negative magnitude mag * 2^exp2 (with sign_bit already positioned at bit e_bits + p_bits)
// to IEEE-754 target format (e_bits, p_bits, bias, max_norm_exp) in one branchless integer RNE step.
static __attribute__((always_inline)) u32 rne_u64_exp2_to_ieee_bits(
    u32 sign_bit,
    u64 mag,
    i32 exp2,
    u32 e_bits,
    u32 p_bits,
    i32 bias,
    i32 max_norm_exp
) {
    u64 mag_safe = (mag != 0ULL) ? mag : 1ULL;
    u32 msb = 63u - clz64_u64(mag_safe);
    i32 e_biased = exp2 + (i32)msb + bias;
    i32 shr_eff = (e_biased >= 1) ? ((i32)msb - (i32)p_bits) : ((1 - bias - (i32)p_bits) - exp2);

    u32 lsh = (shr_eff < 0 && shr_eff > -64) ? (u32)(-shr_eff) : 0u;
    u32 s_clamp = (shr_eff >= 1 && shr_eff <= 63) ? (u32)shr_eff : 1u;
    u64 q = mag_safe >> s_clamp;
    u64 rem = mag_safe & ((1ULL << s_clamp) - 1ULL);
    u64 half = 1ULL << (s_clamp - 1u);
    u32 q_shr = (u32)(q + ((rem > half || (rem == half && ((q & 1ULL) != 0ULL))) ? 1ULL : 0ULL));
    u32 q_64 = (mag_safe > (1ULL << 63u)) ? 1u : 0u;
    u32 q_rne = (shr_eff <= 0)
        ? ((shr_eff <= -32) ? 0u : (u32)(mag_safe << lsh))
        : ((shr_eff >= 65) ? 0u : ((shr_eff == 64) ? q_64 : q_shr));

    u32 base_exp = (e_biased >= 1 && e_biased <= max_norm_exp) ? ((u32)(e_biased - 1) << p_bits) : 0u;
    u32 inf_bits = ((1u << e_bits) - 1u) << p_bits;
    u32 comb = (e_biased > max_norm_exp) ? inf_bits : (base_exp + q_rne);
    u32 clamped = (comb >= inf_bits) ? inf_bits : comb;
    return (mag == 0ULL) ? sign_bit : (sign_bit | clamped);
}

// Single-step integer RNE from StickyAccI64 to 16-bit BF16 bits in [15:0] (+0.0 on exact zero).
static __attribute__((always_inline)) u32 rne_sticky_i64_to_bf16_bits(StickyAccI64 a) {
    if (a.acc == 0LL) {
        return 0u;
    }
    u32 sign16 = (a.acc < 0LL) ? 0x8000u : 0u;
    return rne_u64_exp2_to_ieee_bits(sign16, u64_abs_i64(a.acc), a.exp2, 8u, 7u, 127, 254);
}

// Single-step integer RNE from StickyAccI64 to 16-bit IEEE FP16 bits in [15:0] (+0.0 on exact zero).
static __attribute__((always_inline)) u32 rne_sticky_i64_to_f16_bits(StickyAccI64 a) {
    if (a.acc == 0LL) {
        return 0u;
    }
    u32 sign16 = (a.acc < 0LL) ? 0x8000u : 0u;
    return rne_u64_exp2_to_ieee_bits(sign16, u64_abs_i64(a.acc), a.exp2, 5u, 10u, 15, 30);
}

// Single-step integer RNE from StickyAccI64 to 32-bit IEEE FP32 bits (+0.0 on exact zero).
static __attribute__((always_inline)) u32 rne_sticky_i64_to_f32_bits(StickyAccI64 a) {
    if (a.acc == 0LL) {
        return 0u;
    }
    u32 sign32 = (a.acc < 0LL) ? 0x80000000u : 0u;
    return rne_u64_exp2_to_ieee_bits(sign32, u64_abs_i64(a.acc), a.exp2, 8u, 23u, 127, 254);
}

// Unpack a finite non-zero 32-bit IEEE-754 FP32 bit pattern into a StickyAccI64 (returns 0 on +-0.0).
static __attribute__((always_inline)) StickyAccI64 unpack_ieee_f32_bits_to_sticky_i64(u32 bits) {
    u32 mag = bits & 0x7FFFFFFFu;
    if (mag == 0u || mag >= 0x7F800000u) {
        return sticky_acc_i64_zero();
    }
    u32 sign = bits >> 31u;
    u32 exp_raw = (mag >> 23u) & 0xFFu;
    u32 frac = mag & 0x007FFFFFu;
    u64 sig = (exp_raw == 0u) ? (u64)frac : (u64)(0x00800000u | frac);
    i32 exp2 = (exp_raw == 0u) ? -149 : ((i32)exp_raw - 150);
    i64 signed_sig = (sign != 0u) ? -(i64)sig : (i64)sig;
    return StickyAccI64{signed_sig, exp2};
}

#endif // LSI4_GPU_AMD_STICKY_INT64_ACCUMULATOR_HPP
