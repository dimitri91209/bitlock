// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_STICKY_INT128_ACCUMULATOR_HPP
#define LSI4_GPU_AMD_STICKY_INT128_ACCUMULATOR_HPP

// gpu_amd/include/sticky_int128_accumulator.hpp — Standalone Isolated 128-Bit (2 x u64)
// Sticky-LSB Superaccumulator (StickySuperAccI128), 32-Byte Split-K Partial Record
// (StickySplitKPartU128), and 56-Bit Integer Post-Scale Application.
//
// What this module computes:
//   1. Lean-verified 128-bit (2 x u64) sticky least-significant-bit right shift (u128_sticky_shr_pair).
//   2. StickySplitKPartU128 (32-byte Split-K / MoE partial record) and StickySuperAccI128
//      (126-bit 2 x u64 dynamic window + sticky LSB, providing 102 guard bits above FP32 with
//      zero 256-bit arithmetic and zero compiler runtime library calls), isolated to FP32/FP64
//      weight kernels, sub-64 companion-scaled GEMM (68..84-bit sig24 + subformats 13/15/17), and
//      FP32-I/O MoE paths on AMD RDNA 4 (leaving 14 fast/non-u128 RDNA 4 headers 100% u128-free).
//   3. Single-step 56-bit integer post-scale (apply_int_post_scale_sig56_u128) and sticky-exact
//      raw 62-bit signed compaction (sticky_superacc_i128_compact_to_i64_raw).
//
// Why its math is exact:
//   Matches proofs/LosslessSparseInt4/DirectMatrixCoreAndSuperacc.lean (sticky_lsb_superacc_rne_exact):
//   u128_sticky_shr_pair preserves both quotient parity and remainder non-zero status across
//   arbitrary exponent spans before single-step IEEE-754 Round-to-Nearest-Even output conversion.
//
// Used by:
//   - RDNA 4 u128-capable headers ONLY (via rdna4/common/fp32_u128_epilogue.hpp):
//     gpu_amd/rdna4/{gemm/gemm_direct_int_mc, gemm/gemm_dyadic_strict_fallback,
//     gemv/gemv_float_strict_fallback, moe/moe_bucket_and_swiglu_slice, moe/moe_int_mc,
//     moe/moe_bf16_fast_mc, moe/moe_fp16_fast_mc, moe/moe_dyadic_strict_fallback,
//     funnel/funnel_pass3_exact, epilogue/splitk_integer_epilogue}.hpp
//   - Instinct CDNA headers under gpu_amd/cdna/.
//
// Calls:
//   - Primitives in gpu_amd/include/common_types.hpp ONLY (zero cross-width accumulator includes).

#include "common_types.hpp"

// ============================================================================
// 1. Lean-Verified 128-Bit (2 x u64) Sticky-LSB Right Shift & Partial Record
// ============================================================================

// Unsigned 128-bit (2 x u64) branchless sticky right shift matching Lean u128StickyShrPair.
static __attribute__((always_inline)) void u128_sticky_shr_pair(
    u32 s,
    u64 hi64,
    u64 lo64,
    u64& out_hi,
    u64& out_lo
) {
    bool nz = ((hi64 | lo64) != 0ULL);
    u32 tz128 = (lo64 != 0ULL) ? ctz64_u64(lo64) : (64u + ctz64_u64(hi64));
    u64 st = (nz && (tz128 < s)) ? 1ULL : 0ULL;
    u32 s_lo = (s < 64u) ? s : 0u;
    u32 s_inv = (s > 0u && s < 64u) ? (64u - s) : 0u;
    u32 s_hi = (s >= 64u && s < 128u) ? (s - 64u) : 0u;
    u64 q_hi = (s == 0u) ? hi64 : ((s < 64u) ? (hi64 >> s_lo) : 0ULL);
    u64 q_lo = (s == 0u)
        ? lo64
        : ((s < 64u)
            ? ((lo64 >> s_lo) | ((s_inv != 0u) ? (hi64 << s_inv) : 0ULL))
            : ((s < 128u) ? (hi64 >> s_hi) : 0ULL));
    out_hi = q_hi;
    out_lo = (s == 0u) ? lo64 : (q_lo | st);
}

// 32-byte (8 x u32) Split-K / MoE partial record for FP32/FP64 weight kernels, sub-64 companion GEMM,
// and FP32-I/O MoE paths.
struct alignas(16) StickySplitKPartU128 {
    u64 hi;
    u64 lo;
    i32 exp2;
    u32 sign;
    u32 nonfin_bits;
    u32 pad_u32;
};

static_assert(sizeof(StickySplitKPartU128) == 32, "StickySplitKPartU128 must be 32 bytes");

// ============================================================================
// 2. Dynamic 126-Bit (2 x u64) StickySuperAccI128 & Associative Merge
// ============================================================================

// Dynamic 128-bit (2 x u64, sign-magnitude, hi < 2^62) sticky superaccumulator for FP32/FP64
// weight kernels, sub-64 companion GEMM, and FP32-I/O MoE (102 guard bits above FP32, zero 256-bit math).
struct StickySuperAccI128 {
    u32 sign;
    u32 pad_u32;
    u64 hi;
    u64 lo;
    i32 exp2;
};

static __attribute__((always_inline)) StickySuperAccI128 sticky_superacc_i128_zero() {
    return StickySuperAccI128{0u, 0u, 0ULL, 0ULL, 0};
}

// Branchless odd-significand canonicalizer for StickySuperAccI128 (0 EXEC-divergent branches).
static __attribute__((always_inline)) StickySuperAccI128 sticky_superacc_i128_canonicalize(
    StickySuperAccI128 s
) {
    bool nz = ((s.hi | s.lo) != 0ULL);
    bool lo_z = (s.lo == 0ULL);
    u64 base = lo_z ? s.hi : s.lo;
    u32 tz = nz ? ctz64_u64(base) : 0u;
    u32 inv_tz = (tz != 0u) ? (64u - tz) : 0u;
    u64 nlo = !nz ? 0ULL : (lo_z ? (s.hi >> tz) : ((s.lo >> tz) | ((inv_tz != 0u) ? (s.hi << inv_tz) : 0ULL)));
    u64 nhi = (!nz || lo_z) ? 0ULL : (s.hi >> tz);
    i32 nexp = !nz ? 0 : (s.exp2 + (lo_z ? 64 : 0) + (i32)tz);
    return StickySuperAccI128{nz ? s.sign : 0u, 0u, nhi, nlo, nexp};
}

static __attribute__((always_inline)) StickySuperAccI128 sticky_superacc_i128_from_i64(
    i64 c,
    i32 exp2
) {
    return (c == 0LL)
        ? sticky_superacc_i128_zero()
        : StickySuperAccI128{(c < 0LL) ? 1u : 0u, 0u, 0ULL, u64_abs_i64(c), exp2};
}

// Merge two StickySuperAccI128 values using 2 x u64 sticky shifting with a single canonicalize exit.
static __attribute__((always_inline)) StickySuperAccI128 sticky_superacc_i128_merge(
    StickySuperAccI128 a,
    StickySuperAccI128 b
) {
    bool a_zero = ((a.hi | a.lo) == 0ULL);
    bool b_zero = ((b.hi | b.lo) == 0ULL);
    if (a_zero || (!b_zero && (b.exp2 > a.exp2))) {
        StickySuperAccI128 tmp = a;
        a = b;
        b = tmp;
    }
    StickySuperAccI128 res = a;
    if ((b.hi | b.lo) != 0ULL) {
        u32 msb_a = (a.hi != 0ULL) ? (127u - clz64_u64(a.hi)) : (63u - clz64_u64(a.lo));
        u32 headroom = (msb_a < 124u) ? (124u - msb_a) : 0u;
        u32 d = (u32)(a.exp2 - b.exp2);
        u32 sh_left = (d <= headroom) ? d : (headroom + 1u);
        i32 e_out = (d <= headroom) ? b.exp2 : (a.exp2 - (i32)headroom - 1);

        u64 ah = a.hi;
        u64 al = a.lo;
        if (sh_left >= 64u) {
            ah = al << (sh_left - 64u);
            al = 0ULL;
        } else if (sh_left > 0u) {
            ah = (ah << sh_left) | (al >> (64u - sh_left));
            al = al << sh_left;
        }

        u64 bh = b.hi;
        u64 bl = b.lo;
        if (d > headroom) {
            u128_sticky_shr_pair(d - headroom - 1u, bh, bl, bh, bl);
        }

        u32 out_sign = a.sign;
        u64 rh = 0ULL;
        u64 rl = 0ULL;
        if (a.sign == b.sign) {
            add_u128_pair(ah, al, bh, bl, rh, rl);
        } else {
            bool a_ge_b = (ah > bh) || ((ah == bh) && (al >= bl));
            if (a_ge_b) {
                sub_u128_pair(ah, al, bh, bl, rh, rl);
                out_sign = a.sign;
            } else {
                sub_u128_pair(bh, bl, ah, al, rh, rl);
                out_sign = b.sign;
            }
        }
        if ((rh | rl) == 0ULL) {
            res = sticky_superacc_i128_zero();
        } else {
            if (rh >= (1ULL << 62u)) {
                rl = (rl >> 1u) | (rh << 63u) | (rl & 1ULL);
                rh >>= 1u;
                e_out += 1;
            }
            res = StickySuperAccI128{out_sign, 0u, rh, rl, e_out};
        }
    }
    return sticky_superacc_i128_canonicalize(res);
}

// ============================================================================
// 3. 56-Bit Integer Post-Scale & Raw 62-Bit Signed Sticky Compaction
// ============================================================================

// Single-step 56-bit integer post-scale (comb_sig56 * 2^(comb_exp - 56)) on StickySuperAccI128
// returning StickySuperAccI128 (hi < 2^62) so FP32/companion bias and accumulate merges stay in 128-bit space.
static __attribute__((always_inline)) StickySuperAccI128 apply_int_post_scale_sig56_u128(
    StickySuperAccI128 s,
    u64 comb_sig56,
    i32 comb_exp,
    u32 neg_scale
) {
    if ((s.hi | s.lo) == 0ULL || comb_sig56 == 0ULL) {
        return sticky_superacc_i128_zero();
    }
    if (comb_sig56 == (1ULL << 55u)) {
        return StickySuperAccI128{s.sign ^ (neg_scale & 1u), 0u, s.hi, s.lo, s.exp2 + comb_exp - 1};
    }
    u64 sh = s.hi;
    u64 sl = s.lo;
    i32 se = s.exp2;
    if (sh >= (1ULL << 6u)) {
        u32 msb_h = 63u - clz64_u64(sh);
        u32 shr = msb_h - 5u;
        u128_sticky_shr_pair(shr, sh, sl, sh, sl);
        se += (i32)shr;
    }
    u64 p0_hi = 0ULL;
    u64 out_lo = 0ULL;
    mul_u64_u64_to_u128(sl, comb_sig56, p0_hi, out_lo);
    u64 out_hi = sh * comb_sig56 + p0_hi;
    return StickySuperAccI128{s.sign ^ (neg_scale & 1u), 0u, out_hi, out_lo, se + comb_exp - 56};
}

// Compact a StickySuperAccI128 into raw 62-bit signed (out_acc, out_exp2) preserving sticky LSB exactness
// with zero cross-width accumulator struct dependency inside sticky_int128_accumulator.hpp.
static __attribute__((always_inline)) void sticky_superacc_i128_compact_to_i64_raw(
    StickySuperAccI128 s,
    i64& out_acc,
    i32& out_exp2
) {
    if ((s.hi | s.lo) == 0ULL) {
        out_acc = 0LL;
        out_exp2 = 0;
        return;
    }
    if (s.hi == 0ULL && s.lo < (1ULL << 62u)) {
        out_acc = (s.sign != 0u) ? (i64)(0ULL - s.lo) : (i64)s.lo;
        out_exp2 = s.exp2;
        return;
    }
    u32 msb = (s.hi != 0ULL) ? (127u - clz64_u64(s.hi)) : (63u - clz64_u64(s.lo));
    u32 shr = msb - 61u;
    u64 ch = 0ULL;
    u64 cl = 0ULL;
    u128_sticky_shr_pair(shr, s.hi, s.lo, ch, cl);
    out_acc = (s.sign != 0u) ? (i64)(0ULL - cl) : (i64)cl;
    out_exp2 = s.exp2 + (i32)shr;
}

#endif // LSI4_GPU_AMD_STICKY_INT128_ACCUMULATOR_HPP
