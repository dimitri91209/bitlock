// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_STICKY_INT128_ACCUMULATOR_GLSL
#define LSI4_GPU_VULKAN_STICKY_INT128_ACCUMULATOR_GLSL

// gpu_vulkan/include/sticky_int128_accumulator.glsl — Standalone Isolated 128-Bit (2 x 64-bit)
// Sticky-LSB Superaccumulator (StickySuperAccI128), 32-Byte Split-K Partial Record
// (StickySplitKPartU128), and 56-Bit Integer Post-Scale Application.
//
// What this module computes:
//   1. Lean-verified 128-bit sticky least-significant-bit right shift (u128_sticky_shr_pair,
//      DirectMatrixCoreAndSuperacc.lean::sticky_lsb_superacc_rne_exact) and overflow-free
//      unsigned u128 sign-magnitude merge (sticky_superacc_i128_merge with shr_ovf in {0, 1, 2},
//      VulkanPortableRuntime.lean::vulkan_sticky_i64_and_u128_merge_no_overflow_exact),
//      executing identically on native 2 x uint64_t (Profile_Full) and emulated 2 x uvec2
//      (Profile_Core13).
//   2. 32-byte wire-compatible StickySplitKPartU128 and 126-bit StickySuperAccI128 isolated
//      strictly to FP32/FP64 weight shaders, sub-64 companion GEMM, FP32-I/O MoE, and
//      splitk_integer_epilogue.comp (zero leaks into fast BF16/FP16 or pre-quantized decode).
//   3. Single-step 56-bit integer post-scale (apply_int_post_scale_sig56_u128) and raw 62-bit
//      signed compaction (sticky_superacc_i128_compact_to_i64_raw).
//
// Used by:
//   - Strictly u128-permitted shaders via gpu_vulkan/common/fp32_u128_epilogue.glsl.
//
// Calls:
//   - Primitives in gpu_vulkan/include/common_types.glsl ONLY (zero cross-width includes).

#include "common_types.glsl"

// ============================================================================
// 1. Lean-Verified 128-Bit (2 x Lsi4U64) Sticky-LSB Right Shift & Partial Record
// ============================================================================

void u128_sticky_shr_pair(
    uint s,
    Lsi4U64 hi64,
    Lsi4U64 lo64,
    out Lsi4U64 out_hi,
    out Lsi4U64 out_lo
) {
    bool nz = !lsi4_u64_is_zero(lsi4_u64_or(hi64, lo64));
    if (s == 0u || !nz) {
        out_hi = hi64;
        out_lo = lo64;
        return;
    }
    uint tz128 = !lsi4_u64_is_zero(lo64) ? lsi4_ctz64(lo64) : (64u + lsi4_ctz64(hi64));
    bool dropped = (tz128 < s);
    Lsi4U64 q_hi = lsi4_u64_zero();
    Lsi4U64 q_lo = lsi4_u64_zero();
    if (s < 64u) {
        q_hi = lsi4_u64_shr(hi64, s);
        q_lo = lsi4_u64_or(lsi4_u64_shr(lo64, s), lsi4_u64_shl(hi64, 64u - s));
    } else if (s < 128u) {
        q_lo = lsi4_u64_shr(hi64, s - 64u);
    }
    out_hi = q_hi;
    out_lo = dropped ? lsi4_u64_or(q_lo, lsi4_u64_one()) : q_lo;
}

// Exact 32-byte (8 x u32) Split-K / MoE partial record matching gpu_amd StickySplitKPartU128.
struct StickySplitKPartU128 {
    uint hi_lo;
    uint hi_hi;
    uint lo_lo;
    uint lo_hi;
    int exp2;
    uint sign;
    uint nonfin_bits;
    uint pad_u32;
};

// ============================================================================
// 2. Dynamic 126-Bit StickySuperAccI128 & Associative Merge
// ============================================================================

struct StickySuperAccI128 {
    uint sign;
    uint pad_u32;
    Lsi4U64 hi;
    Lsi4U64 lo;
    int exp2;
};

StickySuperAccI128 sticky_superacc_i128_zero() {
    return StickySuperAccI128(0u, 0u, lsi4_u64_zero(), lsi4_u64_zero(), 0);
}

bool sticky_superacc_i128_is_zero(StickySuperAccI128 s) {
    return lsi4_u64_is_zero(lsi4_u64_or(s.hi, s.lo));
}

StickySuperAccI128 sticky_superacc_i128_from_part(StickySplitKPartU128 p) {
    return StickySuperAccI128(
        p.sign & 1u,
        0u,
        lsi4_u64_from_uvec2(uvec2(p.hi_lo, p.hi_hi)),
        lsi4_u64_from_uvec2(uvec2(p.lo_lo, p.lo_hi)),
        p.exp2
    );
}

StickySplitKPartU128 sticky_part_u128_pack(StickySuperAccI128 s, uint nonfin_bits) {
    uvec2 uh = lsi4_u64_to_uvec2(s.hi);
    uvec2 ul = lsi4_u64_to_uvec2(s.lo);
    return StickySplitKPartU128(uh.x, uh.y, ul.x, ul.y, s.exp2, s.sign & 1u, nonfin_bits, 0u);
}

StickySuperAccI128 sticky_superacc_i128_canonicalize(StickySuperAccI128 s) {
    bool nz = !lsi4_u64_is_zero(lsi4_u64_or(s.hi, s.lo));
    if (!nz) {
        return sticky_superacc_i128_zero();
    }
    bool lo_z = lsi4_u64_is_zero(s.lo);
    Lsi4U64 base = lo_z ? s.hi : s.lo;
    uint tz = lsi4_ctz64(base);
    Lsi4U64 nlo;
    Lsi4U64 nhi;
    if (lo_z) {
        nlo = lsi4_u64_shr(s.hi, tz);
        nhi = lsi4_u64_zero();
    } else if (tz == 0u) {
        nlo = s.lo;
        nhi = s.hi;
    } else {
        nlo = lsi4_u64_or(lsi4_u64_shr(s.lo, tz), lsi4_u64_shl(s.hi, 64u - tz));
        nhi = lsi4_u64_shr(s.hi, tz);
    }
    int nexp = s.exp2 + (lo_z ? 64 : 0) + int(tz);
    return StickySuperAccI128(s.sign & 1u, 0u, nhi, nlo, nexp);
}

StickySuperAccI128 sticky_superacc_i128_from_i64(Lsi4I64 c, int exp2) {
    if (lsi4_i64_is_zero(c)) {
        return sticky_superacc_i128_zero();
    }
    return StickySuperAccI128(lsi4_i64_is_neg(c) ? 1u : 0u, 0u, lsi4_u64_zero(), lsi4_u64_abs_i64(c), exp2);
}

StickySuperAccI128 sticky_superacc_i128_merge(StickySuperAccI128 a, StickySuperAccI128 b) {
    bool a_zero = lsi4_u64_is_zero(lsi4_u64_or(a.hi, a.lo));
    bool b_zero = lsi4_u64_is_zero(lsi4_u64_or(b.hi, b.lo));
    if (a_zero || (!b_zero && (b.exp2 > a.exp2))) {
        StickySuperAccI128 tmp = a;
        a = b;
        b = tmp;
    }
    StickySuperAccI128 res = a;
    if (!lsi4_u64_is_zero(lsi4_u64_or(b.hi, b.lo))) {
        uint msb_a = !lsi4_u64_is_zero(a.hi) ? (127u - lsi4_clz64(a.hi)) : (63u - lsi4_clz64(a.lo));
        uint headroom = (msb_a < 124u) ? (124u - msb_a) : 0u;
        uint d = uint(a.exp2 - b.exp2);
        uint sh_left = (d <= headroom) ? d : (headroom + 1u);
        int e_out = (d <= headroom) ? b.exp2 : (a.exp2 - int(headroom) - 1);

        Lsi4U64 ah = a.hi;
        Lsi4U64 al = a.lo;
        if (sh_left >= 64u) {
            ah = lsi4_u64_shl(al, sh_left - 64u);
            al = lsi4_u64_zero();
        } else if (sh_left > 0u) {
            ah = lsi4_u64_or(lsi4_u64_shl(ah, sh_left), lsi4_u64_shr(al, 64u - sh_left));
            al = lsi4_u64_shl(al, sh_left);
        }

        Lsi4U64 bh = b.hi;
        Lsi4U64 bl = b.lo;
        if (d > headroom) {
            u128_sticky_shr_pair(d - headroom - 1u, bh, bl, bh, bl);
        }

        uint out_sign = a.sign;
        Lsi4U64 rh;
        Lsi4U64 rl;
        if (a.sign == b.sign) {
            lsi4_add_u128_pair(ah, al, bh, bl, rh, rl);
        } else {
            bool a_ge_b = lsi4_u64_gt(ah, bh) || (lsi4_u64_eq(ah, bh) && lsi4_u64_ge(al, bl));
            if (a_ge_b) {
                lsi4_sub_u128_pair(ah, al, bh, bl, rh, rl);
                out_sign = a.sign;
            } else {
                lsi4_sub_u128_pair(bh, bl, ah, al, rh, rl);
                out_sign = b.sign;
            }
        }
        if (lsi4_u64_is_zero(lsi4_u64_or(rh, rl))) {
            res = sticky_superacc_i128_zero();
        } else {
            Lsi4U64 lim63 = lsi4_u64_shl(lsi4_u64_one(), 63u);
            Lsi4U64 lim62 = lsi4_u64_shl(lsi4_u64_one(), 62u);
            uint shr_ovf = lsi4_u64_ge(rh, lim63) ? 2u : (lsi4_u64_ge(rh, lim62) ? 1u : 0u);
            if (shr_ovf != 0u) {
                u128_sticky_shr_pair(shr_ovf, rh, rl, rh, rl);
                e_out += int(shr_ovf);
            }
            res = StickySuperAccI128(out_sign, 0u, rh, rl, e_out);
        }
    }
    return sticky_superacc_i128_canonicalize(res);
}

// ============================================================================
// 3. 56-Bit Integer Post-Scale & Raw 62-Bit Signed Sticky Compaction
// ============================================================================

StickySuperAccI128 apply_int_post_scale_sig56_u128(
    StickySuperAccI128 s,
    Lsi4U64 comb_sig56,
    int comb_exp,
    uint neg_scale
) {
    if (lsi4_u64_is_zero(lsi4_u64_or(s.hi, s.lo)) || lsi4_u64_is_zero(comb_sig56)) {
        return sticky_superacc_i128_zero();
    }
    Lsi4U64 bit55 = lsi4_u64_shl(lsi4_u64_one(), 55u);
    if (lsi4_u64_eq(comb_sig56, bit55)) {
        return StickySuperAccI128(s.sign ^ (neg_scale & 1u), 0u, s.hi, s.lo, s.exp2 + comb_exp - 1);
    }
    Lsi4U64 sh = s.hi;
    Lsi4U64 sl = s.lo;
    int se = s.exp2;
    Lsi4U64 lim6 = lsi4_u64_shl(lsi4_u64_one(), 6u);
    if (lsi4_u64_ge(sh, lim6)) {
        uint msb_h = 63u - lsi4_clz64(sh);
        uint shr = msb_h - 5u;
        u128_sticky_shr_pair(shr, sh, sl, sh, sl);
        se += int(shr);
    }
    Lsi4U64 p0_hi;
    Lsi4U64 out_lo;
    lsi4_mul_u64_u64_to_u128(sl, comb_sig56, p0_hi, out_lo);
    Lsi4U64 out_hi = lsi4_u64_add(lsi4_u64_mul_lo(sh, comb_sig56), p0_hi);
    return StickySuperAccI128(s.sign ^ (neg_scale & 1u), 0u, out_hi, out_lo, se + comb_exp - 56);
}

void sticky_superacc_i128_compact_to_i64_raw(
    StickySuperAccI128 s,
    out Lsi4I64 out_acc,
    out int out_exp2
) {
    if (lsi4_u64_is_zero(lsi4_u64_or(s.hi, s.lo))) {
        out_acc = lsi4_i64_zero();
        out_exp2 = 0;
        return;
    }
    Lsi4U64 lim62 = lsi4_u64_shl(lsi4_u64_one(), 62u);
    if (lsi4_u64_is_zero(s.hi) && !lsi4_u64_ge(s.lo, lim62)) {
        out_acc = lsi4_i64_from_sign_mag((s.sign & 1u) != 0u, s.lo);
        out_exp2 = s.exp2;
        return;
    }
    uint msb = !lsi4_u64_is_zero(s.hi) ? (127u - lsi4_clz64(s.hi)) : (63u - lsi4_clz64(s.lo));
    uint shr = msb - 61u;
    Lsi4U64 ch;
    Lsi4U64 cl;
    u128_sticky_shr_pair(shr, s.hi, s.lo, ch, cl);
    out_acc = lsi4_i64_from_sign_mag((s.sign & 1u) != 0u, cl);
    out_exp2 = s.exp2 + int(shr);
}

#endif // LSI4_GPU_VULKAN_STICKY_INT128_ACCUMULATOR_GLSL
