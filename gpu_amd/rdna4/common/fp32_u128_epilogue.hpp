// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/common/fp32_u128_epilogue.hpp — Isolated RDNA 4 (gfx1201, gfx1200, Wave32)
// 128-Bit (2 x u64) StickySuperAccI128 Coalesced LDS Layouts, Sub-Block Horner Combiners, Inline
// Natural Compressed Sparse Row Residual Helpers, and Self-Resetting grid_z Split-K Reductions.
//
// What this module computes:
//   Isolates all RDNA 4 128-bit (2 x u64) StickySuperAccI128 helpers away from the 14 purely
//   u128-free RDNA 4 kernel headers:
//     1. Rdna4McSpecLds<false, true> and Rdna4McSpecLds<true, true> LDS specializations plus
//        zero_rdna4_mc_spec_lds_acc and 32-bit/16-bit sign+exponent slot packers.
//     2. horner_i64_rem8_to_u128_rdna4, merge_superacc_i128_fused_rdna4, scale_u128_by_u32_rdna4,
//        scale_u128_f32_bits_compact, sticky_superacc_i128_to_sticky_i64,
//        apply_int_post_scale_sig56_u128_to_i64, and decode_fused_gemv_fp32_5limb_rdna4.
//     3. accum_nat_csr_sticky_u128_strided_g_rdna4 and splitk_gridz_reduce_sticky_u128_row16_rdna4.
//
// Why its math is exact:
//   FP32 weight tiles (4..5 byte limbs x 3-limb BFP24 = 67 bits > 2^63 - 1) and sub-64 companion-
//   scaled GEMM tiles (68..84-bit sig24 + subformats 13/15/17) require the 126-bit StickySuperAccI128
//   window (proofs/LosslessSparseInt4/DirectMatrixCoreAndSuperacc.lean:1807,
//   sticky_lsb_superacc_rne_exact) before single-step IEEE-754 Round-to-Nearest-Even conversion.
//
// Used by:
//   - Included strictly by u128-capable RDNA 4 modules:
//     gpu_amd/rdna4/{gemm/gemm_direct_int_mc, gemm/gemm_dyadic_strict_fallback,
//     gemv/gemv_float_strict_fallback, moe/moe_bucket_and_swiglu_slice, moe/moe_int_mc,
//     moe/moe_bf16_fast_mc, moe/moe_fp16_fast_mc, moe/moe_dyadic_strict_fallback,
//     moe/moe_fp32_vdot, funnel/funnel_pass3_exact, epilogue/splitk_integer_epilogue}.hpp.
//
// Calls:
//   - Primitives in gpu_amd/include/sticky_int128_accumulator.hpp and
//     gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp.

#include "../../include/sticky_int128_accumulator.hpp"
#include "ieee754_chunk_epilogue.hpp"

static __attribute__((always_inline)) StickyAccI64 sticky_superacc_i128_to_sticky_i64(
    StickySuperAccI128 s
) {
    i64 acc = 0LL;
    i32 exp2 = 0;
    sticky_superacc_i128_compact_to_i64_raw(s, acc, exp2);
    return StickyAccI64{acc, exp2};
}

static __attribute__((always_inline)) StickyAccI64 apply_int_post_scale_sig56_u128_to_i64(
    StickySuperAccI128 s,
    u64 comb_sig56,
    i32 comb_exp,
    u32 neg_scale
) {
    return sticky_superacc_i128_to_sticky_i64(
        apply_int_post_scale_sig56_u128(s, comb_sig56, comb_exp, neg_scale));
}

template <>
struct __attribute__((aligned(16))) Rdna4McSpecLds<false, true> {
    u64 acc_lo[8][32];
    u32 acc_se_pk[4][32];
};

template <>
struct __attribute__((aligned(16))) Rdna4McSpecLds<true, true> {
    u64 acc_hi[2][128];
    u64 acc_lo[2][128];
    u32 acc_se[2][128];
    u32 act[16][36];
};

static __attribute__((always_inline)) u32 pack_u128_se(u32 sign, i32 exp2) {
    return ((sign & 1u) << 31u) | ((u32)exp2 & 0x7FFFFFFFu);
}

static __attribute__((always_inline)) void unpack_u128_se(u32 se, u32& sign_out, i32& exp2_out) {
    sign_out = se >> 31u;
    u32 raw31 = se & 0x7FFFFFFFu;
    exp2_out = (i32)(raw31 ^ 0x40000000u) - 0x40000000;
}

static __attribute__((always_inline)) void unpack_u128_se16_slot(
    u32 pk, u32 hi_slot, u32& sign_out, i32& exp2_out
) {
    u32 raw16 = (pk >> (hi_slot * 16u)) & 0xFFFFu;
    sign_out = raw16 >> 15u;
    u32 raw15 = raw16 & 0x7FFFu;
    exp2_out = (i32)(raw15 ^ 0x4000u) - 0x4000;
}

static __attribute__((always_inline)) u32 write_u128_se16_slot(
    u32 pk, u32 hi_slot, u32 sign, i32 exp2
) {
    u32 sh = hi_slot * 16u;
    i32 cl = (exp2 < -16384) ? -16384 : ((exp2 > 16383) ? 16383 : exp2);
    u32 slot16 = ((sign & 1u) << 15u) | ((u32)cl & 0x7FFFu);
    return (pk & ~(0xFFFFu << sh)) | (slot16 << sh);
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) void zero_rdna4_mc_spec_lds_acc(
    __attribute__((address_space(3))) Rdna4McSpecLds<IS_PREFILL, USE_U128>& lds,
    u32 tid
) {
    constexpr u32 R_STEP = rdna4_mc_r_step<IS_PREFILL, USE_U128>();
    if constexpr (USE_U128 && IS_PREFILL) {
        #pragma unroll
        for (u32 r = 0u; r < R_STEP; ++r) {
            lds.acc_hi[r][tid] = 0ULL;
            lds.acc_lo[r][tid] = 0ULL;
            lds.acc_se[r][tid] = 0u;
        }
    } else if constexpr (USE_U128) {
        #pragma unroll
        for (u32 r = 0u; r < R_STEP; ++r) {
            lds.acc_lo[r][tid] = 0ULL;
        }
        #pragma unroll
        for (u32 pk = 0u; pk < (R_STEP >> 1u); ++pk) {
            lds.acc_se_pk[pk][tid] = 0u;
        }
    } else if constexpr (IS_PREFILL) {
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < R_STEP; ++r) {
            lds.acc_sig[r][tid] = 0LL;
        }
        lds.acc_exp_pk[0][tid] = 0u;
        lds.acc_exp_pk[1][tid] = 0u;
    } else {
        #pragma unroll
        for (u32 r = 0u; r < R_STEP; ++r) {
            lds.acc_sig[r][tid] = 0LL;
        }
        #pragma unroll
        for (u32 pk = 0u; pk < (R_STEP >> 1u); ++pk) {
            lds.acc_exp_pk[pk][tid] = 0u;
        }
    }
    _wave32_lds_fence();
}

static __attribute__((always_inline)) StickySuperAccI128 horner_i64_rem8_to_u128_rdna4(
    i64 dot_a, u32 rem8, bool b0_any, i32 sx16_exp, i32 base_shift
) {
    if (!b0_any) {
        return sticky_superacc_i128_from_i64(dot_a, sx16_exp + base_shift);
    }
    if (dot_a == 0LL && rem8 == 0u) {
        return sticky_superacc_i128_zero();
    }
    i32 e_out = sx16_exp - 8 + base_shift;
    if (dot_a >= 0LL) {
        u64 m = (u64)dot_a;
        return StickySuperAccI128{0u, 0u, m >> 56u, (m << 8u) | (u64)rem8, e_out};
    }
    u64 m = u64_abs_i64(dot_a);
    u64 hi = 0ULL, lo = 0ULL;
    sub_u128_pair(m >> 56u, m << 8u, 0ULL, (u64)rem8, hi, lo);
    return ((hi | lo) == 0ULL)
        ? sticky_superacc_i128_zero()
        : StickySuperAccI128{1u, 0u, hi, lo, e_out};
}

static __attribute__((always_inline)) StickySuperAccI128 merge_superacc_i128_fused_rdna4(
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
        u32 msb_a = ((a.hi != 0ULL) ? 127u : 63u) - clz64_fast_rdna4((a.hi != 0ULL) ? a.hi : a.lo);
        u32 headroom = (msb_a < 124u) ? (124u - msb_a) : 0u;
        u32 d = (u32)(a.exp2 - b.exp2);
        bool fits = (d <= headroom);
        u32 sh_left = fits ? d : (headroom + 1u);
        i32 e_out = fits ? b.exp2 : (a.exp2 - (i32)headroom - 1);
        u64 ah = a.hi, al = a.lo;
        if (sh_left >= 64u) {
            ah = al << (sh_left - 64u);
            al = 0ULL;
        } else if (sh_left > 0u) {
            ah = (ah << sh_left) | (al >> (64u - sh_left));
            al = al << sh_left;
        }
        u64 bh = b.hi, bl = b.lo;
        if (!fits) {
            u32 s = d - headroom - 1u;
            u32 tz128 = ((b.lo != 0ULL) ? 0u : 64u) + ctz64_fast_rdna4((b.lo != 0ULL) ? b.lo : b.hi);
            u64 st = (tz128 < s) ? 1ULL : 0ULL;
            u32 s_lo = (s < 64u) ? s : 0u;
            u32 s_inv = (s > 0u && s < 64u) ? (64u - s) : 0u;
            u32 s_hi = (s >= 64u && s < 128u) ? (s - 64u) : 0u;
            u64 nbh = (s == 0u) ? b.hi : ((s < 64u) ? (b.hi >> s_lo) : 0ULL);
            u64 nbl = (s == 0u) ? b.lo : ((s < 64u) ? ((b.lo >> s_lo) | ((s_inv != 0u) ? (b.hi << s_inv) : 0ULL)) : ((s < 128u) ? (b.hi >> s_hi) : 0ULL));
            bh = nbh;
            bl = (s == 0u) ? b.lo : (nbl | st);
        }
        u32 out_sign = a.sign;
        u64 rh = 0ULL, rl = 0ULL;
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
    if ((res.hi | res.lo) == 0ULL) return sticky_superacc_i128_zero();
    bool lo_z = (res.lo == 0ULL);
    u32 tz = ctz64_fast_rdna4(lo_z ? res.hi : res.lo);
    u32 inv_tz = (tz != 0u) ? (64u - tz) : 0u;
    u64 nlo = lo_z ? (res.hi >> tz) : ((res.lo >> tz) | ((inv_tz != 0u) ? (res.hi << inv_tz) : 0ULL));
    u64 nhi = lo_z ? 0ULL : (res.hi >> tz);
    return StickySuperAccI128{res.sign, 0u, nhi, nlo, res.exp2 + (lo_z ? 64 : 0) + (i32)tz};
}

static __attribute__((always_inline)) StickySuperAccI128 scale_u128_by_u32_rdna4(
    StickySuperAccI128 s,
    u32 sig32_u,
    i32 exp_sc,
    u32 neg_sc
) {
    if ((s.hi | s.lo) == 0ULL || sig32_u == 0u) return sticky_superacc_i128_zero();
    u32 tz = (u32)__builtin_ctz(sig32_u);
    u32 u = sig32_u >> tz;
    i32 e_eff = exp_sc + (i32)tz;
    if (u == 1u) {
        return StickySuperAccI128{s.sign ^ (neg_sc & 1u), 0u, s.hi, s.lo, s.exp2 + e_eff};
    }
    u64 sh = s.hi, sl = s.lo;
    i32 se = s.exp2;
    if (sh >= (1ULL << 30u)) {
        u32 shr = 32u - (u32)__builtin_clz((u32)(sh >> 30u) | 1u);
        u64 st = ((sl & ((1ULL << shr) - 1ULL)) != 0ULL) ? 1ULL : 0ULL;
        sl = (sl >> shr) | (sh << (64u - shr)) | st;
        sh >>= shr;
        se += (i32)shr;
    }
    u64 p0_hi = 0ULL, out_lo = 0ULL;
    mul_u64_u32_to_u128(sl, u, p0_hi, out_lo);
    u64 out_hi = sh * (u64)u + p0_hi;
    return StickySuperAccI128{s.sign ^ (neg_sc & 1u), 0u, out_hi, out_lo, se + e_eff};
}

static __attribute__((always_inline)) StickySuperAccI128 scale_u128_f32_bits_compact(
    StickySuperAccI128 s, u32 sc_bits
) {
    u32 mag_sc = sc_bits & 0x7FFFFFFFu;
    if ((s.hi | s.lo) == 0ULL || mag_sc == 0u || mag_sc >= 0x7F800000u) {
        return sticky_superacc_i128_zero();
    }
    u32 sgn_sc = sc_bits >> 31u;
    u32 eraw = opaque_u32_v(mag_sc >> 23u);
    u32 frac = opaque_u32_v(mag_sc & 0x007FFFFFu);
    u32 lz = (eraw == 0u) ? ((u32)__builtin_clz(frac) - 8u) : 0u;
    u32 sig24 = (eraw == 0u) ? (frac << lz) : (0x00800000u | frac);
    i32 e_sc = (eraw == 0u) ? (-149 - (i32)lz) : ((i32)eraw - 150);
    u32 tz = (u32)__builtin_ctz(sig24);
    sig24 >>= tz;
    e_sc += (i32)tz;
    if (sig24 == 1u) {
        return StickySuperAccI128{s.sign ^ sgn_sc, 0u, s.hi, s.lo, s.exp2 + e_sc};
    }
    if (s.hi >= (1ULL << 38u)) {
        s.lo = (s.lo >> 24u) | (s.hi << 40u) | (((s.lo & 0x00FFFFFFULL) != 0ULL) ? 1ULL : 0ULL);
        s.hi >>= 24u;
        s.exp2 += 24;
    }
    u64 p0_hi = 0ULL, out_lo = 0ULL;
    mul_u64_u32_to_u128(s.lo, sig24, p0_hi, out_lo);
    u64 out_hi = s.hi * (u64)sig24 + p0_hi;
    return StickySuperAccI128{s.sign ^ sgn_sc, 0u, out_hi, out_lo, s.exp2 + e_sc};
}

// Single-pass 1..5-limb pure-integer FP32 weight unpacker (subformats 1, 2, 5, 7, 12, 13, 15, 17, 18, 24).
// Used by: gpu_amd/rdna4/gemv/gemv_float_strict_fallback.hpp and gpu_amd/rdna4/moe/moe_fp32_vdot.hpp.
// Calls: load_wt_i32x2_rdna4, load_wt_u32_rdna4, pack4_uz16_to_2limbs_perm_rdna4,
//   decode_fused_2of4_sparse_va_rdna4<false>.
static __attribute__((always_inline)) void decode_fused_gemv_fp32_5limb_rdna4(
    u32 eff_sub,
    u32 s_edt,
    CGPtr<u32> va_base_u32,
    CGPtr<u32> aux_base_u32,
    bool nontemp,
    i32x2 cw_pair,
    u32 hi1w,
    u32 g,
    u32 lane,
    i32x2& va0,
    i32x2& va1,
    i32x2& va2,
    i32x2& va3,
    i32x2& va4
) {
    va0 = {0, 0}; va1 = {0, 0}; va2 = {0, 0}; va3 = {0, 0}; va4 = {0, 0};
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_PRELIM1_FP32_27B || eff_sub == 18u) {
        u32 base32_g = g * 64u + lane * 2u;
        i32x2 w0_pair = load_wt_i32x2_rdna4(va_base_u32, base32_g, nontemp);
        i32x2 w1_pair = load_wt_i32x2_rdna4(va_base_u32, 256u + base32_g, nontemp);
        i32x2 w2_pair = load_wt_i32x2_rdna4(va_base_u32, 512u + base32_g, nontemp);
        bool is_p24 = (eff_sub == LSI4_GPU_TILE_SUBFMT_PRELIM1_FP32_27B);
        u32 nw_or_cw = is_p24
            ? (((g & 2u) == 0u) ? (u32)cw_pair[0] : (u32)cw_pair[1])
            : load_wt_u32_rdna4(va_base_u32, 768u + (g >> 1u) * 64u + lane * 2u + (g & 1u), nontemp);
        u32 l0_0 = 0u, l0_1 = 0u, l1_0 = 0u, l1_1 = 0u, l2_0 = 0u, l2_1 = 0u, l3_0 = 0u, l3_1 = 0u, l4_0 = 0u, l4_1 = 0u;
        #pragma unroll
        for (u32 s_wi = 0u; s_wi < 2u; ++s_wi) {
            u32 wi = __builtin_amdgcn_readfirstlane(s_wi);
            u32 w0_r = (wi == 0u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
            u32 w1   = (wi == 0u) ? (u32)w1_pair[0] : (u32)w1_pair[1];
            u32 w2_r = (wi == 0u) ? (u32)w2_pair[0] : (u32)w2_pair[1];
            u32 w_hi = is_p24 ? w0_r : w2_r;
            u32 w_lo = is_p24 ? w2_r : w0_r;
            u32 zlo[4], zhi[4];
            #pragma unroll
            for (u32 qb = 0u; qb < 4u; ++qb) {
                u32 jb = wi * 4u + qb;
                u32 sh8 = qb * 8u;
                u32 sm_hi = (w_hi >> sh8) & 0xFFu;
                u32 mid = (w1 >> sh8) & 0xFFu;
                u32 lo = (w_lo >> sh8) & 0xFFu;
                u32 mant23 = ((sm_hi & 0x7Fu) << 16u) | (mid << 8u) | lo;
                u32 de3 = (((hi1w >> (g * 8u + jb)) & 1u) << 2u)
                        | ((nw_or_cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u);
                u32 nib4 = (nw_or_cw >> (jb * 4u)) & 0xFu;
                u32 edp1 = ((nib4 & 7u) << 1u) | (sm_hi >> 7u);
                u32 sgn = is_p24 ? (sm_hi >> 7u) : (nib4 >> 3u);
                u32 sh_eff = is_p24 ? (15u - de3) : ((15u - edp1) & 15u);
                bool active = is_p24 ? (((sm_hi | mid | lo | (7u - de3)) != 0u)) : (edp1 != 0u);
                u64 mag64 = active ? (((u64)(0x00800000u | mant23)) << sh_eff) : 0ULL;
                u64 z64 = (u64)((sgn != 0u) ? -(i64)mag64 : (i64)mag64);
                zlo[qb] = (u32)z64;
                zhi[qb] = (u32)(z64 >> 32u);
            }
            u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u;
            pack4_uz16_to_2limbs_perm_rdna4(zlo[0], zlo[1], zlo[2], zlo[3], p3, p4);
            pack4_uz16_to_2limbs_perm_rdna4(zlo[0] >> 16u, zlo[1] >> 16u, zlo[2] >> 16u, zlo[3] >> 16u, p1, p2);
            u32 h01 = __builtin_amdgcn_perm(zhi[1], zhi[0], 0x04000400u);
            u32 h23 = __builtin_amdgcn_perm(zhi[3], zhi[2], 0x04000400u);
            p0 = __builtin_amdgcn_perm(h23, h01, 0x05040100u);
            if (wi == 0u) { l0_0 = p0; l1_0 = p1; l2_0 = p2; l3_0 = p3; l4_0 = p4; }
            else          { l0_1 = p0; l1_1 = p1; l2_1 = p2; l3_1 = p3; l4_1 = p4; }
        }
        va0 = {(i32)l0_0, (i32)l0_1};
        va1 = {(i32)l1_0, (i32)l1_1};
        va2 = {(i32)l2_0, (i32)l2_1};
        va3 = {(i32)l3_0, (i32)l3_1};
        va4 = {(i32)l4_0, (i32)l4_1};
    } else if (eff_sub == 1u || eff_sub == 5u) {
        decode_fused_2of4_sparse_va_rdna4<false>(
            eff_sub, s_edt, va_base_u32, aux_base_u32, nontemp, g, 0u, 0u, va0);
    } else {
        u32 id16 = lane & 15u;
        u32 half = lane >> 4u;
        if (eff_sub != 2u) {
            va0 = load_wt_i32x2_rdna4(va_base_u32, g * 64u + lane * 2u, nontemp);
            if (eff_sub >= 12u) va1 = load_wt_i32x2_rdna4(va_base_u32, (4u + g) * 64u + lane * 2u, nontemp);
            if (eff_sub >= 13u) va2 = load_wt_i32x2_rdna4(va_base_u32, (8u + g) * 64u + lane * 2u, nontemp);
            if (eff_sub == 17u) va3 = load_wt_i32x2_rdna4(va_base_u32, (12u + g) * 64u + lane * 2u, nontemp);
        }
        if (eff_sub == 2u || eff_sub == 15u) {
            u32 sl_base = (eff_sub == 2u) ? 0u : 12u;
            i32x2 va_src = load_wt_i32x2_rdna4(va_base_u32, (sl_base + (g >> 1u)) * 64u + (((g & 1u) << 4u) | id16) * 2u, nontemp);
            u32 wn = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
            u32 ev4 = wn & 0x0F0F0F0Fu, od4 = (wn >> 4u) & 0x0F0F0F0Fu;
            u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
            u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
            if (eff_sub == 2u) {
                va0 = {(i32)(u0 | ((u0 & 0x08080808u) * 0x1Eu)), (i32)(u1 | ((u1 & 0x08080808u) * 0x1Eu))};
            } else {
                va3 = {(i32)(u0 << 4u), (i32)(u1 << 4u)};
            }
        }
    }
}

// Inline natural Compressed Sparse Row strided residual accumulation into StickySuperAccI128 + nf_state (FP32 exact).
static __attribute__((always_inline)) void accum_nat_csr_sticky_u128_strided_g_rdna4(
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 tok_base,
    u32 act_dt,
    u32 rm,
    u32 M,
    u32 K,
    u32 g_wave_init,
    u32 g_stride,
    StickySuperAccI128& my_acc128,
    u32& nf_state
) {
    if (rm >= M) return;
    CGPtr<u32> csr_ro = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO);
    CGPtr<u32> csr_ck = (csr_ro != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO) : nullptr;
    CGPtr<u32> csr_cv = (csr_ck != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO) : nullptr;
    if (csr_cv == nullptr) return;
    u32 cbeg = csr_ro[rm], cend = csr_ro[rm + 1u];
    #pragma clang loop unroll(disable)
    for (u32 it = cbeg + g_wave_init; it < cend; it += g_stride) {
        u32 col = csr_ck[it];
        if (col < K) {
            u32 fbits = load_float3_f32_bits_rdna4(x_nat_raw_u32, tok_base + col, act_dt);
            u32 wbits = csr_cv[it];
            u32 fmag = fbits & 0x7FFFFFFFu, wmag = wbits & 0x7FFFFFFFu;
            if (fmag >= 0x7F800000u || wmag >= 0x7F800000u) {
                u32 r_nf = (fmag == 0u || wmag == 0u || fmag > 0x7F800000u || wmag > 0x7F800000u)
                    ? 0x7FC00000u : (0x7F800000u | ((fbits ^ wbits) & 0x80000000u));
                u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                bool cz = ((my_acc128.hi | my_acc128.lo) == 0ULL);
                u32 lhs = (cur_nf != 0u) ? cur_nf
                    : (cz ? ((nf_state & 1u) << 31u)
                    : ((my_acc128.sign != 0u) ? 0xBF800000u : 0x3F800000u));
                nf_state = ieee_nonfin_add_bits_int(lhs, r_nf);
                my_acc128 = sticky_superacc_i128_zero();
            } else if (fmag != 0u && wmag != 0u && nf_state <= 1u) {
                u32 fe = fmag >> 23u, we = wmag >> 23u;
                u32 fs24 = (fe == 0u) ? (fmag & 0x7FFFFFu) : (0x800000u | (fmag & 0x7FFFFFu));
                u32 ws24 = (we == 0u) ? (wmag & 0x7FFFFFu) : (0x800000u | (wmag & 0x7FFFFFu));
                i32 p_exp = ((fe == 0u) ? -149 : ((i32)fe - 150)) + ((we == 0u) ? -149 : ((i32)we - 150));
                u64 prod48 = (u64)fs24 * (u64)ws24;
                my_acc128 = merge_superacc_i128_fused_rdna4(
                    my_acc128,
                    StickySuperAccI128{(fbits ^ wbits) >> 31u, 0u, 0ULL, prod48, p_exp});
            }
        }
    }
}

// HIP-Graph-safe self-resetting `grid_z` Split-K Wave-0 reduction (StickySuperAccI128 FP32 exact).
static __attribute__((always_inline)) bool splitk_gridz_reduce_sticky_u128_row16_rdna4(
    GPtr<u32> sk_ws_u32,
    u32 tile_m,
    u32 grid_z,
    u32 kz_init,
    u32 lane,
    u32 rm,
    u32 M,
    StickySuperAccI128& my_acc128,
    u32& nf_state
) {
    if (grid_z <= 1u) return true;
    if (lane < 16u) {
        GPtr<u32> sp = ptr_add_g_u32_masked_mut(sk_ws_u32, 256u + (tile_m * grid_z + kz_init) * 96u);
        __scoped_atomic_store_n(&sp[lane * 2u + 0u], (u32)my_acc128.lo, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&sp[lane * 2u + 1u], (u32)(my_acc128.lo >> 32u), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&sp[32u + lane * 2u + 0u], (u32)my_acc128.hi, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&sp[32u + lane * 2u + 1u], (u32)(my_acc128.hi >> 32u), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&sp[64u + lane], pack_u128_se(my_acc128.sign, my_acc128.exp2), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&sp[80u + lane], nf_state, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    u32 prev_cnt = (lane == 0u)
        ? __scoped_atomic_fetch_add(&sk_ws_u32[tile_m], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
        : 0u;
    if (__builtin_amdgcn_readfirstlane(prev_cnt) + 1u < grid_z) {
        return false;
    }
    my_acc128 = sticky_superacc_i128_zero();
    nf_state = 0u;
    if (lane < 16u && rm < M) {
        #pragma clang loop unroll(disable)
        for (u32 kz = 0u; kz < grid_z; ++kz) {
            CGPtr<u32> zp = ptr_add_g_u32_masked((CGPtr<u32>)sk_ws_u32, 256u + (tile_m * grid_z + kz) * 96u);
            u32 l_lo = __scoped_atomic_load_n(&zp[lane * 2u + 0u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u32 l_hi = __scoped_atomic_load_n(&zp[lane * 2u + 1u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u32 h_lo = __scoped_atomic_load_n(&zp[32u + lane * 2u + 0u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u32 h_hi = __scoped_atomic_load_n(&zp[32u + lane * 2u + 1u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u32 wse  = __scoped_atomic_load_n(&zp[64u + lane], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u32 wnf  = __scoped_atomic_load_n(&zp[80u + lane], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u64 wlo = ((u64)l_hi << 32u) | (u64)l_lo;
            u64 whi = ((u64)h_hi << 32u) | (u64)h_lo;
            if (wnf > 1u) {
                u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                bool cz = ((my_acc128.hi | my_acc128.lo) == 0ULL);
                u32 lhs = (cur_nf != 0u) ? cur_nf
                    : (cz ? ((nf_state & 1u) << 31u)
                    : ((my_acc128.sign != 0u) ? 0xBF800000u : 0x3F800000u));
                nf_state = ieee_nonfin_add_bits_int(lhs, wnf);
                my_acc128 = sticky_superacc_i128_zero();
            } else if (nf_state <= 1u && (whi | wlo) != 0ULL) {
                u32 wsgn = 0u;
                i32 wexp = 0;
                unpack_u128_se(wse, wsgn, wexp);
                my_acc128 = merge_superacc_i128_fused_rdna4(
                    my_acc128, StickySuperAccI128{wsgn, 0u, whi, wlo, wexp});
            }
        }
    }
    if (lane == 0u) {
        __scoped_atomic_store_n(&sk_ws_u32[tile_m], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    return true;
}
