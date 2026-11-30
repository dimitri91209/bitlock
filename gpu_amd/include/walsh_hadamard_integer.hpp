// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_WALSH_HADAMARD_INTEGER_HPP
#define LSI4_GPU_AMD_WALSH_HADAMARD_INTEGER_HPP

// gpu_amd/include/walsh_hadamard_integer.hpp — Shared Rademacher SplitMix64 Sign-Flip Generator
// & Pure-Integer 32-Bit Register-Resident 64-Point Walsh-Hadamard / 16-Point Kronecker Butterflies.
//
// What this module computes:
//   1. Deterministic per-column Rademacher sign-flip bits (+1 or -1) from either an explicit
//      bitmask plane or a stateless 64-bit SplitMix64 block hash (matching Rust SplitMix64 bit-for-bit).
//   2. Pure-integer 32-bit signed Wave32 (2 elements per lane across 32 lanes) and Wave64
//      (1 element per lane across 64 lanes) unnormalized 64-point Sylvester Walsh-Hadamard (H_64,
//      paired with exp_x -= 3) and 16-point circulant Kronecker (C_4 x C_4, paired with exp_x -= 2)
//      butterflies via __builtin_amdgcn_ds_bpermute (zero floating-point instructions in butterflies).
//   3. Exact multi-window 24-bit integer peeling transforms accumulating across arbitrary exponent
//      spans into StickyAccI64 without overflow or top-window cancellation loss, plus
//      backward-compatible Wave32 and Wave64 wrappers.
//
// Why its math is exact:
//   Each butterfly window peels 24-bit normalized integer chunks |z_j| <= 2^24 - 1, so after 6
//   radix-2 stages |H_64(z)_i| <= 64 * (2^24 - 1) < 2^30 < 2^31 - 1 (and after two C_4 stages
//   |(C_4 x C_4)(z)_i| <= 16 * (2^24 - 1) < 2^28), guaranteeing zero 32-bit signed overflow,
//   zero floating-point butterfly rounding, and exact 2^-3 / 2^-2 exponent shifts.
//
// Used by:
//   - gpu_amd/rdna4/{epilogue/activation_integer_slicer, moe/moe_bucket_and_swiglu_slice, funnel/funnel_pass3_exact}.hpp
//   - gpu_amd/cdna/{activation_integer_slicer, grouped_moe_matrix_core, exact_funnel_and_embed}.hpp
//
// Calls:
//   - Primitives in gpu_amd/include/{common_types, sticky_int64_accumulator,
//     integer_float_bijections}.hpp and __builtin_amdgcn_ds_bpermute.

#include "common_types.hpp"
#include "sticky_int64_accumulator.hpp"
#include "integer_float_bijections.hpp"

// Return 1u if column k_idx receives a Rademacher -1 sign flip, or 0u for +1 (address-space polymorphic).
template <typename PtrT>
static __attribute__((always_inline)) u32 sign_flip_bit(
    PtrT sign_mask_u32,
    u64 sign_seed_u64,
    u32 k_idx
) {
    if (sign_mask_u32 != nullptr) {
        return (sign_mask_u32[k_idx >> 5u] >> (k_idx & 31u)) & 1u;
    }
    if (sign_seed_u64 != 0ULL) {
        u64 blk = (u64)(k_idx >> 6u);
        u64 z = sign_seed_u64 ^ (blk * 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31u);
        return (u32)((z >> (k_idx & 63u)) & 1ULL);
    }
    return 0u;
}

// ============================================================================
// 1. Pure-Integer i32 RDNA 4 Wave32 Butterflies (Lanes 0..31 hold k=lane and k=lane+32)
// ============================================================================

// Unnormalized 64-point Sylvester Walsh-Hadamard transform H_64 in exact signed i32 across Wave32
// (caller applies exp_x -= 3 for orthonormal 2^-3 * H_64; 0 float instructions).
static __attribute__((always_inline)) void wave32_h64_pair_i32(i32& z0, i32& z1, u32 lane) {
    i32 a0 = z0;
    i32 a1 = z1;
    z0 = a0 + a1;
    z1 = a0 - a1;
    #pragma unroll
    for (u32 d = 1u; d <= 16u; d <<= 1u) {
        i32 peer = (i32)((lane ^ d) << 2u);
        i32 p0 = __builtin_amdgcn_ds_bpermute(peer, z0);
        i32 p1 = __builtin_amdgcn_ds_bpermute(peer, z1);
        z0 = ((lane & d) == 0u) ? (z0 + p0) : (p0 - z0);
        z1 = ((lane & d) == 0u) ? (z1 + p1) : (p1 - z1);
    }
}

// Unnormalized 16-point circulant Kronecker transform (C_4 x C_4, forward or transpose inverse)
// in exact signed i32 across Wave32 (caller applies exp_x -= 2 for orthonormal 2^-2 * (C_4 x C_4)).
static __attribute__((always_inline)) void wave32_k16_c4x4_pair_i32(
    i32& z0,
    i32& z1,
    u32 lane,
    bool inverse
) {
    u32 shift_off = inverse ? 1u : 3u;
    u32 neg1 = (lane & ~3u) | ((lane + shift_off) & 3u);
    u32 j4 = (lane >> 2u) & 3u;
    u32 neg4 = (lane & ~12u) | (((j4 + shift_off) & 3u) << 2u);

    i32 p1 = (i32)((lane ^ 1u) << 2u);
    i32 p2 = (i32)((lane ^ 2u) << 2u);
    i32 s0 = z0 + __builtin_amdgcn_ds_bpermute(p1, z0);
    s0 = s0 + __builtin_amdgcn_ds_bpermute(p2, s0);
    i32 n0 = __builtin_amdgcn_ds_bpermute((i32)(neg1 << 2u), z0);
    i32 s1 = z1 + __builtin_amdgcn_ds_bpermute(p1, z1);
    s1 = s1 + __builtin_amdgcn_ds_bpermute(p2, s1);
    i32 n1 = __builtin_amdgcn_ds_bpermute((i32)(neg1 << 2u), z1);
    z0 = s0 - shl_i32_safe(n0, 1u);
    z1 = s1 - shl_i32_safe(n1, 1u);

    i32 p4 = (i32)((lane ^ 4u) << 2u);
    i32 p8 = (i32)((lane ^ 8u) << 2u);
    i32 t0 = z0 + __builtin_amdgcn_ds_bpermute(p4, z0);
    t0 = t0 + __builtin_amdgcn_ds_bpermute(p8, t0);
    i32 m0 = __builtin_amdgcn_ds_bpermute((i32)(neg4 << 2u), z0);
    i32 t1 = z1 + __builtin_amdgcn_ds_bpermute(p4, z1);
    t1 = t1 + __builtin_amdgcn_ds_bpermute(p8, t1);
    i32 m1 = __builtin_amdgcn_ds_bpermute((i32)(neg4 << 2u), z1);
    z0 = t0 - shl_i32_safe(m0, 1u);
    z1 = t1 - shl_i32_safe(m1, 1u);
}

#if defined(__gfx1200__) || defined(__gfx1201__)
// Exact Wave32 pure-integer orthogonal transform (H_64 with exp_x -= 3, or K_16 with exp_x -= 2)
// over arbitrary-range ActDyadicElem pairs (e0, e1) via descending 24-bit i32 butterfly windows
// merged into StickyAccI64 (single butterfly pass on 99.99% of blocks; exact under cancellation).
static __attribute__((always_inline)) void wave32_transform_dyadic_pair_int(
    ActDyadicElem e0,
    ActDyadicElem e1,
    u32 lane,
    u32 tk,
    bool inverse,
    StickyAccI64& out0,
    StickyAccI64& out1,
    u32& nonfin0,
    u32& nonfin1
) {
    bool is_k16 = (tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4);
    if (is_k16) {
        u32 half_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
        nonfin0 = ((__builtin_amdgcn_ballot_w32(e0.nonfin != 0u) & half_mask) != 0u) ? 1u : 0u;
        nonfin1 = ((__builtin_amdgcn_ballot_w32(e1.nonfin != 0u) & half_mask) != 0u) ? 1u : 0u;
    } else {
        u32 any_nf = (__builtin_amdgcn_ballot_w32((e0.nonfin | e1.nonfin) != 0u) != 0u) ? 1u : 0u;
        nonfin0 = any_nf;
        nonfin1 = any_nf;
    }

    u32 rem0 = e0.sig24;
    u32 rem1 = e1.sig24;
    i32 et0 = e0.exp_top;
    i32 et1 = e1.exp_top;
    u32 sgn0 = e0.sign;
    u32 sgn1 = e1.sign;
    out0 = sticky_acc_i64_zero();
    out1 = sticky_acc_i64_zero();
    i32 exp_shift = is_k16 ? -2 : -3;

    while (__builtin_amdgcn_ballot_w32((rem0 | rem1) != 0u) != 0u) {
        i32 k0 = (rem0 != 0u) ? et0 : -32768;
        i32 k1 = (rem1 != 0u) ? et1 : -32768;
        i32 em = (k0 > k1) ? k0 : k1;
        #pragma unroll
        for (u32 o = 16u; o >= 1u; o >>= 1u) {
            i32 p = __builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), em);
            if (p > em) em = p;
        }

        i32 z0 = 0;
        if (rem0 != 0u && (em - et0) <= 23) {
            u32 d = (u32)(em - et0);
            u32 take = rem0 >> d;
            u32 lo = (d == 0u) ? 0u : (rem0 & ((1u << d) - 1u));
            if (lo == 0u) {
                rem0 = 0u;
            } else {
                u32 lz = (u32)__builtin_clz(lo) - 8u;
                rem0 = lo << lz;
                et0 -= (i32)lz;
            }
            z0 = (sgn0 != 0u) ? -(i32)take : (i32)take;
        }

        i32 z1 = 0;
        if (rem1 != 0u && (em - et1) <= 23) {
            u32 d = (u32)(em - et1);
            u32 take = rem1 >> d;
            u32 lo = (d == 0u) ? 0u : (rem1 & ((1u << d) - 1u));
            if (lo == 0u) {
                rem1 = 0u;
            } else {
                u32 lz = (u32)__builtin_clz(lo) - 8u;
                rem1 = lo << lz;
                et1 -= (i32)lz;
            }
            z1 = (sgn1 != 0u) ? -(i32)take : (i32)take;
        }

        if (is_k16) {
            wave32_k16_c4x4_pair_i32(z0, z1, lane, inverse);
        } else {
            wave32_h64_pair_i32(z0, z1, lane);
        }

        i32 win_exp = (em - 23) + exp_shift;
        #pragma clang loop unroll(disable)
        for (u32 h = 0u; h < 2u; ++h) {
            i32 zh = (h == 0u) ? z0 : z1;
            StickyAccI64 cur = (h == 0u) ? out0 : out1;
            StickyAccI64 nxt = sticky_acc_i64_merge(cur, sticky_acc_i64_from_i64((i64)zh, win_exp));
            if (h == 0u) out0 = nxt; else out1 = nxt;
        }
    }
}
#endif

// Compact branchless IEEE-754 FP32 bit unpacker (0 if/else ladders, 0 16-bit narrowing).
static __attribute__((always_inline)) ActDyadicElem unpack_f32_bits_to_dyadic_int(u32 u) {
    u32 s = u >> 31u;
    u32 mag = u & 0x7FFFFFFFu;
    u32 e = opaque_u32_v(mag >> 23u);
    u32 m = mag & 0x007FFFFFu;
    u32 lz = (u32)__builtin_clz(m | 1u) - 8u;
    bool is_nonfin = (e == 0xFFu);
    bool is_zero = (mag == 0u);
    u32 sig24 = (is_nonfin || is_zero) ? 0u : ((e == 0u) ? (m << lz) : (0x00800000u | m));
    i32 et = (is_nonfin || is_zero) ? 0 : ((e == 0u) ? (-126 - (i32)lz) : ((i32)e - 127));
    return ActDyadicElem{(sig24 != 0u) ? s : 0u, sig24, et, is_nonfin ? 1u : 0u};
}

// Extract a 25-bit sticky-LSB signed integer significand at window [em .. em-24] in branchless 32-bit ops.
static __attribute__((always_inline)) i32 extract_dyadic_25b_sticky_i32(ActDyadicElem e, i32 em) {
    u32 d = (e.sig24 != 0u) ? (u32)(em - e.exp_top) : 0u;
    u32 s25 = e.sig24 << 1u;
    u32 dc = (d >= 1u && d <= 30u) ? d : 1u;
    u32 shifted = (d == 0u) ? s25 : ((d <= 30u) ? ((s25 >> dc) | (((s25 & ((1u << dc) - 1u)) != 0u) ? 1u : 0u)) : 1u);
    u32 mag = (e.sig24 != 0u) ? shifted : 0u;
    u32 smask = 0u - e.sign;
    return (i32)((mag ^ smask) - smask);
}

#if defined(__gfx1200__) || defined(__gfx1201__)
static __attribute__((always_inline)) void wave32_h64_pair_i32_compact_loop(i32& z0, i32& z1, u32 lane) {
    i32 a0 = z0;
    i32 a1 = z1;
    z0 = a0 + a1;
    z1 = a0 - a1;
    #pragma clang loop unroll(disable)
    for (u32 d = 1u; d <= 16u; d <<= 1u) {
        i32 peer = (i32)((lane ^ d) << 2u);
        i32 p0 = __builtin_amdgcn_ds_bpermute(peer, z0);
        i32 p1 = __builtin_amdgcn_ds_bpermute(peer, z1);
        z0 = ((lane & d) == 0u) ? (z0 + p0) : (p0 - z0);
        z1 = ((lane & d) == 0u) ? (z1 + p1) : (p1 - z1);
    }
}

static __attribute__((always_inline)) void wave32_transform_f32_pair_int_common(
    f32& v0,
    f32& v1,
    u32 lane,
    u32 tk,
    bool inverse
) {
    bool is_k16 = (tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4);
    u32 b0 = f32_to_u32_bits(v0);
    u32 b1 = f32_to_u32_bits(v1);
    u32 m0 = b0 & 0x7FFFFFFFu;
    u32 m1 = b1 & 0x7FFFFFFFu;
    u32 er0 = opaque_u32_v(m0 >> 23u);
    u32 er1 = opaque_u32_v(m1 >> 23u);
    u32 nf0_in = (er0 == 255u) ? 1u : 0u;
    u32 nf1_in = (er1 == 255u) ? 1u : 0u;

    u32 nf0 = 0u, nf1 = 0u;
    if (is_k16) {
        u32 half_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
        nf0 = ((__builtin_amdgcn_ballot_w32(nf0_in != 0u) & half_mask) != 0u) ? 1u : 0u;
        nf1 = ((__builtin_amdgcn_ballot_w32(nf1_in != 0u) & half_mask) != 0u) ? 1u : 0u;
    } else {
        u32 any_nf = (__builtin_amdgcn_ballot_w32((nf0_in | nf1_in) != 0u) != 0u) ? 1u : 0u;
        nf0 = any_nf;
        nf1 = any_nf;
    }

    u32 eb0 = (m0 == 0u || er0 == 255u) ? 0u : ((er0 == 0u) ? 1u : er0);
    u32 eb1 = (m1 == 0u || er1 == 255u) ? 0u : ((er1 == 0u) ? 1u : er1);
    u32 eb_max = (eb0 > eb1) ? eb0 : eb1;
    #pragma clang loop unroll(disable)
    for (u32 o = 16u; o >= 1u; o >>= 1u) {
        u32 p = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), (i32)eb_max);
        if (p > eb_max) eb_max = p;
    }

    i32 z0 = 0, z1 = 0;
    if (eb_max != 0u) {
        #pragma clang loop unroll(disable)
        for (u32 h = 0u; h < 2u; ++h) {
            u32 bh = (h == 0u) ? b0 : b1;
            u32 mh = (h == 0u) ? m0 : m1;
            u32 erh = (h == 0u) ? er0 : er1;
            u32 ebh = (h == 0u) ? eb0 : eb1;
            u32 s25 = (ebh == 0u) ? 0u : (((erh == 0u) ? (mh & 0x7FFFFFu) : (0x00800000u | (mh & 0x7FFFFFu))) << 1u);
            u32 d = (ebh == 0u) ? 0u : (eb_max - ebh);
            u32 dc = (d >= 1u && d <= 30u) ? d : 1u;
            u32 mag_z = (d == 0u) ? s25
                      : ((d <= 30u) ? ((s25 >> dc) | (((s25 & ((1u << dc) - 1u)) != 0u) ? 1u : 0u)) : 1u);
            u32 smask = (u32)((i32)bh >> 31);
            i32 zh = (i32)((mag_z ^ smask) - smask);
            if (h == 0u) z0 = zh; else z1 = zh;
        }
        if (is_k16) {
            wave32_k16_c4x4_pair_i32(z0, z1, lane, inverse);
        } else {
            wave32_h64_pair_i32_compact_loop(z0, z1, lane);
        }
    }

    i32 base_exp = ((i32)eb_max - 151) + (is_k16 ? -2 : -3);
    #pragma clang loop unroll(disable)
    for (u32 h = 0u; h < 2u; ++h) {
        i32 zh = (h == 0u) ? z0 : z1;
        u32 nfh = (h == 0u) ? nf0 : nf1;
        f32 vh = u32_to_f32((nfh != 0u) ? 0x7FC00000u : rne_i32_exp2_to_f32_bits_int(zh, base_exp));
        if (h == 0u) v0 = vh; else v1 = vh;
    }
}

// Backward-compatible Wave32 H_64 wrapper implemented on top of pure-integer i32 butterflies (0 float ops).
static __attribute__((always_inline)) void wave32_h64_pair(f32& v0, f32& v1, u32 lane) {
    wave32_transform_f32_pair_int_common(v0, v1, lane, LSI4_GPU_TRANSFORM_WHT64_DYADIC, false);
}

// Backward-compatible Wave32 K_16 wrapper implemented on top of pure-integer i32 butterflies (0 float ops).
static __attribute__((always_inline)) void wave32_k16_c4x4_pair(f32& v0, f32& v1, u32 lane, bool inverse) {
    wave32_transform_f32_pair_int_common(v0, v1, lane, LSI4_GPU_TRANSFORM_KRONECKER16_C4X4, inverse);
}
#endif

// ============================================================================
// 2. Pure-Integer i32 Instinct CDNA 3/4 Wave64 Butterflies (Lanes 0..63 hold k=lane)
// ============================================================================

// Unnormalized 64-point Sylvester Walsh-Hadamard transform H_64 in exact signed i32 across Wave64
// (caller applies exp_x -= 3 for orthonormal 2^-3 * H_64; 0 float instructions).
static __attribute__((always_inline)) i32 wave64_h64_lane_i32(i32 z, u32 lane) {
    #pragma unroll
    for (u32 d = 32u; d >= 1u; d >>= 1u) {
        i32 peer = (i32)((lane ^ d) << 2u);
        i32 pz = __builtin_amdgcn_ds_bpermute(peer, z);
        z = ((lane & d) == 0u) ? (z + pz) : (pz - z);
    }
    return z;
}

// Unnormalized 16-point circulant Kronecker transform (C_4 x C_4, forward or transpose inverse)
// in exact signed i32 across Wave64 (caller applies exp_x -= 2; 0 float instructions).
static __attribute__((always_inline)) i32 wave64_k16_c4x4_lane_i32(i32 z, u32 lane, bool inverse) {
    u32 shift_off = inverse ? 1u : 3u;
    #pragma clang loop unroll(disable)
    for (u32 st = 0u; st < 2u; ++st) {
        u32 sh = st * 2u;
        u32 grp_mask = 3u << sh;
        u32 j = (lane >> sh) & 3u;
        u32 neg_lane = (lane & ~grp_mask) | (((j + shift_off) & 3u) << sh);
        i32 p1 = (i32)((lane ^ (1u << sh)) << 2u);
        i32 p2 = (i32)((lane ^ (2u << sh)) << 2u);
        i32 s = z + __builtin_amdgcn_ds_bpermute(p1, z);
        s = s + __builtin_amdgcn_ds_bpermute(p2, s);
        i32 ns = __builtin_amdgcn_ds_bpermute((i32)(neg_lane << 2u), z);
        z = s - shl_i32_safe(ns, 1u);
    }
    return z;
}

#if !defined(__gfx1200__) && !defined(__gfx1201__)
static __attribute__((always_inline)) i32 wave64_h64_lane_i32_compact_loop(i32 z, u32 lane) {
    #pragma clang loop unroll(disable)
    for (u32 d = 32u; d >= 1u; d >>= 1u) {
        i32 peer = (i32)((lane ^ d) << 2u);
        i32 pz = __builtin_amdgcn_ds_bpermute(peer, z);
        z = ((lane & d) == 0u) ? (z + pz) : (pz - z);
    }
    return z;
}

static __attribute__((always_inline)) f32 wave64_transform_f32_lane_int_common(
    f32 v,
    u32 lane,
    u32 tk,
    bool inverse
) {
    bool is_k16 = (tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4);
    u32 b = f32_to_u32_bits(v);
    u32 m = b & w64_vgpr_const(0x7FFFFFFFu);
    u32 er = opaque_u32_v(m >> 23u);
    u64 nf_mask = __builtin_amdgcn_ballot_w64(er == 255u);
    u32 nf = is_k16 ? (((nf_mask & (0xFFFFULL << (lane & 48u))) != 0ULL) ? 1u : 0u)
                    : ((nf_mask != 0ULL) ? 1u : 0u);
    u32 eb = (m == 0u || er == 255u) ? 0u : ((er == 0u) ? 1u : er);
    u32 eb_max = eb;
    #pragma clang loop unroll(disable)
    for (u32 o = 32u; o >= 1u; o >>= 1u) {
        u32 p = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), (i32)eb_max);
        if (p > eb_max) eb_max = p;
    }
    i32 z = 0;
    if (eb_max != 0u && eb != 0u) {
        u32 f = m & w64_vgpr_const(0x007FFFFFu);
        u32 s25 = ((er == 0u) ? f : (w64_vgpr_const(0x00800000u) | f)) << 1u;
        u32 d = eb_max - eb;
        u32 dc = (d >= 1u && d <= 30u) ? d : 1u;
        u32 mag_z = (d == 0u) ? s25
                  : ((d <= 30u) ? ((s25 >> dc) | (((s25 & ((1u << dc) - 1u)) != 0u) ? 1u : 0u)) : 1u);
        u32 smask = (u32)((i32)b >> 31);
        z = (i32)((mag_z ^ smask) - smask);
    }
    z = is_k16 ? wave64_k16_c4x4_lane_i32(z, lane, inverse) : wave64_h64_lane_i32_compact_loop(z, lane);
    i32 base_exp = ((i32)eb_max - 151) + (is_k16 ? -2 : -3);
    return u32_to_f32((nf != 0u) ? w64_vgpr_const(0x7FC00000u) : rne_i32_exp2_to_f32_bits_int(z, base_exp));
}

static __attribute__((always_inline)) f32 wave64_h64_lane(f32 v, u32 lane) {
    return wave64_transform_f32_lane_int_common(v, lane, LSI4_GPU_TRANSFORM_WHT64_DYADIC, false);
}

static __attribute__((always_inline)) f32 wave64_k16_c4x4_lane(f32 v, u32 lane, bool inverse) {
    return wave64_transform_f32_lane_int_common(v, lane, LSI4_GPU_TRANSFORM_KRONECKER16_C4X4, inverse);
}
#endif

#endif // LSI4_GPU_AMD_WALSH_HADAMARD_INTEGER_HPP
