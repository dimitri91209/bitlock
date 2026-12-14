// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/common/raw_act_loaders.hpp — Canonical Single-Definition RDNA 4 (gfx1201, gfx1200,
// Wave32) Aligned global_load_b128 BF16/FP16 Raw Activation Vector Loaders, Rolled Boundary /
// Mixed-Dtype Fallback Loaders, Subnormal Normalizers, and Pure-Integer Activation Slice Helpers.
//
// What this module computes:
//   Loads aligned 8-element BF16 and FP16 activation vectors via single-instruction global_load_b128
//   with rolled (#pragma clang loop unroll(disable)) boundary and mixed-dtype fallbacks, normalizes
//   rare subnormal BF16/FP16 activations losslessly by 2^8 / 2^10, and provides shared Wave32
//   pure-integer BFP16 / BFP24 / INT8 / NVFP4 barrel-shift activation slicing and Infinity-Cache
//   -> LDS lookup-table burst staging helpers.
//
// Why its math is exact:
//   Aligned BF16/FP16 loads preserve raw 16-bit IEEE-754 bit patterns in 32-bit VGPR pairs with
//   zero True16 (.l/.h) sub-register ops; subnormal normalization multiplies by an exact power of
//   two (2^8 for BF16, 2^10 for FP16) and subtracts the exact exponent offset after dot/WMMA; and
//   26-bit sticky significand barrel-slicing guarantees single-step ties-to-even exactness.
//
// Used by:
//   - Included by gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp,
//     gpu_amd/rdna4/epilogue/activation_integer_slicer.hpp, and gpu_amd/rdna4/{gemv,gemm,moe,funnel}/*.hpp.
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/vop3p_float_unpack.hpp and gpu_amd/include/walsh_hadamard_integer.hpp.

#include "vop3p_float_unpack.hpp"
#include "../../include/walsh_hadamard_integer.hpp"

// ============================================================================
// 1. Canonical Raw BF16 / FP16 Activation Vector Loaders & Subnormal Normalizers
// ============================================================================

template <bool TARGET_BF16, typename PtrT>
static __attribute__((always_inline)) u32 load_raw_act_pair16_ptr_rdna4(
    PtrT x_u32,
    u32 tok_base,
    u32 col_even,
    u32 K,
    u32 act_dt
) {
    constexpr u32 WANT_DT = TARGET_BF16 ? LSI4_GPU_DTYPE_BF16 : LSI4_GPU_DTYPE_F16;
    u32 idx0 = tok_base + col_even;
    if (act_dt == WANT_DT && ((idx0 & 1u) == 0u) && (col_even + 2u <= K)) {
        return x_u32[idx0 >> 1u];
    }
    u32 p = 0u;
    #pragma clang loop unroll(disable)
    for (u32 hi = 0u; hi < 2u; ++hi) {
        u32 col = col_even + hi;
        if (col < K) {
            u32 idx = tok_base + col;
            u32 u16v = 0u;
            if (act_dt == WANT_DT) {
                u16v = (x_u32[idx >> 1u] >> ((idx & 1u) << 4u)) & 0xFFFFu;
            } else {
                u32 fb = (act_dt == LSI4_GPU_DTYPE_F32)
                    ? x_u32[idx]
                    : ((act_dt == LSI4_GPU_DTYPE_F16)
                        ? f16_to_f32_bits_int((x_u32[idx >> 1u] >> ((idx & 1u) << 4u)) & 0xFFFFu)
                        : (((x_u32[idx >> 1u] >> ((idx & 1u) << 4u)) & 0xFFFFu) << 16u));
                u16v = TARGET_BF16 ? f32_bits_to_bf16_u16_rdna4(fb) : f32_bits_to_f16_u16_rdna4(fb);
            }
            p |= (u16v << (hi * 16u));
        }
    }
    return p;
}

template <bool TARGET_BF16, typename PtrT>
static __attribute__((always_inline)) i32x4 load_raw_act_vec8_ptr_rdna4(
    PtrT x_u32,
    u32 tok_base,
    u32 col_base,
    u32 K,
    u32 act_dt,
    bool fast_aligned_x = false
) {
    constexpr u32 WANT_DT = TARGET_BF16 ? LSI4_GPU_DTYPE_BF16 : LSI4_GPU_DTYPE_F16;
    u32 idx0 = tok_base + col_base;
    if (fast_aligned_x || (act_dt == WANT_DT && ((idx0 & 1u) == 0u) && (col_base + 8u <= K))) {
        using V4Ptr = const i32x4 __attribute__((address_space(1))) *;
        if constexpr (__is_same(PtrT, CGPtr<u32>)) {
            return *(V4Ptr)ptr_add_g_u32_masked(x_u32, idx0 >> 1u);
        } else {
            return *(const i32x4*)(x_u32 + (idx0 >> 1u));
        }
    }
    u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 4u; ++k) {
        u32 pk = load_raw_act_pair16_ptr_rdna4<TARGET_BF16>(x_u32, tok_base, col_base + k * 2u, K, act_dt);
        p0 = p1; p1 = p2; p2 = p3; p3 = pk;
    }
    return {(i32)p0, (i32)p1, (i32)p2, (i32)p3};
}

// Burst-load all four 8-element (16-byte) BF16 or FP16 activation sub-blocks (a0..a3) for one
// 64-column tile and Wave32 half (half in {0, 1}). When uniform scalar fast_aligned_x is true
// ((act_dt == WANT_DT) && ((K & 63u) == 0u)), issues four unconditional immediate-offset
// global_load_b128 instructions with zero EXEC-mask branches; otherwise falls back to rolled
// bounds-checked / mixed-dtype loading with zero change to exactness.
template <bool TARGET_BF16>
static __attribute__((always_inline)) void load_raw_act_blk64_quad_g_rdna4(
    CGPtr<u32> x_u32,
    u32 tok_base,
    u32 blk64,
    u32 half,
    u32 K,
    u32 act_dt,
    bool fast_aligned_x,
    i32x4& a0,
    i32x4& a1,
    i32x4& a2,
    i32x4& a3
) {
    if (__builtin_expect(fast_aligned_x, 1)) {
        using V4GPtr = const i32x4 __attribute__((address_space(1))) *;
        V4GPtr xp = (V4GPtr)ptr_add_g_u32_masked(x_u32, (tok_base >> 1u) + blk64 * 32u + half * 4u);
        a0 = xp[0u];
        a1 = xp[2u];
        a2 = xp[4u];
        a3 = xp[6u];
        return;
    }
    u32 k64 = blk64 * 64u + half * 8u;
    a0 = {0, 0, 0, 0};
    a1 = {0, 0, 0, 0};
    a2 = {0, 0, 0, 0};
    a3 = {0, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (u32 g = 0u; g < 4u; ++g) {
        i32x4 ag = (blk64 * 64u + g * 16u < K)
            ? load_raw_act_vec8_ptr_rdna4<TARGET_BF16>(x_u32, tok_base, k64 + g * 16u, K, act_dt, false)
            : (i32x4){0, 0, 0, 0};
        a0 = a1;
        a1 = a2;
        a2 = a3;
        a3 = ag;
    }
}

template <bool TARGET_BF16>
static __attribute__((always_inline)) bool has_act_vec8_subnorm_rdna4(i32x4 act_v4) {
    constexpr u32 EXP_MASK = TARGET_BF16 ? 0x7F80u : 0x7C00u;
    auto has_sub = [&](u32 pk) __attribute__((always_inline)) -> bool {
        u32 lo = pk & 0xFFFFu, hi = pk >> 16u;
        return (((lo & 0x7FFFu) != 0u) && ((lo & EXP_MASK) == 0u))
            || (((hi & 0x7FFFu) != 0u) && ((hi & EXP_MASK) == 0u));
    };
    return has_sub((u32)act_v4[0])
        || has_sub((u32)act_v4[1])
        || has_sub((u32)act_v4[2])
        || has_sub((u32)act_v4[3]);
}

template <bool TARGET_BF16>
static __attribute__((always_inline)) void normalize_act_vec8_subnorm_rdna4(
    i32x4& act_v4,
    i32& out_act_exp_adj
) {
    constexpr i32 PRE_SH = TARGET_BF16 ? 8 : 10;
    bool any_sub_lane = has_act_vec8_subnorm_rdna4<TARGET_BF16>(act_v4);
    if (__builtin_amdgcn_ballot_w32(any_sub_lane) == 0u) {
        out_act_exp_adj = 0;
        return;
    }
    u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    u32 s0 = (u32)act_v4[0], s1 = (u32)act_v4[1], s2 = (u32)act_v4[2], s3 = (u32)act_v4[3];
    #pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 4u; ++k) {
        u32 pk = s0;
        s0 = s1; s1 = s2; s2 = s3;
        u32 res = 0u;
        #pragma unroll
        for (u32 hi = 0u; hi < 2u; ++hi) {
            u32 h16 = (pk >> (hi * 16u)) & 0xFFFFu;
            u32 fb = TARGET_BF16 ? (h16 << 16u) : f16_to_f32_bits_int(h16);
            f32 vf = __builtin_amdgcn_ldexpf(u32_to_f32(fb), PRE_SH);
            u32 u16n = TARGET_BF16 ? f32_bits_to_bf16_u16_rdna4(f32_to_u32_bits(vf))
                                   : f32_bits_to_f16_u16_rdna4(f32_to_u32_bits(vf));
            res |= (u16n << (hi * 16u));
        }
        p0 = p1; p1 = p2; p2 = p3; p3 = res;
    }
    act_v4 = {(i32)p0, (i32)p1, (i32)p2, (i32)p3};
    out_act_exp_adj = -PRE_SH;
}

// 2-pass normal (ap == 0) / pre-scaled subnormal (ap == 1) activation vector splitter for multi-token WMMA
// where mixing normal high-exponent and pre-scaled subnormal lanes inside one WMMA tile could overflow BF16/FP16.
template <bool TARGET_BF16>
static __attribute__((always_inline)) i32x4 split_act_vec8_subnorm_pass_rdna4(
    i32x4 act_raw4,
    u32 ap,
    i32& out_act_adj
) {
    constexpr u32 EXP_MASK = TARGET_BF16 ? 0x7F80u : 0x7C00u;
    constexpr i32 PRE_SH   = TARGET_BF16 ? 8 : 10;
    out_act_adj = (ap == 1u) ? -PRE_SH : 0;
    u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    u32 s0 = (u32)act_raw4[0], s1 = (u32)act_raw4[1], s2 = (u32)act_raw4[2], s3 = (u32)act_raw4[3];
    #pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 4u; ++k) {
        u32 pk = s0;
        s0 = s1; s1 = s2; s2 = s3;
        u32 res = 0u;
        #pragma unroll
        for (u32 hi = 0u; hi < 2u; ++hi) {
            u32 h = (pk >> (hi * 16u)) & 0xFFFFu;
            bool sb = ((h & 0x7FFFu) != 0u) && ((h & EXP_MASK) == 0u);
            u32 out16 = 0u;
            if (ap == 0u && !sb) {
                out16 = h;
            } else if (ap == 1u && sb) {
                u32 fb = TARGET_BF16 ? (h << 16u) : f16_to_f32_bits_int(h);
                f32 vf = __builtin_amdgcn_ldexpf(u32_to_f32(fb), PRE_SH);
                out16 = TARGET_BF16 ? f32_bits_to_bf16_u16_rdna4(f32_to_u32_bits(vf))
                                    : f32_bits_to_f16_u16_rdna4(f32_to_u32_bits(vf));
            }
            res |= (out16 << (hi * 16u));
        }
        p0 = p1; p1 = p2; p2 = p3; p3 = res;
    }
    return {(i32)p0, (i32)p1, (i32)p2, (i32)p3};
}

// Compact 2,304-byte stride-36 prefill activation tile buffer (576 B/wave -> full 16-wave/SIMD occupancy,
// zero LDS bank conflicts on both 128-bit cooperative staging stores and 128-bit WMMA B-operand loads).
struct __attribute__((aligned(16))) Rdna4FastFloatPrefillLds {
    u32 act[16][36];
};

struct Rdna4FastFloatDummyLds {};

template <bool TARGET_BF16, typename LdsT>
static __attribute__((always_inline)) void stage_fast_float_prefill_act_stride36_rdna4(
    LdsT& lds,
    CGPtr<u32> x_nat_raw_u32,
    u32 tile_n,
    u32 blk64,
    u32 N,
    u32 K,
    u32 act_dt,
    u32 wave_id,
    u32 lane
) {
    constexpr u32 WANT_DT = TARGET_BF16 ? LSI4_GPU_DTYPE_BF16 : LSI4_GPU_DTYPE_F16;
    u32 col_blk = blk64 * 64u;
    if (act_dt == WANT_DT && ((K & 7u) == 0u) && (col_blk + 64u <= K)) {
        u32 c_sub = lane >> 3u;
        u32 k8 = lane & 7u;
        u32 c_loc = wave_id * 4u + c_sub;
        u32 gn = tile_n * 16u + c_loc;
        using V4GPtr = const i32x4 __attribute__((address_space(1))) *;
        i32x4 v = (gn < N)
            ? *(V4GPtr)ptr_add_g_u32_masked(x_nat_raw_u32, ((gn * K + col_blk) >> 1u) + k8 * 4u)
            : (i32x4){0, 0, 0, 0};
        u32 dst_k = k8 * 4u;
        lds.act[c_loc][dst_k + 0u] = (u32)v[0];
        lds.act[c_loc][dst_k + 1u] = (u32)v[1];
        lds.act[c_loc][dst_k + 2u] = (u32)v[2];
        lds.act[c_loc][dst_k + 3u] = (u32)v[3];
    } else {
        #pragma clang loop unroll(disable)
        for (u32 c_sub = 0u; c_sub < 4u; ++c_sub) {
            u32 c_loc = wave_id * 4u + c_sub;
            u32 gn = tile_n * 16u + c_loc;
            u32 col_ev = col_blk + lane * 2u;
            lds.act[c_loc][lane] = (gn < N && col_ev < K)
                ? load_raw_act_pair16_ptr_rdna4<TARGET_BF16>(x_nat_raw_u32, gn * K, col_ev, K, act_dt)
                : 0u;
        }
    }
    _strict_barrier();
}

// ============================================================================
// 2. Discrete / Multi-Dtype Activation, Scale & Zero-Point Element Loaders
// ============================================================================

template <typename PtrT>
static __attribute__((always_inline)) i32 unpack_discrete_act_i8_val(
    PtrT x_u32,
    u32 idx,
    u32 act_dtype
) {
    bool is8 = (act_dtype == LSI4_GPU_DTYPE_I8 || act_dtype == LSI4_GPU_DTYPE_U8);
    u32 w = x_u32[idx >> (is8 ? 2u : 3u)];
    if (is8) {
        u32 b = (w >> ((idx & 3u) << 3u)) & 0xFFu;
        return (act_dtype == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b;
    }
    u32 nib = (w >> ((idx & 7u) << 2u)) & 0xFu;
    if (act_dtype == LSI4_GPU_DTYPE_NVFP4) return decode_e2m1_twice_i32(nib);
    if (act_dtype == LSI4_GPU_DTYPE_I4_PACKED) return sign_extend_i4(nib);
    return (i32)nib;
}

static __attribute__((always_inline)) i32 unpack_discrete_act_i8_g_rdna4(
    CGPtr<u32> x_u32,
    u32 idx,
    u32 act_dtype
) {
    return unpack_discrete_act_i8_val(x_u32, idx, act_dtype);
}

template <typename PtrT>
static __attribute__((always_inline)) i32 load_qzero_i32_rdna4(
    PtrT qz_u32, u32 z_idx, u32 z_dt_in
) {
    u32 z_dt = __builtin_amdgcn_readfirstlane(z_dt_in);
    bool is8 = (z_dt == LSI4_GPU_DTYPE_I8 || z_dt == LSI4_GPU_DTYPE_U8);
    u32 w = qz_u32[z_idx >> (is8 ? 2u : 3u)];
    if (is8) {
        u32 b = (w >> ((z_idx & 3u) << 3u)) & 0xFFu;
        return (z_dt == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b;
    }
    u32 nib = (w >> ((z_idx & 7u) << 2u)) & 0xFu;
    return (z_dt == LSI4_GPU_DTYPE_I4_PACKED) ? sign_extend_i4(nib) : (i32)nib;
}

static __attribute__((always_inline)) i32 load_qzero_i32_g_rdna4(
    CGPtr<u32> qz_u32, u32 z_idx, u32 z_dt_in
) {
    return load_qzero_i32_rdna4(qz_u32, z_idx, z_dt_in);
}

static __attribute__((always_inline)) u32 load_any_f32_bits_rdna4(
    const u32* ptr, u32 idx, u32 dt_in
) {
    return load_float_elem_f32_bits_int(ptr, idx, __builtin_amdgcn_readfirstlane(dt_in));
}

// Wave-uniform single-load 3-dtype float loader (F32, BF16, F16 ONLY; 0 True16 ops, 0 EXEC waterfalls).
static __attribute__((always_inline)) u32 load_float3_f32_bits_rdna4(
    CGPtr<u32> ptr,
    u32 idx,
    u32 dt
) {
    u32 s_dt = __builtin_amdgcn_readfirstlane(dt);
    u32 raw = ptr[(s_dt == LSI4_GPU_DTYPE_F32) ? idx : (idx >> 1u)];
    u32 h = opaque_u32_v((raw >> ((idx & 1u) << 4u)) & 0xFFFFu);
    return (s_dt == LSI4_GPU_DTYPE_F32) ? raw
        : ((s_dt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h));
}

// Wave-uniform single-load 7-dtype float/scale loader for prequant and MoE kernels (0 w64_vgpr_const, 0 True16).
template <typename PtrT>
static __attribute__((always_inline)) u32 load_prequant_aux_f32_bits_rdna4(
    PtrT ptr_u32,
    u32 idx,
    u32 dt
) {
    u32 s_dt = __builtin_amdgcn_readfirstlane(dt);
    u32 sh_w = (s_dt == LSI4_GPU_DTYPE_F32) ? 0u
             : ((s_dt == LSI4_GPU_DTYPE_BF16 || s_dt == LSI4_GPU_DTYPE_F16) ? 1u : 2u);
    u32 raw = ptr_u32[idx >> sh_w];
    if (s_dt == LSI4_GPU_DTYPE_F32) return raw;
    u32 h16 = opaque_u32_v((raw >> ((idx & 1u) << 4u)) & 0xFFFFu);
    if (s_dt == LSI4_GPU_DTYPE_BF16) return h16 << 16u;
    u32 b8 = opaque_u32_v((raw >> ((idx & 3u) << 3u)) & 0xFFu);
    if (s_dt == LSI4_GPU_DTYPE_E8M0) return (b8 == 0xFFu) ? 0x7FC00000u : (b8 << 23u);
    if (s_dt == LSI4_GPU_DTYPE_UE4M3) b8 &= 0x7Fu;
    bool is_16 = (s_dt == LSI4_GPU_DTYPE_F16);
    bool is_e5 = (s_dt == LSI4_GPU_DTYPE_F8_E5M2);
    u32 p_bits = is_16 ? 10u : (is_e5 ? 2u : 3u);
    u32 bias_add = (is_16 || is_e5) ? 112u : 120u;
    u32 sgn = (is_16 ? (h16 >> 15u) : (b8 >> 7u)) << 31u;
    u32 v_mag = is_16 ? (h16 & 0x7FFFu) : (b8 & 0x7Fu);
    u32 er = v_mag >> p_bits;
    u32 fr = v_mag & ((1u << p_bits) - 1u);
    u32 m_raw = (er == 0u) ? fr : ((1u << p_bits) | fr);
    u32 sh = (u32)__builtin_clz(m_raw | 1u) - (31u - p_bits);
    u32 exp32 = ((er == 0u) ? (bias_add + 1u) : (er + bias_add)) - sh;
    u32 mant23 = ((m_raw << sh) << (23u - p_bits)) & 0x007FFFFFu;
    bool is_nf = (is_16 || is_e5) ? (er == 31u) : (v_mag == 0x7Fu);
    u32 nf_bits = ((is_16 || is_e5) && fr == 0u) ? 0x7F800000u : 0x7FC00000u;
    u32 fin_bits = (v_mag == 0u) ? 0u : ((exp32 << 23u) | mant23);
    return sgn | (is_nf ? nf_bits : fin_bits);
}

static __attribute__((always_inline)) ActDyadicElem unpack_act_elem_dyadic_g_rdna4(
    CGPtr<u32> x_u32,
    u32 idx,
    u32 act_dtype
) {
    return unpack_act_elem_dyadic_int(x_u32, idx, act_dtype);
}

// ============================================================================
// 3. Pure-Integer Wave32 Barrel-Shift Activation Slicers & LDS LUT Stagers
// ============================================================================

struct Rdna4SliceLaneInt {
    u32 sign;
    u32 sig26;
    i32 exp_top;
    u32 nonfin;
    i32 direct_i8;
};

static __attribute__((always_inline)) Rdna4SliceLaneInt rdna4_slice_lane_from_dyadic(
    ActDyadicElem el,
    i32 direct_i8_val
) {
    return Rdna4SliceLaneInt{
        el.sign,
        el.sig24 << 2u,
        el.exp_top,
        el.nonfin,
        direct_i8_val
    };
}

static __attribute__((always_inline)) Rdna4SliceLaneInt rdna4_slice_lane_from_sticky_i64(
    StickyAccI64 sa,
    u32 nf
) {
    if (nf != 0u) {
        return Rdna4SliceLaneInt{0u, 0u, 0, 1u, 0};
    }
    if (sa.acc == 0LL) {
        return Rdna4SliceLaneInt{0u, 0u, 0, 0u, 0};
    }
    u32 sgn = (sa.acc < 0LL) ? 1u : 0u;
    u64 mag = u64_abs_i64(sa.acc);
    u32 msb = 63u - clz64_u64(mag);
    i32 etop = sa.exp2 + (i32)msb;
    u32 s26 = (msb <= 25u)
        ? (u32)(mag << (25u - msb))
        : (u32)sticky_shr_u64(mag, msb - 25u);
    return Rdna4SliceLaneInt{sgn, s26, etop, 0u, 0};
}

static __attribute__((always_inline)) u32 select_rdna4_act_prec_tier(
    u32 act_dtype,
    u32 transform_kind,
    bool is_rotated,
    bool scale_is_unit,
    bool& out_direct_exact_i8
) {
    u32 ov = (transform_kind >> 13u) & 3u;
    bool natural_discrete_i8 = !is_rotated && scale_is_unit && (
        act_dtype == LSI4_GPU_DTYPE_I8 ||
        act_dtype == LSI4_GPU_DTYPE_NVFP4 ||
        act_dtype == LSI4_GPU_DTYPE_I4_PACKED ||
        act_dtype == LSI4_GPU_DTYPE_U4_PACKED
    );
    if (ov == 1u) {
        out_direct_exact_i8 = natural_discrete_i8;
        return LSI4_GPU_PREC_W8A8_I32_I64;
    }
    if (ov == 2u) {
        out_direct_exact_i8 = false;
        return LSI4_GPU_PREC_BFP16_STICKY_I64;
    }
    if (natural_discrete_i8) {
        out_direct_exact_i8 = true;
        return LSI4_GPU_PREC_W8A8_I32_I64;
    }
    if (ov == 3u || act_dtype == LSI4_GPU_DTYPE_F32 || act_dtype == LSI4_GPU_DTYPE_F16 || act_dtype == LSI4_GPU_DTYPE_BF16) {
        out_direct_exact_i8 = false;
        return LSI4_GPU_PREC_BFP24_STICKY_I128;
    }
    out_direct_exact_i8 = false;
    return LSI4_GPU_PREC_BFP16_STICKY_I64;
}

static __attribute__((always_inline)) u32 compute_emax_key_for_lane_int(
    Rdna4SliceLaneInt in_lane,
    u32 m_bits
) {
    if (in_lane.sig26 == 0u) {
        return 0u;
    }
    u32 s0 = 25u - m_bits;
    u32 qf = in_lane.sig26 >> s0;
    u32 rem = in_lane.sig26 & ((1u << s0) - 1u);
    u32 half = 1u << (s0 - 1u);
    u32 q0 = qf + ((rem > half || (rem == half && ((qf & 1u) != 0u))) ? 1u : 0u);
    i32 bump = (q0 >= (2u << m_bits)) ? 1 : 0;
    return (u32)((in_lane.exp_top + bump) + 16384);
}

static __attribute__((always_inline)) i32 exp_x_from_emax_key_int(
    u32 emax_key,
    u32 m_bits,
    i32 e_quantum_min
) {
    if (emax_key == 0u) {
        return 0;
    }
    i32 ex = ((i32)emax_key - 16384) - (i32)m_bits;
    return (ex < e_quantum_min) ? e_quantum_min : ex;
}

template <u32 NUM_Q>
static __attribute__((always_inline)) void stage_lut_2burst_rdna4(
    __attribute__((address_space(3))) u32* dst_lds_u32,
    CGPtr<u32> master_lut_dev,
    u32 byte_off,
    u32 tid
) {
    CGPtr<u32x4> sq = (CGPtr<u32x4>)ptr_add_g_u32_masked(master_lut_dev, byte_off >> 2u);
    __attribute__((address_space(3))) u32x4* dq = (__attribute__((address_space(3))) u32x4*)dst_lds_u32;
    dq[tid] = sq[tid];
    if constexpr (NUM_Q >= 512u) {
        dq[tid + 256u] = sq[tid + 256u];
    } else if (tid < (NUM_Q - 256u)) {
        dq[tid + 256u] = sq[tid + 256u];
    }
    _strict_barrier();
}

template <u32 NUM_Q>
static __attribute__((always_inline)) void stage_lut_1burst_rdna4(
    __attribute__((address_space(3))) u32* dst_lds_u32,
    CGPtr<u32> master_lut_dev,
    u32 byte_off,
    u32 tid
) {
    if (tid < NUM_Q) {
        CGPtr<u32x4> sq = (CGPtr<u32x4>)ptr_add_g_u32_masked(master_lut_dev, byte_off >> 2u);
        __attribute__((address_space(3))) u32x4* dq = (__attribute__((address_space(3))) u32x4*)dst_lds_u32;
        dq[tid] = sq[tid];
    }
    _strict_barrier();
}

static __attribute__((always_inline)) i32x2 pack_16lanes_limb_to_wmma_va_rdna4(u32 u, u32 sh, u32 half) {
    u32 b = (u >> sh) & 0xFFu;
    b |= ((u32)__builtin_amdgcn_update_dpp(0, (i32)b, 0xB1, 0xF, 0xF, true)) << 8u;
    b |= ((u32)__builtin_amdgcn_update_dpp(0, (i32)b, 0x4E, 0xF, 0xF, true)) << 16u;
    i32 w0 = __builtin_amdgcn_readlane((i32)b, 0);
    i32 w1 = __builtin_amdgcn_readlane((i32)b, 4);
    i32 w2 = __builtin_amdgcn_readlane((i32)b, 8);
    i32 w3 = __builtin_amdgcn_readlane((i32)b, 12);
    return {
        (i32)opaque_u32_v((u32)((half == 0u) ? w0 : w2)),
        (i32)opaque_u32_v((u32)((half == 0u) ? w1 : w3))
    };
}

static __attribute__((always_inline)) void unpack_pq_act_blk64_rdna4(
    CGPtr<u32> x_raw_u32,
    u32 tok_base,
    u32 blk64,
    u32 K,
    u32 act_dtype,
    bool direct_exact_i8,
    u32& s24_0,
    i32& exp_0,
    u32& s24_1,
    i32& exp_1
) {
    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
    u32 s_dt = __builtin_amdgcn_readfirstlane(act_dtype);
    s24_0 = 0u; exp_0 = 0; s24_1 = 0u; exp_1 = 0;
    #pragma unroll
    for (u32 s_h = 0u; s_h < 2u; ++s_h) {
        u32 h = __builtin_amdgcn_readfirstlane(s_h);
        u32 kh = blk64 * 64u + h * 32u + lane;
        u32 s24 = 0u;
        i32 etop = 0;
        if (kh < K) {
            if (direct_exact_i8) {
                s24 = (u32)unpack_discrete_act_i8_g_rdna4(x_raw_u32, tok_base + kh, s_dt);
            } else {
                u32 u = load_prequant_aux_f32_bits_rdna4(x_raw_u32, tok_base + kh, s_dt);
                u32 e = opaque_u32_v((u >> 23u) & 0xFFu);
                u32 m = opaque_u32_v(u & 0x007FFFFFu);
                if ((u & 0x7FFFFFFFu) != 0u && e < 0xFFu) {
                    u32 m_in = (e == 0u) ? m : (0x00800000u | m);
                    u32 lz = (u32)__builtin_clz(m_in | 1u) - 8u;
                    s24 = (u & 0x80000000u) | (m_in << lz);
                    etop = (i32)((e == 0u) ? 1u : e) - 127 - (i32)lz;
                }
            }
        }
        if (h == 0u) { s24_0 = s24; exp_0 = etop; }
        else         { s24_1 = s24; exp_1 = etop; }
    }
}

template <bool NEED_SUM16, bool UNROLL_PACK = false>
static __attribute__((always_inline)) u32 peel_pq_16lanes_pass_rdna4(
    bool direct_exact_i8,
    i32 direct_exp_x8,
    bool need_zp_sum,
    u32 half,
    u32& cur_s24,
    i32& cur_exp,
    i32x2& act_b2,
    i32x2& act_b1,
    i32x2& act_b0,
    bool& skip_b1,
    bool& b0_any,
    i32& sx16_e,
    i32& sum_q_g
) {
    i32 qh = 0;
    if (direct_exact_i8) {
        qh = (i32)cur_s24;
        cur_s24 = 0u;
        sx16_e = direct_exp_x8 - 8;
    } else {
        u32 sig24 = cur_s24 & 0x00FFFFFFu;
        u32 sgn = cur_s24 & 0x80000000u;
        u32 mx16 = wave32_max16_u32_zero_ds_rdna4((sig24 != 0u) ? (u32)(cur_exp + 16384) : 0u);
        i32 ex = ((i32)mx16 - 16384) - 22;
        sx16_e = ex + 8;
        u32 rsh = (u32)((23 + ex) - cur_exp);
        if (sig24 != 0u && rsh <= 23u) {
            u32 q_mag = sig24 >> rsh;
            qh = (sgn != 0u) ? -(i32)q_mag : (i32)q_mag;
            u32 rem = sig24 & ((1u << rsh) - 1u);
            if (rem == 0u) {
                cur_s24 = 0u;
            } else {
                u32 lz_r = (u32)__builtin_clz(rem) - 8u;
                cur_s24 = sgn | (rem << lz_r);
                cur_exp -= (i32)lz_r;
            }
        }
    }
    sum_q_g = 0;
    if constexpr (NEED_SUM16) {
        if (need_zp_sum) {
            sum_q_g = wave32_sum16_i32_zero_ds_rdna4(qh);
        }
    }
    u32 u = direct_exact_i8 ? (u32)shl_i32_safe(qh, 16u) : (u32)qh;
    skip_b1 = ((__builtin_amdgcn_ballot_w32((u & 0x0000FF00u) != 0u) & 0xFFFFu) == 0u);
    b0_any  = ((__builtin_amdgcn_ballot_w32((u & 0x000000FFu) != 0u) & 0xFFFFu) != 0u);
    if constexpr (UNROLL_PACK) {
        act_b2 = pack_16lanes_limb_to_wmma_va_rdna4(u, 16u, half);
        act_b1 = skip_b1 ? (i32x2){0, 0} : pack_16lanes_limb_to_wmma_va_rdna4(u, 8u, half);
        act_b0 = b0_any  ? pack_16lanes_limb_to_wmma_va_rdna4(u, 0u, half) : (i32x2){0, 0};
    } else {
        act_b2 = {0, 0}; act_b1 = {0, 0}; act_b0 = {0, 0};
        #pragma unroll
        for (u32 s_lb = 0u; s_lb < 3u; ++s_lb) {
            u32 lb = __builtin_amdgcn_readfirstlane(s_lb);
            if ((lb == 1u && skip_b1) || (lb == 2u && !b0_any)) continue;
            i32x2 pk = pack_16lanes_limb_to_wmma_va_rdna4(u, (2u - lb) * 8u, half);
            if (lb == 0u) act_b2 = pk;
            else if (lb == 1u) act_b1 = pk;
            else act_b0 = pk;
        }
    }
    return direct_exact_i8 ? 0u : (__builtin_amdgcn_ballot_w32((cur_s24 & 0x00FFFFFFu) != 0u) & 0xFFFFu);
}

// Canonical Wave32 pure-integer activation tile record packer supporting both IU8-only inline
// callers (SUPPORT_IU4 == false) and dual IU8/IU4 online slicers (SUPPORT_IU4 == true), while
// preserving RecPtrT's address space (GPtr<u32> or u32*).
template <bool SUPPORT_IU4, typename RecPtrT, typename LdsI32PtrT>
static __attribute__((always_inline)) void pack_act_tile_record_rdna4_int_impl(
    RecPtrT rec,
    Rdna4SliceLaneInt in0,
    Rdna4SliceLaneInt in1,
    u32 lane,
    u32 k16_anchor,
    u32 view_mask,
    u32 prec_tier,
    bool direct_exact_i8,
    i32 direct_exp_x8,
    i32 e_quantum_min,
    bool single_tok,
    LdsI32PtrT s_q24
) {
    bool need_iu8 = SUPPORT_IU4 ? ((view_mask & LSI4_GPU_ACT_VIEW_IU8) != 0u) : true;
    bool need_iu4 = SUPPORT_IU4 ? ((view_mask & LSI4_GPU_ACT_VIEW_IU4) != 0u) : false;

    u32 m_bits = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 22u
               : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 6u : 14u);
    i32 max_mag = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 8388607
                : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 127 : 32767);
    u32 align_sh = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 0u
                 : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 16u : 8u);
    i32 sx16_exp_off = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 8
                     : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? -8 : 0);
    i32 sx24_exp_off = sx16_exp_off - 8;

    u32 any_nonfin = (__builtin_amdgcn_ballot_w32((in0.nonfin | in1.nonfin) != 0u) != 0u) ? 1u : 0u;
    u32 mx16_a = direct_exact_i8 ? ((in0.direct_i8 != 0) ? 16384u : 0u) : compute_emax_key_for_lane_int(in0, m_bits);
    u32 mx16_b = direct_exact_i8 ? ((in1.direct_i8 != 0) ? 16384u : 0u) : compute_emax_key_for_lane_int(in1, m_bits);
    #pragma unroll
    for (u32 o = 8u; o >= 1u; o >>= 1u) {
        i32 peer = (i32)((lane ^ o) << 2u);
        u32 pa = (u32)__builtin_amdgcn_ds_bpermute(peer, (i32)mx16_a);
        u32 pb = (u32)__builtin_amdgcn_ds_bpermute(peer, (i32)mx16_b);
        if (pa > mx16_a) mx16_a = pa;
        if (pb > mx16_b) mx16_b = pb;
    }
    u32 mx16 = (mx16_a > mx16_b) ? mx16_a : mx16_b;
    u32 peer_mx = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 16u) << 2u), (i32)mx16);
    u32 mx64 = (peer_mx > mx16) ? peer_mx : mx16;

    if (mx64 == 0u) {
        if (!single_tok || any_nonfin != 0u) {
            if (need_iu8) {
                rec[lane] = 0u;
                if (lane < 16u) rec[LSI4_RDNA4_ACT_IU8_B0_OFF + lane] = 0u;
            }
            if constexpr (SUPPORT_IU4) {
                if (need_iu4 && lane < 16u) {
                    rec[LSI4_RDNA4_ACT_IU4_N5_OFF + lane] = 0u;
                    rec[LSI4_RDNA4_ACT_IU4_N3_OFF + lane] = 0u;
                    rec[LSI4_RDNA4_ACT_IU4_N1_OFF + lane] = 0u;
                }
            }
        }
        if (lane < 16u) {
            u32 meta_w = (!SUPPORT_IU4 && lane == 3u) ? (prec_tier << 4u) : 0u;
            if (any_nonfin != 0u) {
                if (lane == 0u) meta_w = 0x3F800000u;
                else if (lane == 1u) meta_w = 0x43800000u;
                else if (lane == 2u) meta_w = 0x7F800000u;
                else if (lane == 3u) meta_w = pack_u16_lo_i16_hi((1u << 2u) | (prec_tier << 4u), 0);
            }
            rec[LSI4_RDNA4_ACT_SCALE_X24_WORD + lane] = meta_w;
        }
        return;
    }

    auto slice_one = [&](Rdna4SliceLaneInt el, u32 key, i32& out_exp_x, u32& out_sx24_b, u32& out_sx16_b) -> i32 {
        if (key == 0u) { out_exp_x = 0; out_sx24_b = 0u; out_sx16_b = 0u; return 0; }
        if (direct_exact_i8) {
            out_exp_x = direct_exp_x8;
            out_sx24_b = pow2_exp_to_ieee_f32_bits_int(direct_exp_x8 + sx24_exp_off);
            out_sx16_b = pow2_exp_to_ieee_f32_bits_int(direct_exp_x8 + sx16_exp_off);
            return el.direct_i8;
        }
        i32 ex = exp_x_from_emax_key_int(key, m_bits, e_quantum_min);
        out_exp_x = ex;
        out_sx24_b = pow2_exp_to_ieee_f32_bits_int(ex + sx24_exp_off);
        out_sx16_b = pow2_exp_to_ieee_f32_bits_int(ex + sx16_exp_off);
        i32 q = barrel_slice_sig26_rne_int(el.sign, el.sig26, el.exp_top, ex);
        if (q > max_mag) q = max_mag;
        if (q < -max_mag) q = -max_mag;
        return q;
    };

    i32 exp_x_blk = 0;
    u32 sx24_blk_b = 0u, sx16_blk_b = 0u;
    u32 sx24_a_b = 0u, sx16_a_b = 0u, sx24_b_b = 0u, sx16_b_b = 0u;
    i32 q_sum_0 = 0, q_sum_1 = 0;
    u32 b0_g_flags = 0u;
    u32 any_n10 = 0u, any_n2 = 0u;
    u32 is_single_i8 = (prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 1u : 0u;

    if (need_iu8) {
        u32 key_a = (k16_anchor != 0u) ? mx16_a : mx64;
        u32 key_b = (k16_anchor != 0u) ? mx16_b : mx64;
        i32 ex_a = 0, ex_b = 0;
        i32 q0_16 = slice_one(in0, key_a, ex_a, sx24_a_b, sx16_a_b);
        i32 q1_16 = slice_one(in1, key_b, ex_b, sx24_b_b, sx16_b_b);
        q_sum_0 = q0_16;
        q_sum_1 = q1_16;
        s_q24[lane] = shl_i32_safe(q0_16, align_sh);
        s_q24[lane + 32u] = shl_i32_safe(q1_16, align_sh);
        _wave32_lds_fence();

        u32 b1_w = 0u, b0_w = 0u;
        if (lane < 16u) {
            u32 base = lane * 4u;
            u32 u0 = (u32)s_q24[base + 0u], u1 = (u32)s_q24[base + 1u];
            u32 u2 = (u32)s_q24[base + 2u], u3 = (u32)s_q24[base + 3u];
            u32 b2_w = ((u0 >> 16u) & 0xFFu) | (((u1 >> 16u) & 0xFFu) << 8u)
                     | (((u2 >> 16u) & 0xFFu) << 16u) | (((u3 >> 16u) & 0xFFu) << 24u);
            if (prec_tier != LSI4_GPU_PREC_W8A8_I32_I64) {
                b1_w = ((u0 >> 8u) & 0xFFu) | (((u1 >> 8u) & 0xFFu) << 8u)
                     | (((u2 >> 8u) & 0xFFu) << 16u) | (((u3 >> 8u) & 0xFFu) << 24u);
            }
            if (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) {
                b0_w = (u0 & 0xFFu) | ((u1 & 0xFFu) << 8u) | ((u2 & 0xFFu) << 16u) | ((u3 & 0xFFu) << 24u);
            }
            rec[LSI4_RDNA4_ACT_IU8_B2_OFF + lane] = b2_w;
            rec[LSI4_RDNA4_ACT_IU8_B1_OFF + lane] = b1_w;
        }
        u32 b1_mask16 = __builtin_amdgcn_ballot_w32(lane < 16u && b1_w != 0u);
        u32 b0_mask16 = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128)
            ? __builtin_amdgcn_ballot_w32(lane < 16u && b0_w != 0u) : 0u;
        if ((b1_mask16 | b0_mask16) == 0u) {
            is_single_i8 = 1u;
        }
        if (lane < 16u && (!single_tok || b0_mask16 != 0u)) {
            rec[LSI4_RDNA4_ACT_IU8_B0_OFF + lane] = b0_w;
        }
        b0_g_flags = (((b0_mask16 & 0x000Fu) != 0u) ? (1u << 8u) : 0u)
                   | (((b0_mask16 & 0x00F0u) != 0u) ? (1u << 9u) : 0u)
                   | (((b0_mask16 & 0x0F00u) != 0u) ? (1u << 10u) : 0u)
                   | (((b0_mask16 & 0xF000u) != 0u) ? (1u << 11u) : 0u);

        exp_x_blk = ex_a;
        sx24_blk_b = sx24_a_b;
        sx16_blk_b = sx16_a_b;
        if constexpr (SUPPORT_IU4) {
            if (need_iu4) {
                if (k16_anchor != 0u) {
                    _wave32_lds_fence();
                    i32 dummy_ex = 0;
                    u32 dummy_24 = 0u, dummy_16 = 0u;
                    i32 q0_64 = slice_one(in0, mx64, exp_x_blk, sx24_blk_b, sx16_blk_b);
                    i32 q1_64 = slice_one(in1, mx64, dummy_ex, dummy_24, dummy_16);
                    s_q24[lane] = shl_i32_safe(q0_64, align_sh);
                    s_q24[lane + 32u] = shl_i32_safe(q1_64, align_sh);
                    _wave32_lds_fence();
                }
            } else {
                if (k16_anchor != 0u) {
                    exp_x_blk = direct_exact_i8 ? direct_exp_x8 : exp_x_from_emax_key_int(mx64, m_bits, e_quantum_min);
                    sx24_blk_b = pow2_exp_to_ieee_f32_bits_int(exp_x_blk + sx24_exp_off);
                    sx16_blk_b = pow2_exp_to_ieee_f32_bits_int(exp_x_blk + sx16_exp_off);
                }
                any_n10 = (b0_mask16 != 0u) ? 1u : 0u;
            }
        } else {
            if (k16_anchor != 0u) {
                exp_x_blk = direct_exact_i8 ? direct_exp_x8 : exp_x_from_emax_key_int(mx64, m_bits, e_quantum_min);
                sx24_blk_b = pow2_exp_to_ieee_f32_bits_int(exp_x_blk + sx24_exp_off);
                sx16_blk_b = pow2_exp_to_ieee_f32_bits_int(exp_x_blk + sx16_exp_off);
            }
            any_n10 = (b0_mask16 != 0u) ? 1u : 0u;
        }
    } else if constexpr (SUPPORT_IU4) {
        if (need_iu4) {
            i32 dummy_ex = 0;
            u32 dummy_24 = 0u, dummy_16 = 0u;
            i32 q0_64 = slice_one(in0, mx64, exp_x_blk, sx24_blk_b, sx16_blk_b);
            i32 q1_64 = slice_one(in1, mx64, dummy_ex, dummy_24, dummy_16);
            q_sum_0 = q0_64;
            q_sum_1 = q1_64;
            s_q24[lane] = shl_i32_safe(q0_64, align_sh);
            s_q24[lane + 32u] = shl_i32_safe(q1_64, align_sh);
            _wave32_lds_fence();
        }
    }

    if constexpr (SUPPORT_IU4) {
        if (need_iu4) {
            u32 n2_w = 0u, n10_or = 0u, n1_w = 0u, n0_w = 0u;
            if (lane < 8u) {
                u32 base = lane * 8u;
                u32 n5_w = 0u, n4_w = 0u, n3_w = 0u;
                #pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 u = (u32)s_q24[base + j];
                    u32 sh = j * 4u;
                    n5_w |= ((u >> 20u) & 0xFu) << sh;
                    n4_w |= ((u >> 16u) & 0xFu) << sh;
                    if (prec_tier != LSI4_GPU_PREC_W8A8_I32_I64) {
                        n3_w |= ((u >> 12u) & 0xFu) << sh;
                        n2_w |= ((u >> 8u) & 0xFu) << sh;
                    }
                    if (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) {
                        n1_w |= ((u >> 4u) & 0xFu) << sh;
                        n0_w |= (u & 0xFu) << sh;
                    }
                }
                n10_or = n1_w | n0_w;
                rec[LSI4_RDNA4_ACT_IU4_N5_OFF + lane] = n5_w;
                rec[LSI4_RDNA4_ACT_IU4_N4_OFF + lane] = n4_w;
                rec[LSI4_RDNA4_ACT_IU4_N3_OFF + lane] = n3_w;
            }
            any_n10 = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128
                       && __builtin_amdgcn_ballot_w32(lane < 8u && n10_or != 0u) != 0u) ? 1u : 0u;
            any_n2 = (prec_tier != LSI4_GPU_PREC_W8A8_I32_I64
                      && __builtin_amdgcn_ballot_w32(lane < 8u && n2_w != 0u) != 0u) ? 2u : 0u;
            if (lane < 8u) {
                if (!single_tok || any_n2 != 0u) {
                    rec[LSI4_RDNA4_ACT_IU4_N2_OFF + lane] = n2_w;
                }
                if (!single_tok || any_n10 != 0u) {
                    rec[LSI4_RDNA4_ACT_IU4_N1_OFF + lane] = n1_w;
                    rec[LSI4_RDNA4_ACT_IU4_N0_OFF + lane] = n0_w;
                }
            }
        }
    }

    i32 s16_a = q_sum_0, s16_b = q_sum_1;
    #pragma unroll
    for (u32 o = 8u; o >= 1u; o >>= 1u) {
        i32 peer = (i32)((lane ^ o) << 2u);
        s16_a += __builtin_amdgcn_ds_bpermute(peer, s16_a);
        s16_b += __builtin_amdgcn_ds_bpermute(peer, s16_b);
    }
    i32 sum1_from_16 = __builtin_amdgcn_ds_bpermute(16 << 2, s16_a);
    i32 sum3_from_16 = __builtin_amdgcn_ds_bpermute(16 << 2, s16_b);

    u32 flags_lo16 = any_n10 | any_n2 | (any_nonfin << 2u) | (is_single_i8 << 3u) | (prec_tier << 4u) | b0_g_flags;
    u32 flags_word = pack_u16_lo_i16_hi(flags_lo16, exp_x_blk);
    i32 mx_exp_biased = ((i32)mx64 - 16384) + 150;
    u32 mx_word = (any_nonfin != 0u) ? 0x7F800000u
                : ((mx_exp_biased <= 1) ? 1u : ((mx_exp_biased >= 0x7F7FFFFF) ? 0x7F7FFFFFu : (u32)mx_exp_biased));

    if (lane == 0u) {
        rec[LSI4_RDNA4_ACT_SCALE_X24_WORD] = sx24_blk_b;
        rec[LSI4_RDNA4_ACT_SCALE_X16_WORD] = sx16_blk_b;
        rec[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] = mx_word;
        rec[LSI4_RDNA4_ACT_FLAGS_WORD] = flags_word;
        rec[LSI4_RDNA4_ACT_SUM16_OFF + 0u] = (u32)s16_a;
        rec[LSI4_RDNA4_ACT_SUM16_OFF + 1u] = (u32)sum1_from_16;
        rec[LSI4_RDNA4_ACT_SUM16_OFF + 2u] = (u32)s16_b;
        rec[LSI4_RDNA4_ACT_SUM16_OFF + 3u] = (u32)sum3_from_16;
        if (need_iu8) {
            rec[LSI4_RDNA4_ACT_GROUP_SCALE_X24_OFF + 0u] = sx24_a_b;
            rec[LSI4_RDNA4_ACT_GROUP_SCALE_X24_OFF + 2u] = sx24_b_b;
            rec[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 0u] = sx16_a_b;
            rec[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 2u] = sx16_b_b;
        }
    }
    if (need_iu8 && lane == 16u) {
        rec[LSI4_RDNA4_ACT_GROUP_SCALE_X24_OFF + 1u] = sx24_a_b;
        rec[LSI4_RDNA4_ACT_GROUP_SCALE_X24_OFF + 3u] = sx24_b_b;
        rec[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 1u] = sx16_a_b;
        rec[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 3u] = sx16_b_b;
    }
}

static __attribute__((always_inline)) void pack_act_tile_record_iu8_g_rdna4(
    GPtr<u32> rec,
    Rdna4SliceLaneInt in0,
    Rdna4SliceLaneInt in1,
    u32 lane,
    u32 k16_anchor,
    u32 prec_tier,
    bool direct_exact_i8,
    i32 direct_exp_x8,
    i32 e_quantum_min,
    bool single_tok,
    __attribute__((address_space(3))) i32* s_q24
) {
    pack_act_tile_record_rdna4_int_impl<false>(
        rec, in0, in1, lane, k16_anchor, LSI4_GPU_ACT_VIEW_IU8, prec_tier,
        direct_exact_i8, direct_exp_x8, e_quantum_min, single_tok, s_q24);
}

template <bool ALLOW_INT_ACT, bool NEED_SUM16 = ALLOW_INT_ACT, bool UNROLL_INNER = false>
static __attribute__((always_inline)) void slice_act_inline_k16_per_g_rdna4(
    CGPtr<u32> x_raw_u32,
    u32 tok_base,
    u32 blk64,
    u32 K,
    u32 act_dtype,
    bool direct_exact_i8,
    i32 direct_exp_x8,
    u32& b2_w4,
    u32& b1_w4,
    u32& b0_w4,
    i32& out_sx_ex,
    i32& out_sum16,
    u32& out_s_act_fl,
    bool need_zp_sum = true
) {
    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
    u32 k0 = blk64 * 64u + lane;
    u32 k1 = k0 + 32u;
    u32 s_dt = __builtin_amdgcn_readfirstlane(act_dtype);

    auto slice_half = [&](u32 h, i32& qh_out, i32& exh_out) __attribute__((always_inline)) {
        u32 kh = (h == 0u) ? k0 : k1;
        bool vh = (kh < K);
        Rdna4SliceLaneInt inf{0u, 0u, 0, 0u, 0};
        if (ALLOW_INT_ACT && direct_exact_i8) {
            inf.direct_i8 = vh ? unpack_discrete_act_i8_g_rdna4(x_raw_u32, tok_base + kh, s_dt) : 0;
            inf.sig26 = (inf.direct_i8 != 0) ? 1u : 0u;
        } else if (vh) {
            u32 u = ALLOW_INT_ACT
                ? load_prequant_aux_f32_bits_rdna4(x_raw_u32, tok_base + kh, s_dt)
                : load_float3_f32_bits_rdna4(x_raw_u32, tok_base + kh, s_dt);
            u32 e = opaque_u32_v((u >> 23u) & 0xFFu);
            u32 m = opaque_u32_v(u & 0x007FFFFFu);
            if ((u & 0x7FFFFFFFu) != 0u && e < 0xFFu) {
                u32 m_in = (e == 0u) ? m : (0x00800000u | m);
                u32 lz = (u32)__builtin_clz(m_in | 1u) - 8u;
                inf.sign = u >> 31u;
                inf.sig26 = (m_in << lz) << 2u;
                inf.exp_top = (i32)((e == 0u) ? 1u : e) - 127 - (i32)lz;
            }
        }
        u32 mx16 = (ALLOW_INT_ACT && direct_exact_i8)
            ? ((inf.direct_i8 != 0) ? 16384u : 0u)
            : compute_emax_key_for_lane_int(inf, 22u);
        #pragma unroll
        for (u32 o = 8u; o >= 1u; o >>= 1u) {
            u32 pm = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), (i32)mx16);
            if (pm > mx16) mx16 = pm;
        }
        i32 qh = 0, exh = 0x7FFFFFFF;
        if (ALLOW_INT_ACT && direct_exact_i8) {
            qh = inf.direct_i8;
            if (mx16 != 0u) exh = direct_exp_x8 - 8;
        } else if (mx16 != 0u) {
            i32 e_qmin = (s_dt == LSI4_GPU_DTYPE_BF16) ? -133
                       : ((s_dt == LSI4_GPU_DTYPE_F16) ? -24
                       : ((!ALLOW_INT_ACT) ? -149
                       : ((s_dt == LSI4_GPU_DTYPE_F8_E4M3 || s_dt == LSI4_GPU_DTYPE_UE4M3) ? -9
                       : ((s_dt == LSI4_GPU_DTYPE_F8_E5M2) ? -16 : -149))));
            i32 ex = exp_x_from_emax_key_int(mx16, 22u, e_qmin);
            exh = ex + 8;
            qh = barrel_slice_sig26_rne_int(inf.sign, inf.sig26, inf.exp_top, ex);
            if (qh > 8388607) qh = 8388607;
            if (qh < -8388607) qh = -8388607;
        }
        qh_out = qh;
        exh_out = exh;
    };

    i32 q0 = 0, q1 = 0, ex_sel = 0x7FFFFFFF;
    out_sum16 = 0;
    i32 src_g_lane = (i32)(((lane & 1u) << 4u) << 2u);
    {
        i32 s_sel = 0;
        #pragma unroll
        for (u32 s_h = 0u; s_h < 2u; ++s_h) {
            u32 h = __builtin_amdgcn_readfirstlane(s_h);
            i32 qh = 0, exh = 0x7FFFFFFF;
            slice_half(h, qh, exh);
            if (h == 0u) q0 = qh; else q1 = qh;
            i32 eg = __builtin_amdgcn_ds_bpermute(src_g_lane, exh);
            if ((h == 0u) == (lane < 2u)) ex_sel = eg;
            if constexpr (NEED_SUM16) {
                if (need_zp_sum) {
                    i32 sh = qh;
                    #pragma unroll
                    for (u32 o = 8u; o >= 1u; o >>= 1u) {
                        sh += __builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), sh);
                    }
                    i32 sg = __builtin_amdgcn_ds_bpermute(src_g_lane, sh);
                    if ((h == 0u) == (lane < 2u)) s_sel = sg;
                }
            }
        }
        if constexpr (NEED_SUM16) out_sum16 = s_sel;
    }
    u32 sz_mask4 = __builtin_amdgcn_ballot_w32(lane < 4u && ex_sel == 0x7FFFFFFF) & 0xFu;
    out_sx_ex = (ex_sel == 0x7FFFFFFF) ? 0 : ex_sel;

    u32 align_sh = (ALLOW_INT_ACT && direct_exact_i8) ? 16u : 0u;
    u32 u_a = (u32)shl_i32_safe(q0, align_sh);
    u32 u_b = (u32)shl_i32_safe(q1, align_sh);

    u32 skip_b1 = (__builtin_amdgcn_ballot_w32(((u_a | u_b) & 0x0000FF00u) != 0u) == 0u) ? 1u : 0u;
    u32 b0_a_mask = __builtin_amdgcn_ballot_w32((u_a & 0xFFu) != 0u);
    u32 b0_b_mask = __builtin_amdgcn_ballot_w32((u_b & 0xFFu) != 0u);
    u32 b0_mask4 = (((b0_a_mask & 0x0000FFFFu) != 0u) ? 1u : 0u)
                 | (((b0_a_mask & 0xFFFF0000u) != 0u) ? 2u : 0u)
                 | (((b0_b_mask & 0x0000FFFFu) != 0u) ? 4u : 0u)
                 | (((b0_b_mask & 0xFFFF0000u) != 0u) ? 8u : 0u);
    out_s_act_fl = __builtin_amdgcn_readfirstlane(skip_b1 | (b0_mask4 << 1u) | (sz_mask4 << 5u));
    asm volatile("" : "+s"(out_s_act_fl));

    auto pack_act_limb = [&](u32 lb) __attribute__((always_inline)) -> u32 {
        u32 sh_byte = (2u - lb) * 8u;
        u32 va = (u_a >> sh_byte) & 0xFFu;
        u32 vb = (u_b >> sh_byte) & 0xFFu;
        u32 v2 = va | (vb << 16u);
        u32 p1 = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 1u) << 2u), (i32)v2);
        u32 w4p = v2 | (p1 << 8u);
        u32 p2 = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 2u) << 2u), (i32)w4p);
        u32 w4a = __builtin_amdgcn_perm(p2, w4p, 0x05040100u);
        u32 w4b = __builtin_amdgcn_perm(p2, w4p, 0x07060302u);
        i32 src4 = (i32)(((lane & 7u) * 4u) << 2u);
        u32 ga = (u32)__builtin_amdgcn_ds_bpermute(src4, (i32)w4a);
        u32 gb = (u32)__builtin_amdgcn_ds_bpermute(src4, (i32)w4b);
        return (lane < 8u) ? ga : gb;
    };

    b2_w4 = 0u; b1_w4 = 0u; b0_w4 = 0u;
    if constexpr (UNROLL_INNER) {
        b2_w4 = pack_act_limb(0u);
        if ((out_s_act_fl & 1u) == 0u) b1_w4 = pack_act_limb(1u);
        if (((out_s_act_fl >> 1u) & 0xFu) != 0u) b0_w4 = pack_act_limb(2u);
    } else {
        #pragma unroll
        for (u32 s_lb = 0u; s_lb < 3u; ++s_lb) {
            u32 lb = __builtin_amdgcn_readfirstlane(s_lb);
            if ((lb == 1u && skip_b1 != 0u) || (lb == 2u && b0_mask4 == 0u)) continue;
            u32 pk = pack_act_limb(lb);
            if (lb == 0u) b2_w4 = pk;
            else if (lb == 1u) b1_w4 = pk;
            else b0_w4 = pk;
        }
    }
}

static __attribute__((always_inline)) i32x2 gather_act_va_k16_rdna4(u32 lane, u32 g, u32 w4) {
    i32 p0 = (i32)((g * 4u + (lane >> 4u) * 2u) << 2u);
    i32 x0 = __builtin_amdgcn_ds_bpermute(p0, (i32)w4);
    i32 x1 = __builtin_amdgcn_ds_bpermute(p0 + 4, (i32)w4);
    return {x0, x1};
}

static __attribute__((always_inline)) i32x2 gather_act_va_k16_zero_ds_rdna4(u32 half, u32 g, u32 pk) {
    u32 b = __builtin_amdgcn_readfirstlane(((g & 1u) << 4u) | (g >> 1u));
    i32 w0 = __builtin_amdgcn_readlane((i32)pk, (i32)(b + 0u));
    i32 w1 = __builtin_amdgcn_readlane((i32)pk, (i32)(b + 4u));
    i32 w2 = __builtin_amdgcn_readlane((i32)pk, (i32)(b + 8u));
    i32 w3 = __builtin_amdgcn_readlane((i32)pk, (i32)(b + 12u));
    return {(half == 0u) ? w0 : w2, (half == 0u) ? w1 : w3};
}

static __attribute__((always_inline)) void slice_act_float_dyadic_n1_from_raw_rdna4(
    u32 raw0,
    u32 raw1,
    u32 blk64,
    u32 K,
    u32 act_dtype,
    u32& b2_w4,
    u32& b1_w4,
    u32& b0_w4,
    i32& out_sx0,
    i32& out_sx1,
    i32& out_sx2,
    i32& out_sx3,
    u32& out_s_act_fl
) {
    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
    u32 s_dt = __builtin_amdgcn_readfirstlane(act_dtype);
    bool is_f32 = (s_dt == LSI4_GPU_DTYPE_F32);
    bool is_f16 = (s_dt == LSI4_GPU_DTYPE_F16);
    u32 m_f32 = is_f32 ? 0xFFFFFFFFu : 0u;
    u32 m_f16 = is_f16 ? 0xFFFFFFFFu : 0u;
    i32 e_qmin = is_f16 ? -24 : (is_f32 ? -149 : -133);
    i32 q0 = 0, q1 = 0, ex_a = 0x7FFFFFFF, ex_b = 0x7FFFFFFF;
    #pragma unroll
    for (u32 s_h = 0u; s_h < 2u; ++s_h) {
        u32 h = __builtin_amdgcn_readfirstlane(s_h);
        u32 kh = blk64 * 64u + h * 32u + lane;
        u32 in_k = (kh < K) ? 0xFFFFFFFFu : 0u;
        u32 raw = ((h == 0u) ? raw0 : raw1) & in_k;
        u32 h16 = opaque_u32_v((raw >> ((kh & 1u) << 4u)) & 0xFFFFu);
        u32 f = (raw & m_f32) | ((h16 << 16u) & ~m_f32);
        u32 sgn = ((h16 >> 15u) & m_f16) | ((f >> 31u) & ~m_f16);
        u32 er = (((h16 >> 10u) & 0x1Fu) & m_f16) | (((f >> 23u) & 0xFFu) & ~m_f16);
        u32 fr = ((h16 & 0x3FFu) & m_f16) | ((f & 0x7FFFFFu) & ~m_f16);
        bool fin_nz = ((er | fr) != 0u) && (er < (is_f16 ? 31u : 255u));
        u32 m_in = is_f16
            ? ((er == 0u) ? (fr << 14u) : ((0x400u | fr) << 13u))
            : ((er == 0u) ? (fr << 1u)  : (0x800000u | fr));
        u32 lz = (u32)__builtin_clz(m_in | 1u) - 6u;
        u32 sig26 = fin_nz ? (m_in << lz) : 0u;
        i32 exp_top = ((i32)er - (is_f16 ? 13 : 125)) - (i32)lz;
        u32 q_em = (sig26 + 3u + ((sig26 >> 3u) & 1u)) >> 3u;
        u32 mx16 = fin_nz ? (u32)(exp_top + (i32)(q_em >> 23u) + 16384) : 0u;
        mx16 = wave32_max16_u32_zero_ds_rdna4(mx16);
        i32 ex = __builtin_elementwise_max(((i32)mx16 - 16384) - 22, e_qmin);
        i32 t_shr = (25 - exp_top) + ex;
        bool shr_ok = fin_nz && (mx16 != 0u) && (t_shr < 27);
        u32 sc = shr_ok ? (u32)t_shr : 3u;
        u32 rne_b = ((1u << (sc - 1u)) - 1u) + ((sig26 >> sc) & 1u);
        u32 q_mag = shr_ok ? __builtin_elementwise_min((sig26 + rne_b) >> sc, 8388607u) : 0u;
        u32 sm = 0u - sgn;
        i32 qh = (i32)((q_mag ^ sm) - sm);
        i32 exh = (mx16 != 0u) ? ex : 0x7FFFFFFF;
        if (h == 0u) { q0 = qh; ex_a = exh; }
        else         { q1 = qh; ex_b = exh; }
    }

    i32 r_ex0 = __builtin_amdgcn_readlane(ex_a, 0);
    i32 r_ex1 = __builtin_amdgcn_readlane(ex_a, 16);
    i32 r_ex2 = __builtin_amdgcn_readlane(ex_b, 0);
    i32 r_ex3 = __builtin_amdgcn_readlane(ex_b, 16);
    u32 sz_mask4 = ((r_ex0 == 0x7FFFFFFF) ? 1u : 0u)
                 | ((r_ex1 == 0x7FFFFFFF) ? 2u : 0u)
                 | ((r_ex2 == 0x7FFFFFFF) ? 4u : 0u)
                 | ((r_ex3 == 0x7FFFFFFF) ? 8u : 0u);
    out_sx0 = __builtin_amdgcn_readfirstlane((r_ex0 == 0x7FFFFFFF) ? 0 : r_ex0);
    out_sx1 = __builtin_amdgcn_readfirstlane((r_ex1 == 0x7FFFFFFF) ? 0 : r_ex1);
    out_sx2 = __builtin_amdgcn_readfirstlane((r_ex2 == 0x7FFFFFFF) ? 0 : r_ex2);
    out_sx3 = __builtin_amdgcn_readfirstlane((r_ex3 == 0x7FFFFFFF) ? 0 : r_ex3);

    u32 u_a = (u32)q0, u_b = (u32)q1;
    u32 skip_b1_fl = (__builtin_amdgcn_ballot_w32(((u_a | u_b) & 0x0000FF00u) != 0u) == 0u) ? 1u : 0u;
    u32 b0_a_mask = __builtin_amdgcn_ballot_w32((u_a & 0xFFu) != 0u);
    u32 b0_b_mask = __builtin_amdgcn_ballot_w32((u_b & 0xFFu) != 0u);
    u32 b0_mask4 = (((b0_a_mask & 0x0000FFFFu) != 0u) ? 1u : 0u)
                 | (((b0_a_mask & 0xFFFF0000u) != 0u) ? 2u : 0u)
                 | (((b0_b_mask & 0x0000FFFFu) != 0u) ? 4u : 0u)
                 | (((b0_b_mask & 0xFFFF0000u) != 0u) ? 8u : 0u);
    out_s_act_fl = __builtin_amdgcn_readfirstlane(skip_b1_fl | (b0_mask4 << 1u) | (sz_mask4 << 5u));

    b2_w4 = 0u; b1_w4 = 0u; b0_w4 = 0u;
    #pragma unroll
    for (u32 s_lb = 0u; s_lb < 3u; ++s_lb) {
        u32 lb = __builtin_amdgcn_readfirstlane(s_lb);
        if ((lb == 1u && (out_s_act_fl & 1u) != 0u) || (lb == 2u && ((out_s_act_fl >> 1u) & 0xFu) == 0u)) continue;
        u32 sh_byte = (2u - lb) * 8u;
        u32 v2 = ((u_a >> sh_byte) & 0xFFu) | (((u_b >> sh_byte) & 0xFFu) << 16u);
        u32 p1 = (u32)__builtin_amdgcn_update_dpp(0, (i32)v2, 0xB1, 0xF, 0xF, true);
        u32 w4p = v2 | (p1 << 8u);
        u32 p2 = (u32)__builtin_amdgcn_update_dpp(0, (i32)w4p, 0x4E, 0xF, 0xF, true);
        u32 w4a = __builtin_amdgcn_perm(p2, w4p, 0x05040100u);
        u32 w4b = __builtin_amdgcn_perm(p2, w4p, 0x07060302u);
        u32 w4b_odd = (u32)__builtin_amdgcn_update_dpp(0, (i32)w4b, 0xB1, 0xF, 0xF, true);
        u32 pk = ((lane & 1u) == 0u) ? w4a : w4b_odd;
        if (lb == 0u) b2_w4 = pk;
        else if (lb == 1u) b1_w4 = pk;
        else b0_w4 = pk;
    }
}
