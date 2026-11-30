// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/common/vdot_and_wmma_ops.hpp — Canonical Single-Definition RDNA 4 (gfx1201,
// gfx1200, Wave32) 1-Cycle V_DOT Wrappers, Cross-Half permlanex16 Reductions, Address-Space-Clean
// Pointer Primitives, and 32-Bit VGPR Matrix-Core WMMA / SWMMAC Wrappers.
//
// What this module computes:
//   Defines once for all RDNA 4 kernel families the 32-bit masked global pointer helpers,
//   zero-DS cross-half Wave32 lane reductions (__builtin_amdgcn_permlanex16 / DPP), 1-cycle
//   hardware dot-product wrappers (v_dot4_i32_iu8, v_dot8_i32_iu4, v_dot2_f32_bf16, v_dot2_f32_f16),
//   and 32-bit VGPR Wave32 Matrix-Core WMMA / SWMMAC + radix-256 Horner combiners.
//
// Why its math is exact:
//   Integer V_DOT and WMMA/SWMMAC accumulate exact signed/unsigned 4-bit and 8-bit products in
//   32-bit integers and combine limbs via exact radix-256 shifts in 64-bit integers with zero
//   intermediate float rounding, zero True16 (.l/.h) sub-register ops, and zero division hazards.
//
// Used by:
//   - Included by gpu_amd/rdna4/common/vop3p_float_unpack.hpp and all gpu_amd/rdna4/{gemv,gemm,moe,funnel,epilogue}/*.hpp modules.
//
// Calls:
//   - Primitives in gpu_amd/include/{common_types, sticky_int32_accumulator, sticky_int64_accumulator,
//     integer_float_bijections}.hpp.

#include "../../include/common_types.hpp"
#include "../../include/sticky_int32_accumulator.hpp"
#include "../../include/sticky_int64_accumulator.hpp"
#include "../../include/integer_float_bijections.hpp"

using u32x4 = u32 __attribute__((ext_vector_type(4)));
using i64x8 = i64 __attribute__((ext_vector_type(8)));
using u64x8 = u64 __attribute__((ext_vector_type(8)));

#ifndef LSI4_RDNA4_REQD_WG256
#if __has_attribute(reqd_work_group_size)
#define LSI4_RDNA4_REQD_WG256 __attribute__((reqd_work_group_size(256, 1, 1)))
#define LSI4_RDNA4_REQD_WG32  __attribute__((reqd_work_group_size(32, 1, 1)))
#else
#define LSI4_RDNA4_REQD_WG256
#define LSI4_RDNA4_REQD_WG32
#endif
#endif

// ============================================================================
// 1. SGPR-Base + 32-Bit VGPR Masked Pointer, Descriptor & Weight Load Helpers
// ============================================================================

template <typename T>
static __attribute__((always_inline)) const T* ptr_add_u32_masked(const T* base, u32 idx) {
    return base + ((u64)idx & 0xFFFFFFFFULL);
}

template <typename T>
static __attribute__((always_inline)) T* ptr_add_u32_masked_mut(T* base, u32 idx) {
    return base + ((u64)idx & 0xFFFFFFFFULL);
}

template <typename T>
static __attribute__((always_inline)) CGPtr<T> ptr_add_g_u32_masked(CGPtr<T> base, u32 idx) {
    return base + ((u64)idx & 0xFFFFFFFFULL);
}

template <typename T>
static __attribute__((always_inline)) GPtr<T> ptr_add_g_u32_masked_mut(GPtr<T> base, u32 idx) {
    return base + ((u64)idx & 0xFFFFFFFFULL);
}

template <typename T>
static __attribute__((always_inline)) const T* ptr_add_t_u32_masked(const T* base, u32 idx) {
    return ptr_add_u32_masked(base, idx);
}

template <typename T>
static __attribute__((always_inline)) CGPtr<T> ptr_add_t_u32_masked(CGPtr<T> base, u32 idx) {
    return ptr_add_g_u32_masked(base, idx);
}

static __attribute__((always_inline)) CGPtr<u32> ptr_from_g_u32_pair_rdna4(u32 lo, u32 hi) {
    return (CGPtr<u32>)(((u64)hi << 32u) | (u64)lo);
}

static __attribute__((always_inline)) GPtr<u32> mut_ptr_from_g_u32_pair_rdna4(u32 lo, u32 hi) {
    return (GPtr<u32>)(((u64)hi << 32u) | (u64)lo);
}

static __attribute__((always_inline)) CGPtr<u32> uniform_g_ptr_u32_rdna4(CGPtr<u32> p) {
    u64 u = (u64)p;
    u32 lo = __builtin_amdgcn_readfirstlane((u32)u);
    u32 hi = __builtin_amdgcn_readfirstlane((u32)(u >> 32u));
    return ptr_from_g_u32_pair_rdna4(lo, hi);
}

static __attribute__((always_inline)) GPtr<u32> uniform_mut_g_ptr_u32_rdna4(u32 v_lo, u32 v_hi) {
    u32 lo = __builtin_amdgcn_readfirstlane(v_lo);
    u32 hi = __builtin_amdgcn_readfirstlane(v_hi);
    return mut_ptr_from_g_u32_pair_rdna4(lo, hi);
}

static __attribute__((always_inline)) CGPtr<u32> uniform_const_g_ptr_u32_rdna4(u32 v_lo, u32 v_hi) {
    u32 lo = __builtin_amdgcn_readfirstlane(v_lo);
    u32 hi = __builtin_amdgcn_readfirstlane(v_hi);
    return ptr_from_g_u32_pair_rdna4(lo, hi);
}

static __attribute__((always_inline)) CGPtr<u32> pin_g_ptr_to_vgpr_rdna4(u32 lo, u32 hi) {
    return ptr_from_g_u32_pair_rdna4(opaque_u32_v(lo), opaque_u32_v(hi));
}

static __attribute__((always_inline)) CGPtr<u32> pin_const_g_ptr_rdna4(CGPtr<u32> p) {
    u64 u = (u64)p;
    return pin_g_ptr_to_vgpr_rdna4((u32)u, (u32)(u >> 32u));
}

static __attribute__((always_inline)) GPtr<u32> pin_mut_g_ptr_to_vgpr_rdna4(u32 lo, u32 hi) {
    return mut_ptr_from_g_u32_pair_rdna4(opaque_u32_v(lo), opaque_u32_v(hi));
}

static __attribute__((always_inline)) CGPtr<u32> load_desc_ptr_g_u32_v3(CGPtr<u32> desc, u32 word_idx) {
    return load_desc_ptr_t_u32_v3(desc, word_idx);
}

static __attribute__((always_inline)) CGPtr<u32> load_vptr_g_u32_v3(CGPtr<u32> desc, u32 word_idx) {
    u32 wi = opaque_u32_v(word_idx);
    return ptr_from_g_u32_pair_rdna4(desc[wi], desc[wi + 1u]);
}

static __attribute__((always_inline)) u32 load_wt_u32_rdna4(
    CGPtr<u32> base,
    u32 idx,
    bool nontemp = false
) {
    (void)nontemp;
    return *ptr_add_g_u32_masked(base, idx);
}

static __attribute__((always_inline)) i32x2 load_wt_i32x2_rdna4(
    CGPtr<u32> base,
    u32 idx_u32,
    bool nontemp = false
) {
    (void)nontemp;
    u64 v = *(CGPtr<u64>)ptr_add_g_u32_masked(base, idx_u32);
    return {(i32)(u32)v, (i32)(u32)(v >> 32u)};
}

static __attribute__((always_inline)) void atomic_write_g_u16_slot_v3(
    GPtr<u32> out_u32,
    u32 elem16_idx,
    u32 h16
) {
    atomic_write_u16_slot_v3(out_u32, elem16_idx, h16);
}

// ============================================================================
// 2. Wave32 Cross-Half permlanex16 & Zero-DS Intra-Half Reductions (0 DS Ops)
// ============================================================================

static __attribute__((always_inline)) u32 permlanex16_u32_rdna4(u32 v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, true);
}

static __attribute__((always_inline)) i32 permlanex16_i32_rdna4(i32 v) {
    return (i32)permlanex16_u32_rdna4((u32)v);
}

static __attribute__((always_inline)) i32 sum_halves_i32_permlanex16_rdna4(i32 v) {
    return v + permlanex16_i32_rdna4(v);
}

static __attribute__((always_inline)) i64 sum_halves_i64_permlanex16_rdna4(i64 v) {
    u32 lo = (u32)v;
    u32 hi = (u32)((u64)v >> 32u);
    u32 p_lo = permlanex16_u32_rdna4(lo);
    u32 p_hi = permlanex16_u32_rdna4(hi);
    return v + (i64)(((u64)p_hi << 32u) | (u64)p_lo);
}

static __attribute__((always_inline)) f32 sum_halves_f32_permlanex16_rdna4(f32 v) {
    u32 b = f32_to_u32_bits(v);
    u32 p = permlanex16_u32_rdna4(b);
    return v + u32_to_f32(p);
}

// Zero-DS Wave32 intra-16-lane unsigned max reduction (lanes 0..15 and lanes 16..31 independent; 0 DS ops).
static __attribute__((always_inline)) u32 wave32_max16_u32_zero_ds_rdna4(u32 v) {
    u32 p8 = __builtin_amdgcn_permlane16(v, v, 0xFEDCBA98u, 0x76543210u, false, true);
    v = __builtin_elementwise_max(v, p8);
    u32 p4 = __builtin_amdgcn_permlane16(v, v, 0x32107654u, 0xBA98FEDCu, false, true);
    v = __builtin_elementwise_max(v, p4);
    u32 p2 = (u32)__builtin_amdgcn_update_dpp(0, (i32)v, 0x4E, 0xF, 0xF, true);
    v = __builtin_elementwise_max(v, p2);
    u32 p1 = (u32)__builtin_amdgcn_update_dpp(0, (i32)v, 0xB1, 0xF, 0xF, true);
    return __builtin_elementwise_max(v, p1);
}

// Zero-DS Wave32 intra-16-lane signed sum reduction (lanes 0..15 and lanes 16..31 independent; 0 DS ops).
static __attribute__((always_inline)) i32 wave32_sum16_i32_zero_ds_rdna4(i32 v) {
    v += (i32)__builtin_amdgcn_permlane16((u32)v, (u32)v, 0xFEDCBA98u, 0x76543210u, false, true);
    v += (i32)__builtin_amdgcn_permlane16((u32)v, (u32)v, 0x32107654u, 0xBA98FEDCu, false, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x4E, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0xB1, 0xF, 0xF, true);
    return v;
}

// Zero-DS Wave32 intra-16-lane IEEE-754 FP32 butterfly sum reduction (lanes 0..15 and lanes 16..31
// independent via 4-step DPP row_xmask:1/2/4/8 butterfly; 0 ds_bpermute, 0 LDS).
static __attribute__((always_inline)) f32 wave32_sum16_f32_zero_ds_rdna4(f32 v) {
    v += i32_to_f32(__builtin_amdgcn_update_dpp(0, f32_to_i32(v), 0x161, 0xF, 0xF, true));
    v += i32_to_f32(__builtin_amdgcn_update_dpp(0, f32_to_i32(v), 0x162, 0xF, 0xF, true));
    v += i32_to_f32(__builtin_amdgcn_update_dpp(0, f32_to_i32(v), 0x164, 0xF, 0xF, true));
    v += i32_to_f32(__builtin_amdgcn_update_dpp(0, f32_to_i32(v), 0x168, 0xF, 0xF, true));
    return v;
}

// ============================================================================
// 3. 32-Bit VGPR Vector Bit-Cast Packers & 1-Cycle Wave32 V_DOT Wrappers
// ============================================================================

static __attribute__((always_inline)) short2 pack_short2_from_u32_rdna4(u32 pair_u) {
    return __builtin_bit_cast(short2, (i32)pair_u);
}

static __attribute__((always_inline)) half2 pack_half2_from_u32_rdna4(u32 pair_u) {
    return __builtin_bit_cast(half2, (i32)pair_u);
}

static __attribute__((always_inline)) short8 pack_u32x4_to_short8_rdna4(u32 p0, u32 p1, u32 p2, u32 p3) {
    i32x4 v = {(i32)p0, (i32)p1, (i32)p2, (i32)p3};
    return __builtin_bit_cast(short8, v);
}

static __attribute__((always_inline)) half8 pack_u32x4_to_half8_rdna4(u32 p0, u32 p1, u32 p2, u32 p3) {
    i32x4 v = {(i32)p0, (i32)p1, (i32)p2, (i32)p3};
    return __builtin_bit_cast(half8, v);
}

// 1-cycle v_dot4_i32_iu8 wrapper (compile-time sign flags).
template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32 vdot4_i32_iu8_rdna4(i32 a, i32 b, i32 acc = 0) {
    return __builtin_amdgcn_sudot4(A_SIGNED, a, B_SIGNED, b, acc, false);
}

// 2x 1-cycle v_dot4_i32_iu8 over 8 packed bytes per lane (va[0..1], vb[0..1]).
template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32 vdot4_k8_i32_iu8_rdna4(i32x2 va, i32x2 vb, i32 acc = 0) {
    i32 d = __builtin_amdgcn_sudot4(A_SIGNED, va[0], B_SIGNED, vb[0], acc, false);
    return __builtin_amdgcn_sudot4(A_SIGNED, va[1], B_SIGNED, vb[1], d, false);
}

// 16-element k-group dot product (lanes 0..15 + lanes 16..31 merged via permlanex16).
template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32 vdot4_k16_merged_i32_iu8_rdna4(i32x2 va, i32x2 vb) {
    return sum_halves_i32_permlanex16_rdna4(vdot4_k8_i32_iu8_rdna4<A_SIGNED, B_SIGNED>(va, vb, 0));
}

// Runtime sign-flag dispatcher for 16-element k-group v_dot4_i32_iu8 + permlanex16.
static __attribute__((always_inline)) i32 vdot4_k16_merged_rt_iu8_rdna4(
    bool a_signed,
    i32x2 va,
    bool b_signed,
    i32x2 vb
) {
    i32 d = 0;
    if (a_signed) {
        d = b_signed
            ? vdot4_k8_i32_iu8_rdna4<true, true>(va, vb, 0)
            : vdot4_k8_i32_iu8_rdna4<true, false>(va, vb, 0);
    } else {
        d = b_signed
            ? vdot4_k8_i32_iu8_rdna4<false, true>(va, vb, 0)
            : vdot4_k8_i32_iu8_rdna4<false, false>(va, vb, 0);
    }
    return sum_halves_i32_permlanex16_rdna4(d);
}

// 1-cycle v_dot8_i32_iu4 wrapper (compile-time sign flags).
template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32 vdot8_i32_iu4_rdna4(i32 a, i32 b, i32 acc = 0) {
    return __builtin_amdgcn_sudot8(A_SIGNED, a, B_SIGNED, b, acc, false);
}

// 16-element 4-bit k-group dot product (8 nibbles/half x 2 halves merged via permlanex16).
template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32 vdot8_k16_merged_i32_iu4_rdna4(i32 a, i32 b) {
    return sum_halves_i32_permlanex16_rdna4(vdot8_i32_iu4_rdna4<A_SIGNED, B_SIGNED>(a, b, 0));
}

// 1-cycle v_dot2_f32_bf16 wrapper (32-bit packed pair operands, 0 True16 .l/.h).
static __attribute__((always_inline)) f32 fdot2_f32_bf16_rdna4(u32 a_pair, u32 b_pair, f32 acc = 0.0f) {
    return __builtin_amdgcn_fdot2_f32_bf16(
        __builtin_bit_cast(short2, (i32)a_pair),
        __builtin_bit_cast(short2, (i32)b_pair),
        acc,
        false);
}

// 1-cycle v_dot2_f32_f16 wrapper (32-bit packed pair operands, 0 True16 .l/.h).
static __attribute__((always_inline)) f32 fdot2_f32_f16_rdna4(u32 a_pair, u32 b_pair, f32 acc = 0.0f) {
    return __builtin_amdgcn_fdot2(
        __builtin_bit_cast(half2, (i32)a_pair),
        __builtin_bit_cast(half2, (i32)b_pair),
        acc,
        false);
}

static __attribute__((always_inline)) f32 fdot2_short8_rdna4(i32x4 a_v4, short8 b_s8, f32 acc = 0.0f) {
    i32x4 b_v4 = __builtin_bit_cast(i32x4, b_s8);
    u32 a0 = (u32)a_v4[0], a1 = (u32)a_v4[1], a2 = (u32)a_v4[2], a3 = (u32)a_v4[3];
    u32 b0 = (u32)b_v4[0], b1 = (u32)b_v4[1], b2 = (u32)b_v4[2], b3 = (u32)b_v4[3];
    acc = fdot2_f32_bf16_rdna4(a0, b0, acc);
    acc = fdot2_f32_bf16_rdna4(a1, b1, acc);
    acc = fdot2_f32_bf16_rdna4(a2, b2, acc);
    acc = fdot2_f32_bf16_rdna4(a3, b3, acc);
    return acc;
}

static __attribute__((always_inline)) f32 fdot2_half8_rdna4(i32x4 a_v4, half8 b_h8, f32 acc = 0.0f) {
    i32x4 b_v4 = __builtin_bit_cast(i32x4, b_h8);
    u32 a0 = (u32)a_v4[0], a1 = (u32)a_v4[1], a2 = (u32)a_v4[2], a3 = (u32)a_v4[3];
    u32 b0 = (u32)b_v4[0], b1 = (u32)b_v4[1], b2 = (u32)b_v4[2], b3 = (u32)b_v4[3];
    acc = fdot2_f32_f16_rdna4(a0, b0, acc);
    acc = fdot2_f32_f16_rdna4(a1, b1, acc);
    acc = fdot2_f32_f16_rdna4(a2, b2, acc);
    acc = fdot2_f32_f16_rdna4(a3, b3, acc);
    return acc;
}

// ============================================================================
// 4. RDNA 4 Wave32 Matrix-Core WMMA & SWMMAC Wrappers + Horner Combiners
// ============================================================================

static __attribute__((always_inline)) float8 wmma_f32_16x16x16_bf16_rdna4(
    short8 a,
    short8 b,
    float8 c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

static __attribute__((always_inline)) float8 wmma_f32_16x16x16_f16_rdna4(
    half8 a,
    half8 b,
    float8 c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

template <bool TARGET_BF16, bool USE_FDOT2 = false>
static __attribute__((always_inline)) f32 wmma_16x16x16_gemv_row0_rdna4(
    i32x4 act_v4,
    u32 w_p0,
    u32 w_p1,
    u32 w_p2,
    u32 w_p3
) {
    if constexpr (USE_FDOT2) {
        if constexpr (TARGET_BF16) {
            return sum_halves_f32_permlanex16_rdna4(
                fdot2_short8_rdna4(act_v4, pack_u32x4_to_short8_rdna4(w_p0, w_p1, w_p2, w_p3), 0.0f));
        } else {
            return sum_halves_f32_permlanex16_rdna4(
                fdot2_half8_rdna4(act_v4, pack_u32x4_to_half8_rdna4(w_p0, w_p1, w_p2, w_p3), 0.0f));
        }
    } else {
        float8 zero_f8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (TARGET_BF16) {
            short8 a_s8 = __builtin_bit_cast(short8, act_v4);
            short8 b_s8 = pack_u32x4_to_short8_rdna4(w_p0, w_p1, w_p2, w_p3);
            float8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_s8, b_s8, zero_f8);
            return d[0];
        } else {
            half8 a_h8 = __builtin_bit_cast(half8, act_v4);
            half8 b_h8 = pack_u32x4_to_half8_rdna4(w_p0, w_p1, w_p2, w_p3);
            float8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_h8, b_h8, zero_f8);
            return d[0];
        }
    }
}

template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32x8 wmma_i32_16x16x16_iu8_rdna4(
    i32x2 a,
    i32x2 b,
    i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0}
) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGNED, a, B_SIGNED, b, c, 0);
}

template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32x8 wmma_i32_16x16x32_iu4_rdna4(
    i32x2 a,
    i32x2 b,
    i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0}
) {
    return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(A_SIGNED, a, B_SIGNED, b, c, 0);
}

template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32x8 swmmac_i32_16x16x32_iu8_rdna4(
    i32x2 a,
    i32x4 b,
    i32x8 c,
    i32 vidx
) {
    return __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(A_SIGNED, a, B_SIGNED, b, c, vidx, 0);
}

template <bool A_SIGNED, bool B_SIGNED>
static __attribute__((always_inline)) i32x8 swmmac_i32_16x16x64_iu4_rdna4(
    i32x2 a,
    i32x4 b,
    i32x8 c,
    i32 vidx
) {
    return __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(A_SIGNED, a, B_SIGNED, b, c, vidx, 0);
}

// Signed/unsigned v_swmmac_i32_16x16x64_iu4 guarded by scalar s_cbranch_scc1 (0 PHI inflation).
static __attribute__((always_inline)) i32x8 swmmac_iu4_s1b1_cond_asm(
    i32x2 va, i32x4 vb, i32x8 vc, i32 vidx, u32 cond_s
) {
    asm volatile(
        "s_cmp_eq_u32 %4, 0\n\t"
        "s_cbranch_scc1 .Lskip_sw11_%=\n\t"
        "v_swmmac_i32_16x16x64_iu4 %0, %1, %2, %3 neg_lo:[1,1,0]\n"
        ".Lskip_sw11_%=:"
        : "+v"(vc) : "v"(va), "v"(vb), "v"(vidx), "s"(cond_s) : "scc"
    );
    return vc;
}

static __attribute__((always_inline)) i32x8 swmmac_iu4_s1b0_cond_asm(
    i32x2 va, i32x4 vb, i32x8 vc, i32 vidx, u32 cond_s
) {
    asm volatile(
        "s_cmp_eq_u32 %4, 0\n\t"
        "s_cbranch_scc1 .Lskip_sw10_%=\n\t"
        "v_swmmac_i32_16x16x64_iu4 %0, %1, %2, %3 neg_lo:[1,0,0]\n"
        ".Lskip_sw10_%=:"
        : "+v"(vc) : "v"(va), "v"(vb), "v"(vidx), "s"(cond_s) : "scc"
    );
    return vc;
}

static __attribute__((always_inline)) i32x8 swmmac_iu4_s0b1_cond_asm(
    i32x2 va, i32x4 vb, i32x8 vc, i32 vidx, u32 cond_s
) {
    asm volatile(
        "s_cmp_eq_u32 %4, 0\n\t"
        "s_cbranch_scc1 .Lskip_sw01_%=\n\t"
        "v_swmmac_i32_16x16x64_iu4 %0, %1, %2, %3 neg_lo:[0,1,0]\n"
        ".Lskip_sw01_%=:"
        : "+v"(vc) : "v"(va), "v"(vb), "v"(vidx), "s"(cond_s) : "scc"
    );
    return vc;
}

static __attribute__((always_inline)) i32x8 swmmac_iu4_s0b0_cond_asm(
    i32x2 va, i32x4 vb, i32x8 vc, i32 vidx, u32 cond_s
) {
    asm volatile(
        "s_cmp_eq_u32 %4, 0\n\t"
        "s_cbranch_scc1 .Lskip_sw00_%=\n\t"
        "v_swmmac_i32_16x16x64_iu4 %0, %1, %2, %3\n"
        ".Lskip_sw00_%=:"
        : "+v"(vc) : "v"(va), "v"(vb), "v"(vidx), "s"(cond_s) : "scc"
    );
    return vc;
}

static __attribute__((always_inline)) void split_i32_divmod256_rdna4(
    i32 x, i32& out_quo, u32& out_rem
) {
    u32 biased = (u32)(x + 16777216);
    out_quo = (i32)(biased >> 8u) - 65536;
    out_rem = biased & 0xFFu;
}

// Dual-accumulator v_wmma_i32_16x16x16_iu8 eliminating Matrix-Core -> VALU -> Matrix-Core stalls.
template <bool DUAL_WMMA = true>
static __attribute__((always_inline)) i32x8 exec_wmma_iu8_dual_hi16(
    u32 sign_w,
    i32x2 va_g,
    i32x2 vb2,
    i32x2 vb1,
    bool skip_b1
) {
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
    i32x8 c_hi = (sign_w != 0u)
        ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 1, vb2, zero_c, 0)
        : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 1, vb2, zero_c, 0);
    if constexpr (!DUAL_WMMA) {
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 8u; ++r) c_hi[r] = shl_i32_safe(c_hi[r], 8u);
        if (!skip_b1) {
            c_hi = (sign_w != 0u)
                ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vb1, c_hi, 0)
                : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 0, vb1, c_hi, 0);
        }
        return c_hi;
    } else {
        if (skip_b1) {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) c_hi[r] = shl_i32_safe(c_hi[r], 8u);
            return c_hi;
        }
        i32x8 c_mid = (sign_w != 0u)
            ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vb1, zero_c, 0)
            : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 0, vb1, zero_c, 0);
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            c_hi[r] = combine_radix256_i8_dot(c_hi[r], c_mid[r]);
        }
        return c_hi;
    }
}

template <bool UNROLL_R8>
static __attribute__((always_inline)) void shift_dot_a_rem8_rdna4(
    i64x8& dot_a, u32& rem_lo4, u32& rem_hi4
) {
    if constexpr (UNROLL_R8) {
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            u32 prev_rem = (r < 4u) ? ((rem_lo4 >> (r * 8u)) & 0xFFu) : ((rem_hi4 >> ((r - 4u) * 8u)) & 0xFFu);
            dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 8u; ++r) {
            u32 prev_rem = (r < 4u) ? ((rem_lo4 >> (r * 8u)) & 0xFFu) : ((rem_hi4 >> ((r - 4u) * 8u)) & 0xFFu);
            dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
        }
    }
    rem_lo4 = 0u;
    rem_hi4 = 0u;
}

template <bool UNROLL_R8>
static __attribute__((always_inline)) void add_i32x8_to_i64x8_rdna4(i64x8& dot_a, i32x8 h_g) {
    if constexpr (UNROLL_R8) {
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) dot_a[r] += (i64)h_g[r];
    } else {
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 8u; ++r) dot_a[r] += (i64)h_g[r];
    }
}

template <bool UNROLL_R8>
static __attribute__((always_inline)) void accum_b0_divmod256_rdna4(
    i64x8& dot_a, u32& rem_lo4, u32& rem_hi4, i32x8 l_g
) {
    if constexpr (UNROLL_R8) {
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            i32 l_quo = 0; u32 l_rem = 0u;
            split_i32_divmod256_rdna4(l_g[r], l_quo, l_rem);
            dot_a[r] += (i64)l_quo;
            if (r < 4u) rem_lo4 |= (l_rem << (r * 8u));
            else rem_hi4 |= (l_rem << ((r - 4u) * 8u));
        }
    } else {
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 8u; ++r) {
            i32 l_quo = 0; u32 l_rem = 0u;
            split_i32_divmod256_rdna4(l_g[r], l_quo, l_rem);
            dot_a[r] += (i64)l_quo;
            if (r < 4u) rem_lo4 |= (l_rem << (r * 8u));
            else rem_hi4 |= (l_rem << ((r - 4u) * 8u));
        }
    }
}

// Pure v_perm_b32 byte-slicers packing 4 lane values into 2 or 3 iu8 WMMA limbs.
static __attribute__((always_inline)) void pack4_uz16_to_2limbs_perm_rdna4(
    u32 uz0, u32 uz1, u32 uz2, u32 uz3,
    u32& p1, u32& p0
) {
    u32 t01 = __builtin_amdgcn_perm(uz1, uz0, 0x05010400u);
    u32 t23 = __builtin_amdgcn_perm(uz3, uz2, 0x05010400u);
    p0 = __builtin_amdgcn_perm(t23, t01, 0x05040100u);
    p1 = __builtin_amdgcn_perm(t23, t01, 0x07060302u);
}

static __attribute__((always_inline)) void pack4_uz24_to_3limbs_perm_rdna4(
    u32 uz0, u32 uz1, u32 uz2, u32 uz3,
    u32& p2, u32& p1, u32& p0
) {
    pack4_uz16_to_2limbs_perm_rdna4(uz0, uz1, uz2, uz3, p1, p0);
    u32 h01 = __builtin_amdgcn_perm(uz1, uz0, 0x06020602u);
    u32 h23 = __builtin_amdgcn_perm(uz3, uz2, 0x06020602u);
    p2 = __builtin_amdgcn_perm(h23, h01, 0x05040100u);
}

// Runtime wave-uniform limb Horner WMMA consumer (0 v_movrel via register shift-down).
static __attribute__((always_inline)) void exec_wmma_16x16_limb_loop_rdna4(
    bool sign_w_cur,
    bool is_subseq_limb,
    i32x2 vb_wt,
    i32x2 va_b2,
    i32x2 va_b1,
    i32x2 va_b0,
    bool skip_b1,
    bool b0_any,
    i64& row_dot,
    u32& row_rem
) {
    if (is_subseq_limb) {
        row_dot = shl_i64_safe(row_dot, 8u) + (i64)row_rem;
        row_rem = 0u;
    }
    if (__builtin_amdgcn_ballot_w32((vb_wt[0] | vb_wt[1]) != 0) == 0u) {
        return;
    }
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
    i32x8 c_hi = sign_w_cur
        ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_b2, 1, vb_wt, zero_c, 0)
        : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_b2, 0, vb_wt, zero_c, 0);
    i32 hi_comb = shl_i32_safe(c_hi[0], 8u);
    #pragma unroll
    for (u32 s_al = 0u; s_al < 2u; ++s_al) {
        u32 al = __builtin_amdgcn_readfirstlane(s_al);
        if ((al == 0u) ? skip_b1 : !b0_any) continue;
        i32x2 va_lo = (al == 0u) ? va_b1 : va_b0;
        i32x8 c_lo = sign_w_cur
            ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_lo, 1, vb_wt, zero_c, 0)
            : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_lo, 0, vb_wt, zero_c, 0);
        if (al == 0u) {
            hi_comb += c_lo[0];
        } else {
            i32 l_quo = 0;
            u32 l_rem = 0u;
            split_i32_divmod256_rdna4(c_lo[0], l_quo, l_rem);
            hi_comb += l_quo;
            row_rem = l_rem;
        }
    }
    row_dot += (i64)hi_comb;
}

template <bool USE_VDOT>
static __attribute__((always_inline)) void exec_wmma_or_vdot_16x16_limb_rdna4(
    bool sign_w_cur,
    bool is_subseq_limb,
    i32x2 vb_wt,
    i32x2 va_b2,
    i32x2 va_b1,
    i32x2 va_b0,
    bool skip_b1,
    bool b0_any,
    i64& row_dot,
    u32& row_rem
) {
    if constexpr (!USE_VDOT) {
        exec_wmma_16x16_limb_loop_rdna4(
            sign_w_cur, is_subseq_limb, vb_wt, va_b2, va_b1, va_b0, skip_b1, b0_any, row_dot, row_rem);
        return;
    }
    if (is_subseq_limb) {
        row_dot = shl_i64_safe(row_dot, 8u) + (i64)row_rem;
        row_rem = 0u;
    }
    if (__builtin_amdgcn_ballot_w32((vb_wt[0] | vb_wt[1]) != 0) == 0u) {
        return;
    }
    i32 hi_comb = shl_i32_safe(vdot4_k16_merged_rt_iu8_rdna4(true, va_b2, sign_w_cur, vb_wt), 8u);
    if (!skip_b1) {
        hi_comb += vdot4_k16_merged_rt_iu8_rdna4(false, va_b1, sign_w_cur, vb_wt);
    }
    if (b0_any) {
        i32 l_quo = 0;
        u32 l_rem = 0u;
        split_i32_divmod256_rdna4(vdot4_k16_merged_rt_iu8_rdna4(false, va_b0, sign_w_cur, vb_wt), l_quo, l_rem);
        hi_comb += l_quo;
        row_rem = l_rem;
    }
    row_dot += (i64)hi_comb;
}

// Compile-time limb Horner WMMA consumer: c_out[0] in lanes 0..15 holds row m = lane & 15 directly.
template <u32 UL, bool SIGN_W0_CONST_1>
static __attribute__((always_inline)) void exec_wmma_16x16_limb_const_rdna4(
    u32 sign_w0,
    i32x2 vb_wt,
    i32x2 va_b2,
    i32x2 va_b1,
    i32x2 va_b0,
    bool skip_b1,
    bool b0_any,
    i64& row_dot,
    u32& row_rem
) {
    if constexpr (UL > 0u) {
        row_dot = shl_i64_safe(row_dot, 8u) + (i64)row_rem;
        row_rem = 0u;
    }
    if (__builtin_amdgcn_ballot_w32((vb_wt[0] | vb_wt[1]) != 0) == 0u) {
        return;
    }
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
    i32x8 c_hi;
    if constexpr (UL > 0u) {
        (void)sign_w0;
        c_hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_b2, 0, vb_wt, zero_c, 0);
    } else if constexpr (SIGN_W0_CONST_1) {
        (void)sign_w0;
        c_hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_b2, 1, vb_wt, zero_c, 0);
    } else {
        c_hi = (__builtin_amdgcn_readfirstlane(sign_w0) != 0u)
            ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_b2, 1, vb_wt, zero_c, 0)
            : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_b2, 0, vb_wt, zero_c, 0);
    }
    i32 hi_comb = shl_i32_safe(c_hi[0], 8u);
    if (!skip_b1) {
        i32x8 c_mid;
        if constexpr (UL > 0u) {
            c_mid = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_b1, 0, vb_wt, zero_c, 0);
        } else if constexpr (SIGN_W0_CONST_1) {
            c_mid = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_b1, 1, vb_wt, zero_c, 0);
        } else {
            c_mid = (__builtin_amdgcn_readfirstlane(sign_w0) != 0u)
                ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_b1, 1, vb_wt, zero_c, 0)
                : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_b1, 0, vb_wt, zero_c, 0);
        }
        hi_comb += c_mid[0];
    }
    row_dot += (i64)hi_comb;
    if (b0_any) {
        i32x8 c_lo;
        if constexpr (UL > 0u) {
            c_lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_b0, 0, vb_wt, zero_c, 0);
        } else if constexpr (SIGN_W0_CONST_1) {
            c_lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_b0, 1, vb_wt, zero_c, 0);
        } else {
            c_lo = (__builtin_amdgcn_readfirstlane(sign_w0) != 0u)
                ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_b0, 1, vb_wt, zero_c, 0)
                : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_b0, 0, vb_wt, zero_c, 0);
        }
        i32 l_quo = 0;
        u32 l_rem = 0u;
        split_i32_divmod256_rdna4(c_lo[0], l_quo, l_rem);
        row_dot += (i64)l_quo;
        row_rem = l_rem;
    }
}
