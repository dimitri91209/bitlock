// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_EXACT_FUNNEL_BOUNDS_GLSL
#define LSI4_GPU_VULKAN_EXACT_FUNNEL_BOUNDS_GLSL

// gpu_vulkan/include/exact_funnel_bounds.glsl — Shared Pure-Integer Certified Euclidean L2-Norm,
// Monotonic Ordered uint32 Bijection, Directed Cauchy-Schwarz Lower-Bound & Survivor Filter.
//
// What this module computes:
//   Exact vendor-neutral GLSL mirror of gpu_amd/include/exact_funnel_bounds.hpp using 100% pure
//   integer arithmetic (0 float ops, 0 Sqrt, 0 OpFDiv):
//     1. Monotonic ordered uint32 bijection over IEEE-754 FP32 bit patterns (for atomicMax).
//     2. Upward-certified 64-bit dyadic sum (ceil_dyadic_u64_add) and 32-step integer ceiling
//        square root (isqrt_ceil_u64) over Lsi4U64 (native uint64_t or emulated uvec2).
//     3. Directed next_up / next_down IEEE-754 bit steppers and certified Cauchy-Schwarz row
//        lower-bound / survivor predicates.
//
// Used by:
//   - gpu_vulkan/funnel/funnel_pass2_norm_mark.comp
//
// Calls:
//   - Primitives in gpu_vulkan/include/{common_types, integer_float_bijections}.glsl.

#include "common_types.glsl"
#include "integer_float_bijections.glsl"

uint ieee_bits_to_ordered_u32_int(uint ubits) {
    uint clean = ((ubits & 0x7FFFFFFFu) == 0u) ? 0u : ubits;
    return ((clean & 0x80000000u) != 0u) ? (~clean) : (clean | 0x80000000u);
}

uint ordered_u32_to_ieee_bits_int(uint ord) {
    return ((ord & 0x80000000u) != 0u) ? (ord & 0x7FFFFFFFu) : (~ord);
}

Lsi4U64 ceil_shr_u64(Lsi4U64 val, uint shift) {
    if (shift == 0u || lsi4_u64_is_zero(val)) {
        return val;
    }
    if (shift >= 64u) {
        return lsi4_u64_one();
    }
    Lsi4U64 q = lsi4_u64_shr(val, shift);
    bool rem_nz = (lsi4_ctz64(val) < shift);
    return rem_nz ? lsi4_u64_add(q, lsi4_u64_one()) : q;
}

void ceil_dyadic_u64_add(
    Lsi4U64 ma,
    int ea,
    Lsi4U64 mb,
    int eb,
    out Lsi4U64 m_out,
    out int e_out
) {
    if (lsi4_u64_is_zero(ma)) {
        m_out = mb;
        e_out = eb;
        return;
    }
    if (lsi4_u64_is_zero(mb)) {
        m_out = ma;
        e_out = ea;
        return;
    }
    if (eb > ea) {
        Lsi4U64 tm = ma; ma = mb; mb = tm;
        int te = ea; ea = eb; eb = te;
    }
    uint msb_a = 63u - lsi4_clz64(ma);
    uint headroom = (msb_a < 60u) ? (60u - msb_a) : 0u;
    uint d = uint(ea - eb);
    Lsi4U64 sum;
    if (d <= headroom) {
        sum = lsi4_u64_add(lsi4_u64_shl(ma, d), mb);
        e_out = eb;
    } else {
        sum = lsi4_u64_add(lsi4_u64_shl(ma, headroom), ceil_shr_u64(mb, d - headroom));
        e_out = ea - int(headroom);
    }
    Lsi4U64 lim62 = lsi4_u64_shl(lsi4_u64_one(), 62u);
    while (lsi4_u64_ge(sum, lim62)) {
        sum = ceil_shr_u64(sum, 1u);
        e_out += 1;
    }
    m_out = sum;
}

Lsi4U64 isqrt_ceil_u64(Lsi4U64 x) {
    if (lsi4_u64_is_zero(x)) {
        return lsi4_u64_zero();
    }
    Lsi4U64 rem = x;
    Lsi4U64 root = lsi4_u64_zero();
    Lsi4U64 bit = lsi4_u64_shl(lsi4_u64_one(), 62u);
    while (lsi4_u64_gt(bit, rem)) {
        bit = lsi4_u64_shr(bit, 2u);
    }
    while (!lsi4_u64_is_zero(bit)) {
        Lsi4U64 trial = lsi4_u64_add(root, bit);
        if (lsi4_u64_ge(rem, trial)) {
            rem = lsi4_u64_sub(rem, trial);
            root = lsi4_u64_add(lsi4_u64_shr(root, 1u), bit);
        } else {
            root = lsi4_u64_shr(root, 1u);
        }
        bit = lsi4_u64_shr(bit, 2u);
    }
    return !lsi4_u64_is_zero(rem) ? lsi4_u64_add(root, lsi4_u64_one()) : root;
}

uint ceil_u64_exp2_to_pos_f32_bits_int(Lsi4U64 mag, int exp2) {
    if (lsi4_u64_is_zero(mag)) {
        return 0u;
    }
    uint msb = 63u - lsi4_clz64(mag);
    int e_biased = exp2 + int(msb) + 127;
    if (e_biased >= 1) {
        int shr = int(msb) - 23;
        Lsi4U64 q = (shr <= 0) ? lsi4_u64_shl(mag, uint(-shr)) : ceil_shr_u64(mag, uint(shr));
        Lsi4U64 bit24 = lsi4_u64_shl(lsi4_u64_one(), 24u);
        if (lsi4_u64_ge(q, bit24)) {
            q = lsi4_u64_shr(q, 1u);
            e_biased += 1;
        }
        if (e_biased >= 255) {
            return 0x7F800000u;
        }
        return (uint(e_biased) << 23u) | (lsi4_u64_lo32(q) & 0x007FFFFFu);
    }
    int shr_sub = -149 - exp2;
    if (shr_sub <= 0) {
        return lsi4_u64_lo32(lsi4_u64_shl(mag, uint(-shr_sub))) & 0x007FFFFFu;
    }
    Lsi4U64 q_sub = ceil_shr_u64(mag, uint(shr_sub));
    Lsi4U64 bit23 = lsi4_u64_shl(lsi4_u64_one(), 23u);
    if (lsi4_u64_ge(q_sub, bit23)) {
        return 0x00800000u;
    }
    return lsi4_u64_lo32(q_sub);
}

uint ieee_f32_mul_ceil_pos_bits_int(uint a_pos, uint b_pos) {
    uint ma = a_pos & 0x7FFFFFFFu;
    uint mb = b_pos & 0x7FFFFFFFu;
    if (ma > 0x7F800000u || mb > 0x7F800000u) {
        return 0x7FC00000u;
    }
    if (ma == 0x7F800000u || mb == 0x7F800000u) {
        return (ma == 0u || mb == 0u) ? 0u : 0x7F800000u;
    }
    if (ma == 0u || mb == 0u) {
        return 0u;
    }
    uint ea_raw = ma >> 23u;
    uint sa = (ea_raw == 0u) ? (ma & 0x007FFFFFu) : (0x00800000u | (ma & 0x007FFFFFu));
    int ea = (ea_raw == 0u) ? -149 : (int(ea_raw) - 150);
    uint eb_raw = mb >> 23u;
    uint sb = (eb_raw == 0u) ? (mb & 0x007FFFFFu) : (0x00800000u | (mb & 0x007FFFFFu));
    int eb = (eb_raw == 0u) ? -149 : (int(eb_raw) - 150);
    return ceil_u64_exp2_to_pos_f32_bits_int(lsi4_u64_mul_u32_u32(sa, sb), ea + eb);
}

uint ieee_f32_next_up_bits_int(uint bits) {
    uint mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u || bits == 0x7F800000u) {
        return bits;
    }
    if (mag == 0u) {
        return 1u;
    }
    return ((bits & 0x80000000u) == 0u) ? (bits + 1u) : (bits - 1u);
}

uint ieee_f32_next_down_bits_int(uint bits) {
    return ieee_f32_next_up_bits_int(bits ^ 0x80000000u) ^ 0x80000000u;
}

uint exact_funnel_row_lb_ord_int(uint sa_u, uint row_err_u, uint x_norm_b) {
    uint er_u = ieee_f32_mul_ceil_pos_bits_int(row_err_u & 0x7FFFFFFFu, x_norm_b & 0x7FFFFFFFu);
    if ((sa_u & 0x7FFFFFFFu) < 0x7F800000u && (er_u & 0x7FFFFFFFu) < 0x7F800000u) {
        uint diff_rne = ieee_f32_add_bits_int(sa_u, er_u ^ 0x80000000u);
        uint lb_u = (er_u == 0u) ? sa_u : ieee_f32_next_down_bits_int(diff_rne);
        return ieee_bits_to_ordered_u32_int(lb_u);
    }
    return ieee_bits_to_ordered_u32_int(0xFF800000u);
}

bool exact_funnel_row_keep_int(uint sa_u, uint row_err_u, uint x_norm_b, uint ord_lb) {
    uint er_u = ieee_f32_mul_ceil_pos_bits_int(row_err_u & 0x7FFFFFFFu, x_norm_b & 0x7FFFFFFFu);
    bool nonfinite = ((sa_u & 0x7FFFFFFFu) >= 0x7F800000u) || ((er_u & 0x7FFFFFFFu) >= 0x7F800000u);
    if (nonfinite) {
        return true;
    }
    uint sum_rne = ieee_f32_add_bits_int(sa_u, er_u);
    uint ub_u = (er_u == 0u) ? sa_u : ieee_f32_next_up_bits_int(sum_rne);
    return ieee_bits_to_ordered_u32_int(ub_u) >= ord_lb;
}

#endif // LSI4_GPU_VULKAN_EXACT_FUNNEL_BOUNDS_GLSL
