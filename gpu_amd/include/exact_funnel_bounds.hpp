// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_EXACT_FUNNEL_BOUNDS_HPP
#define LSI4_GPU_AMD_EXACT_FUNNEL_BOUNDS_HPP

// gpu_amd/include/exact_funnel_bounds.hpp — Shared Pure-Integer Certified Euclidean L2-Norm,
// Monotonic uint32 Order Bijection, Directed Cauchy-Schwarz Lower-Bound & Survivor Filter.
//
// What this module computes:
//   Implements once for both AMD RDNA 4 (Wave32) and Instinct CDNA 3/4 (Wave64) the three GPU
//   device stages certifying argmax-exact vocabulary pruning on language-model output heads
//   using 100% pure integer arithmetic (zero floating-point instructions, zero __builtin_sqrtf):
//     1. Upward-certified token Euclidean L2 norm ||x_tok||_2 via exact 48-bit integer squares,
//        62-bit upward-rounded (ceil) dyadic summation, digit-by-digit integer ceiling square root
//        isqrt_ceil_u64, and upward-directed IEEE-754 bit encoding.
//     2. Pass-1 global maximum Cauchy-Schwarz lower bound per token using downward-directed
//        integer subtraction (score_A - ceil(row_err * ||x||_2)) reduced directly in monotonic
//        ordered uint32 space via ds_bpermute and hardware __atomic_fetch_max.
//     3. Pass-2 survivor marking retaining every vocabulary row whose upward-directed upper bound
//        (score_A + ceil(row_err * ||x||_2)) >= max_lb[tok] in monotonic uint32 order (plus any
//        non-finite score or error bound conservatively).
//
// Why its math is exact:
//   Directed upward rounding on ||x||_2 and row_err * ||x||_2 combined with directed outer-interval
//   addition/subtraction guarantees lb_int <= score_A - ||W_B[v]||_2 * ||x||_2 <= logit_true <=
//   score_A + ||W_B[v]||_2 * ||x||_2 <= ub_int strictly across all IEEE-754 octave boundaries,
//   certifying 100% argmax recall with zero floating-point rounding ambiguity.
//
// Used by:
//   - gpu_amd/rdna4/funnel/funnel_pass2_norm_mark.hpp
//   - gpu_amd/cdna/exact_funnel_and_embed.hpp
//
// Calls:
//   - Primitives in gpu_amd/include/{common_types, integer_float_bijections}.hpp.

#include "integer_float_bijections.hpp"

// Map raw IEEE-754 32-bit float bits to a monotonically ordered 32-bit unsigned integer
// (-0.0 canonicalized to +0.0 -> 0x80000000; -Inf 0xFF800000 -> 0x007FFFFF; +Inf -> 0xFF800000).
static __attribute__((always_inline)) u32 ieee_bits_to_ordered_u32_int(u32 ubits) {
    u32 clean = ((ubits & 0x7FFFFFFFu) == 0u) ? 0u : ubits;
    return ((clean & 0x80000000u) != 0u) ? (~clean) : (clean | 0x80000000u);
}

static __attribute__((always_inline)) u32 f32_to_ordered_u32(f32 val) {
    return ieee_bits_to_ordered_u32_int(f32_to_u32_bits(val));
}

static __attribute__((always_inline)) u32 ordered_u32_to_ieee_bits_int(u32 ord) {
    return ((ord & 0x80000000u) != 0u) ? (ord & 0x7FFFFFFFu) : (~ord);
}

static __attribute__((always_inline)) f32 ordered_u32_to_f32(u32 ord) {
    return u32_to_f32(ordered_u32_to_ieee_bits_int(ord));
}

// Upward-rounded (ceiling) right shift of unsigned 64-bit integer val by shift bits.
static __attribute__((always_inline)) u64 ceil_shr_u64(u64 val, u32 shift) {
    if (shift == 0u || val == 0ULL) {
        return val;
    }
    if (shift >= 64u) {
        return 1ULL;
    }
    u64 mask = (1ULL << shift) - 1ULL;
    return (val >> shift) + (((val & mask) != 0ULL) ? 1ULL : 0ULL);
}

// Merge two upward-certified unsigned dyadic accumulators (ma * 2^ea) + (mb * 2^eb) -> (m_out * 2^e_out)
// maintaining m_out < 2^62 and m_out * 2^e_out >= ma * 2^ea + mb * 2^eb unconditionally.
static __attribute__((always_inline)) void ceil_dyadic_u64_add(
    u64 ma,
    i32 ea,
    u64 mb,
    i32 eb,
    u64& m_out,
    i32& e_out
) {
    if (ma == 0ULL) {
        m_out = mb;
        e_out = eb;
        return;
    }
    if (mb == 0ULL) {
        m_out = ma;
        e_out = ea;
        return;
    }
    if (eb > ea) {
        u64 tm = ma; ma = mb; mb = tm;
        i32 te = ea; ea = eb; eb = te;
    }
    u32 msb_a = 63u - clz64_u64(ma);
    u32 headroom = (msb_a < 60u) ? (60u - msb_a) : 0u;
    u32 d = (u32)(ea - eb);
    u64 sum = 0ULL;
    if (d <= headroom) {
        sum = (ma << d) + mb;
        e_out = eb;
    } else {
        sum = (ma << headroom) + ceil_shr_u64(mb, d - headroom);
        e_out = ea - (i32)headroom;
    }
    while (sum >= (1ULL << 62u)) {
        sum = ceil_shr_u64(sum, 1u);
        e_out += 1;
    }
    m_out = sum;
}

// Exact 32-step digit-by-digit integer ceiling square root: returns smallest u64 r with r^2 >= x.
static __attribute__((always_inline)) u64 isqrt_ceil_u64(u64 x) {
    if (x == 0ULL) {
        return 0ULL;
    }
    u64 rem = x;
    u64 root = 0ULL;
    u64 bit = 1ULL << 62u;
    while (bit > rem) {
        bit >>= 2u;
    }
    while (bit != 0ULL) {
        if (rem >= root + bit) {
            rem -= root + bit;
            root = (root >> 1u) + bit;
        } else {
            root >>= 1u;
        }
        bit >>= 2u;
    }
    return (rem != 0ULL) ? (root + 1ULL) : root;
}

// Encode non-negative integer mag * 2^exp2 into an upward-rounded (toward +Inf) IEEE-754 FP32 bit pattern.
static __attribute__((always_inline)) u32 ceil_u64_exp2_to_pos_f32_bits_int(u64 mag, i32 exp2) {
    if (mag == 0ULL) {
        return 0u;
    }
    u32 msb = 63u - clz64_u64(mag);
    i32 e_biased = exp2 + (i32)msb + 127;
    if (e_biased >= 1) {
        i32 shr = (i32)msb - 23;
        u64 q = (shr <= 0) ? (mag << (u32)(-shr)) : ceil_shr_u64(mag, (u32)shr);
        if (q >= (1ULL << 24u)) {
            q >>= 1u;
            e_biased += 1;
        }
        if (e_biased >= 255) {
            return 0x7F800000u;
        }
        return ((u32)e_biased << 23u) | ((u32)q & 0x007FFFFFu);
    }
    i32 shr_sub = -149 - exp2;
    if (shr_sub <= 0) {
        return (u32)(mag << (u32)(-shr_sub)) & 0x007FFFFFu;
    }
    u64 q_sub = ceil_shr_u64(mag, (u32)shr_sub);
    if (q_sub >= (1ULL << 23u)) {
        return 0x00800000u;
    }
    return (u32)q_sub;
}

// Upward-rounded (toward +Inf) product of two non-negative IEEE-754 FP32 bit patterns a_pos, b_pos.
static __attribute__((always_inline)) u32 ieee_f32_mul_ceil_pos_bits_int(u32 a_pos, u32 b_pos) {
    u32 ma = a_pos & 0x7FFFFFFFu;
    u32 mb = b_pos & 0x7FFFFFFFu;
    if (ma > 0x7F800000u || mb > 0x7F800000u) {
        return 0x7FC00000u;
    }
    if (ma == 0x7F800000u || mb == 0x7F800000u) {
        return (ma == 0u || mb == 0u) ? 0u : 0x7F800000u;
    }
    if (ma == 0u || mb == 0u) {
        return 0u;
    }
    u32 ea_raw = ma >> 23u;
    u32 sa = (ea_raw == 0u) ? (ma & 0x007FFFFFu) : (0x00800000u | (ma & 0x007FFFFFu));
    i32 ea = (ea_raw == 0u) ? -149 : ((i32)ea_raw - 150);
    u32 eb_raw = mb >> 23u;
    u32 sb = (eb_raw == 0u) ? (mb & 0x007FFFFFu) : (0x00800000u | (mb & 0x007FFFFFu));
    i32 eb = (eb_raw == 0u) ? -149 : ((i32)eb_raw - 150);
    return ceil_u64_exp2_to_pos_f32_bits_int((u64)sa * (u64)sb, ea + eb);
}

// Next representable IEEE-754 FP32 bit pattern toward +Inf (for conservative upper bounds).
static __attribute__((always_inline)) u32 ieee_f32_next_up_bits_int(u32 bits) {
    u32 mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u || bits == 0x7F800000u) {
        return bits;
    }
    if (mag == 0u) {
        return 1u;
    }
    return ((bits & 0x80000000u) == 0u) ? (bits + 1u) : (bits - 1u);
}

// Next representable IEEE-754 FP32 bit pattern toward -Inf (for conservative lower bounds).
static __attribute__((always_inline)) u32 ieee_f32_next_down_bits_int(u32 bits) {
    return ieee_f32_next_up_bits_int(bits ^ 0x80000000u) ^ 0x80000000u;
}

#if defined(__gfx1200__) || defined(__gfx1201__)
// Upward-rounded (next_up) product of non-negative IEEE-754 FP32 row_err and x_norm bits on RDNA 4
// using 1-cycle non-contracted v_mul_f32 + ieee_f32_next_up_bits_int (0 FMA, 0 hazards).
static __attribute__((always_inline)) u32 ieee_f32_mul_ceil_pos_hw_rdna4(u32 er_raw, u32 x_norm_b) {
    u32 eb = er_raw & 0x7FFFFFFFu;
    if (eb > 0x7F800000u || x_norm_b > 0x7F800000u) return 0x7FC00000u;
    if (eb == 0u || x_norm_b == 0u) return 0u;
    if (eb == 0x7F800000u || x_norm_b == 0x7F800000u) return 0x7F800000u;
    f32 pf;
    asm("v_mul_f32 %0, %1, %2" : "=v"(pf) : "v"(u32_to_f32(eb)), "v"(u32_to_f32(x_norm_b)));
    return ieee_f32_next_up_bits_int(f32_to_u32_bits(pf));
}
#endif

template <typename OutF32PtrT>
static __attribute__((always_inline)) auto rebind_mut_f32_to_u32_ptr(OutF32PtrT p) {
    if constexpr (__is_same(OutF32PtrT, GPtr<f32>)) {
        return (GPtr<u32>)p;
    } else {
        return (u32*)p;
    }
}

// Shared 256-thread pure-integer upward-certified Euclidean L2-norm implementation
// (address-space polymorphic across CGPtr<u32>/GPtr<f32> on RDNA 4 and const u32*/f32* on CDNA).
template <u32 WAVE_SIZE, typename InPtrT, typename OutPtrT>
static __attribute__((always_inline)) void x_l2_norm_common(
    InPtrT __restrict__ x_u32,
    OutPtrT __restrict__ out_norms_f32,
    u32 N_tokens,
    u32 K,
    u32 act_dtype
) {
    constexpr u32 NUM_WAVES = 256u / WAVE_SIZE;
    u32 tok = __builtin_amdgcn_workgroup_id_x();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    if (tok >= N_tokens) return;

    u64 sq_m = 0ULL;
    i32 sq_e = 0;
    u32 nonfin = 0u;
    for (u32 k = tid; k < K; k += 256u) {
        ActDyadicElem el = unpack_act_elem_dyadic_int(x_u32, tok * K + k, act_dtype);
        nonfin |= el.nonfin;
        if (el.sig24 != 0u) {
            u64 term_m = (u64)el.sig24 * (u64)el.sig24;
            i32 term_e = 2 * (el.exp_top - 23);
            ceil_dyadic_u64_add(sq_m, sq_e, term_m, term_e, sq_m, sq_e);
        }
    }

    u32 wlane = tid & (WAVE_SIZE - 1u);
    u32 wave_id = tid / WAVE_SIZE;
    #pragma unroll
    for (u32 off = WAVE_SIZE >> 1u; off >= 1u; off >>= 1u) {
        i32 peer = (i32)((wlane ^ off) << 2u);
        u32 p_lo = (u32)__builtin_amdgcn_ds_bpermute(peer, (i32)(sq_m & 0xFFFFFFFFULL));
        u32 p_hi = (u32)__builtin_amdgcn_ds_bpermute(peer, (i32)(sq_m >> 32u));
        i32 p_e  = __builtin_amdgcn_ds_bpermute(peer, sq_e);
        u32 p_nf = (u32)__builtin_amdgcn_ds_bpermute(peer, (i32)nonfin);
        nonfin |= p_nf;
        ceil_dyadic_u64_add(sq_m, sq_e, ((u64)p_hi << 32u) | (u64)p_lo, p_e, sq_m, sq_e);
    }

    __lds u32 s_lo[NUM_WAVES];
    __lds u32 s_hi[NUM_WAVES];
    __lds i32 s_e[NUM_WAVES];
    __lds u32 s_nf[NUM_WAVES];
    if (wlane == 0u) {
        s_lo[wave_id] = (u32)(sq_m & 0xFFFFFFFFULL);
        s_hi[wave_id] = (u32)(sq_m >> 32u);
        s_e[wave_id] = sq_e;
        s_nf[wave_id] = nonfin;
    }
    _strict_barrier();

    if (tid == 0u) {
        auto out_u32 = rebind_mut_f32_to_u32_ptr(out_norms_f32);
        u64 tot_m = ((u64)s_hi[0] << 32u) | (u64)s_lo[0];
        i32 tot_e = s_e[0];
        u32 tot_nf = s_nf[0];
        #pragma unroll
        for (u32 w = 1u; w < NUM_WAVES; ++w) {
            tot_nf |= s_nf[w];
            ceil_dyadic_u64_add(tot_m, tot_e, ((u64)s_hi[w] << 32u) | (u64)s_lo[w], s_e[w], tot_m, tot_e);
        }
        if (tot_nf != 0u) {
            out_u32[tok] = 0x7F800000u;
        } else if (tot_m == 0ULL) {
            out_u32[tok] = 0u;
        } else {
            u32 lz = clz64_u64(tot_m);
            u64 m_norm = tot_m << lz;
            i32 e_norm = tot_e - (i32)lz;
            if ((e_norm & 1) != 0) {
                m_norm = (m_norm >> 1u) + (m_norm & 1ULL);
                e_norm += 1;
            }
            u64 r = isqrt_ceil_u64(m_norm);
            out_u32[tok] = ceil_u64_exp2_to_pos_f32_bits_int(r, e_norm >> 1);
        }
    }
}

// Shared 256-thread ExactFunnel Pass-1 maximum lower-bound reduction in pure ordered uint32 space.
template <u32 WAVE_SIZE>
static __attribute__((always_inline)) void exact_funnel_max_lb_common(
    const f32* __restrict__ scores_colmajor,
    const f32* __restrict__ row_err_f32,
    const f32* __restrict__ x_l2_norms,
    f32* __restrict__ max_lb_out,
    u32 M,
    u32 N
) {
    constexpr u32 NUM_WAVES = 256u / WAVE_SIZE;
    u32 col_n = __builtin_amdgcn_workgroup_id_y();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 gid = __builtin_amdgcn_workgroup_id_x() * 256u + tid;
    if (col_n >= N) {
        return;
    }

    const u32* scores_u32 = (const u32*)scores_colmajor;
    const u32* row_err_u32 = (const u32*)row_err_f32;
    const u32* norms_u32 = (const u32*)x_l2_norms;
    u32 x_norm_b = norms_u32[col_n];
    u32 best_ord = ieee_bits_to_ordered_u32_int(0xFF800000u);
    if (gid < M) {
        u32 sa_u = scores_u32[col_n * M + gid];
        u32 er_u = ieee_f32_mul_ceil_pos_bits_int(row_err_u32[gid] & 0x7FFFFFFFu, x_norm_b & 0x7FFFFFFFu);
        if ((sa_u & 0x7FFFFFFFu) < 0x7F800000u && (er_u & 0x7FFFFFFFu) < 0x7F800000u) {
            u32 diff_rne = ieee_f32_add_bits_int(sa_u, er_u ^ 0x80000000u);
            u32 lb_u = (er_u == 0u) ? sa_u : ieee_f32_next_down_bits_int(diff_rne);
            best_ord = ieee_bits_to_ordered_u32_int(lb_u);
        }
    }

    u32 wlane = tid & (WAVE_SIZE - 1u);
    u32 wave_id = tid / WAVE_SIZE;
    #pragma unroll
    for (u32 off = WAVE_SIZE >> 1u; off >= 1u; off >>= 1u) {
        u32 peer = (u32)__builtin_amdgcn_ds_bpermute((i32)((wlane ^ off) << 2u), (i32)best_ord);
        best_ord = (peer > best_ord) ? peer : best_ord;
    }

    __lds u32 s_max[NUM_WAVES];
    if (wlane == 0u) s_max[wave_id] = best_ord;
    _strict_barrier();
    if (tid == 0u) {
        u32 wg_best = s_max[0];
        #pragma unroll
        for (u32 w = 1u; w < NUM_WAVES; ++w) {
            if (s_max[w] > wg_best) wg_best = s_max[w];
        }
        __atomic_fetch_max((u32*)&max_lb_out[col_n], wg_best, __ATOMIC_RELAXED);
    }
}

// Shared 256-thread ExactFunnel Pass-2 survivor marking in pure ordered uint32 space.
static __attribute__((always_inline)) void exact_funnel_mark_surv_common(
    const f32* __restrict__ scores_colmajor,
    const f32* __restrict__ row_err_f32,
    const f32* __restrict__ x_l2_norms,
    const f32* __restrict__ max_lb_in,
    u32* __restrict__ surv_indices,
    u32* __restrict__ n_surv_out,
    u32 M,
    u32 N,
    u32 max_surv_cap
) {
    u32 col_n = __builtin_amdgcn_workgroup_id_y();
    u32 row_m = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (col_n >= N || row_m >= M) {
        return;
    }

    const u32* scores_u32 = (const u32*)scores_colmajor;
    const u32* row_err_u32 = (const u32*)row_err_f32;
    const u32* norms_u32 = (const u32*)x_l2_norms;
    u32 ord_lb = ((const u32*)max_lb_in)[col_n];
    u32 x_norm_b = norms_u32[col_n];
    u32 sa_u = scores_u32[col_n * M + row_m];
    u32 er_u = ieee_f32_mul_ceil_pos_bits_int(row_err_u32[row_m] & 0x7FFFFFFFu, x_norm_b & 0x7FFFFFFFu);
    bool nonfinite = ((sa_u & 0x7FFFFFFFu) >= 0x7F800000u) || ((er_u & 0x7FFFFFFFu) >= 0x7F800000u);
    bool keep = nonfinite;
    if (!keep) {
        u32 sum_rne = ieee_f32_add_bits_int(sa_u, er_u);
        u32 ub_u = (er_u == 0u) ? sa_u : ieee_f32_next_up_bits_int(sum_rne);
        keep = (ieee_bits_to_ordered_u32_int(ub_u) >= ord_lb);
    }
    if (keep) {
        u32 slot = __atomic_fetch_add(&n_surv_out[col_n], 1u, __ATOMIC_RELAXED);
        if (slot < max_surv_cap) {
            surv_indices[col_n * max_surv_cap + slot] = row_m;
        }
    }
}

#endif // LSI4_GPU_AMD_EXACT_FUNNEL_BOUNDS_HPP
