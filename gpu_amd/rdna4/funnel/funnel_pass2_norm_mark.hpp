// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/funnel/funnel_pass2_norm_mark.hpp — Stage 3B (RDNA 4 Wave32): Certified L2 Norm,
// Cauchy-Schwarz Lower-Bound Maximum & Vocabulary Survivor Marking Kernels (lsi4_x_l2_norm_f32,
// lsi4_exact_funnel_max_lb_f32, lsi4_exact_funnel_mark_surv_f32,
// lsi4_exact_funnel_norm_max_mark_n1_f32, lsi4_exact_funnel_mark_surv_n1_f32).
//
// What this module computes:
//   Computes upward-certified Euclidean L2 norms ||x_tok||_2, reduces global maximum Cauchy-Schwarz
//   lower bounds max_lb[tok], and marks surviving vocabulary rows whose upper bound meets or exceeds
//   max_lb[tok]. For single-token (N = 1) decode, partitions M vocabulary rows across G =
//   min(ceil(M / 1024), 64) workgroups using a HIP-Graph-safe self-resetting atomic arrival counter
//   (0 hipMemsetAsync) followed by pure-integer Wave32 ballot survivor compaction.
//
// Why its math is exact:
//   Upward-directed rounding on ||x||_2 and row_err[v] * ||x||_2 combined with outer-interval
//   1-ULP bounds guarantees lb <= score_A - ||W_B[v]||_2 * ||x||_2 <= logit_true <=
//   score_A + ||W_B[v]||_2 * ||x||_2 <= ub, certifying 100% argmax recall with zero false pruning.
//   The ACQ_REL arrival counter fires exclusively on the G-th arriving workgroup (done == G) and
//   resets both wg_done_counter[0] and n_surv_out[0] to 0 before launch completion.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/funnel_executor.rs.
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp and
//     gpu_amd/include/exact_funnel_bounds.hpp.

#include "../common/ieee754_chunk_epilogue.hpp"
#include "../../include/exact_funnel_bounds.hpp"

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_x_l2_norm_f32.
// Calls: x_l2_norm_common<32u>.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_x_l2_norm_f32(
    CGPtr<u32> __restrict__ x_u32,
    GPtr<f32> __restrict__ out_norms_f32,
    u32 N_tokens,
    u32 K,
    u32 act_dtype
) {
    x_l2_norm_common<32u>(x_u32, out_norms_f32, N_tokens, K, __builtin_amdgcn_readfirstlane(act_dtype));
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_exact_funnel_max_lb_f32.
// Calls: ieee_f32_mul_ceil_pos_hw_rdna4, ieee_f32_next_down_bits_int, wave32_max16_u32_zero_ds_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_exact_funnel_max_lb_f32(
    CGPtr<f32> __restrict__ scores_colmajor,
    CGPtr<f32> __restrict__ row_err_f32,
    CGPtr<f32> __restrict__ x_l2_norms,
    GPtr<f32> __restrict__ max_lb_out,
    u32 M,
    u32 N
) {
    u32 col_n = __builtin_amdgcn_workgroup_id_y();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 gid = __builtin_amdgcn_workgroup_id_x() * 256u + tid;
    if (col_n >= N) return;

    CGPtr<u32> scores_u32 = (CGPtr<u32>)scores_colmajor;
    CGPtr<u32> row_err_u32 = (CGPtr<u32>)row_err_f32;
    CGPtr<u32> norms_u32 = (CGPtr<u32>)x_l2_norms;
    u32 x_norm_b = __builtin_amdgcn_readfirstlane(norms_u32[col_n]) & 0x7FFFFFFFu;
    u32 best_ord = ieee_bits_to_ordered_u32_int(0xFF800000u);
    if (gid < M) {
        u32 sa_u = scores_u32[col_n * M + gid];
        u32 er_u = ieee_f32_mul_ceil_pos_hw_rdna4(row_err_u32[gid], x_norm_b);
        if ((sa_u & 0x7FFFFFFFu) < 0x7F800000u && (er_u & 0x7FFFFFFFu) < 0x7F800000u) {
            f32 df;
            asm("v_sub_f32 %0, %1, %2" : "=v"(df) : "v"(u32_to_f32(sa_u)), "v"(u32_to_f32(er_u)));
            u32 lb_u = (er_u == 0u) ? sa_u : ieee_f32_next_down_bits_int(f32_to_u32_bits(df));
            best_ord = ieee_bits_to_ordered_u32_int(lb_u);
        }
    }

    u32 wlane = tid & 31u;
    u32 wave_id = tid >> 5u;
    u32 p16 = __builtin_amdgcn_permlanex16(best_ord, best_ord, 0x76543210u, 0xFEDCBA98u, false, true);
    best_ord = __builtin_elementwise_max(best_ord, p16);
    best_ord = wave32_max16_u32_zero_ds_rdna4(best_ord);

    __lds u32 s_max[8];
    if (wlane == 0u) s_max[wave_id] = best_ord;
    _strict_barrier();
    if (tid == 0u) {
        u32 wg_best = s_max[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_max[w] > wg_best) wg_best = s_max[w];
        }
        __atomic_fetch_max((GPtr<u32>)&max_lb_out[col_n], wg_best, __ATOMIC_RELAXED);
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_exact_funnel_mark_surv_f32.
// Calls: ieee_f32_mul_ceil_pos_hw_rdna4, ieee_f32_next_up_bits_int, ieee_bits_to_ordered_u32_int.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_exact_funnel_mark_surv_f32(
    CGPtr<f32> __restrict__ scores_colmajor,
    CGPtr<f32> __restrict__ row_err_f32,
    CGPtr<f32> __restrict__ x_l2_norms,
    CGPtr<f32> __restrict__ max_lb_in,
    GPtr<u32> __restrict__ surv_indices,
    GPtr<u32> __restrict__ n_surv_out,
    u32 M,
    u32 N,
    u32 max_surv_cap
) {
    u32 col_n = __builtin_amdgcn_workgroup_id_y();
    u32 row_m = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (col_n >= N || row_m >= M) return;

    CGPtr<u32> scores_u32 = (CGPtr<u32>)scores_colmajor;
    CGPtr<u32> row_err_u32 = (CGPtr<u32>)row_err_f32;
    CGPtr<u32> norms_u32 = (CGPtr<u32>)x_l2_norms;
    u32 ord_lb = __builtin_amdgcn_readfirstlane(((CGPtr<u32>)max_lb_in)[col_n]);
    u32 x_norm_b = __builtin_amdgcn_readfirstlane(norms_u32[col_n]) & 0x7FFFFFFFu;
    u32 sa_u = scores_u32[col_n * M + row_m];
    u32 er_u = ieee_f32_mul_ceil_pos_hw_rdna4(row_err_u32[row_m], x_norm_b);
    bool nonfinite = ((sa_u & 0x7FFFFFFFu) >= 0x7F800000u) || ((er_u & 0x7FFFFFFFu) >= 0x7F800000u);
    bool keep = nonfinite;
    if (!keep) {
        f32 sf;
        asm("v_add_f32 %0, %1, %2" : "=v"(sf) : "v"(u32_to_f32(sa_u)), "v"(u32_to_f32(er_u)));
        u32 ub_u = (er_u == 0u) ? sa_u : ieee_f32_next_up_bits_int(f32_to_u32_bits(sf));
        keep = (ieee_bits_to_ordered_u32_int(ub_u) >= ord_lb);
    }
    if (keep) {
        u32 slot = __atomic_fetch_add(&n_surv_out[col_n], 1u, __ATOMIC_RELAXED);
        if (slot < max_surv_cap) {
            surv_indices[col_n * max_surv_cap + slot] = row_m;
        }
    }
}

union __attribute__((aligned(16))) Rdna4FunnelNormMaxMarkN1Lds {
    i32 s_q24[8][68];
    struct {
        u32 s_lo[8];
        u32 s_hi[8];
        i32 s_e[8];
        u32 s_nf[8];
        u32 s_max[8];
        u32 s_norm_b;
    } red;
};

// Multi-WG N == 1 ExactFunnel Pass-2A: upward-certified ||x||_2, optional Rdna4ActTile slicing,
// u32x4 global_load_b128 Cauchy-Schwarz lower-bound scan, and HIP-Graph-safe self-resetting
// atomic arrival counter (done == G with ACQ_REL, 0 hipMemsetAsync) writing out_x_norm[0],
// out_max_lb[0], n_surv_out[0] = 0, and resetting wg_done_counter[0] = 0.
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_exact_funnel_norm_max_mark_n1_f32.
// Calls: unpack_act_elem_dyadic_g_rdna4, pack_act_tile_record_iu8_g_rdna4, wave32_max16_u32_zero_ds_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_exact_funnel_norm_max_mark_n1_f32(
    CGPtr<u32> __restrict__ x_raw_u32,
    CGPtr<f32> __restrict__ scores_a,
    CGPtr<f32> __restrict__ row_err_f32,
    GPtr<u32>  __restrict__ act_nat_tiles_out,
    GPtr<f32>  __restrict__ out_x_norm,
    GPtr<f32>  __restrict__ out_max_lb,
    GPtr<u32>  __restrict__ n_surv_out,
    GPtr<u32>  __restrict__ wg_partials,
    GPtr<u32>  __restrict__ wg_done_counter,
    u32 M,
    u32 K,
    u32 act_cfg
) {
    __lds Rdna4FunnelNormMaxMarkN1Lds lds;
    const u32 __attribute__((address_space(4))) * dp =
        (const u32 __attribute__((address_space(4))) *)__builtin_amdgcn_dispatch_ptr();
    u32 grid_x = __builtin_amdgcn_readfirstlane(dp[3] >> 8u);
    if (grid_x == 0u) grid_x = 1u;
    u32 wg_x = __builtin_amdgcn_workgroup_id_x();
    if (wg_x >= grid_x) return;

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wlane = tid & 31u;
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 act_dtype = __builtin_amdgcn_readfirstlane(act_cfg & 0xFFu);

    // Prefetch single-pass scores_a and row_err_f32 before computing ||x||_2 when M <= grid_x * 1024
    // (hides L3/GDDR6 score + envelope latency underneath the 3-barrier ||x||_2 norm reduction).
    using u32x4_g = u32 __attribute__((ext_vector_type(4)));
    CGPtr<u32> scores_u32 = (CGPtr<u32>)scores_a;
    CGPtr<u32> row_err_u32 = (CGPtr<u32>)row_err_f32;
    CGPtr<u32x4_g> scores_v4 = (CGPtr<u32x4_g>)scores_u32;
    CGPtr<u32x4_g> row_err_v4 = (CGPtr<u32x4_g>)row_err_u32;
    u32 tid_u8 = __builtin_amdgcn_workitem_id_x();
    u32 m_vec4 = __builtin_amdgcn_readfirstlane(M >> 2u);
    u32 stride_v4 = grid_x * 256u;
    u32 vid0 = wg_x * 256u + tid_u8;
    bool pf_one_pass = (scores_u32 != nullptr) && (row_err_u32 != nullptr) && (m_vec4 <= stride_v4);
    u32x4_g sa4_pf = (pf_one_pass && vid0 < m_vec4) ? scores_v4[vid0] : (u32x4_g){0u, 0u, 0u, 0u};
    u32x4_g er4_pf = (pf_one_pass && vid0 < m_vec4) ? row_err_v4[vid0] : (u32x4_g){0u, 0u, 0u, 0u};
    bool promote_bfp24 = ((act_cfg >> 8u) & 1u) != 0u;
    bool direct_exact_i8 = (act_dtype == LSI4_GPU_DTYPE_I8 || act_dtype == LSI4_GPU_DTYPE_NVFP4
        || act_dtype == LSI4_GPU_DTYPE_I4_PACKED || act_dtype == LSI4_GPU_DTYPE_U4_PACKED);
    u32 prec_tier = direct_exact_i8 ? LSI4_GPU_PREC_W8A8_I32_I64
        : ((promote_bfp24 || act_dtype == LSI4_GPU_DTYPE_F32 || act_dtype == LSI4_GPU_DTYPE_F16 || act_dtype == LSI4_GPU_DTYPE_BF16)
            ? LSI4_GPU_PREC_BFP24_STICKY_I128 : LSI4_GPU_PREC_BFP16_STICKY_I64);
    i32 direct_exp8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;
    i32 base_qmin = min_subnormal_quantum_exp_for_dtype(act_dtype);

    u64 sq_m = 0ULL;
    i32 sq_e = 0;
    u32 nonfin = 0u;
    u32 num_b64 = (K + 63u) >> 6u;
    #pragma clang loop unroll(disable)
    for (u32 blk64 = wave_id; blk64 < num_b64; blk64 += 8u) {
        u32 k0 = blk64 * 64u + wlane;
        u32 k1 = k0 + 32u;
        ActDyadicElem el0 = (x_raw_u32 != nullptr && k0 < K) ? unpack_act_elem_dyadic_g_rdna4(x_raw_u32, k0, act_dtype) : act_dyadic_zero();
        ActDyadicElem el1 = (x_raw_u32 != nullptr && k1 < K) ? unpack_act_elem_dyadic_g_rdna4(x_raw_u32, k1, act_dtype) : act_dyadic_zero();
        nonfin |= (el0.nonfin | el1.nonfin);
        if (el0.sig24 != 0u) {
            ceil_dyadic_u64_add(sq_m, sq_e, (u64)el0.sig24 * (u64)el0.sig24, 2 * (el0.exp_top - 23), sq_m, sq_e);
        }
        if (el1.sig24 != 0u) {
            ceil_dyadic_u64_add(sq_m, sq_e, (u64)el1.sig24 * (u64)el1.sig24, 2 * (el1.exp_top - 23), sq_m, sq_e);
        }
        if (act_nat_tiles_out != nullptr && ((blk64 >> 3u) % grid_x) == wg_x) {
            i32 di0 = (direct_exact_i8 && k0 < K) ? unpack_discrete_act_i8_g_rdna4(x_raw_u32, k0, act_dtype) : 0;
            i32 di1 = (direct_exact_i8 && k1 < K) ? unpack_discrete_act_i8_g_rdna4(x_raw_u32, k1, act_dtype) : 0;
            pack_act_tile_record_iu8_g_rdna4(
                ptr_add_g_u32_masked_mut(act_nat_tiles_out, blk64 * ACT_TILE_U32_STRIDE),
                rdna4_slice_lane_from_dyadic(el0, di0),
                rdna4_slice_lane_from_dyadic(el1, di1),
                wlane, 1u, prec_tier, direct_exact_i8, direct_exp8, base_qmin, true, lds.s_q24[wave_id]);
            _wave32_lds_fence();
        }
    }

    #pragma unroll
    for (u32 off = 16u; off >= 1u; off >>= 1u) {
        i32 peer = (i32)((wlane ^ off) << 2u);
        u32 p_lo = (u32)__builtin_amdgcn_ds_bpermute(peer, (i32)(sq_m & 0xFFFFFFFFULL));
        u32 p_hi = (u32)__builtin_amdgcn_ds_bpermute(peer, (i32)(sq_m >> 32u));
        i32 p_e  = __builtin_amdgcn_ds_bpermute(peer, sq_e);
        u32 p_nf = (u32)__builtin_amdgcn_ds_bpermute(peer, (i32)nonfin);
        nonfin |= p_nf;
        ceil_dyadic_u64_add(sq_m, sq_e, ((u64)p_hi << 32u) | (u64)p_lo, p_e, sq_m, sq_e);
    }

    _strict_barrier();
    if (wlane == 0u) {
        lds.red.s_lo[wave_id] = (u32)(sq_m & 0xFFFFFFFFULL);
        lds.red.s_hi[wave_id] = (u32)(sq_m >> 32u);
        lds.red.s_e[wave_id]  = sq_e;
        lds.red.s_nf[wave_id] = nonfin;
    }
    _strict_barrier();

    if (tid == 0u) {
        u64 tot_m = ((u64)lds.red.s_hi[0] << 32u) | (u64)lds.red.s_lo[0];
        i32 tot_e = lds.red.s_e[0];
        u32 tot_nf = lds.red.s_nf[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            tot_nf |= lds.red.s_nf[w];
            ceil_dyadic_u64_add(tot_m, tot_e, ((u64)lds.red.s_hi[w] << 32u) | (u64)lds.red.s_lo[w], lds.red.s_e[w], tot_m, tot_e);
        }
        u32 norm_bits = 0u;
        if (tot_nf != 0u) {
            norm_bits = 0x7F800000u;
        } else if (tot_m != 0ULL) {
            u32 lz = clz64_u64(tot_m);
            u64 m_norm = tot_m << lz;
            i32 e_norm = tot_e - (i32)lz;
            if ((e_norm & 1) != 0) {
                m_norm = (m_norm >> 1u) + (m_norm & 1ULL);
                e_norm += 1;
            }
            u64 r = isqrt_ceil_u64(m_norm);
            norm_bits = ceil_u64_exp2_to_pos_f32_bits_int(r, e_norm >> 1);
        }
        lds.red.s_norm_b = norm_bits;
    }
    _strict_barrier();

    u32 x_norm_b = __builtin_amdgcn_readfirstlane(lds.red.s_norm_b) & 0x7FFFFFFFu;
    auto mul_ceil_pos_hw = [&](u32 er_raw) __attribute__((always_inline)) -> u32 {
        return ieee_f32_mul_ceil_pos_hw_rdna4(er_raw, x_norm_b);
    };

    u32 best_ord = ieee_bits_to_ordered_u32_int(0xFF800000u);
    if (scores_u32 != nullptr && row_err_u32 != nullptr && M > 0u) {
        if (pf_one_pass) {
            if (vid0 < m_vec4) {
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 sa_u = sa4_pf[c];
                    u32 er_u = mul_ceil_pos_hw(er4_pf[c]);
                    if ((sa_u & 0x7FFFFFFFu) < 0x7F800000u && (er_u & 0x7FFFFFFFu) < 0x7F800000u) {
                        f32 df;
                        asm("v_sub_f32 %0, %1, %2" : "=v"(df) : "v"(u32_to_f32(sa_u)), "v"(u32_to_f32(er_u)));
                        u32 lb_u = (er_u == 0u) ? sa_u : ieee_f32_next_down_bits_int(f32_to_u32_bits(df));
                        u32 ord = ieee_bits_to_ordered_u32_int(lb_u);
                        best_ord = __builtin_elementwise_max(best_ord, ord);
                    }
                }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (u32 vid = vid0; vid < m_vec4; vid += stride_v4) {
                u32x4_g sa4 = scores_v4[vid];
                u32x4_g er4 = row_err_v4[vid];
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 sa_u = sa4[c];
                    u32 er_u = mul_ceil_pos_hw(er4[c]);
                    if ((sa_u & 0x7FFFFFFFu) < 0x7F800000u && (er_u & 0x7FFFFFFFu) < 0x7F800000u) {
                        f32 df;
                        asm("v_sub_f32 %0, %1, %2" : "=v"(df) : "v"(u32_to_f32(sa_u)), "v"(u32_to_f32(er_u)));
                        u32 lb_u = (er_u == 0u) ? sa_u : ieee_f32_next_down_bits_int(f32_to_u32_bits(df));
                        u32 ord = ieee_bits_to_ordered_u32_int(lb_u);
                        best_ord = __builtin_elementwise_max(best_ord, ord);
                    }
                }
            }
        }
        u32 tail_gid = (m_vec4 << 2u) + tid_u8;
        if (wg_x == 0u && tail_gid < M) {
            u32 sa_u = scores_u32[tail_gid];
            u32 er_u = mul_ceil_pos_hw(row_err_u32[tail_gid]);
            if ((sa_u & 0x7FFFFFFFu) < 0x7F800000u && (er_u & 0x7FFFFFFFu) < 0x7F800000u) {
                f32 df;
                asm("v_sub_f32 %0, %1, %2" : "=v"(df) : "v"(u32_to_f32(sa_u)), "v"(u32_to_f32(er_u)));
                u32 lb_u = (er_u == 0u) ? sa_u : ieee_f32_next_down_bits_int(f32_to_u32_bits(df));
                u32 ord = ieee_bits_to_ordered_u32_int(lb_u);
                best_ord = __builtin_elementwise_max(best_ord, ord);
            }
        }
    }

    u32 p16 = __builtin_amdgcn_permlanex16(best_ord, best_ord, 0x76543210u, 0xFEDCBA98u, false, true);
    best_ord = __builtin_elementwise_max(best_ord, p16);
    best_ord = wave32_max16_u32_zero_ds_rdna4(best_ord);
    if (wlane == 0u) lds.red.s_max[wave_id] = best_ord;
    _strict_barrier();

    if (tid == 0u) {
        u32 wg_best = lds.red.s_max[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            if (lds.red.s_max[w] > wg_best) wg_best = lds.red.s_max[w];
        }
        u32 norm_bits = lds.red.s_norm_b;
        if (grid_x <= 1u) {
            if (out_x_norm != nullptr) {
                __scoped_atomic_store_n((GPtr<u32>)out_x_norm, norm_bits, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            if (out_max_lb != nullptr) {
                __scoped_atomic_store_n((GPtr<u32>)out_max_lb, wg_best, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            if (n_surv_out != nullptr) {
                __scoped_atomic_store_n(&n_surv_out[0], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        } else {
            __scoped_atomic_store_n(&wg_partials[wg_x], wg_best, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u32 prev = __scoped_atomic_fetch_add(&wg_done_counter[0], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (prev + 1u == grid_x) {
                u32 global_best = wg_best;
                #pragma clang loop unroll(disable)
                for (u32 w = 0u; w < grid_x; ++w) {
                    u32 pw = __scoped_atomic_load_n(&wg_partials[w], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    if (pw > global_best) global_best = pw;
                }
                if (out_x_norm != nullptr) {
                    __scoped_atomic_store_n((GPtr<u32>)out_x_norm, norm_bits, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                if (out_max_lb != nullptr) {
                    __scoped_atomic_store_n((GPtr<u32>)out_max_lb, global_best, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                if (n_surv_out != nullptr) {
                    __scoped_atomic_store_n(&n_surv_out[0], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                __scoped_atomic_store_n(&wg_done_counter[0], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
}

// Multi-WG N == 1 ExactFunnel Pass-2B: 100% pure-integer (0 float VALU ops) vocabulary survivor
// compaction reading out_x_norm[0] + out_max_lb[0], loading u32x4 per thread, and compacting
// surviving row indices via __builtin_amdgcn_ballot_w32 with 1 atomic fetch-add per Wave32.
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_exact_funnel_mark_surv_n1_f32.
// Calls: ieee_f32_mul_ceil_pos_bits_int, ieee_f32_add_bits_int, ieee_f32_next_up_bits_int, ieee_bits_to_ordered_u32_int.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_exact_funnel_mark_surv_n1_f32(
    CGPtr<f32> __restrict__ scores_a,
    CGPtr<f32> __restrict__ row_err_f32,
    CGPtr<f32> __restrict__ in_x_norm,
    CGPtr<f32> __restrict__ in_max_lb,
    GPtr<u32>  __restrict__ surv_indices,
    GPtr<u32>  __restrict__ n_surv_out,
    u32 M,
    u32 max_surv_cap
) {
    if (M == 0u || scores_a == nullptr || row_err_f32 == nullptr
        || in_x_norm == nullptr || in_max_lb == nullptr || n_surv_out == nullptr) {
        return;
    }
    const u32 __attribute__((address_space(4))) * dp =
        (const u32 __attribute__((address_space(4))) *)__builtin_amdgcn_dispatch_ptr();
    u32 grid_x = __builtin_amdgcn_readfirstlane(dp[3] >> 8u);
    if (grid_x == 0u) grid_x = 1u;
    u32 wg_x = __builtin_amdgcn_workgroup_id_x();
    if (wg_x >= grid_x) return;

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wlane = tid & 31u;
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 x_norm_b = __builtin_amdgcn_readfirstlane(((CGPtr<u32>)in_x_norm)[0]) & 0x7FFFFFFFu;
    u32 ord_lb   = __builtin_amdgcn_readfirstlane(((CGPtr<u32>)in_max_lb)[0]);

    auto keep_row_int = [&](u32 sa_u, u32 er_raw) __attribute__((always_inline)) -> bool {
        u32 er_u = ieee_f32_mul_ceil_pos_bits_int(er_raw & 0x7FFFFFFFu, x_norm_b);
        if ((sa_u & 0x7FFFFFFFu) >= 0x7F800000u || (er_u & 0x7FFFFFFFu) >= 0x7F800000u) {
            return true;
        }
        u32 sum_rne = ieee_f32_add_bits_int(sa_u, er_u);
        u32 ub_u = (er_u == 0u) ? sa_u : ieee_f32_next_up_bits_int(sum_rne);
        return ieee_bits_to_ordered_u32_int(ub_u) >= ord_lb;
    };

    using u32x4_g = u32 __attribute__((ext_vector_type(4)));
    CGPtr<u32> scores_u32 = (CGPtr<u32>)scores_a;
    CGPtr<u32> row_err_u32 = (CGPtr<u32>)row_err_f32;
    CGPtr<u32x4_g> scores_v4 = (CGPtr<u32x4_g>)scores_u32;
    CGPtr<u32x4_g> row_err_v4 = (CGPtr<u32x4_g>)row_err_u32;
    u32 m_vec4 = __builtin_amdgcn_readfirstlane(M >> 2u);
    u32 low_mask = (wlane == 0u) ? 0u : ((1u << wlane) - 1u);

    #pragma clang loop unroll(disable)
    for (u32 w_base = wg_x * 256u + wave_id * 32u; w_base < m_vec4; w_base += grid_x * 256u) {
        u32 vid = w_base + wlane;
        bool valid = (vid < m_vec4);
        u32x4_g sa4 = valid ? scores_v4[vid] : (u32x4_g){0u, 0u, 0u, 0u};
        u32x4_g er4 = valid ? row_err_v4[vid] : (u32x4_g){0u, 0u, 0u, 0u};
        bool k0 = valid && keep_row_int(sa4[0], er4[0]);
        bool k1 = valid && keep_row_int(sa4[1], er4[1]);
        bool k2 = valid && keep_row_int(sa4[2], er4[2]);
        bool k3 = valid && keep_row_int(sa4[3], er4[3]);

        u32 m0 = __builtin_amdgcn_ballot_w32(k0);
        u32 m1 = __builtin_amdgcn_ballot_w32(k1);
        u32 m2 = __builtin_amdgcn_ballot_w32(k2);
        u32 m3 = __builtin_amdgcn_ballot_w32(k3);
        if ((m0 | m1 | m2 | m3) == 0u) continue;

        u32 c0 = (u32)__builtin_popcount(m0);
        u32 c1 = (u32)__builtin_popcount(m1);
        u32 c2 = (u32)__builtin_popcount(m2);
        u32 c3 = (u32)__builtin_popcount(m3);
        u32 wave_base = 0u;
        if (wlane == 0u) {
            wave_base = __atomic_fetch_add(&n_surv_out[0], c0 + c1 + c2 + c3, __ATOMIC_RELAXED);
        }
        wave_base = __builtin_amdgcn_readfirstlane(wave_base);

        u32 base_m = vid << 2u;
        if (k0) {
            u32 dst = wave_base + (u32)__builtin_popcount(m0 & low_mask);
            if (dst < max_surv_cap && surv_indices != nullptr) surv_indices[dst] = base_m + 0u;
        }
        if (k1) {
            u32 dst = wave_base + c0 + (u32)__builtin_popcount(m1 & low_mask);
            if (dst < max_surv_cap && surv_indices != nullptr) surv_indices[dst] = base_m + 1u;
        }
        if (k2) {
            u32 dst = wave_base + c0 + c1 + (u32)__builtin_popcount(m2 & low_mask);
            if (dst < max_surv_cap && surv_indices != nullptr) surv_indices[dst] = base_m + 2u;
        }
        if (k3) {
            u32 dst = wave_base + c0 + c1 + c2 + (u32)__builtin_popcount(m3 & low_mask);
            if (dst < max_surv_cap && surv_indices != nullptr) surv_indices[dst] = base_m + 3u;
        }
    }

    u32 tail_base = m_vec4 << 2u;
    if (wg_x == 0u && wave_id == 0u && tail_base < M) {
        u32 row_m = tail_base + wlane;
        bool k_tail = (row_m < M) && keep_row_int(scores_u32[row_m], row_err_u32[row_m]);
        u32 m_tail = __builtin_amdgcn_ballot_w32(k_tail);
        if (m_tail != 0u) {
            u32 wave_base = 0u;
            if (wlane == 0u) {
                wave_base = __atomic_fetch_add(&n_surv_out[0], (u32)__builtin_popcount(m_tail), __ATOMIC_RELAXED);
            }
            wave_base = __builtin_amdgcn_readfirstlane(wave_base);
            if (k_tail) {
                u32 dst = wave_base + (u32)__builtin_popcount(m_tail & low_mask);
                if (dst < max_surv_cap && surv_indices != nullptr) surv_indices[dst] = row_m;
            }
        }
    }
}
