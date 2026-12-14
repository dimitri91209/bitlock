// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/funnel/funnel_pass3_exact.hpp — Stage 3D (RDNA 4 Wave32): ExactFunnel Pass-3
// Survivor Replay Kernels — Coalesced N = 1 K-Parallel Pure-Integer Replay & N > 1 Packed 16-Row
// Matrix-Core Kernels (lsi4_rdna4_funnel_pass3_mc, lsi4_rdna4_funnel_pass3_fp32_mc,
// lsi4_rdna4_funnel_int8_pass3_mc, lsi4_rdna4_funnel_int8_pass3_fp32_mc,
// lsi4_rdna4_funnel_int8_pass3_n1_mc, lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc).
//
// What this module computes:
//   Replays exact Plane-A + Plane-B full-precision BF16, FP16, FP8, and FP32 weights strictly over
//   the surviving vocabulary rows marked in Pass-2 (or dense fallback on cap overflow):
//     1. Dedicated single-token (N = 1) 8-Wave K-parallel pure-integer compact LPB7 kernels
//        (lsi4_rdna4_funnel_int8_pass3_n1_mc and lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc) where one
//        256-thread workgroup evaluates one surviving row via coalesced Plane-B burst reads into LDS,
//        5-step Wave32 DPP/permlanex16 bit-offset scans, and direct (i64)p_w * (i64)p_x products.
//     2. Multi-token (N > 1) and indexed-block 16-row Wave32 integer Matrix-Core WMMA kernels
//        accumulating into StickyAccI64 (non-FP32) or StickySuperAccI128 (FP32).
//
// Why its math is exact:
//   Every surviving vocabulary row reconstructs its exact full-mantissa IEEE-754 weight bits from
//   Plane-A + compact row-indexed LPB7 Plane-B bitstreams, accumulates all K columns without
//   intermediate rounding inside StickyAccI64 / StickySuperAccI128 (|p_w * p_x| < 2^48 < 2^62),
//   and performs one ties-to-even conversion to y_out_u32.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/funnel_executor.rs.
//
// Calls:
//   - Shared ExactFunnel and RDNA 4 primitives in gpu_amd/rdna4/funnel/funnel_pass1_vdot_wmma.hpp.

#include "../common/fp32_u128_epilogue.hpp"
#include "funnel_pass1_vdot_wmma.hpp"

template <bool USE_U128, bool IS_SUBFMT7_FAM>
static __attribute__((always_inline)) void run_rdna4_funnel_pass3_mc(
    __attribute__((address_space(3))) Rdna4FunnelMcLds<USE_U128>& lds,
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_per_col,
    CGPtr<u32> __restrict__ act_nat_tiles_u32,
    CGPtr<u32> __restrict__ act_h64_tiles_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 id16 = lane & 15u, half = lane >> 4u;
    u32 wg_x = __builtin_amdgcn_workgroup_id_x(), wg_y = __builtin_amdgcn_workgroup_id_y();

    bool surv_mode = (surv_indices != nullptr);
    u32 row_ld = 0u, tok_n = 0u;
    bool row_valid = false, tok_valid = false, dense_pair_ok = false;

    if (surv_mode) {
        if (wg_x >= N) return;
        u32 surv_cap = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
        u32 ns = __builtin_amdgcn_readfirstlane(n_surv_per_col[wg_x]);
        bool overflow_dense = (ns > surv_cap);
        u32 eff_cnt = overflow_dense ? M : ns;
        if (wg_y * 16u >= eff_cnt) return;
        u32 slot = wg_y * 16u + id16;
        if (overflow_dense) {
            row_ld = slot; row_valid = (row_ld < M);
        } else if (slot < ns) {
            u32 r_idx = surv_indices[wg_x * surv_cap + slot];
            if ((call_flags & LSI4_FUNNEL_CALL_FILTER_ROW_RANGE) != 0u) {
                if (r_idx >= row_offset && r_idx < row_offset + M) { row_ld = r_idx - row_offset; row_valid = true; }
            } else if (r_idx < M) {
                row_ld = r_idx; row_valid = true;
            }
        }
        if (__builtin_amdgcn_ballot_w32(row_valid) == 0u) return;
        tok_n = wg_x; tok_valid = (id16 == 0u);
    } else {
        if (wg_y * 16u >= M) return;
        row_ld = wg_y * 16u + id16; row_valid = (row_ld < M);
        tok_n = wg_x * 16u + id16; tok_valid = (tok_n < N);
        dense_pair_ok = true;
    }

    u32 planes_len = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN]);
    if (planes_len == 0u) return;
    u32 max_words = (planes_len + 3u) >> 2u;
    CGPtr<u32> mc_plan_u32 = IS_SUBFMT7_FAM ? load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO) : nullptr;
    u32 static_flags = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    bool has_plane_b = (static_flags & 1u) != 0u;
    u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = ((static_flags & 2u) != 0u)
        && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    bool inc_b = (call_flags & LSI4_FUNNEL_CALL_INCLUDE_PLANE_B) != 0u;
    bool acc_mode = (call_flags & LSI4_MC_CALL_ACCUMULATE) != 0u;

    CGPtr<u32> tile_dir_u32 = (IS_SUBFMT7_FAM && mc_plan_u32 != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO) : nullptr;
    CGPtr<u32> blk_dir_a_u32 = load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO);
    CGPtr<u32> blk_dir_b_u32 = (inc_b && has_plane_b) ? load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO) : nullptr;
    CGPtr<u32> row_sc_u32 = per_row_comp_only ? load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_SCALE_PTR_LO) : nullptr;
    u32 row_sc_dt = per_row_comp_only ? (comp_cfg0 & 0xFFu) : 0u;

    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 native_dtype = dt_pk & 0xFFu;
    u32 out_dtype = (dt_pk >> 16u) & 0xFFu;
    u32 bias_dtype = (dt_pk >> 24u) & 0xFFu;
    u32 E_bits = 8u, P_bits = 7u;
    float_dtype_exp_mant_bits(native_dtype, E_bits, P_bits);

    u32 num_b64 = (K + 63u) >> 6u;
    u32 eff_stride = (out_row_stride >= row_offset + M) ? out_row_stride : (row_offset + M);
    constexpr u32 N_RGRP = USE_U128 ? 8u : 4u;
    constexpr u32 R_CNT  = USE_U128 ? 1u : 2u;

    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = r_grp * R_CNT;
        StickyAccI64 acc0 = sticky_acc_i64_zero();
        StickyAccI64 acc1 = sticky_acc_i64_zero();
        StickySuperAccI128 acc128 = sticky_superacc_i128_zero();
        if (half == 0u) lds.q_exp_s[id16] = row_valid ? (i32)row_ld : -1;
        _wave32_lds_fence();
        i32 rm0_s = lds.q_exp_s[half * 8u + r_beg];
        i32 rm1_s = (!USE_U128) ? lds.q_exp_s[half * 8u + r_beg + 1u] : -1;
        _wave32_lds_fence();

        #pragma clang loop unroll(disable)
        for (u32 blk64 = 0u; blk64 < num_b64; ++blk64) {
            #pragma clang loop unroll(disable)
            for (u32 g = 0u; g < 4u; ++g) {
                u64 lp_lo64 = 0ULL, lp_hi64 = 0ULL;
                u32 sgn_mask8 = 0u, row_is_h64 = 0u;
                u32 kg_base = blk64 * 64u + g * 16u + half * 8u;
                #pragma clang loop unroll(disable)
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 s32 = 0u, sgn = 0u, h64 = 0u; i32 le = -32768;
                    if (row_valid) {
                        decode_funnel_elem_sig32_rdna4<true, IS_SUBFMT7_FAM>(
                            planes_u32, max_words, planes_len, plan_desc_u32, mc_plan_u32,
                            tile_dir_u32, blk_dir_a_u32, blk_dir_b_u32,
                            row_ld, kg_base + j, M, K, native_dtype, E_bits, P_bits,
                            inc_b, has_plane_b, s32, le, sgn, h64);
                    }
                    lds.rem_sig[j][lane] = s32;
                    u64 le16 = (u64)((u32)le & 0xFFFFu) << ((j & 3u) * 16u);
                    if (j < 4u) lp_lo64 |= le16; else lp_hi64 |= le16;
                    sgn_mask8 |= (sgn << j); row_is_h64 |= h64;
                }
                row_is_h64 |= (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 16u) << 2u), (i32)row_is_h64);
                peel_wmma_iu8_subblock_rdna4<USE_U128>(
                    lds, lp_lo64, lp_hi64, sgn_mask8, row_is_h64,
                    act_nat_tiles_u32, act_h64_tiles_u32, lane, id16, half, tok_n, tok_valid, num_b64, blk64, g, r_beg,
                    [&](u32 r_loc, i64 d64, i32 tot_e) __attribute__((always_inline)) {
                        if constexpr (USE_U128) {
                            (void)r_loc;
                            acc128 = sticky_superacc_i128_merge(acc128, sticky_superacc_i128_from_i64(d64, tot_e));
                        } else {
                            StickyAccI64 cur = (r_loc == 0u) ? acc0 : acc1;
                            StickyAccI64 m = sticky_acc_i64_merge(cur, sticky_acc_i64_from_i64(d64, tot_e));
                            if (r_loc == 0u) acc0 = m; else acc1 = m;
                        }
                    });
            }
        }
        if (!tok_valid) continue;

        u32 prev_lo16 = 0u;
        u32 dense_out_base = tok_n * eff_stride + row_offset + wg_y * 16u + half * 8u;

        #pragma unroll
        for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
            u32 r = r_beg + r_loc;
            i32 rm_signed = (r_loc == 0u) ? rm0_s : rm1_s;
            if (rm_signed < 0) continue;
            u32 rm = (u32)rm_signed;
            u32 dst_idx = tok_n * eff_stride + row_offset + rm;
            StickyAccI64 v = (r_loc == 0u) ? acc0 : acc1;
            StickySuperAccI128 v128 = acc128;

            u32 nonfin_bits = 0u, zero_neg = 0u, rsc_bits = 0x3F800000u;
            #pragma clang loop unroll(disable)
            for (u32 step = 0u; step < 4u; ++step) {
                if (step == 1u) {
                    u64 comb_sig56 = 0ULL; i32 comb_exp = 0;
                    u32 neg_sc = 0u, zero_sc = 0u, nf_sc = 0u;
                    combine_post_sig32_and_row_sc_int(
                        tot_sig32, tot_exp_flags, row_sc_u32 != nullptr, rsc_bits,
                        comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc);
                    u32 s_zero = USE_U128 ? (((v128.hi | v128.lo) == 0ULL) ? 1u : 0u) : ((v.acc == 0LL) ? 1u : 0u);
                    u32 s_neg  = USE_U128 ? (v128.sign & 1u) : ((v.acc < 0LL) ? 1u : 0u);
                    if (nf_sc != 0u) {
                        u32 lhs = (s_zero != 0u) ? (s_neg << 31u) : ((s_neg << 31u) | 0x3F800000u);
                        nonfin_bits = ieee_nonfin_mul_bits_int(lhs, nf_sc);
                        v = sticky_acc_i64_zero();
                    } else if (zero_sc != 0u || s_zero != 0u) {
                        v = sticky_acc_i64_zero();
                        zero_neg = (s_neg ^ neg_sc) & 1u;
                    } else if constexpr (USE_U128) {
                        v = apply_int_post_scale_sig56_u128_to_i64(v128, comb_sig56, comb_exp, neg_sc);
                    } else {
                        v = apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc);
                    }
                    continue;
                }
                bool en = (step == 0u) ? (row_sc_u32 != nullptr)
                        : ((step == 2u) ? (bias_u32 != nullptr && bias_dtype != 0u) : acc_mode);
                if (!en) continue;
                CGPtr<u32> ld_ptr = (step == 0u) ? row_sc_u32 : ((step == 2u) ? bias_u32 : (CGPtr<u32>)y_out_u32);
                u32 ld_dt = (step == 0u) ? row_sc_dt : ((step == 2u) ? bias_dtype : out_dtype);
                u32 fbits = load_funnel_f32_bits_rdna4<!USE_U128>(ld_ptr, (step == 3u) ? dst_idx : rm, ld_dt);
                if (step == 0u) { rsc_bits = fbits; continue; }
                u32 fmag = fbits & 0x7FFFFFFFu;
                if (nonfin_bits != 0u || fmag >= 0x7F800000u) {
                    u32 lhs = (nonfin_bits != 0u) ? nonfin_bits : ((v.acc == 0LL) ? (zero_neg << 31u) : ((v.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                    nonfin_bits = ieee_nonfin_add_bits_int(lhs, fbits);
                } else if (fmag == 0u) {
                    if (v.acc == 0LL) zero_neg &= (fbits >> 31u);
                } else {
                    v = sticky_acc_i64_merge(v, unpack_ieee_f32_bits_to_sticky_i64(fbits));
                    if (v.acc == 0LL) zero_neg = 0u;
                }
            }

            u32 enc = (nonfin_bits == 0u && v.acc == 0LL)
                ? ((zero_neg != 0u) ? ((out_dtype == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
                : encode_sticky_or_nonfin_to_dtype_int(v, nonfin_bits, out_dtype);

            if (out_dtype == LSI4_GPU_DTYPE_F32) {
                y_out_u32[dst_idx] = enc;
            } else if (!USE_U128 && dense_pair_ok && !acc_mode && ((dense_out_base & 1u) == 0u) && ((rm | 1u) < M)) {
                if ((r & 1u) == 0u) prev_lo16 = enc;
                else y_out_u32[(dst_idx - 1u) >> 1u] = pack_u16_pair_perm_07060302(prev_lo16, enc);
            } else {
                atomic_write_g_u16_slot_v3(y_out_u32, dst_idx, enc);
            }
        }
        _wave32_lds_fence();
    }
}

// ExactFunnel Pass-3 & dense two-plane Matrix-Core kernel for non-FP32 dtypes.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_rdna4_funnel_pass3_mc.
// Calls: run_rdna4_funnel_pass3_mc<false, false>.
extern "C" LSI4_RDNA4_REQD_WG32 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_rdna4_funnel_pass3_mc(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_per_col,
    CGPtr<u32> __restrict__ act_nat_tiles_u32,
    CGPtr<u32> __restrict__ act_h64_tiles_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4FunnelMcLds<false> lds;
    run_rdna4_funnel_pass3_mc<false, false>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_per_col,
        act_nat_tiles_u32, act_h64_tiles_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, N, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

// ExactFunnel Pass-3 & dense two-plane Matrix-Core kernel exclusively for FP32.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_rdna4_funnel_pass3_fp32_mc.
// Calls: run_rdna4_funnel_pass3_mc<true, false>.
extern "C" LSI4_RDNA4_REQD_WG32 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_rdna4_funnel_pass3_fp32_mc(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_per_col,
    CGPtr<u32> __restrict__ act_nat_tiles_u32,
    CGPtr<u32> __restrict__ act_h64_tiles_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4FunnelMcLds<true> lds;
    run_rdna4_funnel_pass3_mc<true, false>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_per_col,
        act_nat_tiles_u32, act_h64_tiles_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, N, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

template <bool USE_U128>
union __attribute__((aligned(16))) Rdna4FunnelSubfmt7P3Lds {
    struct {
        i64 sig[8][16];
        i32 exp[8][16];
    } red64;
    struct {
        u64 hi[8][16];
        u64 lo[8][16];
        u32 sign_exp[8][16];
    } red128;
    struct {
        i32 p[8][32];
        i32 e[8][32];
    } w0_tmp;
};

template <bool USE_U128>
static __attribute__((always_inline)) void decode_lpb7_raw_to_pe_rdna4(
    u32 raw_v,
    bool is_f16,
    i32& pj,
    i32& ej,
    i32& msb_out
) {
    if constexpr (USE_U128) {
        u32 mag31 = raw_v & 0x7FFFFFFFu;
        u32 er = mag31 >> 23u;
        bool fin_nz = (mag31 != 0u) && (er < 255u);
        u32 m24 = (er == 0u) ? (mag31 & 0x7FFFFFu) : (0x800000u | (mag31 & 0x7FFFFFu));
        i32 ej_c = (er == 0u) ? -149 : ((i32)er - 150);
        msb_out = fin_nz ? ((er == 0u) ? (-118 - (i32)__builtin_clz(mag31 | 1u)) : ((i32)er - 127)) : -32768;
        u32 sm = 0u - (raw_v >> 31u);
        pj = fin_nz ? (i32)((m24 ^ sm) - sm) : 0;
        ej = fin_nz ? ej_c : -32768;
    } else {
        u32 raw16 = raw_v & 0xFFFFu;
        u32 mag15 = raw16 & 0x7FFFu;
        u32 er = is_f16 ? (mag15 >> 10u) : (mag15 >> 7u);
        bool fin_nz = (mag15 != 0u) && (er < (is_f16 ? 31u : 255u));
        u32 frac = mag15 & (is_f16 ? 0x3FFu : 0x7Fu);
        u32 mp = (er == 0u) ? frac : (frac | (is_f16 ? 0x400u : 0x80u));
        i32 ej_c = (er == 0u) ? (is_f16 ? -24 : -133) : ((i32)er - (is_f16 ? 25 : 134));
        msb_out = fin_nz ? (ej_c + 31 - (i32)__builtin_clz(mp | 1u)) : -32768;
        pj = fin_nz ? (((raw16 >> 15u) != 0u) ? -(i32)mp : (i32)mp) : 0;
        ej = fin_nz ? ej_c : -32768;
    }
}

template <bool USE_U128>
static __attribute__((always_inline)) void unpack_lpb7_saved_pe_rdna4(
    u32 saved_v,
    bool is_f16,
    i32& pj,
    i32& ej
) {
    if constexpr (USE_U128) {
        i32 dummy_msb = 0;
        decode_lpb7_raw_to_pe_rdna4<true>(saved_v, is_f16, pj, ej, dummy_msb);
    } else {
        (void)is_f16;
        pj = ((i32)saved_v) >> 16;
        ej = unpack_i16_from_lo16(saved_v);
    }
}

static __attribute__((always_inline)) u32 funnel_shr32_no_alignbit_rdna4(u32 hi, u32 lo, u32 sh) {
    u32 s = sh & 31u;
    u32 lo_part = opaque_u32_v(lo >> s);
    u32 inv_s = opaque_u32_v(32u - s);
    u32 hi_part = (s == 0u) ? 0u : (hi << inv_s);
    return lo_part | hi_part;
}

template <u32 SLOT>
static __attribute__((always_inline)) void writelane_imm_funnel_rdna4(u32& v_pack, u32 val) {
    writelane_imm_pq_rdna4<SLOT>(v_pack, val);
}

static __attribute__((always_inline)) u32 pack_funnel_ep_scalars_g_rdna4(
    u32 lane,
    CGPtr<u32> plan_desc_u32,
    u32 row_off,
    CGPtr<u32> bias_u32,
    GPtr<u32> y_out_u32,
    u32 tot_sig32,
    u32 tot_ef,
    u32 dt_pk,
    u32 cflags,
    u32 out_rstr,
    u32 st_flags
) {
    (void)lane;
    u64 pd = (u64)plan_desc_u32;
    u64 pb = (u64)bias_u32;
    u64 py = (u64)y_out_u32;
    u32 v = 0u;
    asm volatile("" : "+v"(v));
    writelane_imm_funnel_rdna4<0u>(v, (u32)pd);
    writelane_imm_funnel_rdna4<1u>(v, (u32)(pd >> 32u));
    writelane_imm_funnel_rdna4<2u>(v, row_off);
    writelane_imm_funnel_rdna4<4u>(v, (u32)pb);
    writelane_imm_funnel_rdna4<5u>(v, (u32)(pb >> 32u));
    writelane_imm_funnel_rdna4<6u>(v, (u32)py);
    writelane_imm_funnel_rdna4<7u>(v, (u32)(py >> 32u));
    writelane_imm_funnel_rdna4<8u>(v, tot_sig32);
    writelane_imm_funnel_rdna4<9u>(v, tot_ef);
    writelane_imm_funnel_rdna4<10u>(v, dt_pk);
    writelane_imm_funnel_rdna4<11u>(v, cflags);
    writelane_imm_funnel_rdna4<12u>(v, out_rstr);
    writelane_imm_funnel_rdna4<13u>(v, st_flags);
    return v;
}

// Sum all 4 unsigned bytes in w4 into a 16-bit integer in [0, 1020] (0 True16 ops, 0 float ops).
static __attribute__((always_inline)) u32 sum_u8_pack4_rdna4(u32 w4) {
    u32 pair = (w4 & 0x00FF00FFu) + ((w4 >> 8u) & 0x00FF00FFu);
    return (pair + (pair >> 16u)) & 0xFFFFu;
}

template <bool USE_U128>
static __attribute__((always_inline)) void run_rdna4_funnel_subfmt7_p3_entry_rdna4(
    __attribute__((address_space(3))) Rdna4FunnelSubfmt7P3Lds<USE_U128>& lds,
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_per_col,
    CGPtr<u32> __restrict__ act_nat_tiles_u32,
    CGPtr<u32> __restrict__ act_h64_tiles_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = opaque_u32_v(tid & 31u);
    u32 id16 = lane & 15u, half = lane >> 4u;
    u32 wg_x0 = __builtin_amdgcn_workgroup_id_x(), wg_y0 = __builtin_amdgcn_workgroup_id_y();

    u32 planes_len_init = (plan_desc_u32 != nullptr) ? __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN]) : 0u;
    if (planes_len_init == 0u || K == 0u || M == 0u || N == 0u) return;

    u32 static_flags_init = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    u32 v_ep_pack = pack_funnel_ep_scalars_g_rdna4(
        lane,
        plan_desc_u32,
        __builtin_amdgcn_readfirstlane(row_offset),
        bias_u32,
        y_out_u32,
        __builtin_amdgcn_readfirstlane(tot_sig32),
        __builtin_amdgcn_readfirstlane(tot_exp_flags),
        __builtin_amdgcn_readfirstlane(dtypes_packed),
        __builtin_amdgcn_readfirstlane(call_flags),
        __builtin_amdgcn_readfirstlane(out_row_stride),
        static_flags_init);

    CGPtr<u32> mc_plan_init = load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
    CGPtr<u32> tile_dir_init = (mc_plan_init != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_init, LSI4_MC_WORD_TILE_DIR_PTR_LO) : nullptr;
    u32 bkt_cnt_a = (mc_plan_init != nullptr) ? __builtin_amdgcn_readfirstlane(mc_plan_init[LSI4_MC_WORD_BUCKET_COUNT]) : 0u;
    u32 is_h64_bkt0 = (bkt_cnt_a > 0u)
        ? ((__builtin_amdgcn_readfirstlane(mc_plan_init[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_ELEM_BASIS_CFG]) >> 8u) & 1u)
        : 0u;
    CGPtr<u32> act_src_lpb7_init = (is_h64_bkt0 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
    if (act_nat_tiles_u32 == nullptr && act_h64_tiles_u32 == nullptr) return;

    bool has_plane_b = (static_flags_init & 1u) != 0u;
    bool inc_b = (call_flags & LSI4_FUNNEL_CALL_INCLUDE_PLANE_B) != 0u;
    CGPtr<u32> blk_dir_b_chk = (inc_b && has_plane_b) ? load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO) : nullptr;
    CGPtr<u32> b_u32_init = planes_u32;
    u32 b_len_init = planes_len_init, b_base = 0u;
    if (inc_b && has_plane_b) {
        resolve_v3_plane_b_view_g_rdna4(planes_u32, planes_len_init, plan_desc_u32, b_u32_init, b_len_init, b_base);
    }
    u32 b_max_words_init = (b_len_init + 3u) >> 2u;
    u32 raw_uni_b_off = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF]);
    u32 pb_plane_off_init = (raw_uni_b_off >= b_base) ? (raw_uni_b_off - b_base) : 0u;
    bool is_lpb7 = inc_b && has_plane_b && (blk_dir_b_chk == nullptr) && (bkt_cnt_a > 0u) && (act_src_lpb7_init != nullptr)
        && ((__builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_UNI_B_META]) & LSI4_GPU_BLK_META_ENC_MASK) == LSI4_GPU_ENC_SPLIT3_BF16)
        && (pb_plane_off_init + LSI4_FUNNEL_PLANE_B_HEADER_BYTES <= b_len_init)
        && (__builtin_amdgcn_readfirstlane(funnel_u32_at_byte_clamped(b_u32_init, b_max_words_init, pb_plane_off_init)) == LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC);
    if (!is_lpb7 && wave_id != 0u) return;
    u32 lpb_m_rows_init = is_lpb7 ? __builtin_amdgcn_readfirstlane(funnel_u32_at_byte_clamped(b_u32_init, b_max_words_init, pb_plane_off_init + 4u)) : 0u;
    u32 lpb_bpr_init    = is_lpb7 ? __builtin_amdgcn_readfirstlane(funnel_u32_at_byte_clamped(b_u32_init, b_max_words_init, pb_plane_off_init + 8u)) : 0u;
    u32 lpb_row_offs_off_init = pb_plane_off_init + LSI4_FUNNEL_PLANE_B_HEADER_BYTES;
    u32 lpb_blk_len_off_init  = lpb_row_offs_off_init + (lpb_m_rows_init + 1u) * 4u;

    const u32 __attribute__((address_space(4))) * dp =
        (const u32 __attribute__((address_space(4))) *)__builtin_amdgcn_dispatch_ptr();
    u32 grid_dim_x_init = __builtin_amdgcn_readfirstlane(dp[3] >> 8u);
    u32 grid_dim_y_init = __builtin_amdgcn_readfirstlane(dp[4]);
    if (grid_dim_x_init == 0u) grid_dim_x_init = 1u;
    if (grid_dim_y_init == 0u) grid_dim_y_init = 1u;
    u32 x_grid_lim_init = (surv_indices != nullptr) ? N : ((N + 15u) >> 4u);

    {
        u64 p_sv = (u64)surv_indices, p_ns = (u64)n_surv_per_col;
        u64 p_an = (u64)act_nat_tiles_u32, p_ah = (u64)act_h64_tiles_u32;
        writelane_imm_funnel_rdna4<3u>(v_ep_pack, lpb_blk_len_off_init);
        writelane_imm_funnel_rdna4<14u>(v_ep_pack, (u32)p_sv);
        writelane_imm_funnel_rdna4<15u>(v_ep_pack, (u32)(p_sv >> 32u));
        writelane_imm_funnel_rdna4<16u>(v_ep_pack, (u32)p_ns);
        writelane_imm_funnel_rdna4<17u>(v_ep_pack, (u32)(p_ns >> 32u));
        writelane_imm_funnel_rdna4<18u>(v_ep_pack, (u32)p_an);
        writelane_imm_funnel_rdna4<19u>(v_ep_pack, (u32)(p_an >> 32u));
        writelane_imm_funnel_rdna4<20u>(v_ep_pack, (u32)p_ah);
        writelane_imm_funnel_rdna4<21u>(v_ep_pack, (u32)(p_ah >> 32u));
        writelane_imm_funnel_rdna4<22u>(v_ep_pack, grid_dim_x_init);
        writelane_imm_funnel_rdna4<23u>(v_ep_pack, grid_dim_y_init);
        writelane_imm_funnel_rdna4<24u>(v_ep_pack, x_grid_lim_init);
        writelane_imm_funnel_rdna4<25u>(v_ep_pack, planes_len_init);
        writelane_imm_funnel_rdna4<26u>(v_ep_pack, N);
        writelane_imm_funnel_rdna4<27u>(v_ep_pack, pb_plane_off_init);
        writelane_imm_funnel_rdna4<28u>(v_ep_pack, lpb_m_rows_init);
        writelane_imm_funnel_rdna4<29u>(v_ep_pack, b_max_words_init);
        writelane_imm_funnel_rdna4<30u>(v_ep_pack, bkt_cnt_a);
    }

    u64 p_mc0 = (u64)mc_plan_init, p_td0 = (u64)tile_dir_init;
    u64 p_bu0 = (u64)b_u32_init, p_al0 = (u64)act_src_lpb7_init;
    u32 v_ptr_pack = 0u;
    asm volatile("" : "+v"(v_ptr_pack));
    writelane_imm_funnel_rdna4<0u>(v_ptr_pack, (u32)p_mc0);
    writelane_imm_funnel_rdna4<1u>(v_ptr_pack, (u32)(p_mc0 >> 32u));
    writelane_imm_funnel_rdna4<2u>(v_ptr_pack, (u32)p_td0);
    writelane_imm_funnel_rdna4<3u>(v_ptr_pack, (u32)(p_td0 >> 32u));
    writelane_imm_funnel_rdna4<4u>(v_ptr_pack, (u32)p_bu0);
    writelane_imm_funnel_rdna4<5u>(v_ptr_pack, (u32)(p_bu0 >> 32u));
    writelane_imm_funnel_rdna4<6u>(v_ptr_pack, (u32)p_al0);
    writelane_imm_funnel_rdna4<7u>(v_ptr_pack, (u32)(p_al0 >> 32u));
    writelane_imm_funnel_rdna4<8u>(v_ptr_pack, wg_x0);
    writelane_imm_funnel_rdna4<10u>(v_ptr_pack, lpb_bpr_init);

    u32 native_dtype = __builtin_amdgcn_readfirstlane(dtypes_packed & 0xFFu);
    bool is_f16 = (!USE_U128) && (native_dtype == LSI4_GPU_DTYPE_F16);
    u32 E_bits = 8u, P_bits = 7u;
    float_dtype_exp_mant_bits(native_dtype, E_bits, P_bits);
    constexpr u32 W_raw = USE_U128 ? 32u : 16u;
    i32 e_bias_ieee = is_f16 ? 15 : 127;
    constexpr i32 k_mag = USE_U128 ? 30 : 22;
    constexpr u32 n_w_limbs = USE_U128 ? 4u : 3u;
    u32 num_b64 = (K + 63u) >> 6u;
    u32 blk_step = is_lpb7 ? 8u : 1u;

    #pragma clang loop unroll(disable)
    for (;;) {
        u32 wg_x = unpack_ep_lane_rdna4(v_ptr_pack, 8u);
        if (wg_x >= unpack_ep_lane_rdna4(v_ep_pack, 24u)) break;
        writelane_imm_funnel_rdna4<9u>(v_ptr_pack, wg_y0);

        #pragma clang loop unroll(disable)
        for (;;) {
            u32 wg_y = unpack_ep_lane_rdna4(v_ptr_pack, 9u);
            u32 row_ld = 0xFFFFFFFFu;
            u32 eff_cnt_cur = 0u;
            {
                CGPtr<u32> sv_p = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ep_pack, 14u), unpack_ep_lane_rdna4(v_ep_pack, 15u));
                CGPtr<u32> ns_p = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ep_pack, 16u), unpack_ep_lane_rdna4(v_ep_pack, 17u));
                u32 cf_p = unpack_ep_lane_rdna4(v_ep_pack, 11u);
                u32 ro_p = unpack_ep_lane_rdna4(v_ep_pack, 2u);
                u32 N_cur = unpack_ep_lane_rdna4(v_ep_pack, 26u);
                u32 wx_p = unpack_ep_lane_rdna4(v_ptr_pack, 8u);
                u32 sc_p = cf_p >> LSI4_MC_CALL_SPLITK_SHIFT;
                u32 ns_v = (sv_p != nullptr) ? __builtin_amdgcn_readfirstlane(ns_p[wx_p]) : M;
                bool ov_d = (sv_p == nullptr) || (ns_v > sc_p);
                eff_cnt_cur = ov_d ? M : ns_v;
                if (wg_y * 16u < eff_cnt_cur) {
                    u32 tok_beg = (sv_p != nullptr) ? wx_p : (wx_p * 16u);
                    u32 tok_end = (sv_p != nullptr) ? (wx_p + 1u) : (((tok_beg + 16u) < N_cur) ? (tok_beg + 16u) : N_cur);
                    writelane_imm_funnel_rdna4<12u>(v_ptr_pack, tok_end);
                    writelane_imm_funnel_rdna4<13u>(v_ptr_pack, tok_beg);
                    u32 slot = wg_y * 16u + id16;
                    if (ov_d) {
                        if (slot < M) row_ld = slot;
                    } else if (slot < ns_v) {
                        u32 r_idx = sv_p[wx_p * sc_p + slot];
                        if ((cf_p & LSI4_FUNNEL_CALL_FILTER_ROW_RANGE) != 0u) {
                            if (r_idx >= ro_p && r_idx < ro_p + M) row_ld = r_idx - ro_p;
                        } else if (r_idx < M) {
                            row_ld = r_idx;
                        }
                    }
                }
            }
            if (wg_y * 16u >= eff_cnt_cur) break;

            if (__builtin_amdgcn_ballot_w32(row_ld < M) != 0u) {
                #pragma clang loop unroll(disable)
                for (;;) {
                    u32 tok_n = unpack_ep_lane_rdna4(v_ptr_pack, 13u);
                    if (tok_n >= unpack_ep_lane_rdna4(v_ptr_pack, 12u)) break;
                    StickyAccI64 my_acc = sticky_acc_i64_zero();
                    StickySuperAccI128 my_acc128 = sticky_superacc_i128_zero();

                    u32 cur_body_off = 0u;
                    u32 row_bl_off = 0u;
                    bool row_b_valid = false;
                    if (is_lpb7) {
                        CGPtr<u32> b_u32_tok = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ptr_pack, 4u), unpack_ep_lane_rdna4(v_ptr_pack, 5u));
                        u32 b_mw_tok = unpack_ep_lane_rdna4(v_ep_pack, 29u);
                        u32 pb_plane_off_tok = unpack_ep_lane_rdna4(v_ep_pack, 27u);
                        u32 lpb_m_rows = unpack_ep_lane_rdna4(v_ep_pack, 28u);
                        u32 lpb_bpr    = unpack_ep_lane_rdna4(v_ptr_pack, 10u);
                        u32 lpb_bl_off = unpack_ep_lane_rdna4(v_ep_pack, 3u);
                        row_b_valid = (row_ld < M) && (row_ld < lpb_m_rows) && (num_b64 <= lpb_bpr);
                        row_bl_off = lpb_bl_off + row_ld * lpb_bpr;
                        if (row_b_valid) {
                            u32 r_off = funnel_u32_at_byte_clamped(b_u32_tok, b_mw_tok, pb_plane_off_tok + LSI4_FUNNEL_PLANE_B_HEADER_BYTES + row_ld * 4u);
                            u32 lm0 = (wave_id > 0u) ? funnel_u32_at_byte_clamped(b_u32_tok, b_mw_tok, row_bl_off) : 0u;
                            u32 lm1 = (wave_id > 4u) ? funnel_u32_at_byte_clamped(b_u32_tok, b_mw_tok, row_bl_off + 4u) : 0u;
                            u32 c0 = (wave_id < 4u) ? wave_id : 4u;
                            u32 m0 = (c0 >= 4u) ? 0xFFFFFFFFu : ((1u << (c0 * 8u)) - 1u);
                            u32 c1 = (wave_id > 4u) ? (wave_id - 4u) : 0u;
                            u32 m1 = (c1 == 0u) ? 0u : ((1u << (c1 * 8u)) - 1u);
                            cur_body_off = pb_plane_off_tok + r_off + wave_id + sum_u8_pack4_rdna4(lm0 & m0) + sum_u8_pack4_rdna4(lm1 & m1);
                        }
                    }

                    #pragma clang loop unroll(disable)
                    for (u32 blk64 = wave_id; blk64 < num_b64; blk64 += blk_step) {
                        CGPtr<u32> act_src_lpb7 = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ptr_pack, 6u), unpack_ep_lane_rdna4(v_ptr_pack, 7u));
                        CGPtr<u32> b_u32 = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ptr_pack, 4u), unpack_ep_lane_rdna4(v_ptr_pack, 5u));
                        u32 b_max_words = unpack_ep_lane_rdna4(v_ep_pack, 29u);
                        u32 body_off = cur_body_off;
                        if (is_lpb7) {
                            if (row_b_valid && (blk64 + 8u < num_b64)) {
                                u32 sl0 = funnel_u32_at_byte_clamped(b_u32, b_max_words, row_bl_off + blk64);
                                u32 sl1 = funnel_u32_at_byte_clamped(b_u32, b_max_words, row_bl_off + blk64 + 4u);
                                cur_body_off += 8u + sum_u8_pack4_rdna4(sl0) + sum_u8_pack4_rdna4(sl1);
                            }
                            CGPtr<u32> act_gmem = ptr_add_g_u32_masked(act_src_lpb7, (tok_n * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                            if (__builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD]) == 0u) continue;
                        }

                        u32 va_tile_off = 0u, e_top_a = 0u;
                        bool row_b_ok = row_b_valid, ok_a = false;
                        if (is_lpb7) {
                            u32 bkt_cnt_cur = unpack_ep_lane_rdna4(v_ep_pack, 30u);
                            CGPtr<u32> mc_plan_u32 = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ptr_pack, 0u), unpack_ep_lane_rdna4(v_ptr_pack, 1u));
                            CGPtr<u32> tile_dir_u32 = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ptr_pack, 2u), unpack_ep_lane_rdna4(v_ptr_pack, 3u));

                            u32 tile_id_a = (row_ld >> 4u) * num_b64 + blk64;
                            u32 t_idx_a = tile_id_a, b_idx_a = 0u, dir_sub_a = 7u;
                            if (row_b_ok && tile_dir_u32 != nullptr) {
                                t_idx_a = tile_dir_u32[tile_id_a * 2u + 0u];
                                u32 bm = tile_dir_u32[tile_id_a * 2u + 1u];
                                dir_sub_a = (bm >> 8u) & 0xFFu;
                                b_idx_a = bm & 0xFFu;
                            }
                            if (row_b_ok && dir_sub_a != LSI4_GPU_TILE_SUBFMT_ZERO && b_idx_a < bkt_cnt_cur) {
                                u32 bbase_a = LSI4_MC_HEADER_WORDS + b_idx_a * LSI4_MC_BUCKET_WORDS;
                                u32 cfg4_a = mc_plan_u32[bbase_a + LSI4_MC_BUCKET_TILE_FORMAT_CFG];
                                if ((cfg4_a & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) {
                                    u32 va_slices_a = (cfg4_a >> 16u) & 0xFFu;
                                    u32 p_off_a = mc_plan_u32[bbase_a + LSI4_MC_BUCKET_PLANE_OFF];
                                    u32 va_rel_a = mc_plan_u32[bbase_a + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF];
                                    u32 sc_rel_a = mc_plan_u32[bbase_a + LSI4_MC_BUCKET_SCALE_REL_OFF];
                                    va_tile_off = p_off_a + va_rel_a + t_idx_a * va_slices_a * 256u;
                                    u32 sc_byte_off = p_off_a + sc_rel_a + t_idx_a * 16u + (row_ld & 15u);
                                    e_top_a = (planes_u32[sc_byte_off >> 2u] >> ((sc_byte_off & 3u) << 3u)) & 0xFFu;
                                    ok_a = true;
                                }
                            }
                        }

                        u32 acc_g_bits = 0u;
                        #pragma clang loop unroll(disable)
                        for (u32 s_g = 0u; s_g < 4u; ++s_g) {
                            u32 g = __builtin_amdgcn_readfirstlane(s_g);
                            u32 saved_pe[8];
                            i32 my_msb = -32768;
                            u32 kg_half = blk64 * 64u + g * 16u + half * 8u;
                            CGPtr<u32> act_src_g = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ptr_pack, 6u), unpack_ep_lane_rdna4(v_ptr_pack, 7u));

                            if (is_lpb7) {
                                u32 off_hh = va_tile_off + g * 256u + ((half << 4u) | (row_ld & 15u)) * 8u;
                                i32x2 q_pair = ok_a ? *(CGPtr<i32x2>)ptr_add_g_u32_masked(planes_u32, off_hh >> 2u) : (i32x2){0, 0};
                                u32 w0_hh = (u32)q_pair[0];
                                u32 w1_hh = (u32)q_pair[1];

                                u32 sum_b8 = 0u;
                                #pragma unroll
                                for (u32 idx8 = 0u; idx8 < 8u; ++idx8) {
                                    u32 qb = ((idx8 < 4u) ? (w0_hh >> (idx8 * 8u)) : (w1_hh >> ((idx8 - 4u) * 8u))) & 0xFFu;
                                    i32 q8 = sign_extend_i8(qb);
                                    u32 aq = (q8 < 0) ? (u32)(-q8) : (u32)q8;
                                    sum_b8 += (q8 == 0) ? W_raw : (P_bits - (31u - (u32)__builtin_clz(aq)));
                                }
                                u32 h0_bits = __builtin_amdgcn_permlanex16(sum_b8, sum_b8, 0x76543210u, 0xFEDCBA98u, false, true);
                                u32 cur_gbp = (body_off << 3u) + acc_g_bits + ((half != 0u) ? h0_bits : 0u);
                                acc_g_bits += sum_b8 + h0_bits;

                                u32 tn_cur = unpack_ep_lane_rdna4(v_ptr_pack, 13u);
                                CGPtr<u32> act_chk = ptr_add_g_u32_masked(act_src_g, (tn_cur * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                                if ((__builtin_amdgcn_readfirstlane(act_chk[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g]) & 0x7FFFFFFFu) == 0u) {
                                    continue;
                                }
                                CGPtr<u32> b_cur = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ptr_pack, 4u), unpack_ep_lane_rdna4(v_ptr_pack, 5u));
                                u32 b_mw_cur = unpack_ep_lane_rdna4(v_ep_pack, 29u);

                                if constexpr (!USE_U128) {
                                    u32 base_w = cur_gbp >> 5u;
                                    u32 bit_off = cur_gbp & 31u;
                                    u32 rw0 = 0u, rw1 = 0u, rw2 = 0u, rw3 = 0u, rw4 = 0u;
                                    if (row_b_ok) {
                                        if (base_w + 4u < b_mw_cur) {
                                            CGPtr<u32> bp = ptr_add_g_u32_masked(b_cur, base_w);
                                            rw0 = bp[0]; rw1 = bp[1]; rw2 = bp[2]; rw3 = bp[3]; rw4 = bp[4];
                                        } else {
                                            if (base_w + 0u < b_mw_cur) rw0 = b_cur[base_w + 0u];
                                            if (base_w + 1u < b_mw_cur) rw1 = b_cur[base_w + 1u];
                                            if (base_w + 2u < b_mw_cur) rw2 = b_cur[base_w + 2u];
                                            if (base_w + 3u < b_mw_cur) rw3 = b_cur[base_w + 3u];
                                            if (base_w + 4u < b_mw_cur) rw4 = b_cur[base_w + 4u];
                                        }
                                    }

                                    #pragma unroll
                                    for (u32 idx8 = 0u; idx8 < 8u; ++idx8) {
                                        u32 qb = ((idx8 < 4u) ? (w0_hh >> (idx8 * 8u)) : (w1_hh >> ((idx8 - 4u) * 8u))) & 0xFFu;
                                        i32 q8 = sign_extend_i8(qb);
                                        u32 aq = (q8 < 0) ? (u32)(-q8) : (u32)q8;
                                        u32 m_b = (aq != 0u) ? (31u - (u32)__builtin_clz(aq)) : 0u;
                                        u32 bw = (q8 == 0) ? W_raw : ((P_bits > m_b) ? (P_bits - m_b) : 0u);
                                        u32 wr = bit_off >> 5u;
                                        u32 bs = bit_off & 31u;
                                        bit_off += bw;
                                        u32 lo_w = (wr == 0u) ? rw0 : ((wr == 1u) ? rw1 : ((wr == 2u) ? rw2 : ((wr == 3u) ? rw3 : rw4)));
                                        u32 hi_w = (wr == 0u) ? rw1 : ((wr == 1u) ? rw2 : ((wr == 2u) ? rw3 : ((wr == 3u) ? rw4 : 0u)));
                                        u32 val_bits = funnel_shr32_no_alignbit_rdna4(hi_w, lo_w, bs) & ((1u << bw) - 1u);

                                        bool ok_col = row_b_ok && ((kg_half + idx8) < K);
                                        u32 sgn_q = (q8 < 0) ? 1u : 0u;
                                        u32 lo_b = (P_bits > m_b) ? (P_bits - m_b) : 0u;
                                        u32 exp_ieee = (u32)((i32)e_top_a - 141 + e_bias_ieee + (i32)m_b);
                                        u32 mant = ((aq & ((1u << m_b) - 1u)) << lo_b) | val_bits;
                                        u32 rec_ieee = (sgn_q << (E_bits + P_bits)) | (exp_ieee << P_bits) | mant;
                                        u32 ieee_raw = ok_col ? ((q8 != 0) ? rec_ieee : val_bits) : 0u;

                                        i32 pj = 0, ej = -32768, msb_c = -32768;
                                        decode_lpb7_raw_to_pe_rdna4<false>(ieee_raw, is_f16, pj, ej, msb_c);
                                        if (msb_c > my_msb) my_msb = msb_c;
                                        saved_pe[idx8] = ((u32)pj << 16u) | ((u32)ej & 0xFFFFu);
                                    }
                                } else {
                                    u32 sp0 = 0u, sp1 = 0u, sp2 = 0u, sp3 = 0u, sp4 = 0u, sp5 = 0u, sp6 = 0u, sp7 = 0u;
                                    #pragma unroll
                                    for (u32 s_i8 = 0u; s_i8 < 8u; ++s_i8) {
                                        u32 idx8 = __builtin_amdgcn_readfirstlane(s_i8);
                                        u32 qb = ((idx8 < 4u) ? (w0_hh >> (idx8 * 8u)) : (w1_hh >> ((idx8 - 4u) * 8u))) & 0xFFu;
                                        i32 q8 = sign_extend_i8(qb);
                                        u32 aq = (q8 < 0) ? (u32)(-q8) : (u32)q8;
                                        u32 m_b = (aq != 0u) ? (31u - (u32)__builtin_clz(aq)) : 0u;
                                        u32 bw = (q8 == 0) ? W_raw : (P_bits - m_b);
                                        u32 gbp = cur_gbp;
                                        cur_gbp += bw;

                                        bool ok_col = row_b_ok && ((kg_half + idx8) < K);
                                        u32 w_idx = gbp >> 5u;
                                        u32 b_sh = gbp & 31u;
                                        bool lo_ok = ok_col && (w_idx < b_mw_cur);
                                        bool hi_ok = ok_col && (b_sh + bw > 32u) && (w_idx + 1u < b_mw_cur);
                                        u32 w_lo = lo_ok ? b_cur[lo_ok ? w_idx : 0u] : 0u;
                                        u32 w_hi = hi_ok ? b_cur[hi_ok ? (w_idx + 1u) : 0u] : 0u;
                                        u32 val_bits = funnel_shr32_no_alignbit_rdna4(w_hi, w_lo, b_sh);
                                        u32 bw_mask = (bw >= 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
                                        val_bits &= bw_mask;

                                        u32 sgn_q = (q8 < 0) ? 1u : 0u;
                                        u32 lo_b = P_bits - m_b;
                                        u32 exp_ieee = (u32)((i32)e_top_a - 141 + e_bias_ieee + (i32)m_b);
                                        u32 mant = ((aq & ((1u << m_b) - 1u)) << lo_b) | val_bits;
                                        u32 rec_ieee = (sgn_q << (E_bits + P_bits)) | (exp_ieee << P_bits) | mant;
                                        u32 ieee_raw = ok_col ? ((q8 != 0) ? rec_ieee : val_bits) : 0u;

                                        i32 pj = 0, ej = -32768, msb_c = -32768;
                                        decode_lpb7_raw_to_pe_rdna4<true>(ieee_raw, is_f16, pj, ej, msb_c);
                                        if (msb_c > my_msb) my_msb = msb_c;
                                        sp0 = sp1; sp1 = sp2; sp2 = sp3; sp3 = sp4; sp4 = sp5; sp5 = sp6; sp6 = sp7; sp7 = ieee_raw;
                                    }
                                    saved_pe[0] = sp0; saved_pe[1] = sp1; saved_pe[2] = sp2; saved_pe[3] = sp3;
                                    saved_pe[4] = sp4; saved_pe[5] = sp5; saved_pe[6] = sp6; saved_pe[7] = sp7;
                                }
                            } else {
                                CGPtr<u32> ep_pdesc = ptr_from_g_u32_pair_rdna4(
                                    unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
                                CGPtr<u32> mc_p = ptr_from_g_u32_pair_rdna4(
                                    unpack_ep_lane_rdna4(v_ptr_pack, 0u), unpack_ep_lane_rdna4(v_ptr_pack, 1u));
                                CGPtr<u32> td_p = ptr_from_g_u32_pair_rdna4(
                                    unpack_ep_lane_rdna4(v_ptr_pack, 2u), unpack_ep_lane_rdna4(v_ptr_pack, 3u));
                                CGPtr<u32> an_p = ptr_from_g_u32_pair_rdna4(
                                    unpack_ep_lane_rdna4(v_ep_pack, 18u), unpack_ep_lane_rdna4(v_ep_pack, 19u));
                                CGPtr<u32> ah_p = ptr_from_g_u32_pair_rdna4(
                                    unpack_ep_lane_rdna4(v_ep_pack, 20u), unpack_ep_lane_rdna4(v_ep_pack, 21u));
                                u32 p_len = unpack_ep_lane_rdna4(v_ep_pack, 25u);
                                u32 cf_cur = unpack_ep_lane_rdna4(v_ep_pack, 11u);
                                u32 st_cur = unpack_ep_lane_rdna4(v_ep_pack, 13u);
                                bool inc_b_c = (cf_cur & LSI4_FUNNEL_CALL_INCLUDE_PLANE_B) != 0u;
                                bool has_b_c = (st_cur & 1u) != 0u;
                                CGPtr<u32> blk_dir_a_u32 = load_desc_ptr_g_u32_v3(ep_pdesc, LSI4_V3_DESC_BLK_DIR_A_PTR_LO);
                                CGPtr<u32> blk_dir_b_u32 = (inc_b_c && has_b_c) ? load_desc_ptr_g_u32_v3(ep_pdesc, LSI4_V3_DESC_BLK_DIR_B_PTR_LO) : nullptr;
                                u32 max_words = (p_len + 3u) >> 2u;
                                u32 h64_any = 0u;
                                #pragma clang loop unroll(disable)
                                for (u32 idx8 = 0u; idx8 < 8u; ++idx8) {
                                    u32 s32 = 0u, sgn = 0u, h64 = 0u; i32 le = -32768;
                                    if (row_ld < M) {
                                        decode_funnel_elem_sig32_rdna4<true, true>(
                                            planes_u32, max_words, p_len, ep_pdesc, mc_p,
                                            td_p, blk_dir_a_u32, blk_dir_b_u32,
                                            row_ld, kg_half + idx8, M, K, native_dtype, E_bits, P_bits,
                                            inc_b_c, has_b_c, s32, le, sgn, h64);
                                    }
                                    h64_any |= h64;
                                    i32 pj = 0, ej = -32768;
                                    if (s32 != 0u) {
                                        u32 st1 = s32 >> 31u;
                                        u32 s31 = (st1 != 0u) ? ((s32 >> 1u) | (s32 & 1u)) : s32;
                                        ej = le + (i32)st1;
                                        i32 msb_c = ej + 31 - (i32)__builtin_clz(s31);
                                        if (msb_c > my_msb) my_msb = msb_c;
                                        pj = (sgn != 0u) ? -(i32)s31 : (i32)s31;
                                    }
                                    lds.w0_tmp.p[idx8][lane] = pj;
                                    lds.w0_tmp.e[idx8][lane] = ej;
                                }
                                bool use_h64 = (__builtin_amdgcn_ballot_w32(h64_any != 0u) != 0u) && (ah_p != nullptr);
                                act_src_g = use_h64 ? ah_p : an_p;
                                if (act_src_g == nullptr) continue;
                                #pragma unroll
                                for (u32 idx8 = 0u; idx8 < 8u; ++idx8) saved_pe[idx8] = 0u;
                            }

                            u32 tn_act = unpack_ep_lane_rdna4(v_ptr_pack, 13u);
                            CGPtr<u32> act_gmem = ptr_add_g_u32_masked(act_src_g, (tn_act * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                            u32 sx_bits = __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g]);
                            i32 p_msb = (i32)__builtin_amdgcn_permlanex16((u32)my_msb, (u32)my_msb, 0x76543210u, 0xFEDCBA98u, false, true);
                            i32 r_msb = (p_msb > my_msb) ? p_msb : my_msb;
                            if ((sx_bits & 0x7FFFFFFFu) != 0u && __builtin_amdgcn_ballot_w32(r_msb > -32000) != 0u) {
                                bool sx_zero = false;
                                i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx_bits, sx_zero);
                                (void)sx_zero;
                                u32 s_act_flags = __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_FLAGS_WORD]);
                                bool skip_b1 = (s_act_flags & 8u) != 0u;
                                bool b0_any = ((s_act_flags & (1u << (8u + g))) != 0u);

                                i32 e_base = (r_msb > -32000) ? (r_msb - k_mag) : 0;
                                i32 act_e = sx16_exp - (b0_any ? 8 : 0);
                                bool my_has_tail = false;
                                u32 uz[8];
                                {
                                    u32 sv0 = saved_pe[0], sv1 = saved_pe[1], sv2 = saved_pe[2], sv3 = saved_pe[3];
                                    u32 sv4 = saved_pe[4], sv5 = saved_pe[5], sv6 = saved_pe[6], sv7 = saved_pe[7];
                                    u32 u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
                                    #pragma unroll
                                    for (u32 idx8 = 0u; idx8 < 8u; ++idx8) {
                                        i32 pj = 0, ej = -32768;
                                        if (is_lpb7) {
                                            unpack_lpb7_saved_pe_rdna4<USE_U128>(sv0, is_f16, pj, ej);
                                            sv0 = sv1; sv1 = sv2; sv2 = sv3; sv3 = sv4; sv4 = sv5; sv5 = sv6; sv6 = sv7;
                                        } else {
                                            pj = lds.w0_tmp.p[idx8][lane];
                                            ej = lds.w0_tmp.e[idx8][lane];
                                        }
                                        i32 delta = ej - e_base;
                                        u32 mag_p = (pj < 0) ? (u32)(-pj) : (u32)pj;
                                        u32 sh_l = (delta > 0) ? (u32)delta : 0u;
                                        u32 sh_r = (delta < 0) ? (u32)(-delta) : 0u;
                                        u32 qm = (delta >= 0) ? (mag_p << sh_l) : ((sh_r < 31u) ? (mag_p >> sh_r) : 0u);
                                        bool nz_rem = (pj != 0) && (delta < 0) && ((sh_r >= 31u) || ((mag_p & ((1u << sh_r) - 1u)) != 0u));
                                        my_has_tail = my_has_tail || nz_rem;
                                        u32 u_cur = (pj == 0) ? 0u : (u32)((pj < 0) ? -(i32)qm : (i32)qm);
                                        u0 = u1; u1 = u2; u2 = u3; u3 = u4; u4 = u5; u5 = u6; u6 = u7; u7 = u_cur;
                                    }
                                    uz[0] = u0; uz[1] = u1; uz[2] = u2; uz[3] = u3;
                                    uz[4] = u4; uz[5] = u5; uz[6] = u6; uz[7] = u7;
                                }

                                i32x2 vb0 = {0, 0}, vb1 = {0, 0}, vb2 = {0, 0}, vb3 = {0, 0};
                                if constexpr (USE_U128) {
                                    u32 b3_0 = 0u, b2_0 = 0u, b1_0 = 0u, b0_0 = 0u;
                                    u32 b3_1 = 0u, b2_1 = 0u, b1_1 = 0u, b0_1 = 0u;
                                    pack4_uz16_to_2limbs_perm_rdna4(uz[0] >> 16u, uz[1] >> 16u, uz[2] >> 16u, uz[3] >> 16u, b3_0, b2_0);
                                    pack4_uz16_to_2limbs_perm_rdna4(uz[0] & 0xFFFFu, uz[1] & 0xFFFFu, uz[2] & 0xFFFFu, uz[3] & 0xFFFFu, b1_0, b0_0);
                                    pack4_uz16_to_2limbs_perm_rdna4(uz[4] >> 16u, uz[5] >> 16u, uz[6] >> 16u, uz[7] >> 16u, b3_1, b2_1);
                                    pack4_uz16_to_2limbs_perm_rdna4(uz[4] & 0xFFFFu, uz[5] & 0xFFFFu, uz[6] & 0xFFFFu, uz[7] & 0xFFFFu, b1_1, b0_1);
                                    vb0 = {(i32)b3_0, (i32)b3_1}; vb1 = {(i32)b2_0, (i32)b2_1};
                                    vb2 = {(i32)b1_0, (i32)b1_1}; vb3 = {(i32)b0_0, (i32)b0_1};
                                } else {
                                    u32 b2_0 = 0u, b1_0 = 0u, b0_0 = 0u, b2_1 = 0u, b1_1 = 0u, b0_1 = 0u;
                                    pack4_uz24_to_3limbs_perm_rdna4(uz[0], uz[1], uz[2], uz[3], b2_0, b1_0, b0_0);
                                    pack4_uz24_to_3limbs_perm_rdna4(uz[4], uz[5], uz[6], uz[7], b2_1, b1_1, b0_1);
                                    vb0 = {(i32)b2_0, (i32)b2_1};
                                    vb1 = {(i32)b1_0, (i32)b1_1};
                                    vb2 = {(i32)b0_0, (i32)b0_1};
                                }

                                i32x2 act_b2 = ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B2_OFF))[g * 2u + half];
                                i32x2 act_b1 = skip_b1 ? (i32x2){0, 0} : ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B1_OFF))[g * 2u + half];
                                i32x2 act_b0 = b0_any  ? ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half] : (i32x2){0, 0};

                                i64 row_dot = 0LL;
                                i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
                                #pragma unroll
                                for (u32 s_ul = 0u; s_ul < n_w_limbs; ++s_ul) {
                                    u32 ul = __builtin_amdgcn_readfirstlane(s_ul);
                                    if (ul > 0u) row_dot = shl_i64_safe(row_dot, 8u);
                                    if (__builtin_amdgcn_ballot_w32((vb0[0] | vb0[1]) != 0) != 0u) {
                                        i32x8 c_hi = (ul == 0u)
                                            ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, act_b2, 1, vb0, zero_c, 0)
                                            : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, act_b2, 0, vb0, zero_c, 0);
                                        i32 hi_c = shl_i32_safe(c_hi[0], 8u);
                                        if (!skip_b1) {
                                            i32x8 c_mid = (ul == 0u)
                                                ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, act_b1, 1, vb0, zero_c, 0)
                                                : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, act_b1, 0, vb0, zero_c, 0);
                                            hi_c += c_mid[0];
                                        }
                                        row_dot += b0_any ? shl_i64_safe((i64)hi_c, 8u) : (i64)hi_c;
                                        if (b0_any) {
                                            i32x8 c_lo = (ul == 0u)
                                                ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, act_b0, 1, vb0, zero_c, 0)
                                                : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, act_b0, 0, vb0, zero_c, 0);
                                            row_dot += (i64)c_lo[0];
                                        }
                                    }
                                    vb0 = vb1; vb1 = vb2;
                                    if constexpr (USE_U128) vb2 = vb3;
                                }

                                bool any_tail = (__builtin_amdgcn_ballot_w32(my_has_tail) != 0u);
                                u32 m_lim = any_tail ? 17u : 1u;
                                u32 r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, r4 = 0u, r5 = 0u, r6 = 0u, r7 = 0u;
                                u64 ab2_64 = 0ULL, ab1_64 = 0ULL, ab0_64 = 0ULL;
                                if (any_tail) {
                                    r0 = saved_pe[0]; r1 = saved_pe[1]; r2 = saved_pe[2]; r3 = saved_pe[3];
                                    r4 = saved_pe[4]; r5 = saved_pe[5]; r6 = saved_pe[6]; r7 = saved_pe[7];
                                    ab2_64 = ((u64)(u32)act_b2[1] << 32u) | (u64)(u32)act_b2[0];
                                    ab1_64 = ((u64)(u32)act_b1[1] << 32u) | (u64)(u32)act_b1[0];
                                    ab0_64 = ((u64)(u32)act_b0[1] << 32u) | (u64)(u32)act_b0[0];
                                }
                                #pragma clang loop unroll(disable)
                                for (u32 s_m = 0u; s_m < m_lim; ++s_m) {
                                    u32 m_step = __builtin_amdgcn_readfirstlane(s_m);
                                    i64 m_prod = 0LL;
                                    i32 m_pexp = 0;
                                    if (m_step == 0u) {
                                        if (r_msb > -32000) {
                                            m_prod = row_dot;
                                            m_pexp = act_e + e_base;
                                        }
                                    } else {
                                        u32 t_step = m_step - 1u;
                                        u32 active_half = (t_step >= 8u) ? 1u : 0u;
                                        u32 jt = t_step & 7u;
                                        i64 my_prod = 0LL;
                                        i32 my_pexp = 0;
                                        if (half == active_half) {
                                            i32 pj = 0, ej = -32768;
                                            if (is_lpb7) {
                                                unpack_lpb7_saved_pe_rdna4<USE_U128>(r0, is_f16, pj, ej);
                                                r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                                            } else {
                                                pj = lds.w0_tmp.p[jt][lane];
                                                ej = lds.w0_tmp.e[jt][lane];
                                            }
                                            i32 b2j = sign_extend_i8((u32)ab2_64 & 0xFFu);
                                            u32 b1j = (u32)ab1_64 & 0xFFu;
                                            u32 b0j = (u32)ab0_64 & 0xFFu;
                                            ab2_64 >>= 8u; ab1_64 >>= 8u; ab0_64 >>= 8u;
                                            i32 qx = b0_any ? ((b2j << 16) | (i32)(b1j << 8u) | (i32)b0j) : ((b2j << 8) | (i32)b1j);
                                            if (pj != 0 && qx != 0 && ej < e_base) {
                                                u32 s = (u32)(e_base - ej);
                                                i32 rem_j = pj;
                                                if (s < 31u) {
                                                    u32 rm_mag = ((pj < 0) ? (u32)(-pj) : (u32)pj) & ((1u << s) - 1u);
                                                    rem_j = (pj < 0) ? -(i32)rm_mag : (i32)rm_mag;
                                                }
                                                my_prod = (i64)rem_j * (i64)qx;
                                                my_pexp = act_e + ej;
                                            }
                                        }
                                        u32 p_lo = (u32)my_prod;
                                        u32 p_hi = (u32)((u64)my_prod >> 32u);
                                        m_pexp = my_pexp;
                                        if (active_half != 0u) {
                                            p_lo = __builtin_amdgcn_permlanex16(p_lo, p_lo, 0x76543210u, 0xFEDCBA98u, false, true);
                                            p_hi = __builtin_amdgcn_permlanex16(p_hi, p_hi, 0x76543210u, 0xFEDCBA98u, false, true);
                                            m_pexp = (i32)__builtin_amdgcn_permlanex16((u32)m_pexp, (u32)m_pexp, 0x76543210u, 0xFEDCBA98u, false, true);
                                        }
                                        m_prod = (i64)(((u64)p_hi << 32u) | (u64)p_lo);
                                    }
                                    if (lane < 16u && (row_ld < M) && m_prod != 0LL) {
                                        if constexpr (USE_U128) {
                                            my_acc128 = sticky_superacc_i128_merge(my_acc128, sticky_superacc_i128_from_i64(m_prod, m_pexp));
                                        } else {
                                            my_acc = sticky_acc_i64_merge(my_acc, sticky_acc_i64_from_i64(m_prod, m_pexp));
                                        }
                                    }
                                }
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }

                    if (is_lpb7) _strict_barrier();
                    if (lane < 16u) {
                        if constexpr (USE_U128) {
                            lds.red128.hi[wave_id][lane] = my_acc128.hi;
                            lds.red128.lo[wave_id][lane] = my_acc128.lo;
                            lds.red128.sign_exp[wave_id][lane] = ((my_acc128.sign & 1u) << 31u) | ((u32)my_acc128.exp2 & 0xFFFFu);
                        } else {
                            lds.red64.sig[wave_id][lane] = my_acc.acc;
                            lds.red64.exp[wave_id][lane] = my_acc.exp2;
                        }
                    }
                    if (is_lpb7) _strict_barrier();

                    if (wave_id == 0u) {
                        CGPtr<u32> ep_pdesc = ptr_from_g_u32_pair_rdna4(
                            unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
                        u32 ep_row_off = unpack_ep_lane_rdna4(v_ep_pack, 2u);
                        CGPtr<u32> ep_bias_u32 = ptr_from_g_u32_pair_rdna4(
                            unpack_ep_lane_rdna4(v_ep_pack, 4u), unpack_ep_lane_rdna4(v_ep_pack, 5u));
                        GPtr<u32> ep_y_out_u32 = mut_ptr_from_g_u32_pair_rdna4(
                            unpack_ep_lane_rdna4(v_ep_pack, 6u), unpack_ep_lane_rdna4(v_ep_pack, 7u));
                        u32 ep_tot_sig32 = unpack_ep_lane_rdna4(v_ep_pack, 8u);
                        u32 ep_tot_ef    = unpack_ep_lane_rdna4(v_ep_pack, 9u);
                        u32 ep_dt_pk     = unpack_ep_lane_rdna4(v_ep_pack, 10u);
                        u32 ep_cflags    = unpack_ep_lane_rdna4(v_ep_pack, 11u);
                        u32 ep_rstr      = unpack_ep_lane_rdna4(v_ep_pack, 12u);
                        u32 ep_st_flags  = unpack_ep_lane_rdna4(v_ep_pack, 13u);

                        u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(ep_pdesc[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
                        bool per_row_comp_only = ((ep_st_flags & 2u) != 0u)
                            && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
                            && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
                        CGPtr<u32> row_sc_u32 = per_row_comp_only ? load_desc_ptr_g_u32_v3(ep_pdesc, LSI4_V3_DESC_SCALE_PTR_LO) : nullptr;
                        u32 row_sc_dt = per_row_comp_only ? (comp_cfg0 & 0xFFu) : 0u;
                        u32 out_dtype = (ep_dt_pk >> 16u) & 0xFFu;
                        u32 bias_dtype = (ep_dt_pk >> 24u) & 0xFFu;
                        bool acc_mode = (ep_cflags & LSI4_MC_CALL_ACCUMULATE) != 0u;
                        u32 eff_stride = (ep_rstr >= ep_row_off + M) ? ep_rstr : (ep_row_off + M);
                        u32 n_red_waves = is_lpb7 ? 8u : 1u;

                        if (lane < 16u && (row_ld < M)) {
                            StickyAccI64 v = sticky_acc_i64_zero();
                            StickySuperAccI128 v128 = sticky_superacc_i128_zero();
                            if constexpr (USE_U128) {
                                #pragma clang loop unroll(disable)
                                for (u32 w = 0u; w < n_red_waves; ++w) {
                                    u64 wh = lds.red128.hi[w][lane];
                                    u64 wl = lds.red128.lo[w][lane];
                                    if ((wh | wl) != 0ULL) {
                                        u32 se = lds.red128.sign_exp[w][lane];
                                        v128 = sticky_superacc_i128_merge(
                                            v128, StickySuperAccI128{se >> 31u, 0u, wh, wl, unpack_i16_from_lo16(se)});
                                    }
                                }
                            } else {
                                i32 min_we = 0x3FFFFFFF, max_we = -0x3FFFFFFF;
                                u64 or_mag = 0ULL;
                                #pragma clang loop unroll(disable)
                                for (u32 w = 0u; w < n_red_waves; ++w) {
                                    i64 sw = lds.red64.sig[w][lane];
                                    i32 ew = lds.red64.exp[w][lane];
                                    if (sw != 0LL) {
                                        or_mag |= u64_abs_i64(sw);
                                        if (ew < min_we) min_we = ew;
                                        if (ew > max_we) max_we = ew;
                                    }
                                }
                                if (or_mag != 0ULL && (max_we - min_we) <= 6 && (or_mag < (1ULL << 53u))) {
                                    i64 fast_s = 0LL;
                                    #pragma clang loop unroll(disable)
                                    for (u32 w = 0u; w < n_red_waves; ++w) {
                                        i64 sw = lds.red64.sig[w][lane];
                                        i32 ew = lds.red64.exp[w][lane];
                                        if (sw != 0LL) fast_s += shl_i64_safe(sw, (u32)(ew - min_we));
                                    }
                                    v = sticky_acc_i64_from_i64(fast_s, min_we);
                                } else if (or_mag != 0ULL) {
                                    #pragma clang loop unroll(disable)
                                    for (u32 w = 0u; w < n_red_waves; ++w) {
                                        StickyAccI64 wt{lds.red64.sig[w][lane], lds.red64.exp[w][lane]};
                                        if (wt.acc != 0LL) v = sticky_acc_i64_merge(v, wt);
                                    }
                                }
                            }

                            u32 tn_ep = unpack_ep_lane_rdna4(v_ptr_pack, 13u);
                            u32 dst_idx = tn_ep * eff_stride + ep_row_off + row_ld;
                            u32 nonfin_bits = 0u, zero_neg = 0u, rsc_bits = 0x3F800000u;
                            #pragma clang loop unroll(disable)
                            for (u32 step = 0u; step < 4u; ++step) {
                                if (step == 1u) {
                                    u64 comb_sig56 = 0ULL; i32 comb_exp = 0;
                                    u32 neg_sc = 0u, zero_sc = 0u, nf_sc = 0u;
                                    combine_post_sig32_and_row_sc_int(
                                        ep_tot_sig32, ep_tot_ef, row_sc_u32 != nullptr, rsc_bits,
                                        comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc);
                                    u32 s_zero = USE_U128 ? (((v128.hi | v128.lo) == 0ULL) ? 1u : 0u) : ((v.acc == 0LL) ? 1u : 0u);
                                    u32 s_neg  = USE_U128 ? (v128.sign & 1u) : ((v.acc < 0LL) ? 1u : 0u);
                                    if (nf_sc != 0u) {
                                        u32 lhs = (s_zero != 0u) ? (s_neg << 31u) : ((s_neg << 31u) | 0x3F800000u);
                                        nonfin_bits = ieee_nonfin_mul_bits_int(lhs, nf_sc);
                                        v = sticky_acc_i64_zero();
                                    } else if (zero_sc != 0u || s_zero != 0u) {
                                        v = sticky_acc_i64_zero();
                                        zero_neg = (s_neg ^ neg_sc) & 1u;
                                    } else if constexpr (USE_U128) {
                                        v = apply_int_post_scale_sig56_u128_to_i64(v128, comb_sig56, comb_exp, neg_sc);
                                    } else {
                                        v = apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc);
                                    }
                                    continue;
                                }
                                bool en = (step == 0u) ? (row_sc_u32 != nullptr)
                                        : ((step == 2u) ? (ep_bias_u32 != nullptr && bias_dtype != 0u) : acc_mode);
                                if (!en) continue;
                                CGPtr<u32> ld_ptr = (step == 0u) ? row_sc_u32 : ((step == 2u) ? ep_bias_u32 : (CGPtr<u32>)ep_y_out_u32);
                                u32 ld_dt = (step == 0u) ? row_sc_dt : ((step == 2u) ? bias_dtype : out_dtype);
                                u32 fbits = load_funnel_f32_bits_rdna4<!USE_U128>(ld_ptr, (step == 3u) ? dst_idx : row_ld, ld_dt);
                                if (step == 0u) { rsc_bits = fbits; continue; }
                                u32 fmag = fbits & 0x7FFFFFFFu;
                                if (nonfin_bits != 0u || fmag >= 0x7F800000u) {
                                    u32 lhs = (nonfin_bits != 0u) ? nonfin_bits : ((v.acc == 0LL) ? (zero_neg << 31u) : ((v.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                                    nonfin_bits = ieee_nonfin_add_bits_int(lhs, fbits);
                                } else if (fmag == 0u) {
                                    if (v.acc == 0LL) zero_neg &= (fbits >> 31u);
                                } else {
                                    v = sticky_acc_i64_merge(v, unpack_ieee_f32_bits_to_sticky_i64(fbits));
                                    if (v.acc == 0LL) zero_neg = 0u;
                                }
                            }

                            u32 enc = (nonfin_bits == 0u && v.acc == 0LL)
                                ? ((zero_neg != 0u) ? ((out_dtype == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
                                : encode_sticky_or_nonfin_to_dtype_int(v, nonfin_bits, out_dtype);

                            if (out_dtype == LSI4_GPU_DTYPE_F32) {
                                ep_y_out_u32[dst_idx] = enc;
                            } else {
                                atomic_write_g_u16_slot_v3(ep_y_out_u32, dst_idx, enc);
                            }
                        }
                    }
                    if (is_lpb7) _strict_barrier();
                    writelane_imm_funnel_rdna4<13u>(v_ptr_pack, unpack_ep_lane_rdna4(v_ptr_pack, 13u) + 1u);
                }
            }
            writelane_imm_funnel_rdna4<9u>(v_ptr_pack, unpack_ep_lane_rdna4(v_ptr_pack, 9u) + unpack_ep_lane_rdna4(v_ep_pack, 23u));
        }
        writelane_imm_funnel_rdna4<8u>(v_ptr_pack, unpack_ep_lane_rdna4(v_ptr_pack, 8u) + unpack_ep_lane_rdna4(v_ep_pack, 22u));
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// ExactFunnel Pass-3 & dense swizzled INT8 (subfmt 7) + Plane-B 8-Wave Matrix-Core kernel for non-FP32 dtypes.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_rdna4_funnel_subfmt7_p3_mc.
// Calls: run_rdna4_funnel_subfmt7_p3_entry_rdna4<false>.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_funnel_int8_pass3_mc(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_per_col,
    CGPtr<u32> __restrict__ act_nat_tiles_u32,
    CGPtr<u32> __restrict__ act_h64_tiles_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4FunnelSubfmt7P3Lds<false> lds;
    run_rdna4_funnel_subfmt7_p3_entry_rdna4<false>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_per_col,
        act_nat_tiles_u32, act_h64_tiles_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, N, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

// ExactFunnel Pass-3 & dense swizzled INT8 (subfmt 7) + Plane-B 8-Wave Matrix-Core kernel exclusively for FP32.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_rdna4_funnel_subfmt7_p3_fp32_mc.
// Calls: run_rdna4_funnel_subfmt7_p3_entry_rdna4<true>.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_funnel_int8_pass3_fp32_mc(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_per_col,
    CGPtr<u32> __restrict__ act_nat_tiles_u32,
    CGPtr<u32> __restrict__ act_h64_tiles_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4FunnelSubfmt7P3Lds<true> lds;
    run_rdna4_funnel_subfmt7_p3_entry_rdna4<true>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_per_col,
        act_nat_tiles_u32, act_h64_tiles_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, N, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

// 2,112-byte LDS layout (<= 2,560 B) for single-token (N = 1) K-parallel compact LPB7 Pass-3.
// Note: red64 (128 B) and red128 (192 B) fit strictly inside pb_buf[0] (264 B, wave 0 only),
// disjoint from pb_buf[1..7] ([264..2112), waves 1..7).
template <bool USE_U128>
union __attribute__((aligned(16))) Rdna4FunnelSubfmt7P3N1Lds {
    u32 pb_buf[8][66];
    struct {
        i64 sig[8];
        i32 exp[8];
        u32 nf[8];
    } red64;
    struct {
        u64 hi[8];
        u64 lo[8];
        u32 sign_exp[8];
        u32 nf[8];
    } red128;
};
static_assert(sizeof(Rdna4FunnelSubfmt7P3N1Lds<true>) == 2112u, "Pass-3 N=1 LDS must be 2,112 bytes");

// 5-step Wave32 inclusive prefix sum over 32 unsigned integers using 4 DPP row_shr steps + 1 permlanex16 (0 DS ops).
static __attribute__((always_inline)) u32 wave32_prefix_sum_u32_dpp_permlanex16_rdna4(u32 v, u32 lane) {
    v += (u32)__builtin_amdgcn_update_dpp(0, (i32)v, 0x111, 0xF, 0xF, true);
    v += (u32)__builtin_amdgcn_update_dpp(0, (i32)v, 0x112, 0xF, 0xF, true);
    v += (u32)__builtin_amdgcn_update_dpp(0, (i32)v, 0x114, 0xF, 0xF, true);
    v += (u32)__builtin_amdgcn_update_dpp(0, (i32)v, 0x118, 0xF, 0xF, true);
    u32 row0_tot = __builtin_amdgcn_permlanex16(v, v, 0xFFFFFFFFu, 0xFFFFFFFFu, false, true);
    return v + ((lane >= 16u) ? row0_tot : 0u);
}

// Zero-DS Wave32 32-lane exact signed 64-bit sum reduction using permlanex16 + permlane16 + DPP (0 DS ops).
static __attribute__((always_inline)) i64 wave32_sum_i64_zero_ds_rdna4(i64 v) {
    v = sum_halves_i64_permlanex16_rdna4(v);
    auto add_perm16 = [](i64 x, u32 slo, u32 shi) __attribute__((always_inline)) -> i64 {
        u32 lo = __builtin_amdgcn_permlane16((u32)x, (u32)x, slo, shi, false, true);
        u32 hi = __builtin_amdgcn_permlane16((u32)((u64)x >> 32u), (u32)((u64)x >> 32u), slo, shi, false, true);
        return x + (i64)(((u64)hi << 32u) | (u64)lo);
    };
    v = add_perm16(v, 0xFEDCBA98u, 0x76543210u);
    v = add_perm16(v, 0x32107654u, 0xBA98FEDCu);
    u32 d2_lo = (u32)__builtin_amdgcn_update_dpp(0, (i32)(u32)v, 0x4E, 0xF, 0xF, true);
    u32 d2_hi = (u32)__builtin_amdgcn_update_dpp(0, (i32)((u64)v >> 32u), 0x4E, 0xF, 0xF, true);
    v += (i64)(((u64)d2_hi << 32u) | (u64)d2_lo);
    u32 d1_lo = (u32)__builtin_amdgcn_update_dpp(0, (i32)(u32)v, 0xB1, 0xF, 0xF, true);
    u32 d1_hi = (u32)__builtin_amdgcn_update_dpp(0, (i32)((u64)v >> 32u), 0xB1, 0xF, 0xF, true);
    return v + (i64)(((u64)d1_hi << 32u) | (u64)d1_lo);
}

template <bool USE_U128>
static __attribute__((always_inline)) void run_rdna4_funnel_subfmt7_p3_n1_rdna4(
    __attribute__((address_space(3))) Rdna4FunnelSubfmt7P3N1Lds<USE_U128>& lds,
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_ptr,
    CGPtr<u32> __restrict__ x_raw_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32>  __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    u32 planes_len = (plan_desc_u32 != nullptr) ? __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN]) : 0u;
    if (planes_len == 0u || K == 0u || M == 0u || x_raw_u32 == nullptr || y_out_u32 == nullptr) return;

    u32 wg_y0 = __builtin_amdgcn_workgroup_id_y();
    u32 s_cf_init = __builtin_amdgcn_readfirstlane(call_flags);
    u32 sc_cap_init = s_cf_init >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 ns_v_init = (surv_indices != nullptr && n_surv_ptr != nullptr) ? __builtin_amdgcn_readfirstlane(n_surv_ptr[0]) : M;
    bool ov_dense_init = (surv_indices == nullptr) || (n_surv_ptr == nullptr) || (ns_v_init > sc_cap_init);
    u32 eff_cnt_init = ov_dense_init ? M : ns_v_init;
    if (wg_y0 >= eff_cnt_init) return;

    CGPtr<u32> mc_plan_init = load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
    if (mc_plan_init == nullptr) return;
    CGPtr<u32> tile_dir_init = load_desc_ptr_g_u32_v3(mc_plan_init, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    u32 bkt_cnt_init = __builtin_amdgcn_readfirstlane(mc_plan_init[LSI4_MC_WORD_BUCKET_COUNT]);
    if (bkt_cnt_init == 0u) return;

    u32 static_flags_init = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    bool has_plane_b = (static_flags_init & 1u) != 0u;
    bool inc_b = (s_cf_init & LSI4_FUNNEL_CALL_INCLUDE_PLANE_B) != 0u;
    CGPtr<u32> blk_dir_b_chk = (inc_b && has_plane_b) ? load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO) : nullptr;
    CGPtr<u32> b_u32_init = planes_u32;
    u32 b_len_init = planes_len, b_base = 0u;
    if (inc_b && has_plane_b) {
        resolve_v3_plane_b_view_g_rdna4(planes_u32, planes_len, plan_desc_u32, b_u32_init, b_len_init, b_base);
    }
    u32 b_max_words_init = (b_len_init + 3u) >> 2u;
    u32 raw_uni_b_off = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF]);
    u32 pb_plane_off_init = (raw_uni_b_off >= b_base) ? (raw_uni_b_off - b_base) : 0u;
    u32 s_M_init = __builtin_amdgcn_readfirstlane(M);
    u32 s_bpr_init = (__builtin_amdgcn_readfirstlane(K) + 63u) >> 6u;
    bool is_lpb7 = inc_b && has_plane_b && (blk_dir_b_chk == nullptr)
        && ((__builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_UNI_B_META]) & LSI4_GPU_BLK_META_ENC_MASK) == LSI4_GPU_ENC_SPLIT3_BF16)
        && (pb_plane_off_init + LSI4_FUNNEL_PLANE_B_HEADER_BYTES + (s_M_init + 1u) * 4u <= b_len_init);
    if (inc_b && has_plane_b && !is_lpb7) return;

    u32 lpb_m_rows_init = is_lpb7 ? s_M_init : 0u;
    u32 lpb_bpr_init    = is_lpb7 ? s_bpr_init : 0u;
    u32 lpb_blk_len_off_init = pb_plane_off_init + LSI4_FUNNEL_PLANE_B_HEADER_BYTES + (lpb_m_rows_init + 1u) * 4u;

    const u32 __attribute__((address_space(4))) * dp =
        (const u32 __attribute__((address_space(4))) *)__builtin_amdgcn_dispatch_ptr();
    u32 grid_dim_y_init = __builtin_amdgcn_readfirstlane(dp[4]);
    if (grid_dim_y_init == 0u) grid_dim_y_init = 1u;

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = opaque_u32_v(tid & 31u);

    u32 cfg4_init = __builtin_amdgcn_readfirstlane(mc_plan_init[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
    u32 p_off_init = __builtin_amdgcn_readfirstlane(mc_plan_init[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_PLANE_OFF]);
    u32 va_base_init = p_off_init + __builtin_amdgcn_readfirstlane(mc_plan_init[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
    u32 sc_base_init = p_off_init + __builtin_amdgcn_readfirstlane(mc_plan_init[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_SCALE_REL_OFF]);

    // Pack outer-loop and epilogue uniform scalars into 1 VGPR (0 SGPR spills).
    u32 v_pack = pack_funnel_ep_scalars_g_rdna4(
        lane,
        plan_desc_u32,
        __builtin_amdgcn_readfirstlane(row_offset),
        bias_u32,
        y_out_u32,
        __builtin_amdgcn_readfirstlane(tot_sig32),
        __builtin_amdgcn_readfirstlane(tot_exp_flags),
        __builtin_amdgcn_readfirstlane(dtypes_packed),
        s_cf_init | (ov_dense_init ? 16u : 0u),
        __builtin_amdgcn_readfirstlane(out_row_stride),
        static_flags_init | (is_lpb7 ? 0x100u : 0u));
    {
        u64 p_sv = (u64)surv_indices, p_mc = (u64)mc_plan_init, p_td = (u64)tile_dir_init, p_bu = (u64)b_u32_init;
        writelane_imm_funnel_rdna4<3u>(v_pack, lpb_blk_len_off_init);
        writelane_imm_funnel_rdna4<14u>(v_pack, (u32)p_sv);
        writelane_imm_funnel_rdna4<15u>(v_pack, (u32)(p_sv >> 32u));
        writelane_imm_funnel_rdna4<16u>(v_pack, (u32)p_mc);
        writelane_imm_funnel_rdna4<17u>(v_pack, (u32)(p_mc >> 32u));
        writelane_imm_funnel_rdna4<18u>(v_pack, (u32)p_td);
        writelane_imm_funnel_rdna4<19u>(v_pack, (u32)(p_td >> 32u));
        writelane_imm_funnel_rdna4<20u>(v_pack, (u32)p_bu);
        writelane_imm_funnel_rdna4<21u>(v_pack, (u32)(p_bu >> 32u));
        writelane_imm_funnel_rdna4<22u>(v_pack, grid_dim_y_init);
        writelane_imm_funnel_rdna4<23u>(v_pack, eff_cnt_init);
        writelane_imm_funnel_rdna4<24u>(v_pack, pb_plane_off_init);
        writelane_imm_funnel_rdna4<25u>(v_pack, lpb_m_rows_init);
        writelane_imm_funnel_rdna4<26u>(v_pack, lpb_bpr_init);
        writelane_imm_funnel_rdna4<27u>(v_pack, b_max_words_init);
        writelane_imm_funnel_rdna4<28u>(v_pack, bkt_cnt_init);
        writelane_imm_funnel_rdna4<29u>(v_pack, va_base_init);
        writelane_imm_funnel_rdna4<30u>(v_pack, sc_base_init);
        writelane_imm_funnel_rdna4<31u>(v_pack, cfg4_init);
    }

    u32 s_dt_init = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 act_dt_init = (s_dt_init >> 8u) & 0xFFu;
    bool is_f16 = (!USE_U128) && ((s_dt_init & 0xFFu) == LSI4_GPU_DTYPE_F16);
    u32 E_bits = USE_U128 ? 8u : (is_f16 ? 5u : 8u);
    u32 P_bits = USE_U128 ? 23u : (is_f16 ? 10u : 7u);
    constexpr u32 W_raw = USE_U128 ? 32u : 16u;
    i32 max_fast_span = USE_U128 ? 7 : (is_f16 ? 20 : 23);
    i32 e_bias_ieee = is_f16 ? 15 : 127;
    u32 num_b64 = (K + 63u) >> 6u;

    auto resolve_slot_row = [&](u32 sl) __attribute__((always_inline)) -> u32 {
        u32 cf_s = unpack_ep_lane_rdna4(v_pack, 11u);
        if ((cf_s & 16u) != 0u) return (sl < M) ? sl : 0xFFFFFFFFu;
        const u32 __attribute__((address_space(4))) * sv_s =
            (const u32 __attribute__((address_space(4))) *)ptr_from_g_u32_pair_rdna4(
                unpack_ep_lane_rdna4(v_pack, 14u), unpack_ep_lane_rdna4(v_pack, 15u));
        u32 r_idx = __builtin_amdgcn_readfirstlane(sv_s[sl]);
        u32 ro_s = unpack_ep_lane_rdna4(v_pack, 2u);
        if ((cf_s & LSI4_FUNNEL_CALL_FILTER_ROW_RANGE) != 0u) {
            return (r_idx >= ro_s && r_idx < ro_s + M) ? (r_idx - ro_s) : 0xFFFFFFFFu;
        }
        return (r_idx < M) ? r_idx : 0xFFFFFFFFu;
    };
    bool fast_aligned_b_meta = ((unpack_ep_lane_rdna4(v_pack, 13u) & 0x100u) != 0u)
        && (num_b64 <= unpack_ep_lane_rdna4(v_pack, 26u))
        && (num_b64 <= 64u)
        && (unpack_ep_lane_rdna4(v_pack, 27u) > 0u)
        && ((unpack_ep_lane_rdna4(v_pack, 24u) & 3u) == 0u)
        && ((unpack_ep_lane_rdna4(v_pack, 26u) & 3u) == 0u);
    auto issue_fast_b_meta_pf = [&](u32 r_ld) __attribute__((always_inline)) -> u32 {
        u32 bpr_s = unpack_ep_lane_rdna4(v_pack, 26u);
        u32 b_mw = unpack_ep_lane_rdna4(v_pack, 27u);
        bool ok_s = fast_aligned_b_meta && (r_ld < unpack_ep_lane_rdna4(v_pack, 25u));
        if (!ok_s) return 0u;
        CGPtr<u32> b_p = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 20u), unpack_ep_lane_rdna4(v_pack, 21u));
        u32 pb_off = unpack_ep_lane_rdna4(v_pack, 24u);
        u32 r_bl = unpack_ep_lane_rdna4(v_pack, 3u) + r_ld * bpr_s;
        u32 meta_lane = ((lane * 4u) < num_b64) ? lane : 0u;
        u32 rd_bo = (lane == 16u) ? (pb_off + LSI4_FUNNEL_PLANE_B_HEADER_BYTES + r_ld * 4u) : (r_bl + meta_lane * 4u);
        return b_p[__builtin_elementwise_min(rd_bo >> 2u, b_mw - 1u)];
    };

    // Prefetch first surviving row's metadata before decoding x[0..K) into xc0..xc7.
    u32 pf_row_ld = resolve_slot_row(wg_y0);
    u32 pf_rd_val = issue_fast_b_meta_pf(pf_row_ld);

    // Pre-decode finite BF16/FP16 activation vector x[0..K) once per persistent workgroup when K <= 2048.
    bool can_cache_x4 = (!USE_U128) && (num_b64 <= 32u)
        && (act_dt_init == LSI4_GPU_DTYPE_BF16 || act_dt_init == LSI4_GPU_DTYPE_F16);
    u32 xc0 = 0u, xc1 = 0u, xc2 = 0u, xc3 = 0u;
    u32 xc4 = 0u, xc5 = 0u, xc6 = 0u, xc7 = 0u;
    if constexpr (!USE_U128) {
        if (can_cache_x4) {
            u32 any_nf = 0u;
            #pragma clang loop unroll(disable)
            for (u32 ei = 0u; ei < 8u; ++ei) {
                u32 ck = (wave_id + ((ei >> 1u) * 8u)) * 64u + (lane << 1u) + (ei & 1u);
                u32 pk_x = 0u;
                if (ck < K) {
                    ActDyadicElem el = unpack_act_elem_dyadic_g_rdna4(x_raw_u32, ck, act_dt_init);
                    any_nf |= el.nonfin;
                    if (el.sig24 != 0u && el.nonfin == 0u) {
                        u32 sig11 = el.sig24 >> 13u;
                        u32 eb16 = (u32)(el.exp_top - 23 + 16384) & 0xFFFFu;
                        pk_x = sig11 | ((el.sign & 1u) << 11u) | (eb16 << 16u);
                    }
                }
                if (ei == 0u) xc0 = pk_x;
                else if (ei == 1u) xc1 = pk_x;
                else if (ei == 2u) xc2 = pk_x;
                else if (ei == 3u) xc3 = pk_x;
                else if (ei == 4u) xc4 = pk_x;
                else if (ei == 5u) xc5 = pk_x;
                else if (ei == 6u) xc6 = pk_x;
                else xc7 = pk_x;
            }
            if (__builtin_amdgcn_ballot_w32(any_nf != 0u) != 0u) {
                can_cache_x4 = false;
            }
        }
    }

    #pragma clang loop unroll(disable)
    for (u32 slot = wg_y0; slot < unpack_ep_lane_rdna4(v_pack, 23u); slot += unpack_ep_lane_rdna4(v_pack, 22u)) {
        u32 row_ld = pf_row_ld;
        u32 rd_val_cur = pf_rd_val;
        u32 nx_slot = slot + unpack_ep_lane_rdna4(v_pack, 22u);
        if (row_ld >= M) {
            if (nx_slot < unpack_ep_lane_rdna4(v_pack, 23u)) {
                pf_row_ld = resolve_slot_row(nx_slot);
                pf_rd_val = issue_fast_b_meta_pf(pf_row_ld);
            } else {
                pf_row_ld = 0xFFFFFFFFu;
                pf_rd_val = 0u;
            }
            continue;
        }

        StickyAccI64 my_acc = sticky_acc_i64_zero();
        StickySuperAccI128 my_acc128 = sticky_superacc_i128_zero();
        u32 wave_nf_bits = 0u;

        u32 bpr_cur = unpack_ep_lane_rdna4(v_pack, 26u);
        u32 b_mw_row = unpack_ep_lane_rdna4(v_pack, 27u);
        bool row_b_valid = ((unpack_ep_lane_rdna4(v_pack, 13u) & 0x100u) != 0u)
            && (row_ld < unpack_ep_lane_rdna4(v_pack, 25u))
            && (num_b64 <= bpr_cur) && (b_mw_row > 0u);
        u32 row_bl_off = unpack_ep_lane_rdna4(v_pack, 3u) + row_ld * bpr_cur;
        bool w_fast_b = row_b_valid && fast_aligned_b_meta;
        u32 w_abs_row0 = 0u;
        u32 w_pk = 0u;
        u32 w_base_o = 0u;
        u32 cb_body_off = 0u;

        if (w_fast_b) {
            u32 pb_off = unpack_ep_lane_rdna4(v_pack, 24u);
            u32 r_off = (u32)__builtin_amdgcn_readlane((i32)rd_val_cur, 16);
            w_abs_row0 = __builtin_amdgcn_readfirstlane(pb_off + r_off);
            bool active_q = (lane < 16u) && ((lane * 4u) < num_b64);
            w_pk = active_q ? rd_val_cur : 0u;
            u32 q_sum = active_q ? (4u + sum_u8_pack4_rdna4(w_pk)) : 0u;
            u32 inc_q = wave32_prefix_sum_u32_dpp_permlanex16_rdna4(q_sum, lane);
            w_base_o = inc_q - q_sum;
        } else if (row_b_valid && wave_id < num_b64) {
            CGPtr<u32> b_p = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 20u), unpack_ep_lane_rdna4(v_pack, 21u));
            u32 pb_off = unpack_ep_lane_rdna4(v_pack, 24u);
            u32 r_off = __builtin_amdgcn_readfirstlane(funnel_u32_at_byte_clamped(b_p, b_mw_row, pb_off + LSI4_FUNNEL_PLANE_B_HEADER_BYTES + row_ld * 4u));
            u32 lm0 = (wave_id > 0u) ? __builtin_amdgcn_readfirstlane(funnel_u32_at_byte_clamped(b_p, b_mw_row, row_bl_off)) : 0u;
            u32 lm1 = (wave_id > 4u) ? __builtin_amdgcn_readfirstlane(funnel_u32_at_byte_clamped(b_p, b_mw_row, row_bl_off + 4u)) : 0u;
            u32 c0 = (wave_id < 4u) ? wave_id : 4u;
            u32 m0 = (c0 >= 4u) ? 0xFFFFFFFFu : ((1u << (c0 * 8u)) - 1u);
            u32 c1 = (wave_id > 4u) ? (wave_id - 4u) : 0u;
            u32 m1 = (c1 == 0u) ? 0u : ((1u << (c1 * 8u)) - 1u);
            cb_body_off = __builtin_amdgcn_readfirstlane(
                pb_off + r_off + wave_id + sum_u8_pack4_rdna4(lm0 & m0) + sum_u8_pack4_rdna4(lm1 & m1));
        }

        CGPtr<u32> tile_dir_row = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 18u), unpack_ep_lane_rdna4(v_pack, 19u));
        u32 cfg4_row = unpack_ep_lane_rdna4(v_pack, 31u);
        bool fast_pb_pipe = w_fast_b && (wave_id < num_b64);
        bool fast_pa_b0 = fast_pb_pipe
            && ((tile_dir_row == nullptr) || (unpack_ep_lane_rdna4(v_pack, 28u) == 1u))
            && ((cfg4_row & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8);
        auto resolve_pa_b0_meta = [&](u32 tid_q, u32& t_idx_out) __attribute__((always_inline)) -> u32 {
            u32 sc_align2 = (unpack_ep_lane_rdna4(v_pack, 30u) + (row_ld & 15u)) & 3u;
            if (tile_dir_row == nullptr) {
                t_idx_out = tid_q;
                return 1u | (sc_align2 << 4u);
            }
            const u32 __attribute__((address_space(4))) * td_s =
                (const u32 __attribute__((address_space(4))) *)tile_dir_row;
            u32 raw_ti = __builtin_amdgcn_readfirstlane(td_s[tid_q * 2u + 0u]);
            u32 bm = __builtin_amdgcn_readfirstlane(td_s[tid_q * 2u + 1u]);
            bool ok = (((bm >> 8u) & 0xFFu) != LSI4_GPU_TILE_SUBFMT_ZERO) && ((bm & 0xFFu) == 0u);
            t_idx_out = ok ? raw_ti : 0u;
            return ok ? (1u | (sc_align2 << 4u)) : 0u;
        };

        // Issue cb = wave_id Plane-A (GDDR6) loads first, then Plane-B (PCIe) load, then next surviving
        // row's metadata prefetch last so cb_it == 0 consumes (sc_raw, qw) at s_wait_loadcnt 0x2 while
        // Plane-B and nx_slot metadata remain in flight.
        CGPtr<u32> raw_b_pf = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 20u), unpack_ep_lane_rdna4(v_pack, 21u));
        CGPtr<u32> safe_b_pf = (b_mw_row > 0u) ? raw_b_pf : planes_u32;
        u32 safe_pb0 = 0u, safe_sc0 = 0u, safe_oq0 = 0u;
        u32 pf_pa_meta = 0u;
        if (fast_pb_pipe) {
            u32 q_lane0 = wave_id >> 2u;
            u32 q_sub0 = wave_id & 3u;
            u32 pk0 = (u32)__builtin_amdgcn_readlane((i32)w_pk, (i32)q_lane0);
            u32 bo0 = (u32)__builtin_amdgcn_readlane((i32)w_base_o, (i32)q_lane0);
            u32 sm0 = (q_sub0 == 0u) ? 0u : ((1u << (q_sub0 * 8u)) - 1u);
            u32 boff0 = __builtin_amdgcn_readfirstlane(w_abs_row0 + bo0 + q_sub0 + sum_u8_pack4_rdna4(pk0 & sm0));
            u32 nb0 = ((pk0 >> (q_sub0 * 8u)) & 0xFFu) + 1u;
            u32 nw0 = __builtin_amdgcn_readfirstlane(((boff0 & 3u) + nb0 + 3u) >> 2u);
            u32 lane_pb0 = (lane < nw0) ? lane : 0u;
            safe_pb0 = __builtin_elementwise_min((boff0 >> 2u) + lane_pb0, b_mw_row - 1u);
        }
        if (fast_pa_b0) {
            u32 tid0 = (row_ld >> 4u) * num_b64 + wave_id;
            u32 t_idx0 = 0u;
            pf_pa_meta = resolve_pa_b0_meta(tid0, t_idx0);
            if ((pf_pa_meta & 1u) != 0u) {
                u32 va_sl0 = (cfg4_row >> 16u) & 0xFFu;
                u32 va_off0 = unpack_ep_lane_rdna4(v_pack, 29u) + t_idx0 * va_sl0 * 256u;
                u32 sc_off0 = unpack_ep_lane_rdna4(v_pack, 30u) + t_idx0 * 16u + (row_ld & 15u);
                u32 oq0 = va_off0 + (lane >> 3u) * 256u + ((((lane >> 2u) & 1u) << 4u) | (row_ld & 15u)) * 8u + ((lane >> 1u) & 1u) * 4u;
                safe_sc0 = __builtin_amdgcn_readfirstlane(sc_off0 >> 2u);
                safe_oq0 = oq0 >> 2u;
            }
        }
        u32 pf_sc_raw = planes_u32[safe_sc0];
        u32 pf_qw = planes_u32[safe_oq0];
        __builtin_amdgcn_sched_barrier(0);
        u32 pf_pb_w0 = safe_b_pf[safe_pb0];
        __builtin_amdgcn_sched_barrier(0);
        if (nx_slot < unpack_ep_lane_rdna4(v_pack, 23u)) {
            pf_row_ld = resolve_slot_row(nx_slot);
            pf_rd_val = issue_fast_b_meta_pf(pf_row_ld);
        } else {
            pf_row_ld = 0xFFFFFFFFu;
            pf_rd_val = 0u;
        }
        __builtin_amdgcn_sched_barrier(0);

        u32 cb_it = 0u;
        #pragma clang loop unroll(disable)
        for (u32 cb = wave_id; cb < num_b64; cb += 8u, ++cb_it) {
            u32 cur_body_off = cb_body_off;
            u32 w_base = 0u, need_words = 0u;
            CGPtr<u32> b_u32 = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 20u), unpack_ep_lane_rdna4(v_pack, 21u));
            u32 b_max_words = unpack_ep_lane_rdna4(v_pack, 27u);
            if (row_b_valid) {
                u32 cur_bit_bytes = 0u;
                if (w_fast_b) {
                    u32 q_lane = cb >> 2u;
                    u32 q_sub = cb & 3u;
                    u32 pk_c = (u32)__builtin_amdgcn_readlane((i32)w_pk, (i32)q_lane);
                    u32 bo_c = (u32)__builtin_amdgcn_readlane((i32)w_base_o, (i32)q_lane);
                    u32 sub_mask = (q_sub == 0u) ? 0u : ((1u << (q_sub * 8u)) - 1u);
                    u32 rel_c = bo_c + q_sub + sum_u8_pack4_rdna4(pk_c & sub_mask);
                    cur_body_off = __builtin_amdgcn_readfirstlane(w_abs_row0 + rel_c);
                    cur_bit_bytes = ((pk_c >> (q_sub * 8u)) & 0xFFu) + 1u;
                } else {
                    u32 sl0 = __builtin_amdgcn_readfirstlane(funnel_u32_at_byte_clamped(b_u32, b_max_words, row_bl_off + cb));
                    cur_bit_bytes = (sl0 & 0xFFu) + 1u;
                    if (cb + 8u < num_b64) {
                        u32 sl1 = __builtin_amdgcn_readfirstlane(funnel_u32_at_byte_clamped(b_u32, b_max_words, row_bl_off + cb + 4u));
                        cb_body_off = __builtin_amdgcn_readfirstlane(
                            cur_body_off + 8u + sum_u8_pack4_rdna4(sl0) + sum_u8_pack4_rdna4(sl1));
                    }
                }
                w_base = cur_body_off >> 2u;
                need_words = __builtin_amdgcn_readfirstlane(((cur_body_off & 3u) + cur_bit_bytes + 3u) >> 2u);
            }

            u32 r_in_tile = row_ld & 15u;
            u32 g_c = lane >> 3u;
            u32 half_c = (lane >> 2u) & 1u;
            u32 word_c = (lane >> 1u) & 1u;
            u32 hi16_c = (lane & 1u) << 4u;

            u32 tile_id_a = (row_ld >> 4u) * num_b64 + cb;
            u32 va_tile_off = 0u, sc_byte_off = 0u;
            bool ok_a = false;
            if (__builtin_expect(fast_pa_b0, 1)) {
                ok_a = (pf_pa_meta & 1u) != 0u;
                sc_byte_off = pf_pa_meta >> 4u;
            } else {
                CGPtr<u32> tile_dir_u32 = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 18u), unpack_ep_lane_rdna4(v_pack, 19u));
                if (tile_dir_u32 == nullptr) {
                    u32 cfg4_0 = unpack_ep_lane_rdna4(v_pack, 31u);
                    if ((cfg4_0 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) {
                        u32 va_slices_0 = (cfg4_0 >> 16u) & 0xFFu;
                        va_tile_off = unpack_ep_lane_rdna4(v_pack, 29u) + tile_id_a * va_slices_0 * 256u;
                        sc_byte_off = unpack_ep_lane_rdna4(v_pack, 30u) + tile_id_a * 16u + r_in_tile;
                        ok_a = true;
                    }
                } else {
                    const u32 __attribute__((address_space(4))) * td_s =
                        (const u32 __attribute__((address_space(4))) *)tile_dir_u32;
                    u32 t_idx_a = __builtin_amdgcn_readfirstlane(td_s[tile_id_a * 2u + 0u]);
                    u32 bm = __builtin_amdgcn_readfirstlane(td_s[tile_id_a * 2u + 1u]);
                    u32 dir_sub_a = (bm >> 8u) & 0xFFu;
                    u32 b_idx_a = bm & 0xFFu;
                    if (dir_sub_a != LSI4_GPU_TILE_SUBFMT_ZERO && b_idx_a < unpack_ep_lane_rdna4(v_pack, 28u)) {
                        if (__builtin_expect(b_idx_a == 0u, 1)) {
                            u32 cfg4_0 = unpack_ep_lane_rdna4(v_pack, 31u);
                            if ((cfg4_0 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) {
                                u32 va_slices_0 = (cfg4_0 >> 16u) & 0xFFu;
                                va_tile_off = unpack_ep_lane_rdna4(v_pack, 29u) + t_idx_a * va_slices_0 * 256u;
                                sc_byte_off = unpack_ep_lane_rdna4(v_pack, 30u) + t_idx_a * 16u + r_in_tile;
                                ok_a = true;
                            }
                        } else {
                            CGPtr<u32> mc_plan_u32 = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 16u), unpack_ep_lane_rdna4(v_pack, 17u));
                            u32 bbase_a = LSI4_MC_HEADER_WORDS + b_idx_a * LSI4_MC_BUCKET_WORDS;
                            u32 cfg4_a = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase_a + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                            if ((cfg4_a & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) {
                                u32 va_sl = (cfg4_a >> 16u) & 0xFFu;
                                u32 po = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase_a + LSI4_MC_BUCKET_PLANE_OFF]);
                                u32 vr = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase_a + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
                                u32 sr = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase_a + LSI4_MC_BUCKET_SCALE_REL_OFF]);
                                va_tile_off = po + vr + t_idx_a * va_sl * 256u;
                                sc_byte_off = po + sr + t_idx_a * 16u + r_in_tile;
                                ok_a = true;
                            }
                        }
                    }
                }
            }
            u32 off_q = va_tile_off + g_c * 256u + ((half_c << 4u) | r_in_tile) * 8u + word_c * 4u;
            u32 pb_w0 = pf_pb_w0;
            u32 sc_raw = ok_a ? pf_sc_raw : 0u;
            u32 qw = ok_a ? pf_qw : 0u;
            if (__builtin_expect(!fast_pb_pipe, 0)) {
                u32 idx0 = w_base + lane;
                pb_w0 = (row_b_valid && lane < need_words && idx0 < b_max_words) ? b_u32[idx0] : 0u;
            }
            if (!fast_pa_b0) {
                u32 safe_sc_cur = __builtin_amdgcn_readfirstlane(ok_a ? (sc_byte_off >> 2u) : 0u);
                u32 safe_qw_cur = ok_a ? (off_q >> 2u) : 0u;
                sc_raw = planes_u32[safe_sc_cur];
                qw = planes_u32[safe_qw_cur];
                if (!ok_a) {
                    sc_raw = 0u;
                    qw = 0u;
                }
            }
            u32 e_top_a = ok_a ? ((__builtin_amdgcn_readfirstlane(sc_raw) >> ((sc_byte_off & 3u) << 3u)) & 0xFFu) : 0u;

            u32 qpair16 = qw >> hi16_c;
            i32 q8_0 = sign_extend_i8(qpair16 & 0xFFu);
            i32 q8_1 = sign_extend_i8((qpair16 >> 8u) & 0xFFu);

            u32 aq0 = (q8_0 < 0) ? (u32)(-q8_0) : (u32)q8_0;
            u32 aq1 = (q8_1 < 0) ? (u32)(-q8_1) : (u32)q8_1;
            u32 m0 = (aq0 != 0u) ? (31u - (u32)__builtin_clz(aq0)) : 0u;
            u32 m1 = (aq1 != 0u) ? (31u - (u32)__builtin_clz(aq1)) : 0u;
            u32 bw0 = (q8_0 == 0) ? W_raw : (P_bits - m0);
            u32 bw1 = (q8_1 == 0) ? W_raw : (P_bits - m1);
            u32 pair_bw = bw0 + bw1;

            u32 init_bit_off = (cur_body_off & 3u) << 3u;
            u32 inc_bw = wave32_prefix_sum_u32_dpp_permlanex16_rdna4(pair_bw, lane);
            u32 bp0 = init_bit_off + (inc_bw - pair_bw);
            u32 bp1 = bp0 + bw0;
            u32 act_dt_cur = (unpack_ep_lane_rdna4(v_pack, 10u) >> 8u) & 0xFFu;
            u32 x_pk0 = (cb_it == 0u) ? xc0 : ((cb_it == 1u) ? xc2 : ((cb_it == 2u) ? xc4 : xc6));
            u32 x_pk1 = (cb_it == 0u) ? xc1 : ((cb_it == 1u) ? xc3 : ((cb_it == 2u) ? xc5 : xc7));

            if (row_b_valid) {
                lds.pb_buf[wave_id][lane] = (lane < need_words && (w_base + lane) < b_max_words) ? pb_w0 : 0u;
                if (__builtin_expect(need_words > 32u, 0)) {
                    u32 l1 = 32u + lane;
                    u32 idx1 = w_base + l1;
                    lds.pb_buf[wave_id][l1] = (l1 < need_words && idx1 < b_max_words) ? b_u32[idx1] : 0u;
                    if (need_words > 64u && lane == 0u) {
                        u32 idx2 = w_base + 64u;
                        lds.pb_buf[wave_id][64u] = (idx2 < b_max_words) ? b_u32[idx2] : 0u;
                    }
                }
                if (__builtin_expect(need_words >= 32u && need_words <= 65u, 0) && lane == 0u) {
                    lds.pb_buf[wave_id][need_words] = 0u;
                }
                _wave32_lds_fence();
            }

            // Issue next cb + 8 async non-blocking Plane-A (GDDR6) + Plane-B (PCIe) loads strictly when
            // cb + 8 < num_b64 (0 dummy tail loads, and Plane-A precedes Plane-B in loadcnt so clz + DPP
            // prefix-sum runs at s_wait_loadcnt 0x1 while Plane-B arrives over PCIe 5.0 x16).
            if (cb + 8u < num_b64) {
                u32 cb_nx = __builtin_amdgcn_readfirstlane(cb + 8u);
                u32 safe_sc_n = 0u;
                u32 safe_oq_n = 0u;
                if (fast_pa_b0) {
                    u32 tid_n = (row_ld >> 4u) * num_b64 + cb_nx;
                    u32 t_idx_n = 0u;
                    pf_pa_meta = resolve_pa_b0_meta(tid_n, t_idx_n);
                    if ((pf_pa_meta & 1u) != 0u) {
                        u32 va_sl_n = (cfg4_row >> 16u) & 0xFFu;
                        u32 va_off_n = unpack_ep_lane_rdna4(v_pack, 29u) + t_idx_n * va_sl_n * 256u;
                        u32 sc_off_n = unpack_ep_lane_rdna4(v_pack, 30u) + t_idx_n * 16u + r_in_tile;
                        u32 oq_n = va_off_n + g_c * 256u + ((half_c << 4u) | r_in_tile) * 8u + word_c * 4u;
                        safe_sc_n = __builtin_amdgcn_readfirstlane(sc_off_n >> 2u);
                        safe_oq_n = oq_n >> 2u;
                    }
                }
                pf_sc_raw = planes_u32[safe_sc_n];
                pf_qw = planes_u32[safe_oq_n];
                __builtin_amdgcn_sched_barrier(0);
                if (fast_pb_pipe) {
                    u32 q_lane_n = cb_nx >> 2u;
                    u32 q_sub_n = cb_nx & 3u;
                    u32 pk_n = (u32)__builtin_amdgcn_readlane((i32)w_pk, (i32)q_lane_n);
                    u32 bo_n = (u32)__builtin_amdgcn_readlane((i32)w_base_o, (i32)q_lane_n);
                    u32 sm_n = (q_sub_n == 0u) ? 0u : ((1u << (q_sub_n * 8u)) - 1u);
                    u32 boff_n = __builtin_amdgcn_readfirstlane(w_abs_row0 + bo_n + q_sub_n + sum_u8_pack4_rdna4(pk_n & sm_n));
                    u32 nb_n = ((pk_n >> (q_sub_n * 8u)) & 0xFFu) + 1u;
                    u32 nw_n = __builtin_amdgcn_readfirstlane(((boff_n & 3u) + nb_n + 3u) >> 2u);
                    u32 lane_pbn = (lane < nw_n) ? lane : 0u;
                    u32 safe_pb_i = __builtin_elementwise_min((boff_n >> 2u) + lane_pbn, b_max_words - 1u);
                    pf_pb_w0 = safe_b_pf[safe_pb_i];
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            auto eval_one_col = [&](i32 q8, u32 aq, u32 m_b, u32 bw, u32 bp, u32 col_k, u32 x_pk,
                                    i64& out_prod, i32& out_exp, u32& out_nf) __attribute__((always_inline)) {
                out_prod = 0LL;
                out_exp = 0;
                out_nf = 0u;
                if (col_k >= K) return;
                u32 val_bits = 0u;
                if (row_b_valid) {
                    u32 wi = bp >> 5u;
                    u32 bs = bp & 31u;
                    u32 w_lo = lds.pb_buf[wave_id][wi];
                    u32 w_hi = lds.pb_buf[wave_id][wi + 1u];
                    val_bits = funnel_shr32_no_alignbit_rdna4(w_hi, w_lo, bs);
                    if constexpr (USE_U128) {
                        u32 mask = (bw >= 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
                        val_bits &= mask;
                    } else {
                        val_bits &= (1u << bw) - 1u;
                    }
                }
                u32 sgn_q = (q8 < 0) ? 1u : 0u;
                u32 lo_b = P_bits - m_b;
                u32 exp_ieee = (u32)((i32)e_top_a - 141 + e_bias_ieee + (i32)m_b);
                u32 mant = ((aq & ((1u << m_b) - 1u)) << lo_b) | val_bits;
                u32 rec_ieee = (sgn_q << (E_bits + P_bits)) | (exp_ieee << P_bits) | mant;
                u32 ieee_raw = (q8 != 0) ? rec_ieee : val_bits;

                i32 p_w = 0, e_w = -32768, dummy_msb = 0;
                decode_lpb7_raw_to_pe_rdna4<USE_U128>(ieee_raw, is_f16, p_w, e_w, dummy_msb);
                if constexpr (!USE_U128) {
                    if (can_cache_x4) {
                        u32 sig24 = (x_pk & 0x7FFu) << 13u;
                        if (p_w != 0 && sig24 != 0u) {
                            i32 p_x = ((x_pk & 0x800u) != 0u) ? -(i32)sig24 : (i32)sig24;
                            out_prod = (i64)p_w * (i64)p_x;
                            out_exp = e_w + ((i32)(x_pk >> 16u) - 16384);
                        }
                        return;
                    }
                }
                ActDyadicElem el = unpack_act_elem_dyadic_g_rdna4(x_raw_u32, col_k, act_dt_cur);
                if (el.nonfin != 0u) {
                    u32 x_f32 = load_funnel_f32_bits_rdna4<true>(x_raw_u32, col_k, act_dt_cur);
                    u32 w_sign = USE_U128 ? (ieee_raw & 0x80000000u) : ((ieee_raw & 0x8000u) << 16u);
                    u32 w_f32 = (p_w == 0) ? w_sign : (w_sign | 0x3F800000u);
                    out_nf = ieee_nonfin_mul_bits_int(w_f32, x_f32);
                } else if (p_w != 0 && el.sig24 != 0u) {
                    i32 p_x = (el.sign != 0u) ? -(i32)el.sig24 : (i32)el.sig24;
                    out_prod = (i64)p_w * (i64)p_x;
                    out_exp = e_w + (el.exp_top - 23);
                }
            };

            u32 col0 = cb * 64u + (lane << 1u);
            i64 prod0 = 0LL, prod1 = 0LL;
            i32 exp0 = 0, exp1 = 0;
            u32 nf0 = 0u, nf1 = 0u;
            eval_one_col(q8_0, aq0, m0, bw0, bp0, col0, x_pk0, prod0, exp0, nf0);
            eval_one_col(q8_1, aq1, m1, bw1, bp1, col0 | 1u, x_pk1, prod1, exp1, nf1);

            if (!can_cache_x4 && __builtin_amdgcn_ballot_w32((nf0 | nf1) != 0u) != 0u) {
                #pragma clang loop unroll(disable)
                for (u32 s_el = 0u; s_el < 64u; ++s_el) {
                    u32 el_idx = __builtin_amdgcn_readfirstlane(s_el);
                    u32 nf_sel = ((el_idx & 1u) == 0u) ? nf0 : nf1;
                    u32 nf_cur = (u32)__builtin_amdgcn_readlane((i32)nf_sel, (i32)(el_idx >> 1u));
                    if (lane == 0u && nf_cur != 0u) {
                        wave_nf_bits = (wave_nf_bits != 0u) ? ieee_nonfin_add_bits_int(wave_nf_bits, nf_cur) : nf_cur;
                    }
                }
            }

            // Exact parallel Wave32 band-peeling reduction: peels [e_cut, wave_max_e] bands of width
            // max_fast_span + 1 (24 octaves on BF16, 21 on FP16, 8 on FP32) via wave32_sum_i64_zero_ds_rdna4
            // without falling back to a 64-step serial readlane loop when a block contains tiny products.
            u32 rem0 = (prod0 != 0LL) ? 1u : 0u;
            u32 rem1 = (prod1 != 0LL) ? 1u : 0u;
            #pragma clang loop unroll(disable)
            while (true) {
                u32 be0 = (rem0 != 0u) ? (u32)(exp0 + 32768) : 0u;
                u32 be1 = (rem1 != 0u) ? (u32)(exp1 + 32768) : 0u;
                u32 mx_u = __builtin_elementwise_max(be0, be1);
                mx_u = __builtin_elementwise_max(mx_u, permlanex16_u32_rdna4(mx_u));
                mx_u = wave32_max16_u32_zero_ds_rdna4(mx_u);
                u32 s_mx = __builtin_amdgcn_readfirstlane(mx_u);
                if (s_mx == 0u) break;

                i32 e_cut = ((i32)s_mx - 32768) - max_fast_span;
                bool in0 = (rem0 != 0u) && (exp0 >= e_cut);
                bool in1 = (rem1 != 0u) && (exp1 >= e_cut);
                i64 lane_s = (in0 ? shl_i64_safe(prod0, (u32)(exp0 - e_cut)) : 0LL)
                           + (in1 ? shl_i64_safe(prod1, (u32)(exp1 - e_cut)) : 0LL);
                if (in0) rem0 = 0u;
                if (in1) rem1 = 0u;
                i64 wave_sum = wave32_sum_i64_zero_ds_rdna4(lane_s);
                if (lane == 0u && wave_sum != 0LL) {
                    if constexpr (USE_U128) {
                        my_acc128 = sticky_superacc_i128_merge(my_acc128, sticky_superacc_i128_from_i64(wave_sum, e_cut));
                    } else {
                        my_acc = sticky_acc_i64_merge(my_acc, sticky_acc_i64_from_i64(wave_sum, e_cut));
                    }
                }
                if (__builtin_amdgcn_ballot_w32((rem0 | rem1) != 0u) == 0u) break;
            }
        }

        _strict_barrier();
        if (lane == 0u) {
            if constexpr (USE_U128) {
                lds.red128.hi[wave_id] = my_acc128.hi;
                lds.red128.lo[wave_id] = my_acc128.lo;
                lds.red128.sign_exp[wave_id] = ((my_acc128.sign & 1u) << 31u) | ((u32)my_acc128.exp2 & 0xFFFFu);
                lds.red128.nf[wave_id] = wave_nf_bits;
            } else {
                lds.red64.sig[wave_id] = my_acc.acc;
                lds.red64.exp[wave_id] = my_acc.exp2;
                lds.red64.nf[wave_id] = wave_nf_bits;
            }
        }
        _strict_barrier();

        if (wave_id == 0u) {
            CGPtr<u32> ep_pdesc = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 0u), unpack_ep_lane_rdna4(v_pack, 1u));
            u32 ep_row_off = unpack_ep_lane_rdna4(v_pack, 2u);
            CGPtr<u32> ep_bias_u32 = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 4u), unpack_ep_lane_rdna4(v_pack, 5u));
            GPtr<u32> ep_y_out_u32 = mut_ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_pack, 6u), unpack_ep_lane_rdna4(v_pack, 7u));
            u32 ep_tot_sig32 = unpack_ep_lane_rdna4(v_pack, 8u);
            u32 ep_tot_ef    = unpack_ep_lane_rdna4(v_pack, 9u);
            u32 ep_dt_pk     = unpack_ep_lane_rdna4(v_pack, 10u);
            u32 ep_cflags    = unpack_ep_lane_rdna4(v_pack, 11u);
            u32 ep_st_flags  = unpack_ep_lane_rdna4(v_pack, 13u);

            if (lane == 0u) {
                StickyAccI64 v = sticky_acc_i64_zero();
                StickySuperAccI128 v128 = sticky_superacc_i128_zero();
                u32 nonfin_bits = 0u;
                if constexpr (USE_U128) {
                    #pragma clang loop unroll(disable)
                    for (u32 w = 0u; w < 8u; ++w) {
                        u32 wnf = lds.red128.nf[w];
                        if (wnf != 0u) {
                            nonfin_bits = (nonfin_bits != 0u) ? ieee_nonfin_add_bits_int(nonfin_bits, wnf) : wnf;
                        }
                        u64 wh = lds.red128.hi[w];
                        u64 wl = lds.red128.lo[w];
                        if ((wh | wl) != 0ULL) {
                            u32 se = lds.red128.sign_exp[w];
                            v128 = sticky_superacc_i128_merge(
                                v128, StickySuperAccI128{se >> 31u, 0u, wh, wl, unpack_i16_from_lo16(se)});
                        }
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (u32 w = 0u; w < 8u; ++w) {
                        u32 wnf = lds.red64.nf[w];
                        if (wnf != 0u) {
                            nonfin_bits = (nonfin_bits != 0u) ? ieee_nonfin_add_bits_int(nonfin_bits, wnf) : wnf;
                        }
                        StickyAccI64 wt{lds.red64.sig[w], lds.red64.exp[w]};
                        if (wt.acc != 0LL) v = sticky_acc_i64_merge(v, wt);
                    }
                }

                u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(ep_pdesc[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
                bool per_row_comp_only = ((ep_st_flags & 2u) != 0u)
                    && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
                    && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
                CGPtr<u32> row_sc_u32 = per_row_comp_only ? load_desc_ptr_g_u32_v3(ep_pdesc, LSI4_V3_DESC_SCALE_PTR_LO) : nullptr;
                u32 row_sc_dt = per_row_comp_only ? (comp_cfg0 & 0xFFu) : 0u;
                u32 out_dtype = (ep_dt_pk >> 16u) & 0xFFu;
                u32 bias_dtype = (ep_dt_pk >> 24u) & 0xFFu;
                bool acc_mode = (ep_cflags & LSI4_MC_CALL_ACCUMULATE) != 0u;
                u32 dst_idx = ep_row_off + row_ld;
                (void)out_row_stride;

                u32 zero_neg = 0u, rsc_bits = 0x3F800000u;
                #pragma clang loop unroll(disable)
                for (u32 step = 0u; step < 4u; ++step) {
                    if (step == 1u) {
                        u64 comb_sig56 = 0ULL; i32 comb_exp = 0;
                        u32 neg_sc = 0u, zero_sc = 0u, nf_sc = 0u;
                        combine_post_sig32_and_row_sc_int(
                            ep_tot_sig32, ep_tot_ef, row_sc_u32 != nullptr, rsc_bits,
                            comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc);
                        u32 s_zero = USE_U128 ? (((v128.hi | v128.lo) == 0ULL) ? 1u : 0u) : ((v.acc == 0LL) ? 1u : 0u);
                        u32 s_neg  = USE_U128 ? (v128.sign & 1u) : ((v.acc < 0LL) ? 1u : 0u);
                        if (nonfin_bits != 0u) {
                            u32 rhs = (nf_sc != 0u) ? nf_sc : ((zero_sc != 0u) ? (neg_sc << 31u) : ((neg_sc << 31u) | 0x3F800000u));
                            nonfin_bits = ieee_nonfin_mul_bits_int(nonfin_bits, rhs);
                            v = sticky_acc_i64_zero();
                        } else if (nf_sc != 0u) {
                            u32 lhs = (s_zero != 0u) ? (s_neg << 31u) : ((s_neg << 31u) | 0x3F800000u);
                            nonfin_bits = ieee_nonfin_mul_bits_int(lhs, nf_sc);
                            v = sticky_acc_i64_zero();
                        } else if (zero_sc != 0u || s_zero != 0u) {
                            v = sticky_acc_i64_zero();
                            zero_neg = (s_neg ^ neg_sc) & 1u;
                        } else if constexpr (USE_U128) {
                            v = apply_int_post_scale_sig56_u128_to_i64(v128, comb_sig56, comb_exp, neg_sc);
                        } else {
                            v = apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc);
                        }
                        continue;
                    }
                    bool en = (step == 0u) ? (row_sc_u32 != nullptr)
                            : ((step == 2u) ? (ep_bias_u32 != nullptr && bias_dtype != 0u) : acc_mode);
                    if (!en) continue;
                    CGPtr<u32> ld_ptr = (step == 0u) ? row_sc_u32 : ((step == 2u) ? ep_bias_u32 : (CGPtr<u32>)ep_y_out_u32);
                    u32 ld_dt = (step == 0u) ? row_sc_dt : ((step == 2u) ? bias_dtype : out_dtype);
                    u32 fbits = load_funnel_f32_bits_rdna4<!USE_U128>(ld_ptr, (step == 3u) ? dst_idx : row_ld, ld_dt);
                    if (step == 0u) { rsc_bits = fbits; continue; }
                    u32 fmag = fbits & 0x7FFFFFFFu;
                    if (nonfin_bits != 0u || fmag >= 0x7F800000u) {
                        u32 lhs = (nonfin_bits != 0u) ? nonfin_bits : ((v.acc == 0LL) ? (zero_neg << 31u) : ((v.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                        nonfin_bits = ieee_nonfin_add_bits_int(lhs, fbits);
                    } else if (fmag == 0u) {
                        if (v.acc == 0LL) zero_neg &= (fbits >> 31u);
                    } else {
                        v = sticky_acc_i64_merge(v, unpack_ieee_f32_bits_to_sticky_i64(fbits));
                        if (v.acc == 0LL) zero_neg = 0u;
                    }
                }

                u32 enc = (nonfin_bits == 0u && v.acc == 0LL)
                    ? ((zero_neg != 0u) ? ((out_dtype == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
                    : encode_sticky_or_nonfin_to_dtype_int(v, nonfin_bits, out_dtype);

                if (out_dtype == LSI4_GPU_DTYPE_F32) {
                    ep_y_out_u32[dst_idx] = enc;
                } else {
                    atomic_write_g_u16_slot_v3(ep_y_out_u32, dst_idx, enc);
                }
            }
        }
    }
}

// Dedicated single-token (N == 1) coalesced K-parallel pure-integer ExactFunnel Pass-3 kernel
// for BF16 and FP16 swizzled INT8 (subformat 7) + compact row-indexed LPB7 Plane-B into StickyAccI64.
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/funnel_executor.rs.
// Calls: run_rdna4_funnel_subfmt7_p3_n1_rdna4<false>.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(64)))
void lsi4_rdna4_funnel_int8_pass3_n1_mc(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_ptr,
    CGPtr<u32> __restrict__ x_raw_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32>  __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4FunnelSubfmt7P3N1Lds<false> lds;
    run_rdna4_funnel_subfmt7_p3_n1_rdna4<false>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_ptr,
        x_raw_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

// Dedicated single-token (N == 1) coalesced K-parallel pure-integer ExactFunnel Pass-3 kernel
// exclusively for FP32 swizzled INT8 (subformat 7) + compact row-indexed LPB7 Plane-B into StickySuperAccI128.
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/funnel_executor.rs.
// Calls: run_rdna4_funnel_subfmt7_p3_n1_rdna4<true>.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(64)))
void lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ surv_indices,
    CGPtr<u32> __restrict__ n_surv_ptr,
    CGPtr<u32> __restrict__ x_raw_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32>  __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4FunnelSubfmt7P3N1Lds<true> lds;
    run_rdna4_funnel_subfmt7_p3_n1_rdna4<true>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_ptr,
        x_raw_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

#pragma clang diagnostic pop
