// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/moe/moe_bf16_fast_mc.hpp — Dedicated Lean Stripped-Argument RDNA 4 (gfx1201,
// gfx1200, Wave32) Fast-Inference 1-WMMA BF16 Grouped Mixture-of-Experts Kernels.
//
// What this module computes:
//   1. lsi4_rdna4_moe_gate_up_swiglu_bf16_mc: Single-pass barrier-free L0/L1-cached Rdna4ActTile
//      fused gate + up 1-WMMA BF16 Matrix-Core evaluation (subformats 22, 21, and 16), scoped
//      cyclic StaggerU + pre-WMMA wt_s8 Compressed Sparse Row outlier restoration (under
//      LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE), division-hazard-free SwiGLU, and intermediate
//      Rdna4ActTile packing.
//   2. lsi4_rdna4_moe_grouped_down_bf16_mc: Barrier-free grouped down-projection (and single-
//      projection) 1-WMMA BF16 Matrix-Core evaluation emitting StickySplitKPartI64 / U128 route
//      outputs for lsi4_rdna4_moe_combine_rne.
//
// Why its math is exact:
//   Each [16 x 64] BF16 weight tile is reconstructed bit-for-bit losslessly in full 32-bit VGPRs
//   using packed 2x16-bit integer bitfield ops (unpack_bf16_subfmt22_short8_rdna4<true> and
//   unpack_bf16_subfmt21_or_16_short8_rdna4<true>, including 2^8 subnormal pre-scaling on
//   subformat 21, 2^21 tile-scale restoration on subformat 16, and pre-WMMA CSR wt_s8 restoration
//   backed by Lean 4 Primary Theorem 7) and fed directly into hardware v_wmma_f32_16x16x16_bf16
//   with zero True16 (.l/.h) sub-registers, zero LDS lookup tables, zero dead StrictBitwise/FP16
//   branches, zero v_movrel, and zero register spills.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/moe_executor.rs when accuracy_mode != 0 on BF16 MoE experts.
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp and
//     gpu_amd/rdna4/moe/moe_bucket_and_swiglu_slice.hpp.

#include "../common/fp32_u128_epilogue.hpp"
#include "moe_bucket_and_swiglu_slice.hpp"

// ============================================================================
// 1. Unified Barrier-Free 1-WMMA BF16 Tile Loop (Subformats 22, 21 & 16 -> float8)
// ============================================================================

static __attribute__((always_inline)) i32x4 load_moe_bf16_act_vec8_direct_rdna4(
    CGPtr<u32> g_rec,
    bool rec_nz,
    u32 act_fl,
    u32 g,
    u32 half
) {
    if (!rec_nz) {
        return {0, 0, 0, 0};
    }
    u32 w_off = g * 8u + half * 4u;
    if (__builtin_expect((act_fl & (1u << 12u)) != 0u, 1)) {
        return *(CGPtr<i32x4>)ptr_add_g_u32_masked(g_rec, 48u + w_off);
    }
    u32 o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 4u; ++k) {
        u32 lane_eq = w_off + k;
        u32 pk = 0u;
        if ((act_fl & (1u << 13u)) != 0u) {
            u32 raw = g_rec[48u + lane_eq];
            u32 f0 = f16_to_f32_bits_int(raw & 0xFFFFu);
            u32 f1 = f16_to_f32_bits_int(raw >> 16u);
            pk = f32_bits_to_bf16_u16_rdna4(f0) | (f32_bits_to_bf16_u16_rdna4(f1) << 16u);
        } else {
            pk = convert_moe_bfp_pair_to_raw16_rdna4<true>(g_rec, lane_eq);
        }
        o0 = o1; o1 = o2; o2 = o3; o3 = pk;
    }
    return {(i32)o0, (i32)o1, (i32)o2, (i32)o3};
}

// Unified barrier-free 1-WMMA BF16 evaluator reading L0/L1-cached Rdna4ActTile records directly,
// supporting both sequential blk64 = 0..num_b64-1 (!stagger_rne) and cyclic StaggerU + pre-WMMA
// wt_s8 CSR restoration (stagger_rne).
static __attribute__((always_inline)) bool accum_moe_bf16_1wmma_loop_rdna4(
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> d_act_nat_tiles_u32,
    u32 my_act_row,
    bool tok_valid,
    u32 tile_m,
    bool tile_active,
    u32 M_total,
    u32 K,
    u32 num_b64,
    u32 blk_start,
    bool enable_pre_csr,
    u32 lane,
    float8& c_acc
) {
    if (!tile_active || planes_u32 == nullptr || mc_plan_u32 == nullptr) {
        return true;
    }
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 num_buckets = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    CGPtr<u32> tile_dir_u32 = uniform_g_ptr_u32_rdna4(
        load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO));
    Rdna4HoistedMcBuckets2 hb = hoist_mc_buckets2_sgpr_rdna4(mc_plan_u32, num_buckets);
    Rdna4PreWmmaBf16CsrWave csr_st = init_pre_wmma_bf16_csr_wave_rdna4(
        enable_pre_csr, mc_plan_u32, num_buckets, tile_m * 16u + id16, M_total, blk_start);

    #pragma clang loop unroll(disable)
    for (u32 step = 0u; step < num_b64; ++step) {
        u32 blk64 = wrap_blk64_rdna4(blk_start, step, num_b64);
        if (csr_st.wave_any_csr && blk64 == 0u) {
            csr_st.csr_cur = csr_st.csr_beg;
        }
        CGPtr<u32> g_rec = tok_valid
            ? ptr_add_g_u32_masked(d_act_nat_tiles_u32, (my_act_row * num_b64 + blk64) * ACT_TILE_U32_STRIDE)
            : nullptr;
        bool rec_nz = tok_valid && (g_rec[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] != 0u);
        if ((__builtin_amdgcn_ballot_w32(rec_nz) & 0xFFFFu) == 0u) {
            continue;
        }
        u32 act_fl = rec_nz ? g_rec[LSI4_RDNA4_ACT_FLAGS_WORD] : 0u;

        u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
        u32 t_idx = tile_id, bucket_idx = 0u;
        if (tile_dir_u32 != nullptr) {
            t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
            u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
            bucket_idx = bmeta & 0xFFu;
            if (((bmeta >> 8u) & 0xFFu) == LSI4_GPU_TILE_SUBFMT_ZERO) {
                continue;
            }
        }
        if (bucket_idx >= num_buckets) {
            continue;
        }

        u32 cfg4 = 0u;
        CGPtr<u32> va_base_u32 = nullptr, sc_base_u32 = nullptr, aux_base_u32 = nullptr;
        resolve_mc_bucket_ptrs_sgpr_rdna4(
            hb, planes_u32, mc_plan_u32, bucket_idx, t_idx,
            cfg4, va_base_u32, sc_base_u32, aux_base_u32);
        u32 eff_sub = cfg4 & 0xFFu;
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_ZERO) {
            continue;
        }
        u32 s_scf = (cfg4 >> 8u) & 0xFFu;
        u32 et = resolve_dyadic_1wmma_etop_rdna4<true>(eff_sub, s_scf, sc_base_u32, id16);
        bool is_sub22 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT);
        bool raw_bf16_all = ((__builtin_amdgcn_ballot_w32(rec_nz && ((act_fl & (1u << 12u)) == 0u)) & 0xFFFFu) == 0u);

        if (__builtin_expect(is_sub22 && !csr_st.wave_any_csr && raw_bf16_all && (blk64 * 64u + 64u <= K), 1)) {
            i32x2 cw_pair = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, 256u + lane * 2u);
            u32 hi1w = *ptr_add_g_u32_masked(aux_base_u32, lane);
            #pragma unroll
            for (u32 g = 0u; g < 4u; ++g) {
                i32x4 act_v4 = rec_nz
                    ? *(CGPtr<i32x4>)ptr_add_g_u32_masked(g_rec, 48u + g * 8u + half * 4u)
                    : (i32x4){0, 0, 0, 0};
                i32x2 w0_u = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, g * 64u + lane * 2u);
                u32 cw_u = (g < 2u) ? (u32)cw_pair[0] : (u32)cw_pair[1];
                u32 cw16 = (cw_u >> ((g & 1u) * 16u)) & 0xFFFFu;
                u32 hi8 = (hi1w >> (g * 8u)) & 0xFFu;
                short8 wt_s8 = unpack_bf16_subfmt22_short8_rdna4<true>(et, w0_u, cw16, hi8);
                c_acc = wmma_f32_16x16x16_bf16_rdna4(wt_s8, __builtin_bit_cast(short8, act_v4), c_acc);
            }
            continue;
        }

        i32x2 cw_pair = is_sub22 ? *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, 256u + lane * 2u) : (i32x2){0, 0};
        u32 hi1w = is_sub22 ? *ptr_add_g_u32_masked(aux_base_u32, lane) : 0u;
        bool row_ps = (!is_sub22) && dyadic_1wmma_row_prescaled_rdna4<true>(eff_sub, et);
        u32 ps_mask16 = __builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu;
        bool needs_ts21 = (!is_sub22) && dyadic_1wmma_needs_ts_postscale21_rdna4(eff_sub, s_scf);
        bool direct_c = is_sub22 || (!needs_ts21 && (ps_mask16 == 0u));
        float8 zero_f8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8 acc_w = direct_c ? c_acc : zero_f8;

        #pragma clang loop unroll(disable)
        for (u32 g = 0u; g < 4u; ++g) {
            if (blk64 * 64u + g * 16u < K) {
                i32x4 act_v4 = load_moe_bf16_act_vec8_direct_rdna4(g_rec, rec_nz, act_fl, g, half);
                i32x2 w0_u = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, g * 64u + lane * 2u);
                short8 wt_s8;
                if (is_sub22) {
                    u32 cw_u = (g < 2u) ? (u32)cw_pair[0] : (u32)cw_pair[1];
                    u32 cw16 = (cw_u >> ((g & 1u) * 16u)) & 0xFFFFu;
                    u32 hi8 = (hi1w >> (g * 8u)) & 0xFFu;
                    wt_s8 = unpack_bf16_subfmt22_short8_rdna4<true>(et, w0_u, cw16, hi8);
                } else {
                    u32 nw_u = *ptr_add_g_u32_masked(va_base_u32, 256u + (g >> 1u) * 64u + lane * 2u + (g & 1u));
                    wt_s8 = unpack_bf16_subfmt21_or_16_short8_rdna4<true>(eff_sub, et, w0_u, nw_u, 0u);
                }
                wt_s8 = patch_wt_s8_bf16_csr_rdna4(wt_s8, csr_st, blk64, g, half);
                acc_w = wmma_f32_16x16x16_bf16_rdna4(wt_s8, __builtin_bit_cast(short8, act_v4), acc_w);
            }
        }

        if (direct_c) {
            c_acc = acc_w;
        } else {
            f32 c0 = c_acc[0], c1 = c_acc[1], c2 = c_acc[2], c3 = c_acc[3];
            f32 c4 = c_acc[4], c5 = c_acc[5], c6 = c_acc[6], c7 = c_acc[7];
            f32 d0 = acc_w[0], d1 = acc_w[1], d2 = acc_w[2], d3 = acc_w[3];
            f32 d4 = acc_w[4], d5 = acc_w[5], d6 = acc_w[6], d7 = acc_w[7];
            #pragma clang loop unroll(disable)
            for (u32 r = 0u; r < 8u; ++r) {
                u32 r16 = half * 8u + r;
                f32 add_v = d0;
                if (needs_ts21) {
                    u32 ts_b = load_tile_scale_bits_g_at_rdna4(sc_base_u32, s_scf, r16, 0u);
                    u32 ts_mag = ts_b & 0x7FFFFFFFu;
                    f32 rmul = (ts_mag == 0u || ts_mag >= 0x7F800000u)
                        ? 0.0f
                        : ieee_f32_ldexp_rdna4(u32_to_f32(ts_b), 21);
                    add_v *= rmul;
                } else if (((ps_mask16 >> r16) & 1u) != 0u) {
                    add_v *= 0.00390625f;
                }
                f32 nxt = c0 + add_v;
                c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7; c7 = nxt;
                d0 = d1; d1 = d2; d2 = d3; d3 = d4; d4 = d5; d5 = d6; d6 = d7;
            }
            c_acc = {c0, c1, c2, c3, c4, c5, c6, c7};
        }
    }
    return csr_st.csr_handled;
}

// ============================================================================
// 2. Launch 2 (BF16 Fast): Stripped-Arg Fused Gate + Up + SwiGLU + Inter Slicer
// ============================================================================

// Dedicated stripped-argument BF16 fast-inference Launch-2 MoE Gate + Up + SwiGLU + intermediate
// Rdna4ActTile slicer (0 d_act_h64_tiles_u32, 0 down_prec_flags, 0 StrictBitwise/FP16 branches).
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/moe_executor.rs.
// Calls: accum_moe_bf16_1wmma_loop_rdna4, accum_moe_fast_inline_nat_csr_row8_rdna4,
//   eval_post_scale_f32_rdna4, eval_swiglu_rounded_f32_bits_rdna4,
//   pack_moe_swiglu_inter_iu8_tile_rdna4.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_rdna4_moe_gate_up_swiglu_bf16_mc(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> __restrict__ d_worklist,
    CGPtr<u32> __restrict__ d_counters_u32,
    CGPtr<u32> __restrict__ d_sorted_routes_u32,
    CGPtr<u32> __restrict__ d_act_nat_tiles_u32,
    GPtr<u32> __restrict__ d_inter_nat_tiles_u32,
    f32 down_input_scale_inv,
    u32 inter_dim,
    u32 hidden_dim,
    u32 inter_dtype
) {
    __lds Rdna4MoeFastGateUpLds lds;

    u32 tile_z = __builtin_amdgcn_workgroup_id_z();
    u32 active_tiles = __builtin_amdgcn_readfirstlane(d_counters_u32[0]);
    if (tile_z >= active_tiles || d_inter_nat_tiles_u32 == nullptr || inter_dim == 0u) {
        return;
    }

    CGPtr<u32> wl_u32 = ((CGPtr<u32>)d_worklist) + tile_z * 4u;
    u32 eid = __builtin_amdgcn_readfirstlane(wl_u32[0]);
    u32 route_start = __builtin_amdgcn_readfirstlane(wl_u32[1]);
    u32 route_count = __builtin_amdgcn_readfirstlane(wl_u32[2]);
    CGPtr<u32> exp_w_init = ((CGPtr<u32>)expert_ptrs) + eid * LSI4_MOE_EXPERT_U32_WORDS;

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    u32 blk64_inter = __builtin_amdgcn_workgroup_id_x();

    if (tid == 0u) {
        u64 e64 = (u64)exp_w_init;
        u64 i64p = (u64)d_inter_nat_tiles_u32;
        lds.wg_args[0] = (u32)e64;
        lds.wg_args[1] = (u32)(e64 >> 32u);
        lds.wg_args[2] = (u32)i64p;
        lds.wg_args[3] = (u32)(i64p >> 32u);
        lds.wg_args[4] = f32_to_u32_bits(down_input_scale_inv);
        lds.wg_args[5] = inter_dtype;
        lds.wg_args[6] = inter_dim;
        lds.wg_args[7] = blk64_inter;
    }
    _strict_barrier();

    d_sorted_routes_u32 = pin_const_g_ptr_rdna4(d_sorted_routes_u32);
    d_act_nat_tiles_u32 = pin_const_g_ptr_rdna4(d_act_nat_tiles_u32);

    u32 col64_base = blk64_inter * 64u + wave_id * 16u;
    u32 num_b64 = (hidden_dim + 63u) >> 6u;
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    bool tok_valid = (id16 < route_count);
    u32 my_act_row = tok_valid ? d_sorted_routes_u32[(route_start + id16) * 2u + 0u] : 0u;
    u32 s_inter_dim = __builtin_amdgcn_readfirstlane(lds.wg_args[6]);
    u32 s_blk64_inter = __builtin_amdgcn_readfirstlane(lds.wg_args[7]);
    u32 s_idt = __builtin_amdgcn_readfirstlane(lds.wg_args[5]);
    bool stagger_rne = (s_idt & LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE) != 0u;
    bool torch_n1 = (s_idt & LSI4_MOE_DTYPE_FLAG_TORCH_N1) != 0u;
    bool expert_cnt_eq_1 = (route_count == 1u)
        && (tile_z == 0u || __builtin_amdgcn_readfirstlane(((CGPtr<u32>)d_worklist)[(tile_z - 1u) * 4u]) != eid);
    u32 M_stagger = 2u * s_inter_dim;

    #pragma clang loop unroll(disable)
    for (u32 gu = 0u; gu < 2u; ++gu) {
        u32 s_gu = __builtin_amdgcn_readfirstlane(gu);
        CGPtr<u32> exp_w = uniform_const_g_ptr_u32_rdna4(lds.wg_args[0], lds.wg_args[1]);
        CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w + s_gu * LSI4_MOE_PROJ_U32_WORDS);
        CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_PLANES_LO));
        CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_MC_PLAN_LO));
        u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
        u32 M_total = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_M_TOTAL_ROWS]);
        u32 tile_m = (row_off + col64_base) >> 4u;
        bool tile_active = (col64_base < s_inter_dim) && (tile_m * 16u < M_total);
        u32 tm_stagger = (s_gu * s_inter_dim + col64_base) >> 4u;
        u32 blk_start = !stagger_rne
            ? 0u
            : (torch_n1
                ? stagger_blk_start_moe_bmm_n1_rdna4(tm_stagger, M_stagger, num_b64)
                : (expert_cnt_eq_1
                    ? stagger_blk_start_linear_n1_rdna4(tm_stagger, M_stagger, hidden_dim, num_b64)
                    : stagger_blk_start_n2_plus_rdna4(tm_stagger, M_stagger, hidden_dim, num_b64)));

        float8 cur_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool csr_done = accum_moe_bf16_1wmma_loop_rdna4(
            planes_u32, mc_plan_u32, d_act_nat_tiles_u32, my_act_row, tok_valid,
            tile_m, tile_active, M_total, hidden_dim, num_b64, blk_start, stagger_rne, lane, cur_acc);

        if (tile_active && tok_valid && mc_plan_u32 != nullptr) {
            u32 st_fl = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
            if (!csr_done && (st_fl & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u) {
                accum_moe_fast_inline_nat_csr_row8_rdna4(
                    mc_plan_u32, d_act_nat_tiles_u32, my_act_row, num_b64,
                    hidden_dim, tile_m, half, M_total, cur_acc);
            }
            u32 cc0 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
            bool per_row_c = ((st_fl & LSI4_MC_STATIC_HAS_COMPANION) != 0u)
                && (((cc0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
                && (((cc0 >> 8u) & 0xFFu) == 0u);
            CGPtr<u32> row_sc_u32 = per_row_c ? load_desc_ptr_g_u32_v3(mc_plan_u32, 2u) : nullptr;
            CGPtr<u32> bias_u32 = load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_BIAS_LO);
            u32 bias_dt = __builtin_amdgcn_readfirstlane((exp_w[LSI4_MOE_EXP_FLAGS_WORD] >> (8u + s_gu * 8u)) & 0xFFu);
            bool ps_unit = false, ps_zero = false;
            u32 ps_nf = 0u;
            f32 ps_val = eval_post_scale_f32_rdna4(
                __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_POST_SCALE_SIG24]) << 8u,
                __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_POST_SCALE_EXP_FLAGS]),
                ps_unit, ps_zero, ps_nf);

            f32 c0 = cur_acc[0], c1 = cur_acc[1], c2 = cur_acc[2], c3 = cur_acc[3];
            f32 c4 = cur_acc[4], c5 = cur_acc[5], c6 = cur_acc[6], c7 = cur_acc[7];
            #pragma clang loop unroll(disable)
            for (u32 r = 0u; r < 8u; ++r) {
                f32 v = c0;
                c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7;
                u32 col_in_64 = wave_id * 16u + half * 8u + r;
                u32 rm_local = s_blk64_inter * 64u + col_in_64;
                if (rm_local < s_inter_dim) {
                    if (row_sc_u32 != nullptr) {
                        v *= u32_to_f32(load_moe_aux_f32_bits_rdna4(row_sc_u32, row_off + rm_local, cc0 & 0xFFu));
                    }
                    if (!ps_unit) {
                        v = ps_zero ? ((v < 0.0f) ? -ps_val : ps_val) : (v * ps_val);
                    }
                    if (bias_u32 != nullptr && bias_dt != 0u) {
                        v += u32_to_f32(load_moe_aux_f32_bits_rdna4(bias_u32, rm_local, bias_dt));
                    }
                }
                u32 vb = f32_to_u32_bits(v);
                if (s_gu == 0u) {
                    lds.swiglu_f32[id16][col_in_64] = (rm_local < s_inter_dim) ? vb : 0u;
                } else {
                    u32 gb = lds.swiglu_f32[id16][col_in_64];
                    lds.swiglu_f32[id16][col_in_64] = (rm_local < s_inter_dim)
                        ? eval_swiglu_rounded_f32_bits_rdna4(gb, vb, s_idt)
                        : 0u;
                }
            }
        } else if (tok_valid) {
            #pragma clang loop unroll(disable)
            for (u32 r = 0u; r < 8u; ++r) {
                u32 col_in_64 = wave_id * 16u + half * 8u + r;
                lds.swiglu_f32[id16][col_in_64] = 0u;
            }
        }
    }
    _strict_barrier();
    finish_moe_fast_swiglu_inter_pack_rdna4(
        lds, route_start, route_count, s_inter_dim, s_blk64_inter, s_idt, wave_id, lane);
}

// ============================================================================
// 3. Launch 3 (BF16 Fast): Stripped-Arg Grouped Down / Single-Proj 1-WMMA
// ============================================================================

// Dedicated stripped-argument BF16 fast-inference Launch-3 MoE down-projection (0 d_act_h64_tiles_u32,
// 0 StrictBitwise/FP16 branches, preserving OlmoeExperts BF16 per-expert rounding / RNE combine).
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/moe_executor.rs.
// Calls: accum_moe_bf16_1wmma_loop_rdna4, accum_moe_fast_inline_nat_csr_row8_rdna4,
//   unpack_ieee_f32_bits_to_sticky_i64.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_rdna4_moe_grouped_down_bf16_mc(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> __restrict__ d_worklist,
    CGPtr<u32> __restrict__ d_counters_u32,
    CGPtr<u32> __restrict__ d_sorted_routes_u32,
    CGPtr<u32> __restrict__ d_act_nat_tiles_u32,
    GPtr<u32> __restrict__ d_route_sticky_out_u32,
    u32 out_dim,
    u32 k_dim,
    u32 down_flags
) {
    u32 tile_z = __builtin_amdgcn_workgroup_id_z();
    u32 active_tiles = __builtin_amdgcn_readfirstlane(d_counters_u32[0]);
    if (tile_z >= active_tiles || out_dim == 0u) {
        return;
    }

    CGPtr<u32> wl_u32 = ((CGPtr<u32>)d_worklist) + tile_z * 4u;
    u32 eid = __builtin_amdgcn_readfirstlane(wl_u32[0]);
    u32 route_start = __builtin_amdgcn_readfirstlane(wl_u32[1]);
    u32 route_count = __builtin_amdgcn_readfirstlane(wl_u32[2]);

    u32 sel_code = (down_flags >> LSI4_MOE_DOWN_PROJ_SEL_SHIFT) & 3u;
    u32 proj_idx = (sel_code == 1u) ? 0u : ((sel_code == 2u) ? 1u : 2u);
    CGPtr<u32> exp_table_u32 = (CGPtr<u32>)expert_ptrs;
    CGPtr<u32> pw_d = uniform_g_ptr_u32_rdna4(exp_table_u32 + eid * LSI4_MOE_EXPERT_U32_WORDS + proj_idx * LSI4_MOE_PROJ_U32_WORDS);
    CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_d, LSI4_MOE_PROJ_PLANES_LO));
    CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_d, LSI4_MOE_PROJ_MC_PLAN_LO));
    u32 row_off = __builtin_amdgcn_readfirstlane(pw_d[LSI4_MOE_PROJ_ROW_OFFSET]);
    u32 M_total = __builtin_amdgcn_readfirstlane(pw_d[LSI4_MOE_PROJ_M_TOTAL_ROWS]);

    u32 v_out_lo  = opaque_u32_v((u32)(u64)d_route_sticky_out_u32);
    u32 v_out_hi  = opaque_u32_v((u32)((u64)d_route_sticky_out_u32 >> 32u));
    u32 v_out_dim = opaque_u32_v(out_dim);
    u32 v_fl      = opaque_u32_v(down_flags);
    u32 v_row_off = opaque_u32_v(row_off);

    d_sorted_routes_u32 = pin_const_g_ptr_rdna4(d_sorted_routes_u32);
    d_act_nat_tiles_u32 = pin_const_g_ptr_rdna4(d_act_nat_tiles_u32);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;

    u32 tm_first = row_off >> 4u;
    u32 tm_last = (row_off + out_dim - 1u) >> 4u;
    u32 tile_m = tm_first + __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    bool tile_active = (tile_m <= tm_last) && (tile_m * 16u < M_total);
    bool index_by_tok = (down_flags & LSI4_MOE_DOWN_ACT_INDEXED_BY_TOKEN) != 0u;
    u32 num_b64 = (k_dim + 63u) >> 6u;

    float8 c_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool stagger_rne = (down_flags & LSI4_MOE_DOWN_TORCH_STAGE_RNE) != 0u;
    bool torch_n1 = (down_flags & LSI4_MOE_DOWN_TORCH_N1) != 0u;
    bool expert_cnt_eq_1 = (route_count == 1u)
        && (tile_z == 0u || __builtin_amdgcn_readfirstlane(((CGPtr<u32>)d_worklist)[(tile_z - 1u) * 4u]) != eid);
    u32 local_tm = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    u32 tm_stagger = (sel_code == 2u) ? ((out_dim >> 4u) + local_tm) : local_tm;
    u32 M_stagger = (sel_code != 0u) ? (2u * out_dim) : out_dim;
    u32 blk_start = !stagger_rne
        ? 0u
        : (torch_n1
            ? stagger_blk_start_moe_bmm_n1_rdna4(tm_stagger, M_stagger, num_b64)
            : (expert_cnt_eq_1
                ? stagger_blk_start_linear_n1_rdna4(tm_stagger, M_stagger, k_dim, num_b64)
                : stagger_blk_start_n2_plus_rdna4(tm_stagger, M_stagger, k_dim, num_b64)));
    bool tok_valid = (id16 < route_count);
    u32 r_pos = route_start + id16;
    u32 my_act_row = tok_valid ? (index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos) : 0u;
    bool enable_pre_csr = stagger_rne && ((down_flags & LSI4_MOE_FAST_INLINE_NAT_CSR) != 0u);
    bool down_csr_done = accum_moe_bf16_1wmma_loop_rdna4(
        planes_u32, mc_plan_u32, d_act_nat_tiles_u32, my_act_row, tok_valid,
        tile_m, tile_active, M_total, k_dim, num_b64, blk_start, enable_pre_csr, lane, c_acc);

    if (!tile_active || !tok_valid) {
        return;
    }

    u32 s_fl = __builtin_amdgcn_readfirstlane(v_fl);
    if (!down_csr_done && (s_fl & LSI4_MOE_FAST_INLINE_NAT_CSR) != 0u && mc_plan_u32 != nullptr) {
        u32 st_fl = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
        if ((st_fl & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u) {
            accum_moe_fast_inline_nat_csr_row8_rdna4(
                mc_plan_u32, d_act_nat_tiles_u32, my_act_row, num_b64,
                k_dim, tile_m, half, M_total, c_acc);
        }
    }

    store_moe_fast_down_sticky_routes_rdna4(
        c_acc, d_sorted_routes_u32, route_start, id16, half, tile_m,
        v_out_lo, v_out_hi, v_out_dim, v_row_off, s_fl);
}
