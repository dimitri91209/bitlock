// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/moe/moe_fp16_fast_mc.hpp — Dedicated Lean Stripped-Argument RDNA 4 (gfx1201,
// gfx1200, Wave32) Fast-Inference 1-WMMA FP16 Grouped Mixture-of-Experts Kernels.
//
// What this module computes:
//   1. lsi4_rdna4_moe_gate_up_swiglu_fp16_mc: Single-pass cooperative-LDS fused gate + up 1-WMMA
//      FP16 Matrix-Core evaluation (subformats 23 and 19), inline natural Compressed Sparse Row
//      residual accumulation, division-hazard-free SwiGLU, and intermediate Rdna4ActTile packing.
//   2. lsi4_rdna4_moe_grouped_down_fp16_mc: Cooperative-LDS grouped down-projection (and single-
//      projection) 1-WMMA FP16 Matrix-Core evaluation emitting StickySplitKPartI64 / U128 route
//      outputs for lsi4_rdna4_moe_combine_rne.
//
// Why its math is exact:
//   Each [16 x 64] FP16 weight tile is reconstructed bit-for-bit losslessly in full 32-bit VGPRs
//   using packed 2x16-bit integer bitfield ops (unpack_fp16_subfmt23_half8_rdna4<true> and
//   unpack_fp16_subfmt19_half8_rdna4<true>) and fed directly into hardware v_wmma_f32_16x16x16_f16
//   with zero True16 (.l/.h) sub-registers, zero LDS lookup tables, zero dead StrictBitwise/BF16
//   branches, zero v_movrel, and zero register spills. Preserves the 0-ULP subformat 19 invariant:
//   when eff_sub == 19u with s_scf == LSI4_GPU_TILE_SCALE_F32_16, sc_b encodes 2^(e_top - 36), so
//   e_top = ((sc_b & 0x7FFFFFFFu) == 0u) ? 0u : ((sc_b >> 23u) - 91u), paired with 2^-10 post-scale
//   on 1 <= e_top <= 12 subnormal-prescaled rows and zero ts_b * 2^21 double-scaling.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/moe_executor.rs when accuracy_mode != 0 on FP16 MoE experts.
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp and
//     gpu_amd/rdna4/moe/moe_bucket_and_swiglu_slice.hpp.

#include "../common/fp32_u128_epilogue.hpp"
#include "moe_bucket_and_swiglu_slice.hpp"

// ============================================================================
// 1. Unrolled 1-WMMA FP16 Tile Evaluator (Subformats 23 & 19 -> float8)
// ============================================================================

static __attribute__((always_inline)) void accum_moe_fp16_1wmma_blk64_rdna4(
    const __attribute__((address_space(3))) Rdna4MoeFastActLds& act_lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    u32 tile_m,
    bool tile_active,
    u32 K,
    u32 blk64,
    u32 num_b64,
    u32 lane,
    float8& c_acc
) {
    if (!tile_active || planes_u32 == nullptr || mc_plan_u32 == nullptr) {
        return;
    }
    u32 num_buckets = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
    u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = 23u;
    if (tile_dir_u32 != nullptr) {
        t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
        u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
        bucket_idx = bmeta & 0xFFu;
        dir_sub = (bmeta >> 8u) & 0xFFu;
    }
    if (dir_sub == LSI4_GPU_TILE_SUBFMT_ZERO || bucket_idx >= num_buckets) {
        return;
    }

    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
    u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
    u32 raw_sub = cfg4 & 0xFFu;
    if (raw_sub == LSI4_GPU_TILE_SUBFMT_ZERO) {
        return;
    }
    u32 s_scf = (cfg4 >> 8u) & 0xFFu;
    u32 va_slices = (cfg4 >> 16u) & 0xFFu;
    u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
    u32 eff_sub = (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8 && va_slices == 7u)
        ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
        : raw_sub;

    u32 sc_stride = tile_scale_byte_stride(s_scf);
    u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);

    CGPtr<u32> va_base_u32  = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
    CGPtr<u32> sc_base_u32  = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u));

    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 et = resolve_dyadic_1wmma_etop_rdna4<false>(eff_sub, s_scf, sc_base_u32, id16);
    i32x2 cw_pair = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, 384u + lane * 2u);

    if (eff_sub == LSI4_GPU_TILE_SUBFMT_FP16_8OCT_14BIT) {
        #pragma unroll
        for (u32 g = 0u; g < 4u; ++g) {
            if (blk64 * 64u + g * 16u < K) {
                i32x4 act_v4 = *(const __attribute__((address_space(3))) i32x4*)&act_lds.act16[id16][g * 8u + half * 4u];
                i32x2 w0_u = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, g * 64u + lane * 2u);
                u32 nw_u = *ptr_add_g_u32_masked(va_base_u32, 256u + (g >> 1u) * 64u + lane * 2u + (g & 1u));
                u32 cw_u = (g < 2u) ? (u32)cw_pair[0] : (u32)cw_pair[1];
                u32 cw16 = (cw_u >> ((g & 1u) * 16u)) & 0xFFFFu;
                half8 wt_h8 = unpack_fp16_subfmt23_half8_rdna4<true>(et, w0_u, nw_u, cw16);
                c_acc = wmma_f32_16x16x16_f16_rdna4(wt_h8, __builtin_bit_cast(half8, act_v4), c_acc);
            }
        }
        return;
    }

    CGPtr<u32> aux_base_u32 = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));
    u32 hi1w = *ptr_add_g_u32_masked(aux_base_u32, lane);
    bool row_ps = dyadic_1wmma_row_prescaled_rdna4<false>(eff_sub, et);
    u32 ps_mask16 = __builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu;
    bool direct_c = (ps_mask16 == 0u);
    float8 zero_f8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8 acc_w = direct_c ? c_acc : zero_f8;

    #pragma clang loop unroll(disable)
    for (u32 g = 0u; g < 4u; ++g) {
        if (blk64 * 64u + g * 16u < K) {
            i32x4 act_v4 = *(const __attribute__((address_space(3))) i32x4*)&act_lds.act16[id16][g * 8u + half * 4u];
            i32x2 w0_u = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, g * 64u + lane * 2u);
            u32 nw_u = *ptr_add_g_u32_masked(va_base_u32, 256u + (g >> 1u) * 64u + lane * 2u + (g & 1u));
            u32 cw_u = (g < 2u) ? (u32)cw_pair[0] : (u32)cw_pair[1];
            u32 cw16 = (cw_u >> ((g & 1u) * 16u)) & 0xFFFFu;
            u32 hi8 = (hi1w >> (g * 8u)) & 0xFFu;
            half8 wt_h8 = unpack_fp16_subfmt19_half8_rdna4<false>(et, w0_u, nw_u, cw16, hi8, 0u);
            acc_w = wmma_f32_16x16x16_f16_rdna4(wt_h8, __builtin_bit_cast(half8, act_v4), acc_w);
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
            f32 nxt = c0 + ((((ps_mask16 >> r16) & 1u) != 0u) ? (d0 * 0.0009765625f) : d0);
            c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7; c7 = nxt;
            d0 = d1; d1 = d2; d2 = d3; d3 = d4; d4 = d5; d5 = d6; d6 = d7;
        }
        c_acc = {c0, c1, c2, c3, c4, c5, c6, c7};
    }
}

// ============================================================================
// 2. Launch 2 (FP16 Fast): Stripped-Arg Fused Gate + Up + SwiGLU + Inter Slicer
// ============================================================================

// Dedicated stripped-argument FP16 fast-inference Launch-2 MoE Gate + Up + SwiGLU + intermediate
// Rdna4ActTile slicer (0 d_act_h64_tiles_u32, 0 down_prec_flags, 0 StrictBitwise/BF16 branches).
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/moe_executor.rs.
// Calls: stage_moe_fast_act16_lds_rdna4<false>, accum_moe_fp16_1wmma_blk64_rdna4,
//   accum_moe_fast_inline_nat_csr_row8_rdna4, eval_post_scale_f32_rdna4,
//   eval_swiglu_rounded_f32_bits_rdna4, pack_moe_swiglu_inter_iu8_tile_rdna4.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_rdna4_moe_gate_up_swiglu_fp16_mc(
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

    CGPtr<u32> exp_w = uniform_const_g_ptr_u32_rdna4(lds.wg_args[0], lds.wg_args[1]);
    u32 col64_base = blk64_inter * 64u + wave_id * 16u;
    u32 num_b64 = (hidden_dim + 63u) >> 6u;

    float8 gate_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8 up_acc   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma clang loop unroll(disable)
    for (u32 blk64 = 0u; blk64 < num_b64; ++blk64) {
        bool blk_nz = stage_moe_fast_act16_lds_rdna4<false>(
            lds.act_stage, d_act_nat_tiles_u32, d_sorted_routes_u32,
            route_start, route_count, true, num_b64, blk64, wave_id, lane);
        if (blk_nz) {
            #pragma clang loop unroll(disable)
            for (u32 gu = 0u; gu < 2u; ++gu) {
                u32 s_gu = __builtin_amdgcn_readfirstlane(gu);
                CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w + s_gu * LSI4_MOE_PROJ_U32_WORDS);
                CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_PLANES_LO));
                CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_MC_PLAN_LO));
                u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
                u32 M_total = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_M_TOTAL_ROWS]);
                u32 tile_m = (row_off + col64_base) >> 4u;
                bool tile_active = (col64_base < inter_dim) && (tile_m * 16u < M_total);

                float8 cur_acc = (s_gu == 0u) ? gate_acc : up_acc;
                accum_moe_fp16_1wmma_blk64_rdna4(
                    lds.act_stage, planes_u32, mc_plan_u32, tile_m, tile_active,
                    hidden_dim, blk64, num_b64, lane, cur_acc);
                if (s_gu == 0u) gate_acc = cur_acc; else up_acc = cur_acc;
            }
        }
        _strict_barrier();
    }

    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    bool tok_valid = (id16 < route_count);
    u32 my_act_row = tok_valid ? d_sorted_routes_u32[(route_start + id16) * 2u + 0u] : 0u;
    u32 s_inter_dim = __builtin_amdgcn_readfirstlane(lds.wg_args[6]);
    u32 s_blk64_inter = __builtin_amdgcn_readfirstlane(lds.wg_args[7]);
    u32 s_idt = __builtin_amdgcn_readfirstlane(lds.wg_args[5]);

    #pragma clang loop unroll(disable)
    for (u32 gu = 0u; gu < 2u; ++gu) {
        u32 s_gu = __builtin_amdgcn_readfirstlane(gu);
        CGPtr<u32> exp_w_ep = uniform_const_g_ptr_u32_rdna4(lds.wg_args[0], lds.wg_args[1]);
        CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w_ep + s_gu * LSI4_MOE_PROJ_U32_WORDS);
        CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_MC_PLAN_LO));
        u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
        u32 M_total = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_M_TOTAL_ROWS]);
        u32 tile_m = (row_off + col64_base) >> 4u;
        bool tile_active = (col64_base < s_inter_dim) && (tile_m * 16u < M_total);

        float8 cur_acc = (s_gu == 0u) ? gate_acc : up_acc;
        if (tile_active && tok_valid && mc_plan_u32 != nullptr) {
            u32 st_fl = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
            if ((st_fl & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u) {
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
            u32 bias_dt = __builtin_amdgcn_readfirstlane((exp_w_ep[LSI4_MOE_EXP_FLAGS_WORD] >> (8u + s_gu * 8u)) & 0xFFu);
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
                c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7; c7 = v;
            }
            cur_acc = {c0, c1, c2, c3, c4, c5, c6, c7};
        }
        if (s_gu == 0u) gate_acc = cur_acc; else up_acc = cur_acc;
    }

    if (tok_valid) {
        f32 g0 = gate_acc[0], g1 = gate_acc[1], g2 = gate_acc[2], g3 = gate_acc[3];
        f32 g4 = gate_acc[4], g5 = gate_acc[5], g6 = gate_acc[6], g7 = gate_acc[7];
        f32 u0 = up_acc[0],   u1 = up_acc[1],   u2 = up_acc[2],   u3 = up_acc[3];
        f32 u4 = up_acc[4],   u5 = up_acc[5],   u6 = up_acc[6],   u7 = up_acc[7];
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 8u; ++r) {
            u32 gb = f32_to_u32_bits(g0);
            u32 ub = f32_to_u32_bits(u0);
            g0 = g1; g1 = g2; g2 = g3; g3 = g4; g4 = g5; g5 = g6; g6 = g7;
            u0 = u1; u1 = u2; u2 = u3; u3 = u4; u4 = u5; u5 = u6; u6 = u7;
            u32 col_in_64 = wave_id * 16u + half * 8u + r;
            u32 rm_local = s_blk64_inter * 64u + col_in_64;
            lds.swiglu_f32[id16][col_in_64] = (rm_local < s_inter_dim)
                ? eval_swiglu_rounded_f32_bits_rdna4(gb, ub, s_idt)
                : 0u;
        }
    }
    _strict_barrier();
    finish_moe_fast_swiglu_inter_pack_rdna4(
        lds, route_start, route_count, s_inter_dim, s_blk64_inter, s_idt, wave_id, lane);
}

// ============================================================================
// 3. Launch 3 (FP16 Fast): Stripped-Arg Grouped Down / Single-Proj 1-WMMA
// ============================================================================

// Dedicated stripped-argument FP16 fast-inference Launch-3 MoE down-projection (0 d_act_h64_tiles_u32,
// 0 StrictBitwise/BF16 branches, preserving 0-ULP subformat 19 invariant).
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/moe_executor.rs.
// Calls: stage_moe_fast_act16_lds_rdna4<false>, accum_moe_fp16_1wmma_blk64_rdna4,
//   accum_moe_fast_inline_nat_csr_row8_rdna4, unpack_ieee_f32_bits_to_sticky_i64.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_rdna4_moe_grouped_down_fp16_mc(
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
    __lds Rdna4MoeFastActLds act_lds;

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

    #pragma clang loop unroll(disable)
    for (u32 blk64 = 0u; blk64 < num_b64; ++blk64) {
        bool blk_nz = stage_moe_fast_act16_lds_rdna4<false>(
            act_lds, d_act_nat_tiles_u32, d_sorted_routes_u32,
            route_start, route_count, index_by_tok, num_b64, blk64, wave_id, lane);
        if (blk_nz) {
            accum_moe_fp16_1wmma_blk64_rdna4(
                act_lds, planes_u32, mc_plan_u32, tile_m, tile_active,
                k_dim, blk64, num_b64, lane, c_acc);
        }
        _strict_barrier();
    }

    if (!tile_active || id16 >= route_count) {
        return;
    }

    u32 s_fl = __builtin_amdgcn_readfirstlane(v_fl);
    if ((s_fl & LSI4_MOE_FAST_INLINE_NAT_CSR) != 0u && mc_plan_u32 != nullptr) {
        u32 st_fl = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
        if ((st_fl & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u) {
            u32 r_pos = route_start + id16;
            u32 my_act_row = index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos;
            accum_moe_fast_inline_nat_csr_row8_rdna4(
                mc_plan_u32, d_act_nat_tiles_u32, my_act_row, num_b64,
                k_dim, tile_m, half, M_total, c_acc);
        }
    }

    store_moe_fast_down_sticky_routes_rdna4(
        c_acc, d_sorted_routes_u32, route_start, id16, half, tile_m,
        v_out_lo, v_out_hi, v_out_dim, v_row_off, s_fl);
}
