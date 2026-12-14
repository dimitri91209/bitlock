// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/moe/moe_fp32_vdot.hpp — Dedicated RDNA 4 (gfx1201, gfx1200, Wave32) Single-Token
// (N = 1) 8-Wave32 K-Parallel 1-Cycle v_dot4_i32_iu8 + permlanex16 FP32 Mixture-of-Experts Kernels.
//
// What this module computes:
//   1. Shared 256-thread (8 Wave32 wavefronts/workgroup) K-parallel 1..5-limb integer dot-product
//      tile evaluator (eval_moe_fp32_n1_vdot_tile_rdna4) streaming each compressed [16 x 64] FP32
//      weight tile once across all 8 Wave32s (eliminating the 4x N_RGRP weight re-read of the
//      128-thread multi-token Matrix-Core kernels) and reducing 128-bit StickySuperAccI128 partials
//      across the 8 Wave32s in 2,560 bytes of Local Data Share.
//   2. Launch 2 single-token FP32 fused gate + up + SwiGLU + intermediate Rdna4ActTile slicer
//      (lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot, block = 256, grid.x = ceil(inter_dim / 64)).
//   3. Launch 3 single-token FP32 pure-integer grouped down-projection / single-projection /
//      separate gate-up kernel (lsi4_rdna4_moe_grouped_down_fp32_n1_vdot, block = 256,
//      grid.x = ceil(out_dim / 16) when 16-row aligned or +1 when unaligned, 0 floating-point ops).
//
// Why its math is exact:
//   Each [16 x 64] weight tile in subformats 1, 2, 5, 7, 12, 13, 15, 17, 18, and 24 is unpacked
//   once via decode_fused_gemv_fp32_5limb_rdna4 and contracted against 3-limb BFP24 / 2-limb BFP16
//   Rdna4ActTile slices via 1-cycle v_dot4_i32_iu8 + permlanex16
//   (proofs/LosslessSparseInt4/Rdna4VdotAndFloatTrees.lean::rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact),
//   accumulated without intermediate rounding in the 126-bit StickySuperAccI128 window
//   (proofs/LosslessSparseInt4/DirectMatrixCoreAndSuperacc.lean:1807::sticky_lsb_superacc_rne_exact,
//   proofs/LosslessSparseInt4/Rdna4SubformatsAndFunnel.lean:533::eight_octave_de3_tile_bijection_and_byte_bounds),
//   and rounded once via IEEE-754 Round-to-Nearest-Even (0-ULP bit-identical to dyadic_fp32_mc and
//   direct_fp32_mc, 0 True16 .l/.h ops, 0 v_movrel, 0 flat_*, 0 ds_bpermute, and 0 register spills).
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp (compiled into gpu_amd/bin/gfx120{0,1}.hsaco).
//   - Dispatched at n_tokens == 1 by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/moe_executor.rs.
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/fp32_u128_epilogue.hpp (and transitive common headers)
//     and gpu_amd/rdna4/moe/moe_bucket_and_swiglu_slice.hpp.

#include "../common/fp32_u128_epilogue.hpp"
#include "moe_bucket_and_swiglu_slice.hpp"

// ============================================================================
// 1. Bounded <= 8-KB LDS Layouts & Subformat Family Filter
// ============================================================================

struct __attribute__((aligned(16))) Rdna4MoeFp32N1WaveRedLds {
    u64 hi[8][16];
    u64 lo[8][16];
    u32 se[8][16];
};

static_assert(sizeof(Rdna4MoeFp32N1WaveRedLds) == 2560u, "8-Wave32 StickySuperAccI128 LDS must equal 2,560 bytes");

struct __attribute__((aligned(16))) Rdna4MoeFp32N1GateUpLds {
    Rdna4MoeFp32N1WaveRedLds red;
    u32 gate_f32[64];
    i32 s_q24_inter[68];
    u32 wg_args[18];
};

static_assert(sizeof(Rdna4MoeFp32N1GateUpLds) <= 8192u, "Fused Gate+Up FP32 V_DOT LDS must stay <= 8,192 bytes");

static __attribute__((always_inline)) bool match_moe_fp32_vdot_subfmt_rdna4(u32 eff_sub, u32 fam_mask) {
    if (fam_mask == 0u) {
        return eff_sub == 1u || eff_sub == 2u || eff_sub == 5u || eff_sub == 7u || eff_sub == 12u
            || eff_sub == 13u || eff_sub == 15u || eff_sub == 17u || eff_sub == 18u
            || eff_sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT;
    }
    bool ok = false;
    if ((fam_mask & LSI4_MC_CALL_FAM_DYADIC_FP32) != 0u) {
        ok |= (eff_sub == 18u || eff_sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT);
    }
    if ((fam_mask & LSI4_MC_CALL_FAM_DIRECT_FP32) != 0u) {
        ok |= (eff_sub == 13u || eff_sub == 15u || eff_sub == 17u);
    }
    if ((fam_mask & LSI4_MC_CALL_FAM_DIRECT) != 0u) {
        ok |= (eff_sub == 7u || eff_sub == 12u);
    }
    if ((fam_mask & LSI4_MC_CALL_FAM_SPARSE) != 0u) {
        ok |= (eff_sub == 1u || eff_sub == 2u);
    }
    if ((fam_mask & LSI4_MC_CALL_FAM_SPARSE_INT8) != 0u) {
        ok |= (eff_sub == 5u || eff_sub == 7u);
    }
    return ok;
}

// ============================================================================
// 2. Shared 8-Wave32 K-Parallel 1-Cycle v_dot4_i32_iu8 + permlanex16 Evaluator
// ============================================================================

static __attribute__((always_inline)) StickySuperAccI128 eval_moe_fp32_n1_vdot_tile_rdna4(
    __attribute__((address_space(3))) Rdna4MoeFp32N1WaveRedLds& red_lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> act_nat_tiles_u32,
    CGPtr<u32> act_h64_tiles_u32,
    u32 my_act_row,
    u32 tile_m,
    u32 M_total,
    u32 K,
    u32 fam_mask,
    u32 wave_id,
    u32 lane
) {
    StickySuperAccI128 my_acc128 = sticky_superacc_i128_zero();
    if (mc_plan_u32 == nullptr || K == 0u || tile_m * 16u >= M_total) {
        return my_acc128;
    }
    if (act_nat_tiles_u32 == nullptr && act_h64_tiles_u32 == nullptr) {
        return my_acc128;
    }

    CGPtr<u32> s_planes  = uniform_g_ptr_u32_rdna4(planes_u32);
    CGPtr<u32> s_mc_plan = uniform_g_ptr_u32_rdna4(mc_plan_u32);
    u32 static_flags = __builtin_amdgcn_readfirstlane(s_mc_plan[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 num_buckets  = __builtin_amdgcn_readfirstlane(s_mc_plan[LSI4_MC_WORD_BUCKET_COUNT]);
    bool has_companion = (static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u;
    u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(s_mc_plan[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = has_companion
        && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    bool is_raw_plan = (static_flags & LSI4_MC_STATIC_RAW_MODE) != 0u;
    bool actual_sub64 = has_companion && !per_row_comp_only;
    if (is_raw_plan || actual_sub64 || num_buckets == 0u) {
        return my_acc128;
    }

    u32 num_b64 = (K + 63u) >> 6u;
    u32 half = lane >> 4u;

    #pragma clang loop unroll(disable)
    for (u32 blk64 = wave_id; blk64 < num_b64; blk64 += 8u) {
        CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(s_mc_plan, LSI4_MC_WORD_TILE_DIR_PTR_LO);
        u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
        u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = 16u;
        if (tile_dir_u32 != nullptr) {
            t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
            u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
            bucket_idx = bmeta & 0xFFu;
            dir_sub = (bmeta >> 8u) & 0xFFu;
        }
        if (dir_sub == LSI4_GPU_TILE_SUBFMT_ZERO
            || dir_sub == LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64
            || bucket_idx >= num_buckets) {
            continue;
        }

        u32 bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
        u32 cfg4 = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
        u32 cfg5 = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
        u32 raw_sub = cfg4 & 0xFFu;
        u32 s_scf = (cfg4 >> 8u) & 0xFFu;
        u32 va_slices = (cfg4 >> 16u) & 0xFFu;
        u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
        u32 s_edt = cfg5 & 0xFFu;
        u32 s_h64 = (cfg5 >> 8u) & 1u;
        u32 eff_sub = (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8)
            ? ((va_slices == 14u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14
                : ((va_slices == 7u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
                : LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8))
            : raw_sub;
        if (!match_moe_fp32_vdot_subfmt_rdna4(eff_sub, fam_mask)) {
            continue;
        }

        CGPtr<u32> act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr)
            ? act_h64_tiles_u32
            : act_nat_tiles_u32;
        if (act_src_buf == nullptr) {
            continue;
        }
        CGPtr<u32> act_gmem = uniform_g_ptr_u32_rdna4(
            ptr_add_g_u32_masked(act_src_buf, (my_act_row * num_b64 + blk64) * ACT_TILE_U32_STRIDE));
        u32 mx_bits = __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD]);
        if (mx_bits == 0u) {
            continue;
        }
        u32 act_flags = __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_FLAGS_WORD]);
        bool skip_b1 = (act_flags & 8u) != 0u;
        u32 tier_m = (act_flags >> 4u) & 3u;
        i32 tier_off = (tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8
                     : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0);

        u32 sc_stride = tile_scale_byte_stride(s_scf);
        u32 p_off = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
        CGPtr<u32> va_base_u32 = ptr_add_g_u32_masked(
            s_planes, __builtin_amdgcn_readfirstlane((p_off + s_mc_plan[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
        u32 sc_word_off = __builtin_amdgcn_readfirstlane(
            (p_off + s_mc_plan[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
        CGPtr<u32> aux_base_u32 = ptr_add_g_u32_masked(
            s_planes, __builtin_amdgcn_readfirstlane((p_off + s_mc_plan[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));

        i32x2 blk_cw_pair = {0, 0};
        u32 blk_hi1w = 0u;
        preload_fused_gemv_blk64_meta_rdna4<2u>(
            eff_sub, va_base_u32, aux_base_u32, false, lane, blk_cw_pair, blk_hi1w);

        constexpr u32 L4_MASK = (1u << 15u) | (1u << 17u) | (1u << 24u);
        u32 bit_e = (eff_sub < 32u) ? (1u << eff_sub) : 0u;
        u32 n_limbs = (eff_sub == 18u) ? 5u
                    : (((bit_e & L4_MASK) != 0u) ? 4u
                    : ((eff_sub == 13u) ? 3u
                    : ((eff_sub == 12u) ? 2u : 1u)));
        i32 base_shift = (eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4) ? -1
                       : ((eff_sub == 15u) ? -4 : 0);
        bool has_affine_zp = (eff_sub == 13u) && (s_scf == LSI4_GPU_TILE_SCALE_F32_AFFINE_16);

        u32 sx_b0 = __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 0u]);
        bool all_same_sx = !has_affine_zp
            && (sx_b0 == __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 1u]))
            && (sx_b0 == __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 2u]))
            && (sx_b0 == __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 3u]));
        u32 n_outer = all_same_sx ? 1u : (has_affine_zp ? 8u : 4u);

        #pragma clang loop unroll(disable)
        for (u32 outer_step = 0u; outer_step < n_outer; ++outer_step) {
            bool is_zp_pass = !all_same_sx && (outer_step >= 4u);
            u32 g_beg = all_same_sx ? 0u : (outer_step & 3u);
            u32 g_end = all_same_sx ? 4u : (g_beg + 1u);
            u32 sx_cur_bits = all_same_sx
                ? sx_b0
                : __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g_beg]);
            bool sx_zero = false;
            i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx_cur_bits, sx_zero);
            if (sx_zero) {
                continue;
            }

            u64 t128_hi = 0ULL;
            u64 t128_lo = 0ULL;
            u32 sc_slot = 0u;
            i32 step_exp = sx16_exp - 8 + base_shift;

            if (is_zp_pass) {
                sc_slot = 2u;
                step_exp = sx16_exp + tier_off - 8;
                i32 sum_q_g = __builtin_amdgcn_readfirstlane((i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + g_beg]);
                if (sum_q_g != 0) {
                    i64 zdot = (i64)sum_q_g;
                    t128_lo = (u64)zdot << 8u;
                    t128_hi = (u64)(zdot >> 56);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (u32 s_g = g_beg; s_g < g_end; ++s_g) {
                    u32 g = __builtin_amdgcn_readfirstlane(s_g);
                    bool b0_any = (act_flags & (1u << (8u + g))) != 0u;
                    i32x4 b2_v4 = *(CGPtr<i32x4>)ptr_add_g_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B2_OFF + g * 4u);
                    i32x2 act_b2 = (half == 0u) ? (i32x2){b2_v4[0], b2_v4[1]} : (i32x2){b2_v4[2], b2_v4[3]};
                    i32x2 act_b1 = {0, 0};
                    if (!skip_b1) {
                        i32x4 b1_v4 = *(CGPtr<i32x4>)ptr_add_g_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B1_OFF + g * 4u);
                        act_b1 = (half == 0u) ? (i32x2){b1_v4[0], b1_v4[1]} : (i32x2){b1_v4[2], b1_v4[3]};
                    }
                    i32x2 act_b0 = {0, 0};
                    if (b0_any) {
                        i32x4 b0_v4 = *(CGPtr<i32x4>)ptr_add_g_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF + g * 4u);
                        act_b0 = (half == 0u) ? (i32x2){b0_v4[0], b0_v4[1]} : (i32x2){b0_v4[2], b0_v4[3]};
                    }

                    i32x2 va0 = {0, 0}, va1 = {0, 0}, va2 = {0, 0}, va3 = {0, 0}, va4 = {0, 0};
                    decode_fused_gemv_fp32_5limb_rdna4(
                        eff_sub, s_edt, va_base_u32, aux_base_u32, false,
                        blk_cw_pair, blk_hi1w, g, lane, va0, va1, va2, va3, va4);

                    i64 row_dot = 0LL;
                    u32 row_rem = 0u;
                    #pragma clang loop unroll(disable)
                    for (u32 s_ul = 0u; s_ul < n_limbs; ++s_ul) {
                        u32 ul = __builtin_amdgcn_readfirstlane(s_ul);
                        exec_wmma_or_vdot_16x16_limb_rdna4<true>(
                            ul == 0u, ul > 0u, va0, act_b2, act_b1, act_b0, skip_b1, b0_any, row_dot, row_rem);
                        va0 = va1; va1 = va2; va2 = va3; va3 = va4;
                    }

                    u64 d_lo = ((u64)row_dot << 8u) | (u64)row_rem;
                    u64 d_hi = (u64)(row_dot >> 56);
                    add_u128_pair(t128_hi, t128_lo, d_hi, d_lo, t128_hi, t128_lo);
                }
            }

            if (lane < 16u && (t128_hi | t128_lo) != 0ULL) {
                u32 tsgn = (u32)(t128_hi >> 63u);
                u64 mh = t128_hi;
                u64 ml = t128_lo;
                if (tsgn != 0u) {
                    sub_u128_pair(0ULL, 0ULL, mh, ml, mh, ml);
                }
                StickySuperAccI128 dg{tsgn, 0u, mh, ml, step_exp};
                if (s_scf != LSI4_GPU_TILE_SCALE_NONE) {
                    CGPtr<u32> sc_base_u32 = ptr_add_g_u32_masked(s_planes, sc_word_off);
                    if (s_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = (sc_base_u32[lane >> 2u] >> ((lane & 3u) << 3u)) & 0xFFu;
                        if (e_top == 0u) {
                            dg = sticky_superacc_i128_zero();
                        } else {
                            u32 native_dtype = __builtin_amdgcn_readfirstlane(s_mc_plan[LSI4_MC_WORD_NATIVE_DTYPE]);
                            dg.exp2 += (i32)e_top - exp8_16_bias_for_subfmt_rdna4(eff_sub, native_dtype);
                        }
                    } else {
                        dg = scale_u128_f32_bits_compact(
                            dg, load_tile_scale_bits_g_at_rdna4(sc_base_u32, s_scf, lane, sc_slot));
                    }
                }
                if ((dg.hi | dg.lo) != 0ULL) {
                    my_acc128 = merge_superacc_i128_fused_rdna4(my_acc128, dg);
                }
            }
        }
    }

    if (lane < 16u) {
        red_lds.hi[wave_id][lane] = my_acc128.hi;
        red_lds.lo[wave_id][lane] = my_acc128.lo;
        red_lds.se[wave_id][lane] = pack_u128_se(my_acc128.sign, my_acc128.exp2);
    }
    _strict_barrier();

    if (wave_id == 0u && lane < 16u) {
        #pragma clang loop unroll(disable)
        for (u32 w = 1u; w < 8u; ++w) {
            u64 whi = red_lds.hi[w][lane];
            u64 wlo = red_lds.lo[w][lane];
            if ((whi | wlo) != 0ULL) {
                u32 wsgn = 0u;
                i32 wexp = 0;
                unpack_u128_se(red_lds.se[w][lane], wsgn, wexp);
                my_acc128 = merge_superacc_i128_fused_rdna4(
                    my_acc128, StickySuperAccI128{wsgn, 0u, whi, wlo, wexp});
            }
        }
    }
    _strict_barrier();
    return my_acc128;
}

// ============================================================================
// 3. Launch 2: Single-Token (N = 1) FP32 Fused Gate + Up + SwiGLU + Inter Slicer
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_moe_gate_up_swiglu_mc (n_tokens == 1).
// Calls: eval_moe_fp32_n1_vdot_tile_rdna4, finish_moe_gate_up_row_u128_f32_bits_compact,
//   eval_swiglu_rounded_f32_bits_rdna4, pack_moe_swiglu_inter_iu8_tile_rdna4<false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> __restrict__ d_worklist,
    CGPtr<u32> __restrict__ d_counters_u32,
    CGPtr<u32> __restrict__ d_sorted_routes_u32,
    CGPtr<u32> __restrict__ d_act_nat_tiles_u32,
    CGPtr<u32> __restrict__ d_act_h64_tiles_u32,
    GPtr<u32> __restrict__ d_inter_nat_tiles_u32,
    f32 down_input_scale_inv,
    u32 inter_dim,
    u32 hidden_dim,
    u32 inter_dtype,
    u32 down_prec_flags
) {
    __lds Rdna4MoeFp32N1GateUpLds lds;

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
    u32 num_b64_inter = (inter_dim + 63u) >> 6u;
    if (blk64_inter >= num_b64_inter) {
        return;
    }

    if (tid == 0u) {
        u64 e64  = (u64)exp_w_init;
        u64 i64p = (u64)d_inter_nat_tiles_u32;
        u64 sr64 = (u64)d_sorted_routes_u32;
        u64 an64 = (u64)d_act_nat_tiles_u32;
        u64 ah64 = (u64)d_act_h64_tiles_u32;
        lds.wg_args[0]  = (u32)e64;
        lds.wg_args[1]  = (u32)(e64 >> 32u);
        lds.wg_args[2]  = (u32)i64p;
        lds.wg_args[3]  = (u32)(i64p >> 32u);
        lds.wg_args[4]  = f32_to_u32_bits(down_input_scale_inv);
        lds.wg_args[5]  = inter_dtype;
        lds.wg_args[6]  = down_prec_flags;
        lds.wg_args[7]  = inter_dim;
        lds.wg_args[8]  = blk64_inter;
        lds.wg_args[9]  = route_start;
        lds.wg_args[10] = route_count;
        lds.wg_args[11] = hidden_dim;
        lds.wg_args[12] = (u32)sr64;
        lds.wg_args[13] = (u32)(sr64 >> 32u);
        lds.wg_args[14] = (u32)an64;
        lds.wg_args[15] = (u32)(an64 >> 32u);
        lds.wg_args[16] = (u32)ah64;
        lds.wg_args[17] = (u32)(ah64 >> 32u);
    }
    _strict_barrier();

    u32 s_rcnt = __builtin_amdgcn_readfirstlane(lds.wg_args[10]);

    #pragma clang loop unroll(disable)
    for (u32 c_loc = 0u; c_loc < s_rcnt; ++c_loc) {
        u32 s_cloc = __builtin_amdgcn_readfirstlane(c_loc);

        #pragma clang loop unroll(disable)
        for (u32 gu = 0u; gu < 2u; ++gu) {
            u32 s_gu = __builtin_amdgcn_readfirstlane(gu);

            #pragma clang loop unroll(disable)
            for (u32 r_sub = 0u; r_sub < 4u; ++r_sub) {
                u32 s_rsub = __builtin_amdgcn_readfirstlane(r_sub);
                u32 s_inter_d = __builtin_amdgcn_readfirstlane(lds.wg_args[7]);
                u32 s_blk64_in = __builtin_amdgcn_readfirstlane(lds.wg_args[8]);
                u32 col64_base = s_blk64_in * 64u + s_rsub * 16u;
                if (col64_base >= s_inter_d) {
                    if (wave_id == 0u && lane < 16u) {
                        lds.gate_f32[s_rsub * 16u + lane] = 0u;
                    }
                    continue;
                }

                StickySuperAccI128 row_acc;
                {
                    CGPtr<u32> exp_w_k = uniform_const_g_ptr_u32_rdna4(lds.wg_args[0], lds.wg_args[1]);
                    CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w_k + s_gu * LSI4_MOE_PROJ_U32_WORDS);
                    CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_PLANES_LO));
                    CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_MC_PLAN_LO));
                    u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
                    u32 M_total = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_M_TOTAL_ROWS]);
                    u32 tile_m = (row_off + col64_base) >> 4u;
                    CGPtr<u32> sr_ptr = uniform_const_g_ptr_u32_rdna4(lds.wg_args[12], lds.wg_args[13]);
                    u32 r_pos = __builtin_amdgcn_readfirstlane(lds.wg_args[9]) + s_cloc;
                    u32 my_act_row = __builtin_amdgcn_readfirstlane(sr_ptr[r_pos * 2u + 0u]);
                    CGPtr<u32> an_ptr = uniform_const_g_ptr_u32_rdna4(lds.wg_args[14], lds.wg_args[15]);
                    CGPtr<u32> ah_ptr = uniform_const_g_ptr_u32_rdna4(lds.wg_args[16], lds.wg_args[17]);
                    u32 s_hid_d = __builtin_amdgcn_readfirstlane(lds.wg_args[11]);
                    u32 fam_mask = __builtin_amdgcn_readfirstlane(lds.wg_args[6]) & LSI4_MC_CALL_FAM_MASK;
                    row_acc = eval_moe_fp32_n1_vdot_tile_rdna4(
                        lds.red, planes_u32, mc_plan_u32, an_ptr, ah_ptr,
                        my_act_row, tile_m, M_total, s_hid_d, fam_mask, wave_id, lane);
                }

                if (wave_id == 0u && lane < 16u) {
                    u32 s_id2 = __builtin_amdgcn_readfirstlane(lds.wg_args[7]);
                    u32 s_b64_2 = __builtin_amdgcn_readfirstlane(lds.wg_args[8]);
                    u32 rm_local = s_b64_2 * 64u + s_rsub * 16u + lane;
                    u32 out_b = 0u;
                    if (rm_local < s_id2) {
                        CGPtr<u32> exp_w_k = uniform_const_g_ptr_u32_rdna4(lds.wg_args[0], lds.wg_args[1]);
                        CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w_k + s_gu * LSI4_MOE_PROJ_U32_WORDS);
                        u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
                        u32 cur_b = finish_moe_gate_up_row_u128_f32_bits_compact(
                            row_acc, exp_w_k, s_gu, row_off + rm_local, rm_local);
                        if (s_gu == 0u) {
                            out_b = cur_b;
                        } else {
                            u32 s_idt = __builtin_amdgcn_readfirstlane(lds.wg_args[5]);
                            out_b = eval_swiglu_rounded_f32_bits_rdna4(
                                lds.gate_f32[s_rsub * 16u + lane], cur_b, s_idt);
                        }
                    }
                    lds.gate_f32[s_rsub * 16u + lane] = out_b;
                }
            }
        }
        _strict_barrier();

        if (wave_id == 0u) {
            GPtr<u32> s_inter_nat = uniform_mut_g_ptr_u32_rdna4(lds.wg_args[2], lds.wg_args[3]);
            u32 s_dinv_bits = __builtin_amdgcn_readfirstlane(lds.wg_args[4]);
            u32 s_idt = __builtin_amdgcn_readfirstlane(lds.wg_args[5]);
            u32 s_idt_raw = s_idt & 0xFFu;
            u32 s_dpf = __builtin_amdgcn_readfirstlane(lds.wg_args[6]);
            u32 s_inter_d = __builtin_amdgcn_readfirstlane(lds.wg_args[7]);
            u32 s_blk64_in = __builtin_amdgcn_readfirstlane(lds.wg_args[8]);
            u32 r_pos = __builtin_amdgcn_readfirstlane(lds.wg_args[9]) + s_cloc;
            u32 s_nb64_inter = (s_inter_d + 63u) >> 6u;

            bool scale_is_unit = (s_dinv_bits == 0x3F800000u);
            i32 base_qmin = scale_is_unit
                ? ((s_idt_raw == LSI4_GPU_DTYPE_BF16) ? -133 : ((s_idt_raw == LSI4_GPU_DTYPE_F16) ? -24 : -149))
                : -149;
            u32 inter_tier = (s_idt_raw == LSI4_GPU_DTYPE_F32 || s_idt_raw == LSI4_GPU_DTYPE_F16 || (s_dpf & 1u) != 0u)
                ? LSI4_GPU_PREC_BFP24_STICKY_I128
                : LSI4_GPU_PREC_BFP16_STICKY_I64;

            u32 k0 = s_blk64_in * 64u + lane;
            u32 k1 = k0 + 32u;
            u32 b0_f32 = (k0 < s_inter_d) ? lds.gate_f32[lane] : 0u;
            u32 b1_f32 = (k1 < s_inter_d) ? lds.gate_f32[lane + 32u] : 0u;
            GPtr<u32> rec_ptr = s_inter_nat + (r_pos * s_nb64_inter + s_blk64_in) * ACT_TILE_U32_STRIDE;
            pack_moe_swiglu_inter_iu8_tile_rdna4<false>(
                rec_ptr, b0_f32, b1_f32, lane, inter_tier, base_qmin, s_dinv_bits, lds.s_q24_inter);
        }
        if (s_cloc + 1u < s_rcnt) {
            _strict_barrier();
        }
    }
}

// ============================================================================
// 4. Launch 3: Single-Token (N = 1) Pure-Integer FP32 Grouped Down / Gate / Up
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_moe_grouped_down_mc (n_tokens == 1).
// Calls: eval_moe_fp32_n1_vdot_tile_rdna4 and sticky_superacc_i128_merge (0 floating-point ops).
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_moe_grouped_down_fp32_n1_vdot(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> __restrict__ d_worklist,
    CGPtr<u32> __restrict__ d_counters_u32,
    CGPtr<u32> __restrict__ d_sorted_routes_u32,
    CGPtr<u32> __restrict__ d_act_nat_tiles_u32,
    CGPtr<u32> __restrict__ d_act_h64_tiles_u32,
    GPtr<u32> __restrict__ d_route_sticky_out_u32,
    u32 out_dim,
    u32 k_dim,
    u32 down_flags
) {
    __lds Rdna4MoeFp32N1WaveRedLds red_lds;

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
    CGPtr<u32> pw_d = uniform_g_ptr_u32_rdna4(
        exp_table_u32 + eid * LSI4_MOE_EXPERT_U32_WORDS + proj_idx * LSI4_MOE_PROJ_U32_WORDS);
    CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_d, LSI4_MOE_PROJ_PLANES_LO));
    CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_d, LSI4_MOE_PROJ_MC_PLAN_LO));
    u32 row_off = __builtin_amdgcn_readfirstlane(pw_d[LSI4_MOE_PROJ_ROW_OFFSET]);
    u32 M_total = __builtin_amdgcn_readfirstlane(pw_d[LSI4_MOE_PROJ_M_TOTAL_ROWS]);

    u32 tm_first = row_off >> 4u;
    u32 tm_last = (row_off + out_dim - 1u) >> 4u;
    u32 tile_m = tm_first + __builtin_amdgcn_workgroup_id_x();
    if (tile_m > tm_last) {
        return;
    }

    u32 v_out_lo  = opaque_u32_v((u32)(u64)d_route_sticky_out_u32);
    u32 v_out_hi  = opaque_u32_v((u32)((u64)d_route_sticky_out_u32 >> 32u));
    u32 v_out_dim = opaque_u32_v(out_dim);
    u32 v_fl      = opaque_u32_v(down_flags);
    u32 v_row_off = opaque_u32_v(row_off);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;

    d_sorted_routes_u32 = pin_const_g_ptr_rdna4(d_sorted_routes_u32);
    d_act_nat_tiles_u32 = pin_const_g_ptr_rdna4(d_act_nat_tiles_u32);
    d_act_h64_tiles_u32 = pin_const_g_ptr_rdna4(d_act_h64_tiles_u32);

    bool index_by_tok = (down_flags & LSI4_MOE_DOWN_ACT_INDEXED_BY_TOKEN) != 0u;
    u32 fam_mask = down_flags & LSI4_MC_CALL_FAM_MASK;

    #pragma clang loop unroll(disable)
    for (u32 c_loc = 0u; c_loc < route_count; ++c_loc) {
        u32 r_pos = route_start + c_loc;
        u32 my_act_row = __builtin_amdgcn_readfirstlane(
            index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos);
        u32 r_slot = __builtin_amdgcn_readfirstlane(d_sorted_routes_u32[r_pos * 2u + 1u]);

        StickySuperAccI128 row_acc = eval_moe_fp32_n1_vdot_tile_rdna4(
            red_lds, planes_u32, mc_plan_u32, d_act_nat_tiles_u32, d_act_h64_tiles_u32,
            my_act_row, tile_m, M_total, k_dim, fam_mask, wave_id, lane);

        if (wave_id == 0u && lane < 16u) {
            GPtr<u32> s_rout = uniform_mut_g_ptr_u32_rdna4(v_out_lo, v_out_hi);
            u32 s_odim = __builtin_amdgcn_readfirstlane(v_out_dim);
            u32 s_fl = __builtin_amdgcn_readfirstlane(v_fl);
            u32 s_roff = __builtin_amdgcn_readfirstlane(v_row_off);
            bool acc_partial = (s_fl & LSI4_MOE_DOWN_ACCUMULATE_PARTIAL) != 0u;

            u32 rg = tile_m * 16u + lane;
            if (rg >= s_roff && rg < s_roff + s_odim) {
                u32 dst_idx = r_slot * s_odim + (rg - s_roff);
                if (acc_partial) {
                    StickySplitKPartU128 prev = ((CGPtr<StickySplitKPartU128>)s_rout)[dst_idx];
                    row_acc = sticky_superacc_i128_merge(
                        StickySuperAccI128{prev.sign & 1u, 0u, prev.hi, prev.lo, prev.exp2}, row_acc);
                }
                ((GPtr<StickySplitKPartU128>)s_rout)[dst_idx] =
                    StickySplitKPartU128{row_acc.hi, row_acc.lo, row_acc.exp2, row_acc.sign & 1u, 0u, 0u};
            }
        }
    }
}
