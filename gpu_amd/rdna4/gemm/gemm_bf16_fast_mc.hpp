// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/gemm/gemm_bf16_fast_mc.hpp — Stage 2B.1 (RDNA 4 Wave32): Dedicated Stripped-Argument
// Fast-Inference BF16 VOP3P 2x16-Bit Unpack -> 1-WMMA Tiled GEMM (N <= 16) & Prefill (N > 16) Kernels.
//
// What this module computes:
//   Provides two dedicated single-dtype fast-inference (accuracy_mode != 0) BF16 Matrix-Core entrypoints
//   on AMD RDNA 4 (gfx1201, gfx1200, Wave32) with dead fallback arguments and non-BF16 / strict-bitwise
//   branches stripped out:
//     1. lsi4_rdna4_dyadic_bf16_mc_gemm_f32: 1-Wave32 (32-thread, 0 B LDS, 0 barriers) tiled GEMM for
//        multi-token batches 5 <= N <= 16 (and N <= 16 dispatches).
//     2. lsi4_rdna4_dyadic_bf16_mc_prefill_f32: 4-Wave32 (128-thread, 2,304 B stride-36 LDS) cooperative
//        prefill GEMM for N > 16 batches.
//
// Why its math is exact:
//   Subformat 22 (8-octave 11-bit BF16), subformat 21 (15-octave + IEEE subnormal sm8 + sh4 BF16), and
//   subformat 16 (6-slice dyadic BF16) reconstruct 100% bit-exact original IEEE-754 BF16 weight bits in
//   full 32-bit VGPRs via pure-integer byte-permute and packed 2x16-bit bitfield ops (zero LDS lookup
//   tables, zero activation bit-slicing, zero True16 .l/.h sub-register ops), feeding hardware
//   v_wmma_f32_16x16x16_bf16 directly into register-resident float8 accumulators (with 2^-8 subnormal
//   row compensation on 1 <= e_top <= 14 subformat 21 rows and exact ts * 2^21 scaling on non-EXP8_16
//   subformat 16 rows), followed by inline natural Compressed Sparse Row residuals and ties-to-even RNE.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/linear_executor.rs.
//
// Calls:
//   - Shared RDNA 4 primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp (transitively importing
//     raw_act_loaders.hpp, vop3p_float_unpack.hpp, and vdot_and_wmma_ops.hpp).

#include "../common/ieee754_chunk_epilogue.hpp"

template <bool IS_PREFILL, typename LdsT>
static __attribute__((always_inline)) void run_dyadic_bf16_fast_mc_rdna4(
    LdsT& lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    CGPtr<u32> bias_u32,
    GPtr<u32> out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 wg_y = __builtin_amdgcn_workgroup_id_y();
    constexpr u32 WAVES = IS_PREFILL ? 4u : 1u;
    if (wg_y * (WAVES * 16u) >= M || tile_n * 16u >= N || K == 0u) {
        return;
    }

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = IS_PREFILL ? __builtin_amdgcn_readfirstlane(tid >> 5u) : 0u;
    u32 lane = tid & 31u;
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 tile_m = wg_y * WAVES + wave_id;
    u32 tok_n = tile_n * 16u + id16;
    bool tok_valid = (tok_n < N);

    u32 s_dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 s_cf = __builtin_amdgcn_readfirstlane(call_flags);
    u32 s_rstr = __builtin_amdgcn_readfirstlane(out_row_stride);
    u32 v_ep_pack = pack_pq_ep_scalars_rdna4(
        lane, bias_u32, out_u32, ps_sig32, ps_exp_flags, s_dt_pk, s_cf, s_rstr);

    u32 act_dt = s_dt_pk & 0xFFu;
    u32 raw_sk = s_cf >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 split_k = (raw_sk > 1u) ? raw_sk : 1u;
    u32 num_b64 = (K + 63u) >> 6u;
    u32 kz_init = __builtin_amdgcn_workgroup_id_z();
    u32 chunk_b64 = (split_k > 1u) ? div_u32_pure_int(num_b64 + split_k - 1u, split_k) : num_b64;
    u32 blk_start = kz_init * chunk_b64;
    u32 blk_end = blk_start + chunk_b64;
    if (blk_end > num_b64) blk_end = num_b64;

    u32 num_b_tot = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);

    bool stagger_rne = ((s_cf & LSI4_MC_CALL_TORCH_STAGE_RNE) != 0u) && (split_k == 1u);
    u32 stagger_start = stagger_rne
        ? stagger_blk_start_n2_plus_rdna4(tile_m, M, K, num_b64)
        : blk_start;
    u32 num_steps = (blk_end > blk_start) ? (blk_end - blk_start) : 0u;
    bool per_wave_act = IS_PREFILL && stagger_rne && (K == 2048u) && (M > 32u);
    bool want_pre_csr = stagger_rne && ((s_cf & LSI4_MC_CALL_INLINE_CSR) != 0u) && (tile_m * 16u < M);
    Rdna4PreWmmaBf16CsrWave csr_st = init_pre_wmma_bf16_csr_wave_rdna4(
        want_pre_csr, mc_plan_u32, num_b_tot, tile_m * 16u + id16, M, stagger_start);

    float8 zf8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8 c_acc = zf8;

    #pragma clang loop unroll(disable)
    for (u32 step = 0u; step < num_steps; ++step) {
        u32 blk64 = stagger_rne ? wrap_blk64_rdna4(stagger_start, step, num_b64) : (blk_start + step);
        if (csr_st.wave_any_csr && blk64 == 0u) {
            csr_st.csr_cur = csr_st.csr_beg;
        }
        if constexpr (IS_PREFILL) {
            if (!per_wave_act) {
                stage_fast_float_prefill_act_stride36_rdna4<true>(
                    lds, x_nat_raw_u32, tile_n, blk64, N, K, act_dt, wave_id, lane);
            }
        } else {
            (void)lds;
        }

        if (tile_m * 16u < M) {
            u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
            u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = 22u;
            if (tile_dir_u32 != nullptr) {
                t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                bucket_idx = bmeta & 0xFFu;
                dir_sub = (bmeta >> 8u) & 0xFFu;
            }
            bool dir_bf16_dyadic = (tile_dir_u32 == nullptr)
                || dir_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT
                || dir_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
                || dir_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8;
            if (dir_sub != LSI4_GPU_TILE_SUBFMT_ZERO && bucket_idx < num_b_tot && dir_bf16_dyadic) {
                u32 bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
                u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                u32 raw_sub = cfg4 & 0xFFu;
                u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                u32 s_h64 = (cfg5 >> 8u) & 1u;
                u32 eff_sub = (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8)
                    ? ((va_slices == 6u) ? 16u : 0u) : raw_sub;

                if (s_h64 == 0u && (eff_sub == 22u || eff_sub == 21u || eff_sub == 16u)) {
                    u32 s_scf = (cfg4 >> 8u) & 0xFFu;
                    u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                    u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                    u32 sc_stride = tile_scale_byte_stride(s_scf);
                    CGPtr<u32> va_base_u32 = ptr_add_g_u32_masked(
                        planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
                    CGPtr<u32> sc_base_u32 = ptr_add_g_u32_masked(
                        planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u));
                    u32 e_top = resolve_dyadic_1wmma_etop_rdna4<true>(eff_sub, s_scf, sc_base_u32, id16);

                    bool is_sub22 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT);
                    bool row_ps = (!is_sub22) && dyadic_1wmma_row_prescaled_rdna4<true>(eff_sub, e_top);
                    u32 ps_mask16 = __builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu;
                    bool needs_ts21 = (!is_sub22) && dyadic_1wmma_needs_ts_postscale21_rdna4(eff_sub, s_scf);
                    bool direct_c = is_sub22 || ((ps_mask16 == 0u) && !needs_ts21);
                    float8 acc_cur = direct_c ? c_acc : zf8;

                    i32x2 cw_pair = {0, 0};
                    u32 hi1w = 0u;
                    if (is_sub22) {
                        CGPtr<u32> aux_base_u32 = ptr_add_g_u32_masked(
                            planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));
                        cw_pair = load_wt_i32x2_rdna4(va_base_u32, 256u + lane * 2u, false);
                        hi1w = load_wt_u32_rdna4(aux_base_u32, lane, false);
                    }

                    #pragma unroll
                    for (u32 g = 0u; g < 4u; ++g) {
                        u32 kg16 = blk64 * 64u + g * 16u;
                        if (kg16 < K) {
                            i32x4 act_v4 = {0, 0, 0, 0};
                            if constexpr (IS_PREFILL) {
                                if (per_wave_act) {
                                    if (tok_valid) {
                                        act_v4 = load_raw_act_vec8_ptr_rdna4<true>(
                                            x_nat_raw_u32, tok_n * K, kg16 + half * 8u, K, act_dt);
                                    }
                                } else {
                                    u32 ao = g * 8u + half * 4u;
                                    if (tok_valid) {
                                        act_v4 = {(i32)lds.act[id16][ao + 0u], (i32)lds.act[id16][ao + 1u],
                                                  (i32)lds.act[id16][ao + 2u], (i32)lds.act[id16][ao + 3u]};
                                    }
                                }
                            } else if (tok_valid) {
                                act_v4 = load_raw_act_vec8_ptr_rdna4<true>(x_nat_raw_u32, tok_n * K, kg16 + half * 8u, K, act_dt);
                            }
                            i32x2 w0_p = load_wt_i32x2_rdna4(va_base_u32, g * 64u + lane * 2u, false);
                            short8 wt_s8;
                            if (is_sub22) {
                                u32 cw_u = (g < 2u) ? (u32)cw_pair[0] : (u32)cw_pair[1];
                                u32 cw16 = (cw_u >> ((g & 1u) * 16u)) & 0xFFFFu;
                                u32 hi8 = (hi1w >> (g * 8u)) & 0xFFu;
                                wt_s8 = unpack_bf16_subfmt22_short8_rdna4<true>(e_top, w0_p, cw16, hi8);
                            } else {
                                u32 nw_u = load_wt_u32_rdna4(va_base_u32, 256u + (g >> 1u) * 64u + lane * 2u + (g & 1u), false);
                                wt_s8 = unpack_bf16_subfmt21_or_16_short8_rdna4<true>(eff_sub, e_top, w0_p, nw_u, 0u);
                            }
                            wt_s8 = patch_wt_s8_bf16_csr_rdna4(wt_s8, csr_st, blk64, g, half);
                            acc_cur = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                                wt_s8, __builtin_bit_cast(short8, act_v4), acc_cur);
                        }
                    }

                    if (direct_c) {
                        c_acc = acc_cur;
                    } else {
                        #pragma unroll
                        for (u32 r = 0u; r < 8u; ++r) {
                            u32 r16 = half * 8u + r;
                            f32 row_mul = (((ps_mask16 >> r16) & 1u) != 0u) ? 0.00390625f : 1.0f;
                            if (needs_ts21) {
                                u32 ts_b = load_tile_scale_bits_g_at_rdna4(sc_base_u32, s_scf, r16, 0u);
                                u32 tmag = ts_b & 0x7FFFFFFFu;
                                row_mul = (tmag == 0u || tmag >= 0x7F800000u)
                                    ? 0.0f
                                    : __builtin_amdgcn_ldexpf(u32_to_f32(ts_b), 21);
                            }
                            c_acc[r] += acc_cur[r] * row_mul;
                        }
                    }
                }
            }
        }

        if constexpr (IS_PREFILL) {
            if (!per_wave_act) {
                _strict_barrier();
            }
        }
    }

    finish_fast_float_wmma_epilogue_rdna4(
        c_acc, v_ep_pack, mc_plan_u32, x_nat_raw_u32,
        tile_m, half, tok_n, tok_valid, M, N, K, csr_st.csr_handled);
}

// ============================================================================
// Exported Fast-Inference RDNA 4 BF16 1-WMMA Tiled GEMM & Prefill Entrypoints
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/linear_executor.rs.
// Calls: run_dyadic_bf16_fast_mc_rdna4<false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_rdna4_dyadic_bf16_mc_gemm_f32(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ mc_plan_u32,
    CGPtr<u32> __restrict__ x_nat_raw_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    Rdna4FastFloatDummyLds dummy_lds;
    run_dyadic_bf16_fast_mc_rdna4<false>(
        dummy_lds, planes_u32, mc_plan_u32, x_nat_raw_u32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, M, N, K, dtypes_packed, call_flags, out_row_stride);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/linear_executor.rs.
// Calls: run_dyadic_bf16_fast_mc_rdna4<true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_rdna4_dyadic_bf16_mc_prefill_f32(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ mc_plan_u32,
    CGPtr<u32> __restrict__ x_nat_raw_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    __lds Rdna4FastFloatPrefillLds lds;
    run_dyadic_bf16_fast_mc_rdna4<true>(
        lds, planes_u32, mc_plan_u32, x_nat_raw_u32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, M, N, K, dtypes_packed, call_flags, out_row_stride);
}
