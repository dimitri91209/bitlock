// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/gemm/gemm_dyadic_strict_fallback.hpp — Stage 2B.3 (RDNA 4 Wave32): Rolled Cold
// Strict-Bitwise (Kulisch896) Dyadic GEMM/Prefill Fallbacks, FP32 4/5-Limb StickySuperAccI128
// Dyadic GEMM/Prefill Kernels, and <= 96-VGPR Compressed-VRAM Survivor Row Replay.
//
// What this module computes:
//   1. Cold Strict-Bitwise (accuracy_mode == 0) & general fallback dyadic Matrix-Core GEMM/Prefill
//      entrypoints (lsi4_v3_matrix_core_gemm_f32, lsi4_v3_dyadic_mc_prefill_f32) executing rolled
//      2/3-limb integer WMMA Horner slices (subformats 16, 19, 21, 22, 23, 25) over natural and
//      rotated Walsh-Hadamard integer activation tiles into 62-bit StickyAccI64.
//   2. Exact FP32 dyadic Matrix-Core GEMM/Prefill entrypoints (lsi4_v3_dyadic_fp32_dec_f32,
//      lsi4_v3_dyadic_fp32_pre_f32) executing 4-limb subformat 24 (27-bit FP32) and 5-limb
//      subformat 18 (28-bit FP32) integer WMMA Horner slices into 128-bit StickySuperAccI128.
//   3. ExactFunnel candidate survivor row dot-product replay and legacy block-64 compressed-VRAM
//      evaluator (lsi4_v3_compressed_gemm_f32), capped at <= 96 VGPRs with 0 spills.
//
// Why its math is exact:
//   Multi-limb signed/unsigned 8-bit integer WMMA slices reconstruct every encoded BF16, FP16,
//   FP8, and FP32 weight mantissa bit losslessly (preserving the 0-ULP FP16 subformat 19 scale
//   invariant on zero/subnormal rows) and accumulate exact integer partial products into StickyAccI64
//   or StickySuperAccI128 before single-step IEEE-754 ties-to-even rounding.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/{linear_executor, funnel_executor}.rs.
//
// Calls:
//   - Shared primitives in gpu_amd/rdna4/common/{ieee754_chunk_epilogue, raw_act_loaders,
//     vop3p_float_unpack, vdot_and_wmma_ops}.hpp and gpu_amd/rdna4/gemm/gemm_direct_int_mc.hpp.

#include "../common/fp32_u128_epilogue.hpp"
#include "gemm_direct_int_mc.hpp"

// ============================================================================
// 1. Dyadic Subformat Matcher & Rolled Cold Strict-Bitwise / FP32 GEMM Template
// ============================================================================

template <bool USE_U128>
static __attribute__((always_inline)) bool match_dyadic_subfmt_rdna4(u32 sub) {
    if constexpr (USE_U128) {
        return sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14
            || sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT;
    } else {
        return sub == 16u || sub == 19u || sub == 21u
            || sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT
            || sub == LSI4_GPU_TILE_SUBFMT_FP16_8OCT_14BIT
            || sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT;
    }
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) void run_dyadic_mc_gemm_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* planes_u32,
    const u32* mc_plan_u32,
    const u32* act_nat_tiles_u32,
    const u32* act_h64_tiles_u32,
    const u32* x_nat_raw_u32,
    const f32* x_h64_f32,
    const u32* bias_u32,
    u32* out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    constexpr u32 WAVES = IS_PREFILL ? 4u : 1u;
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 wave_id = IS_PREFILL ? __builtin_amdgcn_readfirstlane(tid >> 5u) : 0u;
    u32 lane = tid & 31u;
    u32 tile_m = __builtin_amdgcn_workgroup_id_y() * WAVES + wave_id;

    u32 static_flags = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    bool has_companion = (static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u;
    u32 native_dtype = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 comp_cfg0_init = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = has_companion
        && (((comp_cfg0_init >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (((comp_cfg0_init >> 8u) & 0xFFu) == 0u);
    u32 raw_sk = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 split_k = (raw_sk > 1u) ? raw_sk : 1u;

    u32 num_b64 = (K + 63u) >> 6u;
    u32 kz_init = __builtin_amdgcn_workgroup_id_z();
    u32 chunk_b64 = (split_k > 1u) ? div_u32_pure_int(num_b64 + split_k - 1u, split_k) : num_b64;
    u32 blk_start = kz_init * chunk_b64;
    u32 blk_end = blk_start + chunk_b64;
    if (blk_end > num_b64) blk_end = num_b64;
    u32 v_ep_pack = pack_mc_ep_scalars_rdna4(
        lane, x_nat_raw_u32, x_h64_f32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, dtypes_packed, call_flags, out_row_stride,
        static_flags, per_row_comp_only);

    // Stash kernel pointer pairs & loop bounds in 1 VGPR via v_writelane_b32 so live SGPR pressure
    // across the K-loop stays well below 90 with 0 SGPR spills.
    u32 v_k_pack = 0u;
    asm volatile("" : "+v"(v_k_pack));
    writelane_imm_pq_rdna4<0u>(v_k_pack, (u32)(u64)planes_u32);
    writelane_imm_pq_rdna4<1u>(v_k_pack, (u32)((u64)planes_u32 >> 32u));
    writelane_imm_pq_rdna4<2u>(v_k_pack, (u32)(u64)mc_plan_u32);
    writelane_imm_pq_rdna4<3u>(v_k_pack, (u32)((u64)mc_plan_u32 >> 32u));
    writelane_imm_pq_rdna4<4u>(v_k_pack, (u32)(u64)act_nat_tiles_u32);
    writelane_imm_pq_rdna4<5u>(v_k_pack, (u32)((u64)act_nat_tiles_u32 >> 32u));
    writelane_imm_pq_rdna4<6u>(v_k_pack, (u32)(u64)act_h64_tiles_u32);
    writelane_imm_pq_rdna4<7u>(v_k_pack, (u32)((u64)act_h64_tiles_u32 >> 32u));
    writelane_imm_pq_rdna4<8u>(v_k_pack, M);
    writelane_imm_pq_rdna4<9u>(v_k_pack, N);
    writelane_imm_pq_rdna4<10u>(v_k_pack, K);
    writelane_imm_pq_rdna4<11u>(v_k_pack, blk_start);
    writelane_imm_pq_rdna4<12u>(v_k_pack, blk_end);
    writelane_imm_pq_rdna4<13u>(v_k_pack, native_dtype);

    bool use_coop_lds = IS_PREFILL && (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr);
    if (!use_coop_lds && tile_m * 16u >= M) return;

    constexpr u32 R_STEP = IS_PREFILL ? (USE_U128 ? 2u : 4u) : 8u;
    constexpr u32 N_RGRP = 8u / R_STEP;
    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = IS_PREFILL ? (r_grp * R_STEP) : 0u;
        Rdna4AccHi8 acc_hi_dec = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        zero_rdna4_mc_spec_lds_acc<IS_PREFILL, USE_U128>(lds, tid);

        u32 s_blk_beg = unpack_ep_lane_rdna4(v_k_pack, 11u);
        u32 s_blk_end = unpack_ep_lane_rdna4(v_k_pack, 12u);

        #pragma clang loop unroll(disable)
        for (u32 blk64 = s_blk_beg; blk64 < s_blk_end; ++blk64) {
            u32 s_M = unpack_ep_lane_rdna4(v_k_pack, 8u);
            u32 s_N = unpack_ep_lane_rdna4(v_k_pack, 9u);
            u32 s_K = unpack_ep_lane_rdna4(v_k_pack, 10u);
            u32 s_nat_dt = unpack_ep_lane_rdna4(v_k_pack, 13u);
            u32 s_num_b64 = (s_K + 63u) >> 6u;
            const u32* s_an = (const u32*)(((u64)unpack_ep_lane_rdna4(v_k_pack, 5u) << 32u) | (u64)unpack_ep_lane_rdna4(v_k_pack, 4u));
            const u32* s_ah = (const u32*)(((u64)unpack_ep_lane_rdna4(v_k_pack, 7u) << 32u) | (u64)unpack_ep_lane_rdna4(v_k_pack, 6u));

            if constexpr (IS_PREFILL) {
                if (use_coop_lds) {
                    stage_rdna4_prefill_act_stride36<USE_U128>(
                        lds, (s_ah != nullptr) ? s_ah : s_an,
                        tile_n, s_N, s_num_b64, blk64, wave_id, lane);
                }
            }

            if (tile_m * 16u < s_M) {
                const u32* s_planes = (const u32*)(((u64)unpack_ep_lane_rdna4(v_k_pack, 1u) << 32u) | (u64)unpack_ep_lane_rdna4(v_k_pack, 0u));
                const u32* s_mp     = (const u32*)(((u64)unpack_ep_lane_rdna4(v_k_pack, 3u) << 32u) | (u64)unpack_ep_lane_rdna4(v_k_pack, 2u));
                const u32* tile_dir_u32 = load_desc_ptr_u32_v3(s_mp, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * s_num_b64 + blk64);
                u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = USE_U128 ? 18u : 16u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                    u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                    bucket_idx = bmeta & 0xFFu;
                    dir_sub = (bmeta >> 8u) & 0xFFu;
                }
                bool dir_maybe_dyadic = (tile_dir_u32 == nullptr)
                    || dir_sub == 16u || dir_sub == 18u || dir_sub == 19u || dir_sub == 21u
                    || dir_sub == 22u || dir_sub == 23u || dir_sub == 24u || dir_sub == 25u;
                if (dir_sub != LSI4_GPU_TILE_SUBFMT_ZERO
                    && bucket_idx < (u32)__builtin_amdgcn_readfirstlane(s_mp[LSI4_MC_WORD_BUCKET_COUNT])
                    && dir_maybe_dyadic) {
                    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                    u32 cfg4 = __builtin_amdgcn_readfirstlane(s_mp[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                    u32 raw_sub = cfg4 & 0xFFu;
                    u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                    u32 eff_sub = raw_sub;
                    if (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8) {
                        eff_sub = (va_slices == 14u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14
                                : ((va_slices == 7u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
                                : LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8);
                    }
                    if (match_dyadic_subfmt_rdna4<USE_U128>(eff_sub)) {
                        u32 p_off = __builtin_amdgcn_readfirstlane(s_mp[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                        u32 cfg5 = __builtin_amdgcn_readfirstlane(s_mp[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 s_scf = (cfg4 >> 8u) & 0xFFu;
                        u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                        u32 s_h64 = (cfg5 >> 8u) & 1u;
                        u32 sc_stride = tile_scale_byte_stride(s_scf);
                        const u32* va_base_u32  = ptr_add_u32_masked(s_planes, __builtin_amdgcn_readfirstlane((p_off + s_mp[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
                        const u32* sc_base_u32  = ptr_add_u32_masked(s_planes, __builtin_amdgcn_readfirstlane((p_off + s_mp[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u));
                        const u32* aux_base_u32 = ptr_add_u32_masked(s_planes, __builtin_amdgcn_readfirstlane((p_off + s_mp[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));

                        u32 id16 = lane & 15u;
                        u32 half = lane >> 4u;
                        u32 tok_n = tile_n * 16u + id16;
                        bool tok_valid = (tok_n < s_N);
                        const u32* act_src_buf = (s_h64 != 0u && s_ah != nullptr) ? s_ah : s_an;
                        if (act_src_buf != nullptr) {
                            const u32* act_gmem = ptr_add_u32_masked(act_src_buf, ((tok_valid ? tok_n : 0u) * s_num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                            u32 mx_bits = tok_valid ? load_act_meta_word_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD) : 0u;

                            if (__builtin_amdgcn_ballot_w32(mx_bits != 0u) != 0u) {
                                u32 act_flags = tok_valid ? load_act_meta_word_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_RDNA4_ACT_FLAGS_WORD) : 0u;
                                bool skip_b1 = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & 8u) == 0u)) == 0u);
                                u32 n_iu8_limbs = USE_U128
                                    ? ((eff_sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT) ? 4u : 5u)
                                    : ((eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT
                                        || eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) ? 2u : 3u);

                                u32 e_top_21 = 1u, e_top_f16 = 1u, sgn_w = 0u;
                                if constexpr (!USE_U128) {
                                    e_top_21 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4)
                                        ? resolve_dyadic_1wmma_etop_rdna4<true>(eff_sub, s_scf, sc_base_u32, id16)
                                        : 1u;
                                    e_top_f16 = (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7)
                                        ? resolve_dyadic_1wmma_etop_rdna4<false>(eff_sub, s_scf, sc_base_u32, id16)
                                        : 1u;
                                    sgn_w = (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7)
                                        ? *ptr_add_u32_masked(aux_base_u32, lane)
                                        : 0u;
                                }

                                #pragma clang loop unroll(disable)
                                for (u32 g = 0u; g < 4u; ++g) {
                                    i32x2 va0 = {0, 0}, va1 = {0, 0}, va2 = {0, 0};
                                    i32x2 w0_pair = {0, 0}, w1_pair = {0, 0}, w2_pair = {0, 0};
                                    u32 nw_or_cw = 0u, hi1w = 0u;
                                    if constexpr (USE_U128) {
                                        (void)e_top_21; (void)e_top_f16; (void)sgn_w; (void)va0; (void)va1; (void)va2;
                                        u32 base32_g = g * 64u + lane * 2u;
                                        w0_pair = *(const i32x2*)ptr_add_u32_masked(va_base_u32, base32_g);
                                        w1_pair = *(const i32x2*)ptr_add_u32_masked(va_base_u32, 256u + base32_g);
                                        w2_pair = *(const i32x2*)ptr_add_u32_masked(va_base_u32, 512u + base32_g);
                                        if (eff_sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT) {
                                            nw_or_cw = *ptr_add_u32_masked(va_base_u32, 768u + lane * 2u + (g >> 1u));
                                            hi1w = *ptr_add_u32_masked(aux_base_u32, lane);
                                        } else {
                                            u32 nib_off = 768u + (g >> 1u) * 64u + lane * 2u + (g & 1u);
                                            nw_or_cw = *ptr_add_u32_masked(va_base_u32, nib_off);
                                        }
                                    } else if (eff_sub >= LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT) {
                                        (void)w0_pair; (void)w1_pair; (void)w2_pair; (void)nw_or_cw; (void)hi1w;
                                        unpack_prelim1_de3_nonfp32_rdna4(eff_sub, va_base_u32, aux_base_u32, g, lane, va0, va1, va2);
                                    } else {
                                        (void)w0_pair; (void)w1_pair; (void)w2_pair; (void)nw_or_cw; (void)hi1w;
                                        u32 base32_g = g * 64u + lane * 2u;
                                        u32 nib_off = 256u + (g >> 1u) * 64u + lane * 2u + (g & 1u);
                                        i32x2 w0_legacy = *(const i32x2*)ptr_add_u32_masked(va_base_u32, base32_g);
                                        u32 nw = *ptr_add_u32_masked(va_base_u32, nib_off);
                                        u32 cw = (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7)
                                            ? *ptr_add_u32_masked(va_base_u32, 384u + lane * 2u + (g >> 1u))
                                            : 0u;
                                        unpack_dyadic_3limb_1x_rdna4(eff_sub, e_top_21, e_top_f16, w0_legacy, nw, cw, sgn_w, g, va0, va1, va2);
                                    }

                                    i64x8 dot_a = {0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL};
                                    u32 rem_lo4 = 0u, rem_hi4 = 0u;
                                    bool any_g = false;
                                    bool b0_any = (__builtin_amdgcn_ballot_w32((act_flags & (1u << (8u + g))) != 0u) != 0u);
                                    i32x2 vb2 = tok_valid ? load_act_iu8_pair_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, g, half, 0u) : (i32x2){0, 0};
                                    i32x2 vb1 = (tok_valid && !skip_b1) ? load_act_iu8_pair_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, g, half, 1u) : (i32x2){0, 0};

                                    #pragma clang loop unroll(disable)
                                    for (u32 limb = 0u; limb < n_iu8_limbs; ++limb) {
                                        shift_dot_a_rem8_rdna4<true>(dot_a, rem_lo4, rem_hi4);

                                        i32x2 va_g = {0, 0};
                                        if constexpr (USE_U128) {
                                            va_g = unpack_dyadic_or_prelim1_fp32_1limb_rdna4<false>(
                                                eff_sub, w0_pair, w1_pair, w2_pair, nw_or_cw, hi1w, g, limb);
                                        } else {
                                            va_g = (limb == 0u) ? va0 : ((limb == 1u) ? va1 : va2);
                                        }
                                        u32 sign_w = (limb == 0u) ? 1u : 0u;

                                        if (__builtin_amdgcn_ballot_w32((va_g[0] | va_g[1]) != 0) != 0u) {
                                            any_g = true;
                                            i32x8 h_g = exec_wmma_iu8_dual_hi16<true>(sign_w, va_g, vb2, vb1, skip_b1);
                                            add_i32x8_to_i64x8_rdna4<true>(dot_a, h_g);
                                            if (b0_any) {
                                                i32x2 vb0 = tok_valid ? ((const i32x2*)ptr_add_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half] : (i32x2){0, 0};
                                                i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
                                                i32x8 l_g = (sign_w != 0u)
                                                    ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vb0, z8, 0)
                                                    : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 0, vb0, z8, 0);
                                                accum_b0_divmod256_rdna4<true>(dot_a, rem_lo4, rem_hi4, l_g);
                                            }
                                        }
                                    }

                                    if (any_g) {
                                        u32 sx16_g_bits = tok_valid ? act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                                        bool sx_zero = false;
                                        i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);

                                        merge_step_lds_acc_rdna4<IS_PREFILL, USE_U128, true, false>(
                                            lds, s_mp, tid, r_beg, dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                            sx16_exp, 0, sc_base_u32, s_scf, eff_sub, s_nat_dt, 0u,
                                            false, 0u, 0, 0, tile_m, half, s_M, s_K, false, &acc_hi_dec);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (IS_PREFILL) {
                if (use_coop_lds) _strict_barrier();
            }
        }

        u32 ep_M = unpack_ep_lane_rdna4(v_k_pack, 8u);
        u32 ep_N = unpack_ep_lane_rdna4(v_k_pack, 9u);
        u32 ep_K = unpack_ep_lane_rdna4(v_k_pack, 10u);
        if (tile_m * 16u < ep_M) {
            const u32* ep_mp    = (const u32*)(((u64)unpack_ep_lane_rdna4(v_k_pack, 3u) << 32u) | (u64)unpack_ep_lane_rdna4(v_k_pack, 2u));
            const u32* ep_xn    = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 1u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 0u));
            const u32* ep_xh    = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 3u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 2u));
            const u32* ep_bi    = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 5u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 4u));
            u32* ep_ou          = (u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 7u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 6u));
            u32 ep_ps_sig       = unpack_mc_ep_scalar_rdna4(v_ep_pack, 8u);
            u32 ep_ps_ef        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 9u);
            u32 ep_dt           = unpack_mc_ep_scalar_rdna4(v_ep_pack, 10u);
            u32 ep_cf           = unpack_mc_ep_scalar_rdna4(v_ep_pack, 11u);
            u32 ep_rstr         = unpack_mc_ep_scalar_rdna4(v_ep_pack, 12u);
            u32 ep_sf           = unpack_mc_ep_scalar_rdna4(v_ep_pack, 13u);
            bool ep_prc         = unpack_mc_ep_scalar_rdna4(v_ep_pack, 14u) != 0u;
            u32 tok_out = tile_n * 16u + (lane & 15u);
            if (tok_out < ep_N) {
                finish_mc_spec_epilogue_rdna4<IS_PREFILL, USE_U128, true>(
                    lds, ep_mp, ep_xn, ep_xh, ep_bi, ep_ou,
                    ep_ps_sig, ep_ps_ef, ep_dt, ep_cf,
                    tid, r_beg, ep_sf, ep_prc, ep_M, ep_N, ep_K, (ep_K + 63u) >> 6u, tile_m, lane >> 4u, tok_out,
                    ep_rstr, &acc_hi_dec);
            }
        }
    }
}

// ============================================================================
// 2. Five Exported RDNA 4 Wave32 Strict-Bitwise / FP32 Dyadic & Replay Entrypoints
// ============================================================================

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_dyadic_mc_gemm_rdna4<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_v3_matrix_core_gemm_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<false, false> lds;
    run_dyadic_mc_gemm_rdna4<false, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_dyadic_mc_gemm_rdna4<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_v3_dyadic_mc_prefill_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<true, false> lds;
    run_dyadic_mc_gemm_rdna4<true, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_dyadic_mc_gemm_rdna4<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_v3_dyadic_fp32_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<false, true> lds;
    run_dyadic_mc_gemm_rdna4<false, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_dyadic_mc_gemm_rdna4<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_v3_dyadic_fp32_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<true, true> lds;
    run_dyadic_mc_gemm_rdna4<true, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// ExactFunnel Pass-1 / Pass-3 candidate survivor row dot-product replay and legacy non-swizzled
// block-64 compressed-VRAM evaluator, capped at <= 96 VGPRs with 0 spills via wave-uniform SGPR
// row/descriptor hoisting and live-range separation between swizzled and block-64 decoders.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_v3_compressed_gemm and
//   engine/src/runtime/{funnel_executor, linear_executor}.rs.
// Calls: load_desc_ptr_u32_v3, try_decode_mc_swizzled_elem_f32, decode_v3_block64_lane_f32,
//   apply_companion_scale_zp_v3, load_act_elem_f32, accum_strided_mc_csr_wave_f32,
//   __builtin_amdgcn_ds_bpermute.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_v3_compressed_gemm_f32(
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ surv_indices,
    const u32* __restrict__ n_surv_per_col,
    const u32* __restrict__ x_u32,
    f32* __restrict__ c_out,
    f32 tensor_scale_s2,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    const f32* __restrict__ x_h64_f32,
    u32 row_offset,
    u32 M_stride
) {
    u32 col_n = __builtin_amdgcn_workgroup_id_x();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = (u32)__builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    if (col_n >= N) return;

    u32 slot_m = __builtin_amdgcn_workgroup_id_y() * 8u + wave_id;
    u32 row_m = slot_m;
    if (surv_indices != nullptr) {
        u32 ns = (u32)__builtin_amdgcn_readfirstlane(n_surv_per_col[col_n]);
        if (slot_m >= ns) return;
        u32 surv_cap = call_flags >> 16u;
        u32 r_idx = (u32)__builtin_amdgcn_readfirstlane(surv_indices[col_n * surv_cap + slot_m]);
        if ((call_flags & LSI4_FUNNEL_CALL_FILTER_ROW_RANGE) != 0u) {
            if (r_idx < row_offset || r_idx >= row_offset + M) return;
            row_m = r_idx - row_offset;
        } else {
            row_m = r_idx;
        }
    }
    if (row_m >= M) return;

    u32 planes_len = (u32)__builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN]);
    if (planes_len == 0u) return;

    u32 num_b64 = (K + 63u) >> 6u;
    __lds f32 w_stash_lds[4][256];
    f32 lane_acc = 0.0f;

    #pragma clang loop unroll(disable)
    for (u32 b = 0u; b < num_b64; ++b) {
        w_stash_lds[0][tid] = 0.0f;
        w_stash_lds[1][tid] = 0.0f;
        w_stash_lds[2][tid] = 0.0f;
        w_stash_lds[3][tid] = 0.0f;
        u32 h64_0 = 0u, h64_b = 0u;
        bool has_b_nat = false;

        #pragma clang loop unroll(disable)
        for (u32 half = 0u; half < 2u; ++half) {
            u32 cur_tid = __builtin_amdgcn_workitem_id_x();
            u32 cur_lane = cur_tid & 31u;
            asm volatile("" : "+v"(cur_tid), "+v"(cur_lane));
            u32 kg = b * 64u + half * 32u + cur_lane;
            asm volatile("" : "+v"(kg));
            if (kg < K) {
                u32 nat_dt = dtypes_packed & 0xFFu;
                const u32* s_mc_plan = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
                f32 wv = 0.0f, b_nat = 0.0f;
                u32 is_h64_a = 0u, is_h64_b = 0u;
                bool swiz_ok = try_decode_mc_swizzled_elem_f32(
                    planes_u32, planes_len, s_mc_plan, row_m, kg, M, K, nat_dt, wv, is_h64_a);
                asm volatile("" : "+v"(wv), "+v"(is_h64_a));

                if (!swiz_ok) {
                    u32 kg_fb = b * 64u + half * 32u + (__builtin_amdgcn_workitem_id_x() & 31u);
                    asm volatile("" : "+v"(kg_fb));
                    decode_v3_fallback_block64_two_plane_lane_f32(
                        planes_u32, planes_len, plan_desc_u32, nat_dt, row_m * K + kg_fb,
                        call_flags & 1u, wv, is_h64_a, b_nat, has_b_nat, is_h64_b);
                }

                if (half == 0u) {
                    w_stash_lds[0][cur_tid] = wv;
                    w_stash_lds[2][cur_tid] = b_nat;
                    h64_0 = is_h64_a;
                    h64_b = is_h64_b;
                } else {
                    w_stash_lds[1][cur_tid] = wv;
                    w_stash_lds[3][cur_tid] = b_nat;
                }
            }
        }

        u32 tid_m = __builtin_amdgcn_workitem_id_x();
        f32 w0 = w_stash_lds[0][tid_m];
        f32 w1 = w_stash_lds[1][tid_m];
        f32 b0_nat = w_stash_lds[2][tid_m];
        f32 b1_nat = w_stash_lds[3][tid_m];
        if (has_b_nat && (h64_b == h64_0)) {
            w0 += b0_nat;
            w1 += b1_nat;
        }

        u32 static_flags_m = (u32)__builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
        bool has_companion = (static_flags_m & 2u) != 0u;
        bool scale_s2_nonunit = (tensor_scale_s2 != 1.0f);
        u32 x_dtype = (dtypes_packed >> 8u) & 0xFFu;

        #pragma clang loop unroll(disable)
        for (u32 half = 0u; half < 2u; ++half) {
            u32 cur_lane = __builtin_amdgcn_workitem_id_x() & 31u;
            asm volatile("" : "+v"(cur_lane));
            u32 kg = b * 64u + half * 32u + cur_lane;
            if (kg < K) {
                f32 xv_nat = load_act_elem_f32(x_u32, col_n * K + kg, x_dtype);
                u32 n_ab = (has_b_nat && (h64_b != h64_0)) ? 2u : 1u;
                #pragma clang loop unroll(disable)
                for (u32 ab = 0u; ab < n_ab; ++ab) {
                    f32 wv = (ab == 0u) ? ((half == 0u) ? w0 : w1) : ((half == 0u) ? b0_nat : b1_nat);
                    u32 hflag = (ab == 0u) ? h64_0 : h64_b;
                    if (has_companion) wv = apply_companion_scale_zp_v3(wv, row_m, kg, M, K, plan_desc_u32);
                    if (scale_s2_nonunit) wv *= tensor_scale_s2;
                    f32 xv = (hflag != 0u && x_h64_f32 != nullptr) ? x_h64_f32[col_n * K + kg] : xv_nat;
                    lane_acc += wv * xv;
                }
            }
        }
    }

    const u32* mc_plan_csr = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
    if ((call_flags & 1u) != 0u && mc_plan_csr != nullptr
        && ((mc_plan_csr[LSI4_MC_WORD_STATIC_FLAGS] & (LSI4_MC_STATIC_HAS_NAT_CSR | LSI4_MC_STATIC_HAS_H64_CSR)) != 0u)) {
        lane_acc = accum_strided_mc_csr_wave_f32<32u>(
            lane_acc, mc_plan_csr, x_u32, x_h64_f32, tensor_scale_s2, row_m, col_n, K, (dtypes_packed >> 8u) & 0xFFu, lane);
    }

    f32 s = lane_acc;
    #pragma unroll
    for (u32 d = 1u; d <= 16u; d <<= 1u) {
        s += i32_to_f32(__builtin_amdgcn_ds_bpermute((i32)((lane ^ d) << 2u), f32_to_i32(s)));
    }

    if (lane == 0u) {
        u32 eff_stride = (M_stride >= row_offset + M) ? M_stride : (row_offset + M);
        u32 out_idx = col_n * eff_stride + row_offset + row_m;
        c_out[out_idx] = (((call_flags >> 1u) & 1u) != 0u) ? (c_out[out_idx] + s) : s;
    }
}

#pragma clang diagnostic pop
