// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/moe/moe_dyadic_strict_fallback.hpp — RDNA 4 (gfx1201, gfx1200, Wave32) Cold
// Strict-Bitwise (Kulisch) & FP32 Dyadic Mixture-of-Experts Kernels, Deterministic Smallest-Expert
// Weighted Combine Kernels, Auxiliary Raw/Tier Dequantizers, CSR Patch & Bounded Scratch Unpacker.
//
// What this module computes:
//   1. Cold Strict-Bitwise (accuracy_mode == 0 Kulisch unit-test mode & rotated/mixed dyadic
//      fallback) and FP32 StickySuperAccI128 dyadic MoE Matrix-Core entrypoints:
//      lsi4_rdna4_moe_gate_up_swiglu_dyadic_mc, lsi4_rdna4_moe_gate_up_swiglu_dyadic_fp32_mc,
//      lsi4_rdna4_moe_grouped_down_dyadic_mc, and lsi4_rdna4_moe_grouped_down_dyadic_fp32_mc.
//   2. Launch 4 pure-integer weighted combine entrypoints (zero floating-point instructions):
//      lsi4_rdna4_moe_combine_rne (O(top_k) slot-ordered StickyAccI32 single-final-RNE combine
//      for OlmoeExperts TORCH_STAGE_RNE, plus smallest-(expert_id, slot) StickyAccI64 combine)
//      and lsi4_rdna4_moe_combine_fp32_rne (128-bit StickySuperAccI128 pure-integer combine).
//   3. Auxiliary Stage 2C kernels: lsi4_rdna4_dequant_raw_to_f32, lsi4_rdna4_dequant_tier_to_f32,
//      lsi4_csr_patch_gemm_f32, and bounded on-stream lsi4_v3_unpack_to_scratch (capped <= 96 VGPRs).
//
// Why its math is exact:
//   Strict-Bitwise BF16/FP16 dyadic evaluation splits wide-octave tiles (subformats 16, 19, 21)
//   into 3 non-overlapping 4-octave significand bands so every 16-element Matrix-Core partial sum
//   is 100% rounding-free in IEEE-754 FP32 before exact accumulation into StickyAccI64, while
//   guarding ts_b * 2^21 post-scaling strictly to BF16 subformat 16 (never FP16 subformat 19).
//   FP32 dyadic tiles (subformats 18, 24) accumulate 4–5 byte limbs into 128-bit StickySuperAccI128
//   with zero floating-point instructions prior to single-step ties-to-even rounding.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs,
//     engine/src/runtime/moe_executor.rs, and engine/src/runtime/linear_executor.rs.
//
// Calls:
//   - Primitives in gpu_amd/include/sticky_int32_accumulator.hpp,
//     gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp, and gpu_amd/rdna4/moe/moe_int_mc.hpp.

#include "../../include/sticky_int32_accumulator.hpp"
#include "../common/fp32_u128_epilogue.hpp"
#include "moe_int_mc.hpp"

// ============================================================================
// 1. Rolled Strict-Bitwise & FP32 Dyadic MoE Unpacker and Tile K-Loop
// ============================================================================

static __attribute__((always_inline)) void unpack_moe_dyadic_3limb_compact_rdna4(
    u32 eff_sub,
    u32 e_top_21,
    u32 e_top_f16,
    i32x2 w0_pair,
    u32 nw,
    u32 cw,
    u32 sgn_w,
    u32 hi1w,
    u32 g,
    i32x2& va0,
    i32x2& va1,
    i32x2& va2
) {
    u32 b2_lo = 0u, b2_hi = 0u, b1_lo = 0u, b1_hi = 0u, b0_lo = 0u, b0_hi = 0u;
    bool is_p_bf16 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT);
    bool is_p_fp16 = (eff_sub == LSI4_GPU_TILE_SUBFMT_FP16_8OCT_14BIT);
    bool is_p_fp8  = (eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT);
    #pragma clang loop unroll(disable)
    for (u32 wi = 0u; wi < 2u; ++wi) {
        u32 w0 = (wi == 0u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
        u32 p2 = 0u, p1 = 0u, p0 = 0u;
        #pragma clang loop unroll(disable)
        for (u32 qb = 0u; qb < 4u; ++qb) {
            u32 jb = wi * 4u + qb;
            u32 b0v = (w0 >> (qb * 8u)) & 0xFFu;
            u32 nib = (nw >> (jb * 4u)) & 0xFu;
            u32 mag = 0u, sgn = 0u;
            if (is_p_fp8) {
                sgn = (nib >> 3u) & 1u;
                u32 de3 = (((hi1w >> (g * 8u + jb)) & 1u) << 2u) | ((cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u);
                mag = (nib == 0u && de3 == 7u) ? 0u : ((8u | (nib & 0x7u)) << (7u - de3));
            } else if (is_p_bf16) {
                sgn = b0v >> 7u;
                u32 de3 = (((hi1w >> (g * 8u + jb)) & 1u) << 2u) | ((cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u);
                mag = (b0v == 0u && de3 == 7u) ? 0u : ((128u | (b0v & 0x7Fu)) << (7u - de3));
            } else if (is_p_fp16) {
                sgn = b0v >> 7u;
                u32 mant = ((b0v & 0x7Fu) << 3u) | (nib & 0x7u);
                u32 de3 = (((cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u) << 1u) | ((nib >> 3u) & 1u);
                mag = (sgn == 0u && mant == 0u && de3 == 7u) ? 0u : ((1024u | mant) << (7u - de3));
            } else if (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4) {
                sgn = (b0v >> 7u) & 1u;
                u32 mant7 = b0v & 0x7Fu;
                bool active = (e_top_21 != 0u) && (nib != 0u);
                bool is_sub = (nib > e_top_21);
                u32 u_sig = is_sub ? mant7 : (128u | mant7);
                u32 sh = ((is_sub ? 16u : 15u) - nib) & 15u;
                mag = active ? (u_sig << sh) : 0u;
            } else if (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7) {
                u32 cr = (cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u;
                u32 code14 = b0v | (nib << 8u) | (cr << 12u);
                u32 edp1 = (code14 >> 10u) & 0xFu;
                u32 m10 = code14 & 0x3FFu;
                sgn = (sgn_w >> (g * 8u + jb)) & 1u;
                bool is_norm = (edp1 <= 12u);
                u32 u_sig = is_norm ? (1024u | m10) : m10;
                u32 sh = (is_norm ? (12u - edp1) : (12u - e_top_f16)) & 15u;
                mag = (edp1 != 0u) ? (u_sig << sh) : 0u;
            } else {
                u32 code12 = b0v | (nib << 8u);
                u32 edp1 = (code12 >> 7u) & 0xFu;
                sgn = (code12 >> 11u) & 1u;
                u32 u_sig = 128u | (code12 & 0x7Fu);
                u32 sh = (15u - edp1) & 15u;
                mag = (edp1 != 0u) ? (u_sig << sh) : 0u;
            }
            u32 uz = (u32)((sgn != 0u) ? -(i32)mag : (i32)mag);
            u32 sh8 = qb * 8u;
            p2 |= (((uz >> 16u) & 0xFFu) << sh8);
            p1 |= (((uz >> 8u) & 0xFFu) << sh8);
            p0 |= ((uz & 0xFFu) << sh8);
        }
        if (wi == 0u) { b2_lo = p2; b1_lo = p1; b0_lo = p0; }
        else { b2_hi = p2; b1_hi = p1; b0_hi = p0; }
    }
    if (is_p_bf16 || is_p_fp8) {
        va0 = {(i32)b1_lo, (i32)b1_hi};
        va1 = {(i32)b0_lo, (i32)b0_hi};
        va2 = {0, 0};
    } else {
        va0 = {(i32)b2_lo, (i32)b2_hi};
        va1 = {(i32)b1_lo, (i32)b1_hi};
        va2 = {(i32)b0_lo, (i32)b0_hi};
    }
}

template <u32 FAM, bool CHECK_PLAN_MODE, bool FUSED_EPILOGUE>
static __attribute__((always_inline)) void eval_moe_dyadic_strict_tile_k_loop_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<true, moe_fam_uses_u128_rdna4<FAM>()>& lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> act_nat_tiles_u32,
    CGPtr<u32> act_h64_tiles_u32,
    CGPtr<u32> d_sorted_routes_u32,
    u32 route_start,
    u32 route_count,
    bool index_by_tok,
    u32 tile_m,
    bool tile_active,
    u32 M_total,
    u32 K,
    u32 tid,
    u32 wave_id,
    u32 lane,
    u32 r_beg,
    const __attribute__((address_space(3))) u32* wg_args_lds = nullptr,
    u32 fused_gu = 0u
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_rdna4<FAM>();

    zero_rdna4_mc_spec_lds_acc<true, USE_U128>(lds, tid);
    if constexpr (CHECK_PLAN_MODE) {
        if (mc_plan_u32 == nullptr) {
            return;
        }
    }

    u32 num_b64 = (K + 63u) >> 6u;
    bool use_coop_lds = (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr);
    CGPtr<u32> single_act_src = (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
    if constexpr (!FUSED_EPILOGUE) {
        if (single_act_src == nullptr) {
            return;
        }
    }

    u32 static_flags = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 native_dtype = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 num_buckets = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    if constexpr (CHECK_PLAN_MODE) {
        bool has_companion = (static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u;
        u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
        bool per_row_comp_only = has_companion
            && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
            && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
        bool is_raw_plan = (static_flags & LSI4_MC_STATIC_RAW_MODE) != 0u;
        bool actual_sub64 = has_companion && !per_row_comp_only;
        if (is_raw_plan || actual_sub64) {
            return;
        }
    }

    // Keep pointers in SGPRs on !USE_U128 (plenty of SGPR headroom) to save 10 VGPRs and prevent VGPR spills.
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    bool tok_valid = (id16 < route_count);
    u32 my_act_row = 0u;
    if (tok_valid) {
        u32 r_pos = route_start + id16;
        my_act_row = index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos;
    }

    u32 total_blk_iters = FUSED_EPILOGUE ? (num_b64 + 1u) : num_b64;
    #pragma clang loop unroll(disable)
    for (u32 blk64 = 0u; blk64 < total_blk_iters; ++blk64) {
        bool is_ep_iter = FUSED_EPILOGUE && (blk64 == num_b64);
        if (!is_ep_iter && use_coop_lds) {
            stage_rdna4_moe_act_stride36<USE_U128>(
                lds, single_act_src, d_sorted_routes_u32, route_start, route_count,
                index_by_tok, num_b64, blk64, wave_id, lane);
        }

        if (tile_active && tile_m * 16u < M_total) {
            CGPtr<u32> s_planes  = uniform_g_ptr_u32_rdna4(planes_u32);
            CGPtr<u32> s_mc_plan = uniform_g_ptr_u32_rdna4(mc_plan_u32);
            u32 s_scf = 0u, eff_sub = 16u;
            CGPtr<u32> va_base_u32 = nullptr;
            CGPtr<u32> sc_base_u32 = nullptr;
            CGPtr<u32> aux_base_u32 = nullptr;
            CGPtr<u32> act_gmem = nullptr;
            u32 act_flags = 0u;
            bool skip_b1 = false;
            bool run_v3_tile = is_ep_iter;

            if (!is_ep_iter) {
                CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(s_mc_plan, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
                u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = 16u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                    u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                    bucket_idx = bmeta & 0xFFu;
                    dir_sub = (bmeta >> 8u) & 0xFFu;
                }
                if (dir_sub != LSI4_GPU_TILE_SUBFMT_ZERO
                    && dir_sub != LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64
                    && bucket_idx < num_buckets) {
                    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                    u32 cfg4 = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                    u32 cfg5 = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                    u32 raw_sub = cfg4 & 0xFFu;
                    s_scf = (cfg4 >> 8u) & 0xFFu;
                    u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                    u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                    u32 s_h64 = (cfg5 >> 8u) & 1u;
                    eff_sub = raw_sub;
                    if (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8) {
                        eff_sub = (va_slices == 14u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14
                                : ((va_slices == 7u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
                                : LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8);
                    }
                    if (match_moe_v3_subfmt_rdna4<FAM>(eff_sub)) {
                        u32 sc_stride = tile_scale_byte_stride(s_scf);
                        u32 p_off = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                        va_base_u32  = ptr_add_g_u32_masked(s_planes, __builtin_amdgcn_readfirstlane((p_off + s_mc_plan[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
                        sc_base_u32  = ptr_add_g_u32_masked(s_planes, __builtin_amdgcn_readfirstlane((p_off + s_mc_plan[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u));
                        aux_base_u32 = ptr_add_g_u32_masked(s_planes, __builtin_amdgcn_readfirstlane((p_off + s_mc_plan[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));

                        CGPtr<u32> act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                        act_gmem = ptr_add_g_u32_masked(act_src_buf, (my_act_row * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                        u32 mx_bits = tok_valid ? load_moe_act_meta_word_g_rdna4<USE_U128>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD) : 0u;
                        if (__builtin_amdgcn_ballot_w32(mx_bits != 0u) != 0u) {
                            act_flags = tok_valid ? load_moe_act_meta_word_g_rdna4<USE_U128>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_RDNA4_ACT_FLAGS_WORD) : 0u;
                            skip_b1 = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & 8u) == 0u)) == 0u);
                            run_v3_tile = true;
                        }
                    }
                }
            }

            if (run_v3_tile) {
                eff_sub = __builtin_amdgcn_readfirstlane(eff_sub);
                s_scf   = __builtin_amdgcn_readfirstlane(s_scf);

                if constexpr (!USE_U128) {
                    bool raw16_ok = !is_ep_iter
                        && (native_dtype == LSI4_GPU_DTYPE_BF16 || native_dtype == LSI4_GPU_DTYPE_F16)
                        && eff_sub != LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT
                        && (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & ((1u << 12u) | (1u << 13u))) == 0u)) == 0u);
                    if (raw16_ok) {
                        bool is_bf = (native_dtype == LSI4_GPU_DTYPE_BF16);
                        u32 et_raw = is_bf
                            ? resolve_dyadic_1wmma_etop_rdna4<true>(eff_sub, s_scf, sc_base_u32, id16)
                            : resolve_dyadic_1wmma_etop_rdna4<false>(eff_sub, s_scf, sc_base_u32, id16);
                        bool row_ps = is_bf
                            ? dyadic_1wmma_row_prescaled_rdna4<true>(eff_sub, et_raw)
                            : dyadic_1wmma_row_prescaled_rdna4<false>(eff_sub, et_raw);
                        u32 ps_mask16 = __builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu;
                        bool needs_ts21 = dyadic_1wmma_needs_ts_postscale21_rdna4(eff_sub, s_scf);

                        i32x2 cw_pair = (eff_sub == 22u)
                            ? *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, 256u + lane * 2u)
                            : ((eff_sub == 23u || eff_sub == 19u)
                                ? *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, 384u + lane * 2u)
                                : (i32x2){0, 0});
                        u32 hi1w_d = (eff_sub == 22u || eff_sub == 19u) ? *ptr_add_g_u32_masked(aux_base_u32, lane) : 0u;
                        u32 n_sp = (eff_sub == 22u || eff_sub == 23u) ? 1u : 3u;
                        float8 zf8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        u32 act_tag = tok_valid ? (act_flags & ((1u << 12u) | (1u << 13u))) : 0u;
                        bool same_fmt = is_bf ? ((act_tag & (1u << 12u)) != 0u) : ((act_tag & (1u << 13u)) != 0u);

                        #pragma clang loop unroll(disable)
                        for (u32 g = 0u; g < 4u; ++g) {
                            u32 kg16 = blk64 * 64u + g * 16u;
                            if (kg16 >= K) {
                                continue;
                            }
                            i32x4 act_raw4 = tok_valid
                                ? *(CGPtr<i32x4>)ptr_add_g_u32_masked(act_gmem, 48u + g * 8u + half * 4u)
                                : (i32x4){0, 0, 0, 0};
                            if (tok_valid && !same_fmt) {
                                u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                                u32 s0 = (u32)act_raw4[0], s1 = (u32)act_raw4[1], s2 = (u32)act_raw4[2], s3 = (u32)act_raw4[3];
                                #pragma clang loop unroll(disable)
                                for (u32 k = 0u; k < 4u; ++k) {
                                    u32 pk = s0;
                                    s0 = s1; s1 = s2; s2 = s3;
                                    u32 h0 = pk & 0xFFFFu, h1 = pk >> 16u;
                                    u32 f0 = is_bf ? f16_to_f32_bits_int(h0) : (h0 << 16u);
                                    u32 f1 = is_bf ? f16_to_f32_bits_int(h1) : (h1 << 16u);
                                    u32 o0 = is_bf ? f32_bits_to_bf16_u16_rdna4(f0) : f32_bits_to_f16_u16_rdna4(f0);
                                    u32 o1 = is_bf ? f32_bits_to_bf16_u16_rdna4(f1) : f32_bits_to_f16_u16_rdna4(f1);
                                    p0 = p1; p1 = p2; p2 = p3; p3 = o0 | (o1 << 16u);
                                }
                                act_raw4 = {(i32)p0, (i32)p1, (i32)p2, (i32)p3};
                            }

                            bool any_sub_l = is_bf
                                ? has_act_vec8_subnorm_rdna4<true>(act_raw4)
                                : has_act_vec8_subnorm_rdna4<false>(act_raw4);
                            u32 n_ap = (__builtin_amdgcn_ballot_w32(any_sub_l) != 0u) ? 2u : 1u;

                            i32x2 w0_u = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, g * 64u + lane * 2u);
                            u32 cw_u = (g < 2u) ? (u32)cw_pair[0] : (u32)cw_pair[1];
                            u32 cw16 = (cw_u >> ((g & 1u) * 16u)) & 0xFFFFu;
                            u32 hi8 = (hi1w_d >> (g * 8u)) & 0xFFu;
                            u32 nw_u = (eff_sub == 22u) ? 0u : *ptr_add_g_u32_masked(va_base_u32, 256u + (g >> 1u) * 64u + lane * 2u + (g & 1u));

                            #pragma clang loop unroll(disable)
                            for (u32 ap = 0u; ap < n_ap; ++ap) {
                                i32 act_adj = (n_ap == 1u || ap == 0u) ? 0 : (is_bf ? -8 : -10);
                                i32x4 act_v4 = act_raw4;
                                if (n_ap > 1u) {
                                    u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                                    u32 s0 = (u32)act_raw4[0], s1 = (u32)act_raw4[1], s2 = (u32)act_raw4[2], s3 = (u32)act_raw4[3];
                                    u32 exp_msk = is_bf ? 0x7F80u : 0x7C00u;
                                    u32 mnt_msk = is_bf ? 0x007Fu : 0x03FFu;
                                    #pragma clang loop unroll(disable)
                                    for (u32 k = 0u; k < 4u; ++k) {
                                        u32 pk = s0;
                                        s0 = s1; s1 = s2; s2 = s3;
                                        u32 out_p = 0u;
                                        #pragma clang loop unroll(disable)
                                        for (u32 hi = 0u; hi < 2u; ++hi) {
                                            u32 h16 = (pk >> (hi * 16u)) & 0xFFFFu;
                                            u32 sgn = h16 & 0x8000u;
                                            u32 mnt = h16 & mnt_msk;
                                            bool is_sub = ((h16 & exp_msk) == 0u) && (mnt != 0u);
                                            u32 out16 = 0u;
                                            if (ap == 0u) {
                                                out16 = is_sub ? sgn : h16;
                                            } else if (is_sub) {
                                                if (is_bf) {
                                                    u32 lz = (u32)__builtin_clz(mnt) - 24u;
                                                    out16 = sgn | ((9u - lz) << 7u) | ((mnt << lz) & 0x7Fu);
                                                } else {
                                                    u32 lz = (u32)__builtin_clz(mnt) - 21u;
                                                    out16 = sgn | ((11u - lz) << 10u) | ((mnt << lz) & 0x3FFu);
                                                }
                                            }
                                            out_p |= (out16 << (hi * 16u));
                                        }
                                        p0 = p1; p1 = p2; p2 = p3; p3 = out_p;
                                    }
                                    act_v4 = {(i32)p0, (i32)p1, (i32)p2, (i32)p3};
                                }

                                #pragma clang loop unroll(disable)
                                for (u32 sp_i = 0u; sp_i < n_sp; ++sp_i) {
                                    u32 sp_part = (n_sp == 1u) ? 0u : (sp_i + 1u);
                                    u32 wp0 = 0u, wp1 = 0u, wp2 = 0u, wp3 = 0u;
                                    #pragma clang loop unroll(disable)
                                    for (u32 k = 0u; k < 4u; ++k) {
                                        u32 w_src = (k < 2u) ? (u32)w0_u[0] : (u32)w0_u[1];
                                        u32 pk = 0u;
                                        #pragma clang loop unroll(disable)
                                        for (u32 hi = 0u; hi < 2u; ++hi) {
                                            u32 jb = 2u * k + hi;
                                            u32 b0v = (w_src >> ((jb & 3u) * 8u)) & 0xFFu;
                                            u32 nib = (nw_u >> (jb * 4u)) & 0xFu;
                                            u32 cr2 = (cw16 >> (jb * 2u)) & 3u;
                                            u32 hbit = (hi8 >> jb) & 1u;
                                            u32 w16 = 0u;
                                            if (eff_sub == 22u) {
                                                u32 de = (hbit << 2u) | cr2;
                                                if (et_raw != 0u && !(b0v == 0u && de == 7u)) {
                                                    w16 = ((b0v & 0x80u) << 8u) | (((et_raw - de) & 0xFFu) << 7u) | (b0v & 0x7Fu);
                                                }
                                            } else if (eff_sub == 23u) {
                                                u32 de = (cr2 << 1u) | (nib >> 3u);
                                                u32 mlo = nib & 7u;
                                                if (et_raw != 0u && !(b0v == 0u && mlo == 0u && de == 7u)) {
                                                    w16 = ((b0v & 0x80u) << 8u) | (((et_raw - de) & 0x1Fu) << 10u) | (((b0v & 0x7Fu) << 3u) | mlo);
                                                }
                                            } else if (is_bf) {
                                                bool is21 = (eff_sub == 21u);
                                                u32 edp1 = is21 ? nib : (((b0v | (nib << 8u)) >> 7u) & 0xFu);
                                                u32 sgn15 = is21 ? ((b0v & 0x80u) << 8u) : ((((b0v | (nib << 8u)) >> 11u) & 1u) << 15u);
                                                u32 mant7 = b0v & 0x7Fu;
                                                bool keep = (sp_part == 1u) ? (edp1 <= 5u) : ((sp_part == 2u) ? (edp1 >= 6u && edp1 <= 10u) : (edp1 >= 11u));
                                                if (et_raw == 0u || edp1 == 0u || !keep) {
                                                    w16 = (is21 && sp_part == 1u) ? sgn15 : 0u;
                                                } else if (!is21 || edp1 <= et_raw) {
                                                    u32 exp8 = (et_raw + 1u - edp1) + (row_ps ? 8u : 0u);
                                                    w16 = sgn15 | ((exp8 & 0xFFu) << 7u) | mant7;
                                                } else {
                                                    u32 lz = (u32)__builtin_clz(mant7 | 1u) - 24u;
                                                    w16 = (mant7 == 0u) ? sgn15 : (sgn15 | ((9u - lz) << 7u) | ((mant7 << lz) & 0x7Fu));
                                                }
                                            } else {
                                                u32 code14 = b0v | (nib << 8u) | (cr2 << 12u);
                                                u32 edp1 = (code14 >> 10u) & 0xFu;
                                                u32 m10 = code14 & 0x3FFu;
                                                u32 sgn15 = hbit << 15u;
                                                bool keep = (sp_part == 1u) ? (edp1 <= 4u) : ((sp_part == 2u) ? (edp1 >= 5u && edp1 <= 8u) : (edp1 >= 9u));
                                                if (et_raw != 0u && edp1 != 0u && keep) {
                                                    if (edp1 <= 12u) {
                                                        u32 exp5 = (et_raw + 1u - edp1) + (row_ps ? 10u : 0u);
                                                        w16 = sgn15 | ((exp5 & 0x1Fu) << 10u) | m10;
                                                    } else if (m10 != 0u) {
                                                        u32 lz = (u32)__builtin_clz(m10) - 21u;
                                                        w16 = sgn15 | ((11u - lz) << 10u) | ((m10 << lz) & 0x3FFu);
                                                    }
                                                }
                                            }
                                            pk |= (w16 << (hi * 16u));
                                        }
                                        wp0 = wp1; wp1 = wp2; wp2 = wp3; wp3 = pk;
                                    }
                                    i32x4 wt_v4 = {(i32)wp0, (i32)wp1, (i32)wp2, (i32)wp3};
                                    float8 d_out = is_bf
                                        ? wmma_f32_16x16x16_bf16_rdna4(__builtin_bit_cast(short8, wt_v4), __builtin_bit_cast(short8, act_v4), zf8)
                                        : wmma_f32_16x16x16_f16_rdna4(__builtin_bit_cast(half8, wt_v4), __builtin_bit_cast(half8, act_v4), zf8);
                                    if (tok_valid) {
                                        i32 sub_e = is_bf ? -8 : -10;
                                        f32 d0 = (r_beg == 0u) ? d_out[0] : d_out[4];
                                        f32 d1 = (r_beg == 0u) ? d_out[1] : d_out[5];
                                        f32 d2 = (r_beg == 0u) ? d_out[2] : d_out[6];
                                        f32 d3 = (r_beg == 0u) ? d_out[3] : d_out[7];
                                        #pragma clang loop unroll(disable)
                                        for (u32 r_loc = 0u; r_loc < 4u; ++r_loc) {
                                            f32 dr = d0;
                                            d0 = d1; d1 = d2; d2 = d3;
                                            u32 r16 = half * 8u + r_beg + r_loc;
                                            u32 db = f32_to_u32_bits(dr);
                                            if ((db & 0x7FFFFFFFu) != 0u) {
                                                StickyAccI64 dg = unpack_ieee_f32_bits_to_sticky_i64(db);
                                                dg.exp2 += act_adj + ((((ps_mask16 >> r16) & 1u) != 0u) ? sub_e : 0);
                                                if (needs_ts21) {
                                                    u32 ts_b = load_tile_scale_bits_g_at_rdna4(sc_base_u32, s_scf, r16, 0u);
                                                    StickyAccI64 ts = unpack_ieee_f32_bits_to_sticky_i64(ts_b);
                                                    dg = sticky_acc_i64_from_i64(dg.acc * ts.acc, dg.exp2 + ts.exp2 + 21);
                                                }
                                                if (dg.acc != 0LL) {
                                                    StickyAccI64 cur{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                                                    StickyAccI64 m = sticky_acc_i64_merge(cur, dg);
                                                    lds.acc_sig[r_loc][tid] = m.acc;
                                                    lds.acc_exp_pk[r_loc >> 1u][tid] = write_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u, m.exp2);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (use_coop_lds) {
                            _strict_barrier();
                        }
                        continue;
                    }
                }

                u32 n_dy_limbs = USE_U128
                    ? ((eff_sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT) ? 4u : 5u)
                    : ((eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT
                        || eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) ? 2u : 3u);
                u32 e_top_21 = 1u, e_top_f16 = 1u, sgn_w = 0u;
                if constexpr (!USE_U128) {
                    if (!is_ep_iter) {
                        e_top_21 = (eff_sub == 21u && s_scf == LSI4_GPU_TILE_SCALE_EXP8_16)
                            ? opaque_u32_v((*ptr_add_g_u32_masked(sc_base_u32, id16 >> 2u) >> ((id16 & 3u) << 3u)) & 0xFFu)
                            : 1u;
                        e_top_f16 = (eff_sub == 19u)
                            ? resolve_dyadic_1wmma_etop_rdna4<false>(eff_sub, s_scf, sc_base_u32, id16)
                            : 1u;
                        sgn_w = (eff_sub == 19u) ? *ptr_add_g_u32_masked(aux_base_u32, lane) : 0u;
                    }
                }
                u32 g_end = is_ep_iter ? 1u : 4u;
                #pragma clang loop unroll(disable)
                for (u32 g = 0u; g < g_end; ++g) {
                    MoeDot8 dot_a = zero_moe_dot8_rdna4();
                    u32 rem_lo4 = 0u, rem_hi4 = 0u;
                    bool any_g = is_ep_iter;
                    bool b0_any = !is_ep_iter && (__builtin_amdgcn_ballot_w32((act_flags & (1u << (8u + g))) != 0u) != 0u);

                    i32x2 va0 = {0, 0}, va1 = {0, 0}, va2 = {0, 0};
                    i32x2 w0_p = {0, 0}, w1_p = {0, 0}, w2_p = {0, 0};
                    u32 nw = 0u, hi1w = 0u;
                    if (!is_ep_iter) {
                        u32 base32_g = g * 64u + lane * 2u;
                        if constexpr (USE_U128) {
                            (void)e_top_21; (void)e_top_f16; (void)sgn_w; (void)va0; (void)va1; (void)va2;
                            w0_p = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, base32_g);
                            w1_p = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, 256u + base32_g);
                            w2_p = *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, 512u + base32_g);
                            if (eff_sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT) {
                                nw = *ptr_add_g_u32_masked(va_base_u32, 768u + lane * 2u + (g >> 1u));
                                hi1w = *ptr_add_g_u32_masked(aux_base_u32, lane);
                            } else {
                                u32 nib_off = 768u + (g >> 1u) * 64u + lane * 2u + (g & 1u);
                                nw = *ptr_add_g_u32_masked(va_base_u32, nib_off);
                            }
                        } else {
                            (void)w0_p; (void)w1_p; (void)w2_p; (void)nw; (void)hi1w;
                            bool is_bf16_22 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT);
                            bool is_fp16_23 = (eff_sub == LSI4_GPU_TILE_SUBFMT_FP16_8OCT_14BIT);
                            bool is_fp8_25  = (eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT);
                            i32x2 w0_u = is_fp8_25 ? (i32x2){0, 0} : *(CGPtr<i32x2>)ptr_add_g_u32_masked(va_base_u32, base32_g);
                            u32 nw_u = is_bf16_22 ? 0u : *ptr_add_g_u32_masked(va_base_u32, (is_fp8_25 ? 0u : 256u) + (g >> 1u) * 64u + lane * 2u + (g & 1u));
                            u32 cw_u = (eff_sub == 19u || is_bf16_22 || is_fp16_23 || is_fp8_25)
                                ? *ptr_add_g_u32_masked(va_base_u32, (is_fp8_25 ? 128u : (is_bf16_22 ? 256u : 384u)) + lane * 2u + (g >> 1u))
                                : 0u;
                            u32 hi1_u = (is_bf16_22 || is_fp8_25) ? *ptr_add_g_u32_masked(aux_base_u32, lane) : 0u;
                            unpack_moe_dyadic_3limb_compact_rdna4(eff_sub, e_top_21, e_top_f16, w0_u, nw_u, cw_u, sgn_w, hi1_u, g, va0, va1, va2);
                        }

                        #pragma clang loop unroll(disable)
                        for (u32 limb = 0u; limb < n_dy_limbs; ++limb) {
                            shift_moe_dot8_rem8_rdna4(dot_a, rem_lo4, rem_hi4);
                            i32x2 va_g = {0, 0};
                            if constexpr (USE_U128) {
                                va_g = unpack_dyadic_or_prelim1_fp32_1limb_rdna4<false>(
                                    eff_sub, w0_p, w1_p, w2_p, nw, hi1w, g, limb);
                            } else {
                                va_g = (limb == 0u) ? va0 : ((limb == 1u) ? va1 : va2);
                            }
                            u32 sign_w = (limb == 0u) ? 1u : 0u;
                            if (__builtin_amdgcn_ballot_w32((va_g[0] | va_g[1]) != 0) != 0u) {
                                any_g = true;
                                accum_moe_horner_limb_rdna4<USE_U128, false>(
                                    lds, act_gmem, use_coop_lds, id16, g, half,
                                    tok_valid, skip_b1, b0_any, sign_w, va_g, dot_a, rem_lo4, rem_hi4);
                            }
                        }
                    }
                    if (any_g) {
                        u32 sx16_g_bits = (!is_ep_iter && tok_valid) ? act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                        bool sx_zero = false;
                        i32 sx16_exp = is_ep_iter ? 0 : ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                        if constexpr (FUSED_EPILOGUE) {
                            merge_moe_fused_k_or_ep_lds_rdna4<USE_U128, true>(
                                lds, wg_args_lds, is_ep_iter, fused_gu, tid, wave_id, id16, half, r_beg,
                                dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                sx16_exp, 0, sc_base_u32, s_scf, eff_sub, native_dtype, 0u);
                        } else {
                            merge_moe_down_step_lds_acc_g_rdna4<USE_U128, true, false>(
                                lds, s_mc_plan, tid, r_beg, dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                sx16_exp, 0, sc_base_u32, s_scf, eff_sub, native_dtype, 0u,
                                false, 0u, 0, 0, tile_m, half, M_total, K, false);
                        }
                    }
                }
            }
        }
        if (!is_ep_iter && use_coop_lds) {
            _strict_barrier();
        }
    }
}

// ============================================================================
// 2. Cold Strict-Bitwise & FP32 Dyadic Gate+Up and Down Entrypoints
// ============================================================================

template <u32 FAM>
static __attribute__((always_inline)) void run_rdna4_moe_gate_up_swiglu_dyadic_strict_mc(
    __attribute__((address_space(3))) Rdna4MoeGateUpLds<moe_fam_uses_u128_rdna4<FAM>()>& lds,
    CGPtr<Lsi4MoeExpertPtrs> expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> d_worklist,
    CGPtr<u32> d_counters_u32,
    CGPtr<u32> d_sorted_routes_u32,
    CGPtr<u32> d_act_nat_tiles_u32,
    CGPtr<u32> d_act_h64_tiles_u32,
    GPtr<u32> d_inter_nat_tiles_u32,
    f32 down_input_scale_inv,
    u32 inter_dim,
    u32 hidden_dim,
    u32 inter_dtype,
    u32 down_prec_flags
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_rdna4<FAM>();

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

    if (tid == 0u) {
        u64 e64 = (u64)exp_w_init;
        u64 i64p = (u64)d_inter_nat_tiles_u32;
        lds.k.wg_args[0] = (u32)e64;
        lds.k.wg_args[1] = (u32)(e64 >> 32u);
        lds.k.wg_args[2] = (u32)i64p;
        lds.k.wg_args[3] = (u32)(i64p >> 32u);
        lds.k.wg_args[4] = f32_to_u32_bits(down_input_scale_inv);
        lds.k.wg_args[5] = inter_dtype;
        lds.k.wg_args[6] = down_prec_flags;
        lds.k.wg_args[7] = inter_dim;
        lds.k.wg_args[8] = blk64_inter;
        lds.k.wg_args[9] = route_start;
    }
    _strict_barrier();

    constexpr u32 N_RGRP = USE_U128 ? 4u : 2u;
    constexpr u32 R_STEP = USE_U128 ? 2u : 4u;
    d_sorted_routes_u32 = pin_const_g_ptr_rdna4(d_sorted_routes_u32);
    if constexpr (USE_U128) {
        d_act_nat_tiles_u32 = pin_const_g_ptr_rdna4(d_act_nat_tiles_u32);
        d_act_h64_tiles_u32 = pin_const_g_ptr_rdna4(d_act_h64_tiles_u32);
    }

    #pragma clang loop unroll(disable)
    for (u32 gu = 0u; gu < 2u; ++gu) {
        u32 s_gu = __builtin_amdgcn_readfirstlane(gu);
        CGPtr<u32> exp_w_k = uniform_const_g_ptr_u32_rdna4(lds.k.wg_args[0], lds.k.wg_args[1]);
        CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w_k + s_gu * LSI4_MOE_PROJ_U32_WORDS);
        CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_PLANES_LO));
        CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_MC_PLAN_LO));
        u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
        u32 M_total = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_M_TOTAL_ROWS]);
        u32 col64_base = blk64_inter * 64u + wave_id * 16u;
        u32 tile_m = ((row_off + col64_base) >> 4u);
        bool tile_active = (col64_base < inter_dim) && (tile_m * 16u < M_total);

        #pragma clang loop unroll(disable)
        for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
            u32 r_beg = r_grp * R_STEP;
            eval_moe_dyadic_strict_tile_k_loop_rdna4<FAM, false, true>(
                lds.k.mc, planes_u32, mc_plan_u32, d_act_nat_tiles_u32, d_act_h64_tiles_u32,
                d_sorted_routes_u32, route_start, route_count, true,
                tile_m, tile_active, M_total, hidden_dim, tid, wave_id, lane, r_beg,
                lds.k.wg_args, s_gu);
            _strict_barrier();
        }
        asm volatile("s_wait_storecnt 0" ::: "memory");
        _strict_barrier();
    }

    GPtr<u32> s_inter_nat = uniform_mut_g_ptr_u32_rdna4(lds.k.wg_args[2], lds.k.wg_args[3]);
    u32 s_dinv_bits = __builtin_amdgcn_readfirstlane(lds.k.wg_args[4]);
    u32 s_idt = __builtin_amdgcn_readfirstlane(lds.k.wg_args[5]);
    u32 s_idt_raw = s_idt & 0xFFu;
    u32 s_dpf = __builtin_amdgcn_readfirstlane(lds.k.wg_args[6]);
    _strict_barrier();

    bool scale_is_unit = (s_dinv_bits == 0x3F800000u);
    i32 base_qmin = scale_is_unit
        ? ((s_idt_raw == LSI4_GPU_DTYPE_BF16) ? -133 : ((s_idt_raw == LSI4_GPU_DTYPE_F16) ? -24 : -149))
        : -149;
    u32 inter_tier = (s_idt_raw == LSI4_GPU_DTYPE_F32 || s_idt_raw == LSI4_GPU_DTYPE_F16 || (s_dpf & 1u) != 0u)
        ? LSI4_GPU_PREC_BFP24_STICKY_I128
        : LSI4_GPU_PREC_BFP16_STICKY_I64;

    __attribute__((address_space(3))) i32* s_q24 = lds.s_q24_inter[wave_id];
    u32 k0 = blk64_inter * 64u + lane;
    u32 k1 = k0 + 32u;

    #pragma clang loop unroll(disable)
    for (u32 sub_t = 0u; sub_t < 4u; ++sub_t) {
        u32 tok_loc = wave_id * 4u + sub_t;
        if (tok_loc >= route_count) {
            break;
        }
        u32 r_pos = route_start + tok_loc;
        GPtr<u32> rec_ptr = s_inter_nat + (r_pos * num_b64_inter + blk64_inter) * ACT_TILE_U32_STRIDE;
        u32 b0_f32 = (k0 < inter_dim) ? rec_ptr[lane] : 0u;
        u32 b1_f32 = (k1 < inter_dim) ? rec_ptr[lane + 32u] : 0u;
        asm volatile("s_wait_loadcnt 0" ::: "memory");
        pack_moe_swiglu_inter_iu8_tile_rdna4<false>(rec_ptr, b0_f32, b1_f32, lane, inter_tier, base_qmin, s_dinv_bits, s_q24);
        _wave32_lds_fence();
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs (StrictBitwise / cold dyadic fallback).
// Calls: run_rdna4_moe_gate_up_swiglu_dyadic_strict_mc<RDNA4_MOE_FAM_DYADIC>.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128), amdgpu_num_vgpr(96)))
void lsi4_rdna4_moe_gate_up_swiglu_dyadic_mc(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ ep, CGPtr<Lsi4MoeTileWorkItem> __restrict__ wl,
    CGPtr<u32> __restrict__ cnt, CGPtr<u32> __restrict__ sr,
    CGPtr<u32> __restrict__ an, CGPtr<u32> __restrict__ ah,
    GPtr<u32> __restrict__ in_nat,
    f32 d_inv, u32 inter_d, u32 hid_d, u32 inter_dt, u32 d_pf
) {
    __lds Rdna4MoeGateUpLds<false> lds;
    run_rdna4_moe_gate_up_swiglu_dyadic_strict_mc<RDNA4_MOE_FAM_DYADIC>(
        lds, ep, wl, cnt, sr, an, ah, in_nat, d_inv, inter_d, hid_d, inter_dt, d_pf);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs (FP32 StickySuperAccI128 dyadic MoE).
// Calls: run_rdna4_moe_gate_up_swiglu_dyadic_strict_mc<RDNA4_MOE_FAM_DYADIC_FP32>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128), amdgpu_num_vgpr(96)))
void lsi4_rdna4_moe_gate_up_swiglu_dyadic_fp32_mc(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ ep, CGPtr<Lsi4MoeTileWorkItem> __restrict__ wl,
    CGPtr<u32> __restrict__ cnt, CGPtr<u32> __restrict__ sr,
    CGPtr<u32> __restrict__ an, CGPtr<u32> __restrict__ ah,
    GPtr<u32> __restrict__ in_nat,
    f32 d_inv, u32 inter_d, u32 hid_d, u32 inter_dt, u32 d_pf
) {
    __lds Rdna4MoeGateUpLds<true> lds;
    run_rdna4_moe_gate_up_swiglu_dyadic_strict_mc<RDNA4_MOE_FAM_DYADIC_FP32>(
        lds, ep, wl, cnt, sr, an, ah, in_nat, d_inv, inter_d, hid_d, inter_dt, d_pf);
}
#pragma clang diagnostic pop

template <u32 FAM>
static __attribute__((always_inline)) void run_rdna4_moe_grouped_down_dyadic_strict_mc(
    __attribute__((address_space(3))) Rdna4McSpecLds<true, moe_fam_uses_u128_rdna4<FAM>()>& lds,
    CGPtr<Lsi4MoeExpertPtrs> expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> d_worklist,
    CGPtr<u32> d_counters_u32,
    CGPtr<u32> d_sorted_routes_u32,
    CGPtr<u32> d_act_nat_tiles_u32,
    CGPtr<u32> d_act_h64_tiles_u32,
    GPtr<u32> d_route_sticky_out_u32,
    u32 out_dim,
    u32 k_dim,
    u32 down_flags
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_rdna4<FAM>();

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
    u32 r_slot = (id16 < route_count) ? d_sorted_routes_u32[(route_start + id16) * 2u + 1u] : 0u;

    if constexpr (USE_U128) {
        d_sorted_routes_u32 = pin_const_g_ptr_rdna4(d_sorted_routes_u32);
        d_act_nat_tiles_u32 = pin_const_g_ptr_rdna4(d_act_nat_tiles_u32);
        d_act_h64_tiles_u32 = pin_const_g_ptr_rdna4(d_act_h64_tiles_u32);
    }

    constexpr u32 N_RGRP = USE_U128 ? 4u : 2u;
    constexpr u32 R_STEP = USE_U128 ? 2u : 4u;

    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = r_grp * R_STEP;
        eval_moe_dyadic_strict_tile_k_loop_rdna4<FAM, true, false>(
            lds, planes_u32, mc_plan_u32, d_act_nat_tiles_u32, d_act_h64_tiles_u32,
            d_sorted_routes_u32, route_start, route_count, index_by_tok,
            tile_m, tile_active, M_total, k_dim, tid, wave_id, lane, r_beg);

        if (tile_active && id16 < route_count) {
            GPtr<u32> s_rout = uniform_mut_g_ptr_u32_rdna4(v_out_lo, v_out_hi);
            u32 s_odim = __builtin_amdgcn_readfirstlane(v_out_dim);
            u32 s_fl = __builtin_amdgcn_readfirstlane(v_fl);
            u32 s_roff = __builtin_amdgcn_readfirstlane(v_row_off);
            bool acc_partial = (s_fl & LSI4_MOE_DOWN_ACCUMULATE_PARTIAL) != 0u;
            bool part_u128 = USE_U128 || ((s_fl & LSI4_MC_CALL_SPLITK_U128) != 0u);

            #pragma clang loop unroll(disable)
            for (u32 r_loc = 0u; r_loc < R_STEP; ++r_loc) {
                u32 r16 = half * 8u + r_beg + r_loc;
                u32 rg = tile_m * 16u + r16;
                if (rg < s_roff || rg >= s_roff + s_odim) {
                    continue;
                }
                u32 dst_idx = r_slot * s_odim + (rg - s_roff);
                if constexpr (USE_U128) {
                    u32 cs = 0u; i32 ce = 0;
                    unpack_u128_se(lds.acc_se[r_loc][tid], cs, ce);
                    StickySuperAccI128 v128{cs, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], ce};
                    if (acc_partial) {
                        StickySplitKPartU128 prev = ((CGPtr<StickySplitKPartU128>)s_rout)[dst_idx];
                        v128 = sticky_superacc_i128_merge(StickySuperAccI128{prev.sign & 1u, 0u, prev.hi, prev.lo, prev.exp2}, v128);
                    }
                    ((GPtr<StickySplitKPartU128>)s_rout)[dst_idx] =
                        StickySplitKPartU128{v128.hi, v128.lo, v128.exp2, v128.sign & 1u, 0u, 0u};
                } else {
                    StickyAccI64 v64{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                    if (part_u128) {
                        StickySuperAccI128 v128 = sticky_superacc_i128_from_i64(v64.acc, v64.exp2);
                        if (acc_partial) {
                            StickySplitKPartU128 prev = ((CGPtr<StickySplitKPartU128>)s_rout)[dst_idx];
                            v128 = sticky_superacc_i128_merge(StickySuperAccI128{prev.sign & 1u, 0u, prev.hi, prev.lo, prev.exp2}, v128);
                        }
                        ((GPtr<StickySplitKPartU128>)s_rout)[dst_idx] =
                            StickySplitKPartU128{v128.hi, v128.lo, v128.exp2, v128.sign & 1u, 0u, 0u};
                    } else {
                        if (acc_partial) {
                            StickySplitKPartI64 prev = ((CGPtr<StickySplitKPartI64>)s_rout)[dst_idx];
                            v64 = sticky_acc_i64_merge(StickyAccI64{prev.acc, prev.exp2}, v64);
                        }
                        ((GPtr<StickySplitKPartI64>)s_rout)[dst_idx] =
                            StickySplitKPartI64{v64.acc, v64.exp2, 0u};
                    }
                }
            }
        }
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs (StrictBitwise / cold dyadic fallback).
// Calls: run_rdna4_moe_grouped_down_dyadic_strict_mc<RDNA4_MOE_FAM_DYADIC>.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128), amdgpu_num_vgpr(96)))
void lsi4_rdna4_moe_grouped_down_dyadic_mc(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ ep, CGPtr<Lsi4MoeTileWorkItem> __restrict__ wl,
    CGPtr<u32> __restrict__ cnt, CGPtr<u32> __restrict__ sr,
    CGPtr<u32> __restrict__ an, CGPtr<u32> __restrict__ ah,
    GPtr<u32> __restrict__ r_out, u32 out_d, u32 k_d, u32 fl
) {
    __lds Rdna4McSpecLds<true, false> lds;
    run_rdna4_moe_grouped_down_dyadic_strict_mc<RDNA4_MOE_FAM_DYADIC>(
        lds, ep, wl, cnt, sr, an, ah, r_out, out_d, k_d, fl);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs (FP32 StickySuperAccI128 dyadic MoE).
// Calls: run_rdna4_moe_grouped_down_dyadic_strict_mc<RDNA4_MOE_FAM_DYADIC_FP32>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128), amdgpu_num_vgpr(96)))
void lsi4_rdna4_moe_grouped_down_dyadic_fp32_mc(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ ep, CGPtr<Lsi4MoeTileWorkItem> __restrict__ wl,
    CGPtr<u32> __restrict__ cnt, CGPtr<u32> __restrict__ sr,
    CGPtr<u32> __restrict__ an, CGPtr<u32> __restrict__ ah,
    GPtr<u32> __restrict__ r_out, u32 out_d, u32 k_d, u32 fl
) {
    __lds Rdna4McSpecLds<true, true> lds;
    run_rdna4_moe_grouped_down_dyadic_strict_mc<RDNA4_MOE_FAM_DYADIC_FP32>(
        lds, ep, wl, cnt, sr, an, ah, r_out, out_d, k_d, fl);
}
#pragma clang diagnostic pop

// ============================================================================
// 3. Launch 4: Pure-Integer O(top_k) StickyAccI32 / StickyAccI64 Single-Final-RNE Combine
// ============================================================================

template <bool USE_U128>
static __attribute__((always_inline)) void run_rdna4_moe_combine_rne_common(
    CGPtr<Lsi4MoeExpertPtrs> expert_ptrs,
    CGPtr<i32> expert_ids_i32,
    CGPtr<u32> expert_weights_u32,
    CGPtr<u32> d_route_sticky_out_u32,
    CGPtr<u32> d_native_route_f32_u32,
    GPtr<u32> y_out_u32,
    u32 num_experts,
    u32 n_tokens,
    u32 top_k,
    u32 out_dim,
    u32 out_dtype
) {
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    if (tok >= n_tokens || out_dim == 0u) {
        return;
    }
    u32 col_tid = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    u32 out_dt_masked = __builtin_amdgcn_readfirstlane(out_dtype);
    u32 dt_raw = out_dt_masked & 0xFFu;
    bool torch_stage_rne = (out_dt_masked & LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE) != 0u;
    bool is_f32_out = (dt_raw == LSI4_GPU_DTYPE_F32);
    u32 rm0 = is_f32_out ? col_tid : (col_tid * 2u);
    if (rm0 >= out_dim) {
        return;
    }
    bool has_rm1 = (!is_f32_out) && (rm0 + 1u < out_dim);
    CGPtr<u32> exp_table_u32 = (CGPtr<u32>)expert_ptrs;

    StickyAccI32 acc0_32 = sticky_acc_i32_zero();
    StickyAccI32 acc1_32 = sticky_acc_i32_zero();
    StickyAccI64 acc0_64 = sticky_acc_i64_zero();
    StickyAccI64 acc1_64 = sticky_acc_i64_zero();
    StickySuperAccI128 acc0_128 = sticky_superacc_i128_zero();
    StickySuperAccI128 acc1_128 = sticky_superacc_i128_zero();
    u32 nf0 = 0u, nf1 = 0u;

    u32 r_tok_base = tok * top_k;
    u64 prev_key = 0ULL;
    bool first = true;

    #pragma clang loop unroll(disable)
    for (u32 step = 0u; step < top_k; ++step) {
        u32 best_slot = 0xFFFFFFFFu;
        u32 best_eid = 0u;
        u32 best_ew_b = 0u;

        if (torch_stage_rne) {
            u32 r_idx_s = r_tok_base + step;
            i32 eid_s = expert_ids_i32[r_idx_s];
            u32 ew_s = (expert_weights_u32 != nullptr) ? expert_weights_u32[r_idx_s] : 0x3F800000u;
            if (eid_s < 0 || (u32)eid_s >= num_experts || (ew_s & 0x7FFFFFFFu) == 0u) {
                continue;
            }
            best_slot = step;
            best_eid = (u32)eid_s;
            best_ew_b = ew_s;
        } else {
            u64 best_key = 0xFFFFFFFFFFFFFFFFULL;
            #pragma clang loop unroll(disable)
            for (u32 slot = 0u; slot < top_k; ++slot) {
                u32 r_idx = r_tok_base + slot;
                i32 eid = expert_ids_i32[r_idx];
                u32 ew_b = (expert_weights_u32 != nullptr) ? expert_weights_u32[r_idx] : 0x3F800000u;
                if (eid < 0 || (u32)eid >= num_experts || (ew_b & 0x7FFFFFFFu) == 0u) {
                    continue;
                }
                u64 key = ((u64)(u32)eid << 32u) | (u64)slot;
                if ((first || key > prev_key) && key < best_key) {
                    best_key = key;
                    best_slot = slot;
                    best_eid = (u32)eid;
                    best_ew_b = ew_b;
                }
            }
            if (best_slot == 0xFFFFFFFFu) {
                break;
            }
            prev_key = best_key;
            first = false;
        }

        u32 ew_sig24 = 0u, ew_flags = 0u, ew_nf = 0u;
        i32 ew_exp2 = 0;
        if (!torch_stage_rne) {
            decompose_f32_bits_to_post_scale_int(best_ew_b, ew_sig24, ew_exp2, ew_flags, ew_nf);
        }
        u32 ew_b_r = torch_stage_rne ? round_f32_bits_to_dtype_f32_bits_int(best_ew_b, dt_raw) : best_ew_b;

        u32 r_idx = r_tok_base + best_slot;
        CGPtr<u32> exp_w = exp_table_u32 + best_eid * LSI4_MOE_EXPERT_U32_WORDS;
        CGPtr<u32> pw_d = exp_w + 2u * LSI4_MOE_PROJ_U32_WORDS;
        u32 exp_fl = exp_w[LSI4_MOE_EXP_FLAGS_WORD];
        bool is_nat = (d_native_route_f32_u32 != nullptr) && ((exp_fl & LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT) != 0u);

        u32 ps_sig = opaque_u32_v(pw_d[LSI4_MOE_PROJ_POST_SCALE_SIG24]);
        u32 ps_ef_raw = opaque_u32_v(pw_d[LSI4_MOE_PROJ_POST_SCALE_EXP_FLAGS]);
        i32 ps_exp2 = unpack_i16_from_lo16(ps_ef_raw & 0xFFFFu);
        u32 ps_flags = ps_ef_raw >> 16u;
        u32 row_off = pw_d[LSI4_MOE_PROJ_ROW_OFFSET];
        u32 bias_dt = __builtin_amdgcn_readfirstlane((exp_fl >> 24u) & 0xFFu);
        CGPtr<u32> bias_u32 = load_desc_ptr_g_u32_v3(pw_d, LSI4_MOE_PROJ_BIAS_LO);

        CGPtr<u32> row_sc_u32 = nullptr;
        u32 row_sc_dt = 0u;
        if (!is_nat) {
            CGPtr<u32> mc_p = load_desc_ptr_g_u32_v3(pw_d, LSI4_MOE_PROJ_MC_PLAN_LO);
            if (mc_p != nullptr) {
                u32 sf = mc_p[LSI4_MC_WORD_STATIC_FLAGS];
                u32 cc0 = mc_p[LSI4_MC_WORD_COMPANION_DTYPE_CFG];
                if (((sf & LSI4_MC_STATIC_HAS_COMPANION) != 0u)
                    && (((cc0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
                    && (((cc0 >> 8u) & 0xFFu) == 0u)) {
                    row_sc_u32 = load_desc_ptr_g_u32_v3(mc_p, 2u);
                    row_sc_dt = __builtin_amdgcn_readfirstlane(cc0 & 0xFFu);
                }
            }
        }

        #pragma clang loop unroll(disable)
        for (u32 c = 0u; c < (has_rm1 ? 2u : 1u); ++c) {
            u32 rm = rm0 + c;
            u32 p_idx = r_idx * out_dim + rm;
            u32 cur_nf = torch_stage_rne ? 0u : ((c == 0u) ? nf0 : nf1);
            u32 exp_torch_b = 0u;

            if constexpr (USE_U128) {
                StickySuperAccI128 cur_acc = (c == 0u) ? acc0_128 : acc1_128;
                StickySuperAccI128 term = sticky_superacc_i128_zero();
                bool has_term = false;

                if (!torch_stage_rne && ew_nf != 0u) {
                    cur_nf = best_ew_b;
                } else if (is_nat) {
                    u32 nat_idx = (pw_d[LSI4_MOE_PROJ_M_TOTAL_ROWS] * n_tokens + tok) * out_dim + rm;
                    u32 fb = d_native_route_f32_u32[nat_idx];
                    if (torch_stage_rne) {
                        exp_torch_b = round_f32_bits_to_dtype_f32_bits_int(fb, dt_raw);
                    } else if ((fb & 0x7FFFFFFFu) >= 0x7F800000u) {
                        cur_nf = fb;
                    } else if ((fb & 0x7FFFFFFFu) != 0u) {
                        StickyAccI64 t = apply_int_post_scale_sticky_i64(
                            unpack_ieee_f32_bits_to_sticky_i64(fb), ew_sig24, ew_exp2, ew_flags);
                        term = sticky_superacc_i128_from_i64(t.acc, t.exp2);
                        has_term = true;
                    }
                } else {
                    StickySplitKPartU128 pt = ((CGPtr<StickySplitKPartU128>)d_route_sticky_out_u32)[p_idx];
                    StickySuperAccI128 v128{pt.sign & 1u, 0u, pt.hi, pt.lo, pt.exp2};
                    if ((v128.hi | v128.lo) != 0ULL && row_sc_u32 != nullptr) {
                        v128 = sticky_superacc_i128_canonicalize(
                            scale_u128_f32_bits_compact(v128, load_moe_aux_f32_bits_rdna4(row_sc_u32, row_off + rm, row_sc_dt)));
                    }
                    if ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u || ps_sig == 0u) {
                        v128 = sticky_superacc_i128_zero();
                    } else if ((v128.hi | v128.lo) != 0ULL) {
                        u32 neg_ps = ((ps_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
                        v128 = sticky_superacc_i128_canonicalize(
                            apply_int_post_scale_sig56_u128(v128, (u64)ps_sig << 32u, ps_exp2, neg_ps));
                    }
                    if (bias_u32 != nullptr && bias_dt != 0u) {
                        u32 bb = load_moe_aux_f32_bits_rdna4(bias_u32, rm, bias_dt);
                        if ((bb & 0x7FFFFFFFu) >= 0x7F800000u) cur_nf = bb;
                        else if ((bb & 0x7FFFFFFFu) != 0u) {
                            StickyAccI64 bt = unpack_ieee_f32_bits_to_sticky_i64(bb);
                            v128 = sticky_superacc_i128_merge(v128, sticky_superacc_i128_from_i64(bt.acc, bt.exp2));
                        }
                    }
                    if (torch_stage_rne) {
                        u32 enc_exp = encode_sticky_or_nonfin_to_dtype_int(sticky_superacc_i128_to_sticky_i64(v128), cur_nf, dt_raw);
                        exp_torch_b = (dt_raw == LSI4_GPU_DTYPE_BF16) ? bf16_to_f32_bits_int(enc_exp)
                            : ((dt_raw == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(enc_exp) : enc_exp);
                    } else if ((v128.hi | v128.lo) != 0ULL) {
                        u32 neg_ew = ((ew_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
                        term = sticky_superacc_i128_canonicalize(
                            apply_int_post_scale_sig56_u128(v128, (u64)ew_sig24 << 32u, ew_exp2, neg_ew));
                        has_term = true;
                    }
                }
                if (!torch_stage_rne) {
                    if (has_term) {
                        cur_acc = sticky_superacc_i128_merge(cur_acc, term);
                    }
                    if (c == 0u) acc0_128 = cur_acc; else acc1_128 = cur_acc;
                }
            } else {
                StickyAccI64 cur_acc = (c == 0u) ? acc0_64 : acc1_64;
                StickyAccI64 term = sticky_acc_i64_zero();
                bool has_term = false;

                if (!torch_stage_rne && ew_nf != 0u) {
                    cur_nf = best_ew_b;
                } else if (is_nat) {
                    u32 nat_idx = (pw_d[LSI4_MOE_PROJ_M_TOTAL_ROWS] * n_tokens + tok) * out_dim + rm;
                    u32 fb = d_native_route_f32_u32[nat_idx];
                    if (torch_stage_rne) {
                        exp_torch_b = round_f32_bits_to_dtype_f32_bits_int(fb, dt_raw);
                    } else if ((fb & 0x7FFFFFFFu) >= 0x7F800000u) {
                        cur_nf = fb;
                    } else if ((fb & 0x7FFFFFFFu) != 0u) {
                        term = apply_int_post_scale_sticky_i64(
                            unpack_ieee_f32_bits_to_sticky_i64(fb), ew_sig24, ew_exp2, ew_flags);
                        has_term = true;
                    }
                } else {
                    StickySplitKPartI64 pt = ((CGPtr<StickySplitKPartI64>)d_route_sticky_out_u32)[p_idx];
                    StickyAccI64 v64{pt.acc, pt.exp2};
                    if (v64.acc != 0LL && row_sc_u32 != nullptr) {
                        v64 = scale_sticky_f32_bits_compact(v64, load_moe_aux_f32_bits_rdna4(row_sc_u32, row_off + rm, row_sc_dt));
                    }
                    if ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u || ps_sig == 0u) {
                        v64 = sticky_acc_i64_zero();
                    } else if (v64.acc != 0LL) {
                        bool is_unit_ps = (ps_sig == 0x00800000u)
                            && (ps_exp2 == 1)
                            && ((ps_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) == 0u);
                        if (!is_unit_ps) {
                            v64 = apply_int_post_scale_sticky_i64(v64, ps_sig, ps_exp2, ps_flags);
                        }
                    }
                    if (bias_u32 != nullptr && bias_dt != 0u) {
                        u32 bb = load_moe_aux_f32_bits_rdna4(bias_u32, rm, bias_dt);
                        if ((bb & 0x7FFFFFFFu) >= 0x7F800000u) cur_nf = bb;
                        else if ((bb & 0x7FFFFFFFu) != 0u) {
                            v64 = sticky_acc_i64_merge(v64, unpack_ieee_f32_bits_to_sticky_i64(bb));
                        }
                    }
                    if (torch_stage_rne) {
                        if (cur_nf == 0u && dt_raw == LSI4_GPU_DTYPE_BF16) {
                            StickyAccI32 v32 = sticky_acc_i32_from_i64_compact(v64.acc, v64.exp2);
                            exp_torch_b = bf16_to_f32_bits_int(rne_sticky_i32_to_bf16_bits(v32));
                        } else if (cur_nf == 0u && dt_raw == LSI4_GPU_DTYPE_F16) {
                            StickyAccI32 v32 = sticky_acc_i32_from_i64_compact(v64.acc, v64.exp2);
                            exp_torch_b = f16_to_f32_bits_int(rne_sticky_i32_to_f16_bits(v32));
                        } else {
                            u32 enc_exp = encode_sticky_or_nonfin_to_dtype_int(v64, cur_nf, dt_raw);
                            exp_torch_b = (dt_raw == LSI4_GPU_DTYPE_BF16) ? bf16_to_f32_bits_int(enc_exp)
                                : ((dt_raw == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(enc_exp) : enc_exp);
                        }
                    } else if (v64.acc != 0LL) {
                        term = apply_int_post_scale_sticky_i64(v64, ew_sig24, ew_exp2, ew_flags);
                        has_term = true;
                    }
                }
                if (!torch_stage_rne) {
                    if (has_term) {
                        cur_acc = sticky_acc_i64_merge(cur_acc, term);
                    }
                    if (c == 0u) acc0_64 = cur_acc; else acc1_64 = cur_acc;
                }
            }

            if (torch_stage_rne) {
                u32 w_term = round_f32_bits_to_dtype_f32_bits_int(ieee_f32_mul_bits_int(exp_torch_b, ew_b_r), dt_raw);
                u32 wt_mag = w_term & 0x7FFFFFFFu;
                u32 prev_nf = (c == 0u) ? nf0 : nf1;
                if (wt_mag >= 0x7F800000u) {
                    StickyAccI32 cur32 = (c == 0u) ? acc0_32 : acc1_32;
                    u32 lhs = (prev_nf != 0u) ? prev_nf
                        : ((cur32.acc == 0) ? 0u : ((cur32.acc < 0) ? 0xBF800000u : 0x3F800000u));
                    u32 nxt_nf = ieee_nonfin_add_bits_int(lhs, w_term);
                    if (c == 0u) {
                        nf0 = nxt_nf;
                        acc0_32 = sticky_acc_i32_zero();
                    } else {
                        nf1 = nxt_nf;
                        acc1_32 = sticky_acc_i32_zero();
                    }
                } else if (prev_nf == 0u && wt_mag != 0u) {
                    if (dt_raw == LSI4_GPU_DTYPE_BF16) {
                        StickyAccI32 wt32 = unpack_bf16_u16_to_sticky_i32((w_term >> 16u) & 0xFFFFu);
                        if (c == 0u) acc0_32 = sticky_acc_i32_merge(acc0_32, wt32);
                        else         acc1_32 = sticky_acc_i32_merge(acc1_32, wt32);
                    } else if (dt_raw == LSI4_GPU_DTYPE_F16) {
                        StickyAccI32 wt32 = unpack_f16_u16_to_sticky_i32(f32_bits_to_f16_rne_int(w_term));
                        if (c == 0u) acc0_32 = sticky_acc_i32_merge(acc0_32, wt32);
                        else         acc1_32 = sticky_acc_i32_merge(acc1_32, wt32);
                    } else {
                        StickyAccI64 wt64 = unpack_ieee_f32_bits_to_sticky_i64(w_term);
                        if constexpr (USE_U128) {
                            StickySuperAccI128 wt128 = sticky_superacc_i128_from_i64(wt64.acc, wt64.exp2);
                            if (c == 0u) acc0_128 = sticky_superacc_i128_merge(acc0_128, wt128);
                            else         acc1_128 = sticky_superacc_i128_merge(acc1_128, wt128);
                        } else {
                            if (c == 0u) acc0_64 = sticky_acc_i64_merge(acc0_64, wt64);
                            else         acc1_64 = sticky_acc_i64_merge(acc1_64, wt64);
                        }
                    }
                }
            } else {
                if (c == 0u) nf0 = cur_nf; else nf1 = cur_nf;
            }
        }
    }

    if constexpr (USE_U128) {
        acc0_64 = sticky_superacc_i128_to_sticky_i64(acc0_128);
        acc1_64 = sticky_superacc_i128_to_sticky_i64(acc1_128);
    }

    auto encode_final_out = [&](StickyAccI32 a32, StickyAccI64 a64, u32 nf_b) __attribute__((always_inline)) -> u32 {
        if (torch_stage_rne && nf_b == 0u) {
            if (dt_raw == LSI4_GPU_DTYPE_BF16) return rne_sticky_i32_to_bf16_bits(a32);
            if (dt_raw == LSI4_GPU_DTYPE_F16) return rne_sticky_i32_to_f16_bits(a32);
        }
        return encode_sticky_or_nonfin_to_dtype_int(a64, nf_b, dt_raw);
    };

    u32 out_base = tok * out_dim + rm0;
    u32 enc0 = encode_final_out(acc0_32, acc0_64, nf0);
    if (is_f32_out) {
        y_out_u32[out_base] = enc0;
        return;
    }
    if (has_rm1 && ((out_base & 1u) == 0u)) {
        u32 enc1 = encode_final_out(acc1_32, acc1_64, nf1);
        y_out_u32[out_base >> 1u] = pack_u16_pair_perm_07060302(enc0, enc1);
    } else {
        atomic_write_g_u16_slot_v3(y_out_u32, out_base, enc0);
        if (has_rm1) {
            u32 enc1 = encode_final_out(acc1_32, acc1_64, nf1);
            atomic_write_g_u16_slot_v3(y_out_u32, out_base + 1u, enc1);
        }
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_rdna4_moe_combine_rne_common<false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_moe_combine_rne(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ ep, CGPtr<i32> __restrict__ eids,
    CGPtr<u32> __restrict__ ew, CGPtr<u32> __restrict__ r_sticky,
    CGPtr<u32> __restrict__ r_nat_f32, GPtr<u32> __restrict__ y_out,
    u32 n_exp, u32 n_tok, u32 top_k, u32 out_d, u32 out_dt
) {
    run_rdna4_moe_combine_rne_common<false>(ep, eids, ew, r_sticky, r_nat_f32, y_out, n_exp, n_tok, top_k, out_d, out_dt);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_rdna4_moe_combine_rne_common<true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_moe_combine_fp32_rne(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ ep, CGPtr<i32> __restrict__ eids,
    CGPtr<u32> __restrict__ ew, CGPtr<u32> __restrict__ r_sticky,
    CGPtr<u32> __restrict__ r_nat_f32, GPtr<u32> __restrict__ y_out,
    u32 n_exp, u32 n_tok, u32 top_k, u32 out_d, u32 out_dt
) {
    run_rdna4_moe_combine_rne_common<true>(ep, eids, ew, r_sticky, r_nat_f32, y_out, n_exp, n_tok, top_k, out_d, out_dt);
}

// ============================================================================
// 4. Grouped MoE Natural Compressed Sparse Row Sticky Partial Merger
// ============================================================================

static __attribute__((always_inline)) void merge_moe_nat_csr_sticky_row_g_rdna4(
    CGPtr<u32> exp_table_u32,
    CGPtr<i32> expert_ids_i32,
    CGPtr<u32> expert_weights_u32,
    CGPtr<u32> act_raw_u32,
    GPtr<u32> sticky_out_u32,
    u32 r_slot,
    u32 rm,
    u32 out_rows,
    u32 k_cols,
    u32 dtypes_packed,
    u32 active_tier
) {
    u32 at_v = opaque_u32_v(active_tier);
    u32 num_experts = at_v & 0x00FFFFFFu;
    u32 top_k = at_v >> 24u;
    if (top_k == 0u || num_experts == 0u || exp_table_u32 == nullptr
        || expert_ids_i32 == nullptr || act_raw_u32 == nullptr || sticky_out_u32 == nullptr) {
        return;
    }

    i32 eid = expert_ids_i32[r_slot];
    if (eid < 0 || (u32)eid >= num_experts) {
        return;
    }
    u32 ew_b = (expert_weights_u32 != nullptr) ? expert_weights_u32[r_slot] : 0x3F800000u;
    if ((ew_b & 0x7FFFFFFFu) == 0u) {
        return;
    }

    CGPtr<u32> exp_w = pin_const_g_ptr_rdna4(exp_table_u32 + (u32)eid * LSI4_MOE_EXPERT_U32_WORDS);
    u32 exp_fl = opaque_u32_v(exp_w[LSI4_MOE_EXP_FLAGS_WORD]);
    if ((exp_fl & LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT) != 0u) {
        return;
    }

    u32 dt_v = opaque_u32_v(dtypes_packed);
    u32 act_dt = opaque_u32_v(dt_v & 0xFFu);
    u32 proj_idx = opaque_u32_v((dt_v >> 8u) & 3u);
    u32 part_u128 = opaque_u32_v((dt_v >> 10u) & 1u);
    u32 act_elem_stride = opaque_u32_v((dt_v >> 11u) & 0xFu);

    CGPtr<u32> pw = exp_w + proj_idx * LSI4_MOE_PROJ_U32_WORDS;
    CGPtr<u32> mc_p = pin_const_g_ptr_rdna4(load_vptr_g_u32_v3(pw, LSI4_MOE_PROJ_MC_PLAN_LO));
    if (mc_p == nullptr) {
        return;
    }
    u32 st_flags = opaque_u32_v(mc_p[LSI4_MC_WORD_STATIC_FLAGS]);
    if ((st_flags & LSI4_MC_STATIC_HAS_NAT_CSR) == 0u) {
        return;
    }

    u32 plan_row = pw[LSI4_MOE_PROJ_ROW_OFFSET] + rm;
    if (plan_row >= pw[LSI4_MOE_PROJ_M_TOTAL_ROWS]) {
        return;
    }

    CGPtr<u32> ro = pin_const_g_ptr_rdna4(load_vptr_g_u32_v3(mc_p, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO));
    CGPtr<u32> csr_ck = pin_const_g_ptr_rdna4(load_vptr_g_u32_v3(mc_p, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO));
    CGPtr<u32> csr_cv = pin_const_g_ptr_rdna4(load_vptr_g_u32_v3(mc_p, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO));
    if (ro == nullptr || csr_ck == nullptr || csr_cv == nullptr) {
        return;
    }

    u32 iter_beg = ro[plan_row];
    u32 iter_end = ro[plan_row + 1u];
    if (iter_beg >= iter_end) {
        return;
    }

    u32 tok = (act_elem_stride == 0u) ? div_u32_pure_int(r_slot, top_k) : 0u;
    u32 dst_idx = r_slot * out_rows + rm;
    StickyAccI64 s64 = sticky_acc_i64_zero();
    StickySuperAccI128 s128 = sticky_superacc_i128_zero();
    u32 nonfin = 0u;
    if (part_u128 != 0u) {
        StickySplitKPartU128 p = ((CGPtr<StickySplitKPartU128>)sticky_out_u32)[dst_idx];
        s128 = StickySuperAccI128{p.sign & 1u, 0u, p.hi, p.lo, p.exp2};
        nonfin = p.nonfin_bits;
    } else {
        StickySplitKPartI64 p = ((CGPtr<StickySplitKPartI64>)sticky_out_u32)[dst_idx];
        s64 = StickyAccI64{p.acc, p.exp2};
        nonfin = p.nonfin_bits;
    }

    u32 k_lim = opaque_u32_v(k_cols);
    #pragma clang loop unroll(disable)
    for (u32 it = iter_beg; it < iter_end; ++it) {
        u32 col = csr_ck[it];
        if (col >= k_lim) {
            continue;
        }
        u32 xb = (act_elem_stride == 0u)
            ? load_act_any_dtype_f32_bits_int(act_raw_u32, tok * k_lim + col, act_dt)
            : act_raw_u32[(r_slot * k_lim + col) * act_elem_stride];
        u32 wb = csr_cv[it];
        u32 xmag = xb & 0x7FFFFFFFu;
        if (xmag >= 0x7F800000u) {
            u32 tnf = ((wb & 0x7FFFFFFFu) == 0u)
                ? 0x7FC00000u
                : ((xb ^ (wb & 0x80000000u)) | ((xmag > 0x7F800000u) ? 0x00400000u : 0u));
            nonfin = (nonfin == 0u) ? tnf : ieee_nonfin_add_bits_int(nonfin, tnf);
        } else {
            StickyAccI64 xs = unpack_ieee_f32_bits_to_sticky_i64(xb);
            StickyAccI64 ws = unpack_ieee_f32_bits_to_sticky_i64(wb);
            if (xs.acc != 0LL && ws.acc != 0LL) {
                i64 prod = ws.acc * xs.acc;
                i32 pexp = ws.exp2 + xs.exp2;
                if (part_u128 != 0u) {
                    s128 = sticky_superacc_i128_merge(s128, sticky_superacc_i128_from_i64(prod, pexp));
                } else {
                    s64 = sticky_acc_i64_merge(s64, sticky_acc_i64_from_i64(prod, pexp));
                }
            }
        }
    }

    if (part_u128 != 0u) {
        ((GPtr<StickySplitKPartU128>)sticky_out_u32)[dst_idx] =
            StickySplitKPartU128{s128.hi, s128.lo, s128.exp2, s128.sign & 1u, nonfin, 0u};
    } else {
        ((GPtr<StickySplitKPartI64>)sticky_out_u32)[dst_idx] =
            StickySplitKPartI64{s64.acc, s64.exp2, nonfin};
    }
}
