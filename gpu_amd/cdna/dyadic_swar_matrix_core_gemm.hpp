// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_CDNA_DYADIC_SWAR_MATRIX_CORE_GEMM_HPP
#define LSI4_GPU_AMD_CDNA_DYADIC_SWAR_MATRIX_CORE_GEMM_HPP

// gpu_amd/cdna/dyadic_swar_matrix_core_gemm.hpp — Stage 2B (Instinct CDNA 3/4 Wave64):
// Template-Specialized <16-KB 1x-Unrolled Dyadic Matrix-Core GEMM Kernels (Subformats 16, 18,
// 19, 21), Compact Swizzled Element Decoder (Subformats 0..21), and Survivor Row Replay.
//
// What this module computes:
//   1. Four dedicated <16,384-byte .text Instinct CDNA 3/4 (gfx942, gfx950, Wave64) 1x-unrolled
//      dyadic Matrix-Core GEMM entrypoints specialized across Decode (N <= 16, 1 wave = 64
//      threads/WG, 0 cross-wave barriers) vs Prefill (N > 16, 4 waves = 256 threads/WG,
//      bank-conflict-free LDS staging) and i64 vs FP32 u128 (2 x u64) accumulator tiers:
//        - lsi4_cdna_v3_matrix_core_gemm_f32 (Decode, i64) & lsi4_cdna_v3_dyadic_mc_prefill_f32
//          (Prefill, i64): 3-limb BF16 subformat 16 (12-bit), FP16 subformat 19 (14-bit), and
//          BF16 subformat 21 (1,552-byte sign+mantissa byte + shift nibble + 1-byte E8M0 row
//          exponent).
//        - lsi4_cdna_v3_dyadic_fp32_dec_f32 (Decode, u128) & lsi4_cdna_v3_dyadic_fp32_pre_f32
//          (Prefill, u128): 5-limb FP32 subformat 18 (28-bit) under 128-bit StickySuperAccI128.
//   2. cdna_try_decode_mc_swizzled_elem_f32: Compact exact single-element decoder over
//      subformats 0..21 and scale_fmt 0..5 (including unaligned [16 x 64] zero-padded boundary
//      tiles, subformat 20, and subformat 21 e_max == 0 / signed-zero / BF16-subnormal exact
//      reconstruction).
//   3. lsi4_cdna_v3_compressed_gemm_f32: Wave64 ExactFunnel survivor-row dot-product replay and
//      legacy non-swizzled block-64 plane evaluator.
//
// Why its math is exact:
//   Matches proofs/LosslessSparseInt4/DirectMatrixCoreAndSuperacc.lean
//   (subfmt21_byte_sm_nib_sh_bijection_exact, sticky_i64_dtype_matched_rne_exact, and
//   sticky_lsb_superacc_rne_exact): explicitly guards e_top == 0 all-zero rows, sh_nib == 0
//   (+0.0 / -0.0) signed zeros, and IEEE-754 BF16 subnormals (sh_nib == e_top + 1 when
//   1 <= e_top <= 14 -> mant7 << (16 - sh_nib)) with zero subtraction underflow.
//
// Used by:
//   - Included third by gpu_amd/lsi4_cdna_instinct.cpp
//   - cdna_try_decode_mc_swizzled_elem_f32 called by grouped_moe_matrix_core.hpp and
//     exact_funnel_and_embed.hpp
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/{linear_executor, funnel_executor}.rs
//
// Calls:
//   - Primitives in gpu_amd/cdna/direct_matrix_core_gemm.hpp and gpu_amd/include/*.hpp.

#include "direct_matrix_core_gemm.hpp"

template <bool USE_U128>
static __attribute__((always_inline)) bool match_dyadic_subfmt_cdna(u32 sub) {
    if constexpr (USE_U128) {
        return sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14;
    } else {
        return sub == 16u || sub == 19u || sub == 21u;
    }
}

// 1x-unrolled Wave64 K=64 unpacker for 3-limb dyadic BF16 subformat 21 (sm_byte + sh_nib),
// BF16 subformat 16, and FP16 subformat 19 directly into register-resident i32x4 MFMA slices.
static __attribute__((always_inline)) void unpack_dyadic_3limb_k64_cdna(
    const u32* va_base_u32,
    const u32* aux_base_u32,
    u32 eff_sub,
    u32 e_top_21,
    u32 e_top_f16,
    u32 group,
    u32 id16,
    i32x4& va0,
    i32x4& va1,
    i32x4& va2
) {
    va0 = {0, 0, 0, 0};
    va1 = {0, 0, 0, 0};
    va2 = {0, 0, 0, 0};

    #pragma clang loop unroll(disable)
    for (u32 half = 0u; half < 2u; ++half) {
        u32 lane32 = (half << 4u) | id16;
        u32 base32_g = group * 64u + lane32 * 2u;
        u32 nib_off = 256u + (group >> 1u) * 64u + lane32 * 2u + (group & 1u);
        i32x2 w0_pair = *(const i32x2*)ptr_add_u32_masked(va_base_u32, base32_g);
        u32 nw = *ptr_add_u32_masked(va_base_u32, nib_off);
        u32 cw = (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7)
            ? *ptr_add_u32_masked(va_base_u32, 384u + lane32 * 2u + (group >> 1u))
            : 0u;
        u32 sgn_w = (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7)
            ? *ptr_add_u32_masked(aux_base_u32, lane32)
            : 0u;

        #pragma clang loop unroll(disable)
        for (u32 wi = 0u; wi < 2u; ++wi) {
            u32 w0 = (wi == 0u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
            u32 p2 = 0u, p1 = 0u, p0 = 0u;
            #pragma unroll
            for (u32 qb = 0u; qb < 4u; ++qb) {
                u32 jb = wi * 4u + qb;
                u32 b0v = (w0 >> (qb * 8u)) & 0xFFu;
                u32 nib = opaque_u32_v((nw >> (jb * 4u)) & 0xFu);
                u32 mag = 0u;
                u32 sgn = 0u;

                if (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4) {
                    sgn = (b0v >> 7u) & 1u;
                    u32 mant7 = b0v & 0x7Fu;
                    bool active = (e_top_21 != 0u) && (nib != 0u);
                    bool is_sub = (nib > e_top_21);
                    u32 u_sig = is_sub ? mant7 : (128u | mant7);
                    u32 sh = ((is_sub ? 16u : 15u) - nib) & 15u;
                    mag = active ? (u_sig << sh) : 0u;
                } else if (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7) {
                    u32 cr = (cw >> ((group & 1u) * 16u + jb * 2u)) & 0x3u;
                    u32 code14 = b0v | (nib << 8u) | (cr << 12u);
                    u32 edp1 = opaque_u32_v((code14 >> 10u) & 0xFu);
                    u32 m10 = code14 & 0x3FFu;
                    sgn = (sgn_w >> (group * 8u + jb)) & 1u;
                    bool is_norm = (edp1 <= 12u);
                    u32 u_sig = is_norm ? (1024u | m10) : m10;
                    u32 sh = (is_norm ? (12u - edp1) : (12u - e_top_f16)) & 15u;
                    mag = (edp1 != 0u) ? (u_sig << sh) : 0u;
                } else {
                    u32 code12 = b0v | (nib << 8u);
                    u32 edp1 = opaque_u32_v((code12 >> 7u) & 0xFu);
                    sgn = (code12 >> 11u) & 1u;
                    u32 u_sig = 128u | (code12 & 0x7Fu);
                    u32 sh = (15u - edp1) & 15u;
                    mag = (edp1 != 0u) ? (u_sig << sh) : 0u;
                }

                i32 z = (sgn != 0u) ? -(i32)mag : (i32)mag;
                u32 uz = (u32)z;
                u32 sh8 = qb * 8u;
                p2 |= (((uz >> 16u) & 0xFFu) << sh8);
                p1 |= (((uz >> 8u) & 0xFFu) << sh8);
                p0 |= ((uz & 0xFFu) << sh8);
            }
            u32 dst_w = half * 2u + wi;
            va0[dst_w] = (i32)p2;
            va1[dst_w] = (i32)p1;
            va2[dst_w] = (i32)p0;
        }
    }
}

// 1x-unrolled Wave64 K=64 single-limb unpacker for 5-limb dyadic FP32 subformat 18 (28-bit code28),
// computing one register-resident i32x4 MFMA slice per limb iteration (<13 KB .text, 0 spills).
static __attribute__((always_inline)) i32x4 unpack_dyadic_fp32_single_limb_k64_cdna(
    const u32* va_base_u32,
    u32 group,
    u32 id16,
    u32 limb
) {
    i32x4 va_out = {0, 0, 0, 0};
    u32 target_byte = 4u - limb;

    #pragma clang loop unroll(disable)
    for (u32 half = 0u; half < 2u; ++half) {
        u32 lane32 = (half << 4u) | id16;
        u32 base32_g = group * 64u + lane32 * 2u;
        u32 nib_off = 768u + (group >> 1u) * 64u + lane32 * 2u + (group & 1u);
        i32x2 w0_pair = *(const i32x2*)ptr_add_u32_masked(va_base_u32, base32_g);
        i32x2 w1_pair = *(const i32x2*)ptr_add_u32_masked(va_base_u32, 256u + base32_g);
        i32x2 w2_pair = *(const i32x2*)ptr_add_u32_masked(va_base_u32, 512u + base32_g);
        u32 nw = *ptr_add_u32_masked(va_base_u32, nib_off);

        #pragma clang loop unroll(disable)
        for (u32 wi = 0u; wi < 2u; ++wi) {
            u32 w0 = (wi == 0u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
            u32 w1 = (wi == 0u) ? (u32)w1_pair[0] : (u32)w1_pair[1];
            u32 w2 = (wi == 0u) ? (u32)w2_pair[0] : (u32)w2_pair[1];
            u32 pk = 0u;
            #pragma unroll
            for (u32 qb = 0u; qb < 4u; ++qb) {
                u32 jb = wi * 4u + qb;
                u32 sh8 = qb * 8u;
                u32 code28 = ((w0 >> sh8) & 0xFFu)
                           | (((w1 >> sh8) & 0xFFu) << 8u)
                           | (((w2 >> sh8) & 0xFFu) << 16u)
                           | (((nw >> (jb * 4u)) & 0xFu) << 24u);
                u32 edp1 = (code28 >> 23u) & 0xFu;
                u32 sgn = (code28 >> 27u) & 1u;
                u32 u_sig = 0x00800000u | (code28 & 0x007FFFFFu);
                u32 nz = (edp1 + 15u) >> 4u;
                u32 sh = (15u - edp1) & 15u;
                u64 mag64 = ((u64)u_sig << sh) & (0ULL - (u64)nz);
                u64 neg_mask = 0ULL - (u64)sgn;
                u64 z64 = (mag64 ^ neg_mask) + (u64)sgn;
                u32 b_sel = (u32)(z64 >> (target_byte * 8u)) & 0xFFu;
                pk |= (b_sel << sh8);
            }
            va_out[half * 2u + wi] = (i32)pk;
        }
    }
    return va_out;
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) void run_dyadic_mc_gemm_cdna(
    __attribute__((address_space(3))) CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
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
    (void)x_nat_raw_u32; (void)x_h64_f32;
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    mc_plan_u32 = pin_ptr_to_vgpr(mc_plan_u32);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    act_h64_tiles_u32 = pin_ptr_to_vgpr(act_h64_tiles_u32);
    u32 raw_sk_s = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 split_k_s = (raw_sk_s > 1u) ? raw_sk_s : 1u;
    u32 num_b64_s = (K + 63u) >> 6u;
    u32 chunk_b64_s = (split_k_s > 1u) ? (u32)__builtin_amdgcn_readfirstlane(div_u32_cdna_int(opaque_u32_v(num_b64_s + split_k_s - 1u), opaque_u32_v(split_k_s))) : num_b64_s;
    u32 blk_start = __builtin_amdgcn_workgroup_id_z() * chunk_b64_s;
    u32 blk_end = blk_start + chunk_b64_s;
    if (blk_end > num_b64_s) blk_end = num_b64_s;
    u32 num_b64 = opaque_u32_v(num_b64_s);

    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    constexpr u32 WAVES = IS_PREFILL ? 4u : 1u;
    u32 tile_n = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 wave_id = IS_PREFILL ? (tid >> 6u) : 0u;
    u32 lane = tid & 63u;
    u32 tile_m = opaque_u32_v(__builtin_amdgcn_workgroup_id_y()) * WAVES + wave_id;
    u32 coop_u = (IS_PREFILL && (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr)) ? 1u : 0u;
    if (coop_u == 0u && tile_m * 16u >= M) return;

    u32 static_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 native_dtype = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 comp_cfg0_init = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    u32 per_row_u = (((static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u)
        && (opaque_u32_v((comp_cfg0_init >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0_init >> 8u) & 0xFFu) == 0u)) ? 1u : 0u;
    u32 kfl = opaque_u32_v(coop_u | (per_row_u << 1u));

    stash_cdna_epilogue_args_lds<IS_PREFILL, USE_U128>(
        lds, wave_id, lane, bias_u32, out_u32, ps_sig32, ps_exp_flags, dtypes_packed, call_flags, out_row_stride, per_row_u);

    constexpr u32 N_RGRP = USE_U128 ? 2u : 1u;
    constexpr u32 R_STEP = USE_U128 ? 2u : 4u;
    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = r_grp * R_STEP;
        zero_cdna_mc_spec_lds_acc<IS_PREFILL, USE_U128>(lds, tid);

        #pragma clang loop unroll(disable)
        for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
            if constexpr (IS_PREFILL) {
                if ((kfl & 1u) != 0u) {
                    stage_cdna_prefill_act_t<USE_U128>(
                        lds, (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32,
                        tile_n, N, num_b64, blk64, wave_id, lane);
                }
            }

            if (tile_m * 16u < M) {
                const u32* tile_dir_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO));
                u32 tile_id = tile_m * num_b64 + blk64;
                u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = USE_U128 ? 18u : 16u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = tile_dir_u32[tile_id * 2u + 0u];
                    u32 bmeta = tile_dir_u32[tile_id * 2u + 1u];
                    bucket_idx = opaque_u32_v(bmeta & 0xFFu);
                    dir_sub = opaque_u32_v((bmeta >> 8u) & 0xFFu);
                }
                bool dir_maybe_dyadic = (tile_dir_u32 == nullptr)
                    || dir_sub == 16u || dir_sub == 18u || dir_sub == 19u || dir_sub == 21u;
                if (bucket_idx < opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]) && dir_maybe_dyadic) {
                    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                    u32 cfg4 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                    u32 raw_sub = opaque_u32_v(cfg4 & 0xFFu);
                    u32 va_slices = opaque_u32_v((cfg4 >> 16u) & 0xFFu);
                    u32 eff_sub = raw_sub;
                    if (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8) {
                        eff_sub = (va_slices == 14u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14
                                : ((va_slices == 7u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
                                : LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8);
                    }
                    if (match_dyadic_subfmt_cdna<USE_U128>(eff_sub)) {
                        u32 p_off = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
                        u32 cfg5 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 s_scf = opaque_u32_v((cfg4 >> 8u) & 0xFFu);
                        u32 aux_stride = opaque_u32_v((cfg4 >> 24u) & 0xFFu) * 64u;
                        u32 s_h64 = (cfg5 >> 8u) & 1u;
                        u32 sc_stride = (s_scf == 1u) ? 32u
                                      : ((s_scf == 2u || s_scf == 3u) ? 64u
                                      : ((s_scf == 4u) ? 128u : ((s_scf == 5u) ? 16u : 0u)));
                        const u32* va_base_u32  = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
                        const u32* sc_base_u32  = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
                        const u32* aux_base_u32 = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u);

                        u32 id16 = lane & 15u;
                        u32 group = lane >> 4u;
                        u32 tok_n = tile_n * 16u + id16;
                        bool use_coop_lds = (kfl & 1u) != 0u;
                        u32 tv_u = (tok_n < N) ? CDNA_MFLAG_TOK_VALID : 0u;
                        const u32* act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                        const u32* act_gmem = ptr_add_u32_masked(act_src_buf, (((tv_u != 0u) ? tok_n : 0u) * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
                        u32 mx_bits = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_CDNA_ACT_MAX_ABS_BITS_WORD) : 0u;

                        if (__builtin_amdgcn_ballot_w64(mx_bits != 0u) != 0ULL) {
                            u32 act_flags = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_CDNA_ACT_FLAGS_WORD) : 0u;
                            u32 sk_b1_u = (__builtin_amdgcn_ballot_w64((tv_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL) ? 1u : 0u;
                            u32 b0_u    = (__builtin_amdgcn_ballot_w64((act_flags & 1u) != 0u) != 0ULL) ? 1u : 0u;
                            u32 sx16_blk_bits = load_act_meta_word_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 33u, LSI4_CDNA_ACT_SCALE_X16_WORD);
                            bool sx_z_b = false;
                            i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_blk_bits, sx_z_b);
                            // tfl: bit0=tok_valid, bit1=sx_zero, bit2=b0_any, bit3=skip_b1, bit4=any_tile
                            u32 tfl = opaque_u32_v(tv_u | (sx_z_b ? CDNA_MFLAG_SX_ZERO : 0u) | (b0_u << 2u) | (sk_b1_u << 3u));

                            i32x4 va0 = {0, 0, 0, 0}, va1 = {0, 0, 0, 0}, va2 = {0, 0, 0, 0};
                            if constexpr (USE_U128) {
                                (void)aux_base_u32; (void)va0; (void)va1; (void)va2;
                            } else {
                                u32 e_top_21 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4)
                                    ? ((s_scf == LSI4_GPU_TILE_SCALE_EXP8_16)
                                        ? opaque_u32_v((*ptr_add_u32_masked(sc_base_u32, id16 >> 2u) >> ((id16 & 3u) << 3u)) & 0xFFu)
                                        : 1u)
                                    : 1u;
                                u32 e_top_f16 = (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7)
                                    ? (((*ptr_add_u32_masked(sc_base_u32, id16)) >> 23u) - 91u)
                                    : 1u;
                                unpack_dyadic_3limb_k64_cdna(
                                    va_base_u32, aux_base_u32, eff_sub, e_top_21, e_top_f16, group, id16, va0, va1, va2);
                            }

                            bool valid_nz = ((tfl & 3u) == 1u);
                            i32x4 vb2 = valid_nz ? load_act_iu8_k64_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, group, 0u) : (i32x4){0, 0, 0, 0};
                            i32x4 vb1 = (valid_nz && ((tfl & 8u) == 0u)) ? load_act_iu8_k64_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, group, 1u) : (i32x4){0, 0, 0, 0};
                            i32x4 vb0 = (valid_nz && ((tfl & 4u) != 0u)) ? ((const i32x4*)ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF))[group] : (i32x4){0, 0, 0, 0};

                            i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                            u32 rem4 = 0u;
                            constexpr u32 n_iu8_limbs = USE_U128 ? 5u : 3u;

                            #pragma clang loop unroll(disable)
                            for (u32 limb = 0u; limb < n_iu8_limbs; ++limb) {
                                #pragma unroll
                                for (u32 r = 0u; r < 4u; ++r) {
                                    u32 prev_rem = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
                                    dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
                                }
                                rem4 = 0u;

                                i32x4 va_l = {0, 0, 0, 0};
                                if constexpr (USE_U128) {
                                    va_l = unpack_dyadic_fp32_single_limb_k64_cdna(va_base_u32, group, id16, limb);
                                } else {
                                    va_l = (limb == 0u) ? va0 : ((limb == 1u) ? va1 : va2);
                                }
                                if (__builtin_amdgcn_ballot_w64((va_l[0] | va_l[1] | va_l[2] | va_l[3]) != 0) != 0ULL) {
                                    tfl = opaque_u32_v(tfl | 16u);
                                    accum_horner_limb_k64_cdna(dot_a, rem4, (limb == 0u) ? 1u : 0u, va_l, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                }
                            }

                            if ((tfl & 16u) != 0u) {
                                merge_step_lds_acc_cdna<IS_PREFILL, USE_U128, true, false>(
                                    lds, mc_plan_u32, tid, r_beg, dot_a, rem4,
                                    tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO | CDNA_MFLAG_B0_ANY),
                                    sx16_exp, 0, sc_base_u32, s_scf, eff_sub, native_dtype, 0u,
                                    0u, 0, 0, tile_m, group, M, K);
                            }
                        }
                    }
                }
            }
            if constexpr (IS_PREFILL) {
                if ((kfl & 1u) != 0u) _strict_barrier();
            }
        }

        u32 tok_out = tile_n * 16u + (lane & 15u);
        if (tile_m * 16u < M && tok_out < N) {
            finish_mc_spec_epilogue_cdna<IS_PREFILL, USE_U128, true>(
                lds, mc_plan_u32, tid, wave_id, r_beg, M, N, tile_m, lane >> 4u, tok_out);
        }
    }
}

// ============================================================================
// Four Exported <16-KB CDNA Wave64 Dyadic Matrix-Core Entrypoints (Stage 2B)
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_dyadic_mc_gemm_cdna<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_matrix_core_gemm_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<false, false> lds;
    run_dyadic_mc_gemm_cdna<false, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_dyadic_mc_gemm_cdna<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_dyadic_mc_prefill_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<true, false> lds;
    run_dyadic_mc_gemm_cdna<true, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_dyadic_mc_gemm_cdna<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_dyadic_fp32_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<false, true> lds;
    run_dyadic_mc_gemm_cdna<false, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_dyadic_mc_gemm_cdna<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_dyadic_fp32_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<true, true> lds;
    run_dyadic_mc_gemm_cdna<true, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

static __attribute__((always_inline)) u32 cdna_load_byte_unchecked_v3(const u32* p, u32 bo) {
    return (p[bo >> 2u] >> ((bo & 3u) << 3u)) & 0xFFu;
}

static __attribute__((always_inline)) u32 cdna_load_u16_aligned_v3(const u32* p, u32 bo) {
    return (p[bo >> 2u] >> ((bo & 2u) << 3u)) & 0xFFFFu;
}

// Compact exact single-element decoder over SwizzledTilePlaneHeader subformats 0..21 and
// scale_fmt 0..5 (kept compact via rne_i32_exp2_to_f32_bits_int and unroll(disable) so callers
// such as lsi4_cdna_v3_embed_gather_gpu and lsi4_cdna_v3_unpack_to_scratch stay well < 32,768 B).
static __attribute__((always_inline)) bool cdna_try_decode_mc_swizzled_elem_f32(
    const u32* planes_u32,
    u32 planes_len,
    const u32* mc_plan_u32,
    u32 row_m,
    u32 kg,
    u32 M,
    u32 K,
    u32 native_dtype,
    f32& out_val,
    u32& out_is_h64
) {
    if (mc_plan_u32 == nullptr || row_m >= M || kg >= K) return false;
    if ((mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS] & LSI4_MC_STATIC_RAW_MODE) != 0u) return false;

    u32 num_b64 = (K + 63u) >> 6u;
    u32 tile_m = __builtin_amdgcn_readfirstlane(row_m >> 4u);
    u32 r = __builtin_amdgcn_readfirstlane(row_m & 15u);
    u32 col_blk = __builtin_amdgcn_readfirstlane(kg >> 6u);
    u32 j = kg & 63u;
    u32 tile_id = tile_m * num_b64 + col_blk;

    const u32* tile_dir_u32 = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    u32 t_idx = tile_id, bucket_idx = 0u;
    if (tile_dir_u32 != nullptr) {
        t_idx = tile_dir_u32[tile_id * 2u + 0u];
        u32 bmeta = tile_dir_u32[tile_id * 2u + 1u];
        u32 dir_sub = opaque_u32_v((bmeta >> 8u) & 0xFFu);
        if (dir_sub == LSI4_GPU_TILE_SUBFMT_ZERO) {
            out_val = 0.0f; out_is_h64 = 0u; return true;
        }
        if (dir_sub == LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64) return false;
        bucket_idx = opaque_u32_v(bmeta & 0xFFu);
    }
    if (bucket_idx >= opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])) return false;

    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
    u32 p_off   = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
    u32 va_rel  = mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF];
    u32 sc_rel  = mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF];
    u32 aux_rel = mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF];
    u32 cfg4    = mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG];
    u32 cfg5    = mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG];

    u32 subfmt     = opaque_u32_v(cfg4 & 0xFFu);
    u32 scale_fmt  = opaque_u32_v((cfg4 >> 8u) & 0xFFu);
    u32 va_slices  = opaque_u32_v((cfg4 >> 16u) & 0xFFu);
    u32 aux_stride = opaque_u32_v((cfg4 >> 24u) & 0xFFu) * 64u;
    u32 elem_dtype = opaque_u32_v(cfg5 & 0xFFu);
    out_is_h64     = (cfg5 >> 8u) & 1u;

    u32 sc_stride = (scale_fmt == 1u) ? 32u
                  : ((scale_fmt == 2u || scale_fmt == 3u) ? 64u
                  : ((scale_fmt == 4u) ? 128u : ((scale_fmt == 5u) ? 16u : 0u)));
    u32 va_off  = p_off + va_rel  + t_idx * va_slices * 256u;
    u32 sc_off  = p_off + sc_rel  + t_idx * sc_stride;
    u32 aux_off = p_off + aux_rel + t_idx * aux_stride;
    if (va_off + va_slices * 256u > planes_len || sc_off + sc_stride > planes_len || aux_off + aux_stride > planes_len) {
        return false;
    }

    u32 e_top_exp8 = (scale_fmt == 5u) ? cdna_load_byte_unchecked_v3(planes_u32, sc_off + r) : 0u;
    i32 exp8_bias = (subfmt == 21u) ? 148 : ((subfmt == 20u && native_dtype == LSI4_GPU_DTYPE_F16) ? 29 : 141);
    const u32* sc_ptr = planes_u32 + (sc_off >> 2u);
    f32 sc_hi = (scale_fmt == 5u) ? 1.0f : load_tile_scale_at(sc_ptr, scale_fmt, r, 0u);
    f32 sc_lo = (scale_fmt == 3u) ? load_tile_scale_at(sc_ptr, scale_fmt, r, 1u) : 0.0f;
    f32 zp    = (scale_fmt == 4u) ? load_tile_scale_at(sc_ptr, scale_fmt, r, 2u) : 0.0f;

    u32 bo_iu8 = (j >> 4u) * 256u + ((((j >> 3u) & 1u) << 4u) | r) * 8u + (j & 7u);
    if (subfmt == 21u) {
        u32 g = j >> 4u;
        u32 tlane8 = (((j >> 3u) & 1u) << 4u) | r;
        u32 sm = cdna_load_byte_unchecked_v3(planes_u32, va_off + bo_iu8);
        u32 nw = planes_u32[(va_off + 1024u + (g >> 1u) * 256u + tlane8 * 8u + (g & 1u) * 4u) >> 2u];
        u32 sh = (nw >> ((j & 7u) * 4u)) & 0xFu;
        u32 sgn = (sm >> 7u) & 1u;
        u32 raw_bf16 = (e_top_exp8 == 0u || sh == 0u)
            ? (sgn << 15u)
            : ((sgn << 15u) | (((e_top_exp8 + 1u - sh) & 0xFFu) << 7u) | (sm & 0x7Fu));
        out_val = u32_to_f32(raw_bf16 << 16u);
        return true;
    }

    f32 val = 0.0f;
    i32 q_common = 0;
    f32 sc_common = sc_hi, zp_common = 0.0f;
    bool use_q_common = false;

    u32 n_iu8 = (subfmt == 17u) ? 4u
              : ((subfmt == 13u || subfmt == 15u) ? 3u
              : ((subfmt == 12u) ? 2u
              : ((subfmt == 7u || subfmt == 9u || subfmt == 10u || subfmt == 11u || subfmt == 20u) ? 1u : 0u)));
    if (n_iu8 > 0u) {
        u32 acc_u = 0u;
        #pragma clang loop unroll(disable)
        for (u32 lb = 0u; lb < n_iu8; ++lb) {
            u32 b = cdna_load_byte_unchecked_v3(planes_u32, va_off + lb * 1024u + bo_iu8);
            acc_u = (lb == 0u) ? (u32)sign_extend_i8(b) : ((acc_u << 8u) | b);
        }
        q_common = (i32)acc_u;
        if (subfmt == 13u) zp_common = zp;
        use_q_common = true;
    }

    if (subfmt == 2u || subfmt == 14u || subfmt == 10u || subfmt == 15u || subfmt == 20u) {
        u32 d4_base = va_off + ((subfmt == 15u) ? 3072u : ((subfmt == 10u || subfmt == 20u) ? 1024u : 0u));
        u32 tlane4 = (((j >> 4u) & 1u) << 4u) | r;
        u32 rem16 = j & 15u;
        u32 vb = cdna_load_byte_unchecked_v3(planes_u32, d4_base + (j >> 5u) * 256u + tlane4 * 8u + (rem16 >> 1u));
        u32 nib = ((rem16 & 1u) == 0u) ? (vb & 0xFu) : ((vb >> 4u) & 0xFu);
        if (subfmt == 2u || subfmt == 14u) {
            q_common = sign_extend_i4(nib) + ((native_dtype == 11u && scale_fmt == 0u) ? 8 : 0);
            zp_common = zp;
            use_q_common = true;
        } else {
            q_common = (i32)(((u32)q_common << 4u) | nib);
        }
    } else if (subfmt == 3u || subfmt == 4u || subfmt == 6u) {
        u32 q = (j >> 2u) & 7u, l_in_q = j & 3u;
        u32 tlane = ((j >> 5u) << 4u) | r;
        u32 odd_off = (l_in_q >= 2u) ? 256u : 0u;
        u32 bh = cdna_load_byte_unchecked_v3(planes_u32, va_off + odd_off + tlane * 8u + q);
        q_common = sign_extend_i4(((l_in_q & 1u) == 0u) ? (bh & 0xFu) : ((bh >> 4u) & 0xFu));
        if (subfmt == 6u) {
            u32 bl = cdna_load_byte_unchecked_v3(planes_u32, va_off + 512u + odd_off + tlane * 8u + q);
            u32 nl = ((l_in_q & 1u) == 0u) ? (bl & 0xFu) : ((bl >> 4u) & 0xFu);
            q_common = (i32)(((u32)q_common << 4u) | nl);
        }
        use_q_common = true;
    } else if (subfmt == 8u) {
        u32 tlane = (((j >> 3u) & 1u) << 4u) | r;
        u32 b_in_8 = j & 7u;
        u32 pk = cdna_load_byte_unchecked_v3(planes_u32, va_off + (j >> 4u) * 128u + tlane * 4u + (b_in_8 & 3u));
        q_common = decode_e2m1_twice_i32((b_in_8 < 4u) ? (pk & 0xFu) : ((pk >> 4u) & 0xFu));
        sc_common = 0.5f;
        use_q_common = true;
    } else if (subfmt == 16u || subfmt == 18u || subfmt == 19u) {
        u32 sc_bits = (u32)f32_to_i32(sc_hi);
        u32 g = j >> 4u, g_pair = g >> 1u, sub = g & 1u, jb = j & 7u;
        u32 tlane8 = (((j >> 3u) & 1u) << 4u) | r;
        bool is14 = (subfmt == 18u || va_slices == 14u);
        bool is7  = (subfmt == 19u || va_slices == 7u);
        u32 nw = planes_u32[(va_off + (is14 ? 3072u : 1024u) + g_pair * 256u + tlane8 * 8u + sub * 4u) >> 2u];
        u32 b0v = cdna_load_byte_unchecked_v3(planes_u32, va_off + bo_iu8);
        u32 b1v = is14 ? cdna_load_byte_unchecked_v3(planes_u32, va_off + 1024u + bo_iu8) : 0u;
        u32 b2v = is14 ? cdna_load_byte_unchecked_v3(planes_u32, va_off + 2048u + bo_iu8) : 0u;
        u32 cw = is7 ? planes_u32[(va_off + 1536u + tlane8 * 8u + g_pair * 4u) >> 2u] : 0u;
        u32 sgn_w = is7 ? planes_u32[(aux_off + tlane8 * 4u) >> 2u] : 0u;
        u32 nib = (nw >> (jb * 4u)) & 0xFu;
        u32 code14 = b0v | (nib << 8u) | (((cw >> (sub * 16u + jb * 2u)) & 0x3u) << 12u);
        u32 code28 = b0v | (b1v << 8u) | (b2v << 16u) | (nib << 24u);
        u32 edp1 = is14 ? ((code28 >> 23u) & 0xFu) : (is7 ? ((code14 >> 10u) & 0xFu) : ((code14 >> 7u) & 0xFu));
        u32 e_top = is14 ? ((sc_bits >> 23u) + 37u) : (is7 ? ((sc_bits >> 23u) - 91u) : ((sc_bits >> 23u) + 21u));
        u32 exp = e_top + 1u - edp1;
        u32 sgn = is14 ? ((code28 >> 27u) & 1u) : (is7 ? ((sgn_w >> (g * 8u + jb)) & 1u) : ((code14 >> 11u) & 1u));
        u32 m10 = code14 & 0x3FFu;
        u32 dec_bits = is14
            ? ((sgn << 31u) | (exp << 23u) | (code28 & 0x7FFFFFu))
            : (is7 ? f16_to_f32_bits_int((sgn << 15u) | ((edp1 <= 12u) ? ((exp << 10u) | m10) : m10))
                   : (((sgn << 15u) | (exp << 7u) | (code14 & 0x7Fu)) << 16u));
        val = (edp1 != 0u) ? u32_to_f32(dec_bits) : 0.0f;
    }

    if (subfmt == 1u || subfmt == 4u || subfmt == 9u || subfmt == 20u) {
        if (subfmt == 9u || subfmt == 20u) q_common = shl_i32_safe(q_common, 4u);
        u32 q = (j >> 2u) & 7u, l_in_q = j & 3u;
        u32 tlane4 = ((j >> 5u) << 4u) | r;
        u32 vidx = planes_u32[(aux_off + tlane4 * 4u) >> 2u];
        u32 sel = (vidx >> (4u * q)) & 0xFu;
        u32 l0 = sel & 3u, l1 = (sel >> 2u) & 3u;
        if (l0 != l1 && (l_in_q == l0 || l_in_q == l1)) {
            u32 sp_base = va_off + ((subfmt == 20u) ? 1536u : ((subfmt == 9u) ? 1024u : ((subfmt == 4u) ? 512u : 0u)));
            u32 sb = cdna_load_byte_unchecked_v3(planes_u32, sp_base + tlane4 * 8u + q);
            u32 nib = (l_in_q == l0) ? (sb & 0xFu) : ((sb >> 4u) & 0xFu);
            if (subfmt == 1u) {
                q_common = (elem_dtype == 10u) ? decode_e2m1_twice_i32(nib) : sign_extend_i4(nib);
                if (elem_dtype == 10u) sc_common = 0.5f * sc_hi;
                use_q_common = true;
            } else if (subfmt == 4u) {
                zp_common = (f32)sign_extend_i4(nib) * sc_lo;
            } else if (subfmt == 20u) {
                q_common += (i32)nib;
            } else {
                q_common += sign_extend_i4(nib);
            }
        }
    } else if (subfmt == 5u || subfmt == 11u) {
        if (subfmt == 11u) q_common = shl_i32_safe(q_common, 8u);
        u32 s = j >> 5u;
        u32 tlane_sp = (((j >> 4u) & 1u) << 4u) | r;
        u32 q = (j >> 2u) & 3u, l_in_q = j & 3u;
        u32 vidx16 = cdna_load_u16_aligned_v3(planes_u32, aux_off + s * 64u + tlane_sp * 2u);
        u32 sel = (vidx16 >> (4u * q)) & 0xFu;
        u32 l0 = sel & 3u, l1 = (sel >> 2u) & 3u;
        if (l0 != l1 && (l_in_q == l0 || l_in_q == l1)) {
            u32 sp8_base = va_off + ((subfmt == 11u) ? 1024u : 0u);
            u32 b_off = sp8_base + s * 256u + tlane_sp * 8u + 2u * q + ((l_in_q == l0) ? 0u : 1u);
            i32 sv = sign_extend_i8(cdna_load_byte_unchecked_v3(planes_u32, b_off));
            q_common = (subfmt == 11u) ? (q_common + sv) : sv;
            use_q_common = true;
        }
    }

    if (use_q_common) {
        if (scale_fmt == 5u) {
            val = (e_top_exp8 == 0u || q_common == 0)
                ? 0.0f
                : u32_to_f32(rne_i32_exp2_to_f32_bits_int(q_common, (i32)e_top_exp8 - exp8_bias));
        } else {
            val = (f32)q_common * sc_common + zp_common;
        }
    }
    out_val = val;
    return true;
}

// Zero-decompression Wave64 compressed-VRAM GEMM and ExactFunnel Pass-1 / Pass-3 candidate
// survivor row dot-product replay on Instinct CDNA 3/4.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_v3_compressed_gemm and
//   engine/src/runtime/{funnel_executor, linear_executor}.rs.
// Calls: load_desc_ptr_u32_v3, cdna_try_decode_mc_swizzled_elem_f32, decode_v3_block64_lane_f32,
//   decode_raw_native_at_v3, apply_companion_scale_zp_v3, load_act_elem_f32,
//   accum_strided_mc_csr_wave_f32<64u>, __builtin_amdgcn_ds_bpermute, f32_to_i32, i32_to_f32.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_compressed_gemm_f32(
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
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    plan_desc_u32 = pin_ptr_to_vgpr(plan_desc_u32);
    surv_indices = pin_ptr_to_vgpr(surv_indices);
    n_surv_per_col = pin_ptr_to_vgpr(n_surv_per_col);
    x_u32 = pin_ptr_to_vgpr(x_u32);
    x_h64_f32 = (const f32*)pin_ptr_to_vgpr(x_h64_f32);
    c_out = (f32*)pin_ptr_to_vgpr(c_out);
    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);
    dtypes_packed = opaque_u32_v(dtypes_packed);
    call_flags = opaque_u32_v(call_flags);
    row_offset = opaque_u32_v(row_offset);
    M_stride = opaque_u32_v(M_stride);

    u32 col_n = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = tid >> 6u;
    u32 lane = tid & 63u;
    if (col_n >= N) return;

    u32 slot_m = opaque_u32_v(__builtin_amdgcn_workgroup_id_y()) * 4u + wave_id;
    u32 row_m = slot_m;
    if (surv_indices != nullptr) {
        u32 ns = n_surv_per_col[col_n];
        if (slot_m >= ns) return;
        u32 surv_cap = call_flags >> 16u;
        u32 r_idx = surv_indices[col_n * surv_cap + slot_m];
        if ((call_flags & 4u) != 0u) {
            if (r_idx < row_offset || r_idx >= row_offset + M) return;
            row_m = r_idx - row_offset;
        } else {
            row_m = r_idx;
        }
    }
    if (row_m >= M) return;

    u32 planes_len = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN]);
    if (planes_len == 0u) return;
    u32 static_flags = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);

    u32 native_dtype = opaque_u32_v(dtypes_packed & 0xFFu);
    u32 x_dtype = opaque_u32_v((dtypes_packed >> 8u) & 0xFFu);
    u32 E_bits = 8u, P_bits = 7u;
    if (native_dtype == LSI4_GPU_DTYPE_F16) { E_bits = 5u; P_bits = 10u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F32) { E_bits = 8u; P_bits = 23u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F8_E5M2) { E_bits = 5u; P_bits = 2u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) { E_bits = 4u; P_bits = 3u; }

    u32 include_plane_b = call_flags & 1u;
    u32 acc_mode = (call_flags >> 1u) & 1u;
    u32 cfl = opaque_u32_v((static_flags & 3u) | (include_plane_b << 2u));

    const u32* mc_plan_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
    u32 num_b64 = (K + 63u) >> 6u;
    f32 acc = 0.0f;

    for (u32 b = 0u; b < num_b64; ++b) {
        u32 kg = b * 64u + lane;
        f32 wv = 0.0f;
        f32 b_nat = 0.0f;
        u32 is_h64_a = 0u;
        u32 is_h64_b = 0u;
        u32 has_b_nat_u = 0u;

        if (kg < K) {
            if (!cdna_try_decode_mc_swizzled_elem_f32(
                    planes_u32, planes_len, mc_plan_u32, row_m, kg, M, K, native_dtype, wv, is_h64_a)) {
                u32 elem_idx = row_m * K + kg;
                u32 blk64 = elem_idx >> 6u;
                u32 lane64 = elem_idx & 63u;

                const u32* blk_dir_a_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO);
                u32 off_a = (blk_dir_a_u32 != nullptr)
                    ? blk_dir_a_u32[blk64 * 2u + 0u]
                    : (plan_desc_u32[LSI4_V3_DESC_UNI_A_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_A_STRIDE]);
                u32 meta_a = (blk_dir_a_u32 != nullptr)
                    ? blk_dir_a_u32[blk64 * 2u + 1u]
                    : plan_desc_u32[LSI4_V3_DESC_UNI_A_META];
                u32 off_b = 0u;
                u32 meta_b = LSI4_GPU_ENC_ZERO_SENTINEL;
                if ((cfl & 5u) == 5u) {
                    const u32* blk_dir_b_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO);
                    off_b = (blk_dir_b_u32 != nullptr)
                        ? blk_dir_b_u32[blk64 * 2u + 0u]
                        : (plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_B_STRIDE]);
                    meta_b = (blk_dir_b_u32 != nullptr)
                        ? blk_dir_b_u32[blk64 * 2u + 1u]
                        : plan_desc_u32[LSI4_V3_DESC_UNI_B_META];
                }

                u32 enc_a = opaque_u32_v(meta_a & LSI4_GPU_BLK_META_ENC_MASK);
                u32 enc_b = opaque_u32_v(meta_b & LSI4_GPU_BLK_META_ENC_MASK);
                is_h64_a = (meta_a >> 11u) & 1u;
                wv = decode_v3_block64_lane_f32(
                    planes_u32, planes_len, off_a, meta_a, off_b, meta_b, native_dtype, E_bits, P_bits, lane64, include_plane_b);
                if (((cfl & 5u) == 5u) && enc_a != LSI4_GPU_ENC_SPLIT3_BF16
                    && enc_b == LSI4_GPU_ENC_PASSTHROUGH) {
                    b_nat = decode_raw_native_at_v3(planes_u32, planes_len, off_b, lane64, native_dtype);
                    has_b_nat_u = 1u;
                    is_h64_b = (meta_b >> 11u) & 1u;
                }
            }
        }

        if (has_b_nat_u != 0u && (is_h64_b == is_h64_a)) {
            wv += b_nat;
        }

        if (kg < K) {
            if ((cfl & 2u) != 0u) {
                wv = apply_companion_scale_zp_v3(wv, row_m, kg, M, K, plan_desc_u32);
            }
            wv *= tensor_scale_s2;
            f32 xv_nat = load_act_elem_f32(x_u32, col_n * K + kg, x_dtype);
            f32 xv = (is_h64_a != 0u && x_h64_f32 != nullptr) ? x_h64_f32[col_n * K + kg] : xv_nat;
            acc += wv * xv;
            if (has_b_nat_u != 0u && (is_h64_b != is_h64_a)) {
                f32 bv = b_nat;
                if ((cfl & 2u) != 0u) {
                    bv = apply_companion_scale_zp_v3(bv, row_m, kg, M, K, plan_desc_u32);
                }
                bv *= tensor_scale_s2;
                f32 xb = (is_h64_b != 0u && x_h64_f32 != nullptr) ? x_h64_f32[col_n * K + kg] : xv_nat;
                acc += bv * xb;
            }
        }
    }

    if (include_plane_b != 0u && mc_plan_u32 != nullptr
        && ((mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS] & (LSI4_MC_STATIC_HAS_NAT_CSR | LSI4_MC_STATIC_HAS_H64_CSR)) != 0u)) {
        acc = accum_strided_mc_csr_wave_f32<64u>(
            acc, mc_plan_u32, x_u32, x_h64_f32, tensor_scale_s2, row_m, col_n, K, x_dtype, lane);
    }

    #pragma unroll
    for (u32 d = 1u; d <= 32u; d <<= 1u) {
        acc += i32_to_f32(__builtin_amdgcn_ds_bpermute((i32)((lane ^ d) << 2u), f32_to_i32(acc)));
    }

    if (lane == 0u) {
        u32 eff_stride = (M_stride >= row_offset + M) ? M_stride : (row_offset + M);
        u32 out_idx = col_n * eff_stride + row_offset + row_m;
        c_out[out_idx] = (acc_mode != 0u) ? (c_out[out_idx] + acc) : acc;
    }
}

#endif // LSI4_GPU_AMD_CDNA_DYADIC_SWAR_MATRIX_CORE_GEMM_HPP
