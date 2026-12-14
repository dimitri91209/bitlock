// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/gemv/gemv_prequant_vdot.hpp — RDNA 4 (gfx1201, gfx1200, Wave32) Pure-Integer
// Pre-Quantized Decode GEMV Kernels (NVFP4, FP8, INT8, INT4, GPTQ, AWQ) Using 1-Cycle V_DOT
// (v_dot4_i32_iu8, v_dot8_i32_iu4) at N = 1, v_wmma_i32_16x16x16_iu8 at N > 1, and Non-Contracted
// 1-Cycle Hardware IEEE-754 Chunk Reductions.
//
// What this module computes:
//   Eight single-launch 256-thread (8 Wave32s/workgroup) pre-quantized decode GEMV entrypoints
//   preserving the canonical 14-parameter C ABI:
//     1. lsi4_rdna4_fused_gemv_prequant_raw & lsi4_rdna4_fused_gemv_prequant_raw_n1: Raw unswizzled
//        companion-scaled weights (INT8, UINT8, INT4, UINT4, NVFP4 E2M1 + UE4M3, FP8 E4M3) with
//        1-cycle v_dot8_i32_iu4 / v_dot4_i32_iu8 at N = 1, 0x38u 16-column block-scale mask, and
//        b64_seq4_alltree pairwise binary-tree chunk reductions on row/tensor-scaled integer weights.
//     2. lsi4_rdna4_fused_gemv_prequant_int_swiz & lsi4_rdna4_fused_gemv_prequant_int_swiz_n1:
//        Swizzled discrete integer and NVFP4 tiles (subformats 0, 1, 2, 5, 7, 8, 10, 12, 14),
//        featuring an unrolled 1-limb subformat 7 (INT8) fastpath with b64_seq4_alltree pairwise
//        tree chunk reductions.
//     3. lsi4_rdna4_fused_gemv_prequant_fp8_swiz & lsi4_rdna4_fused_gemv_prequant_fp8_swiz_n1:
//        Swizzled FP8 E4M3 tiles (subformats 0, 7, 25) with inline natural Compressed Sparse Row
//        residual accumulation and 256-column chunk StickyAccI64 -> IEEE-754 FP32 reductions.
//     4. lsi4_rdna4_fused_gemv_prequant_gptq_gidx & lsi4_rdna4_fused_gemv_prequant_gptq_gidx_n1:
//        Load-time pre-swizzled GPTQ/AWQ desc_act (.g_idx) tiles with 16-column V_DOT + permlanex16
//        (N = 1) / single 16x16x16 WMMA (N >= 2), 64-column StickyAccI64 -> FP32 rounding, and
//        b64_256_w8_tree 256-column chunk tree reductions plus inline natural Compressed Sparse Row.
//
// Why its math is exact:
//   For BF16/FP16/INT8/NVFP4 activations and pre-quantized weights (<= 15-bit significands), each
//   16-column integer dot product fits losslessly in 32-bit integers via v_dot4_i32_iu8 /
//   v_dot8_i32_iu4 (merged across wave halves via permlanex16) or v_wmma_i32_16x16x16_iu8, and
//   explicit non-contracted v_add_f32 / v_mul_f32 operations preserve the exact sub-block and
//   256-column chunk rounding tree of the input .safetensors reference forward pass (zero FMA
//   contraction drift, zero True16 .l/.h ops, zero division hazards).
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp (compiled into gpu_amd/bin/gfx120{0,1}.hsaco).
//   - Dispatched by engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/{vdot_and_wmma_ops, vop3p_float_unpack,
//     raw_act_loaders, ieee754_chunk_epilogue}.hpp.

#include "../common/ieee754_chunk_epilogue.hpp"

struct __attribute__((aligned(16))) Rdna4FusedGemvPqLds {
    u32 lut_pq[256];                    // [0..1024): 1-KB FP8 E4M3 integer significand lookup table
    u32 chunk_f32[80][16];              // [1024..6144): [0..64) chunk partials + [64..80) cross-batch sums
};
static_assert(sizeof(Rdna4FusedGemvPqLds) <= 8192u, "Pre-quantized GEMV LDS must stay <= 8,192 bytes");

// Unpack 1..2 integer limbs for swizzled discrete integer/NVFP4 (PQ_SUB_MODE == 3) or swizzled FP8 (PQ_SUB_MODE == 4).
template <u32 PQ_SUB_MODE>
static __attribute__((always_inline)) void decode_fused_gemv_pq_subblock_rdna4(
    __attribute__((address_space(3))) const u32* lds_lut,
    u32 eff_sub,
    u32 s_edt,
    CGPtr<u32> va_base_u32,
    CGPtr<u32> aux_base_u32,
    bool nontemp,
    i32x2 cw_pair,
    u32 hi1w_meta,
    u32 g,
    u32 lane,
    i32x2& va0,
    i32x2& va1,
    i32x2& va2
) {
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    va0 = {0, 0}; va1 = {0, 0}; va2 = {0, 0};

    if constexpr (PQ_SUB_MODE == 4u) {
        (void)s_edt; (void)aux_base_u32; (void)id16; (void)half;
        if (eff_sub == 7u) {
            va0 = load_wt_i32x2_rdna4(va_base_u32, g * 64u + lane * 2u, nontemp);
            return;
        }
        u32 nw = load_wt_u32_rdna4(va_base_u32, (g >> 1u) * 64u + lane * 2u + (g & 1u), nontemp);
        u32 cw = ((g & 2u) == 0u) ? (u32)cw_pair[0] : (u32)cw_pair[1];
        u32 b1_lo = 0u, b1_hi = 0u, b0_lo = 0u, b0_hi = 0u;
        #pragma unroll
        for (u32 s_wi = 0u; s_wi < 2u; ++s_wi) {
            u32 wi = __builtin_amdgcn_readfirstlane(s_wi);
            u32 u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            #pragma unroll
            for (u32 s_qb = 0u; s_qb < 4u; ++s_qb) {
                u32 jb = wi * 4u + __builtin_amdgcn_readfirstlane(s_qb);
                u32 sm4 = (nw >> (jb * 4u)) & 0xFu;
                u32 de3 = (((hi1w_meta >> (g * 8u + jb)) & 1u) << 2u) | ((cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u);
                u32 v = lds_lut[(de3 << 4u) | sm4];
                u0 = u1; u1 = u2; u2 = u3; u3 = v;
            }
            u32 p1 = 0u, p0 = 0u;
            pack4_uz16_to_2limbs_perm_rdna4(u0, u1, u2, u3, p1, p0);
            if (wi == 0u) { b1_lo = p1; b0_lo = p0; } else { b1_hi = p1; b0_hi = p0; }
        }
        va0 = {(i32)b1_lo, (i32)b1_hi};
        va1 = {(i32)b0_lo, (i32)b0_hi};
    } else {
        (void)lds_lut; (void)cw_pair; (void)hi1w_meta;
        if (eff_sub == 8u) {
            u32 pk = load_wt_u32_rdna4(va_base_u32, g * 32u + lane, nontemp);
            i32 o0 = 0, o1 = 0;
            #pragma unroll
            for (u32 hi = 0u; hi < 2u; ++hi) {
                i32 d = unpack_nvfp4_n4_to_2e2m1_i8x4((pk >> (hi * 4u)) & 0x0F0F0F0Fu);
                if (hi == 0u) o0 = d; else o1 = d;
            }
            va0 = {o0, o1};
        } else {
            if (eff_sub >= 7u && eff_sub != 14u) {
                va0 = load_wt_i32x2_rdna4(va_base_u32, g * 64u + lane * 2u, nontemp);
                if (eff_sub == 12u) {
                    va1 = load_wt_i32x2_rdna4(va_base_u32, (4u + g) * 64u + lane * 2u, nontemp);
                }
            }
            if (eff_sub == 2u || eff_sub == 14u || eff_sub == 10u) {
                u32 sl_base = (eff_sub == 10u) ? 4u : 0u;
                u32 wn = opaque_u32_v(load_wt_u32_rdna4(va_base_u32, (sl_base + (g >> 1u)) * 64u + (((g & 1u) << 4u) | id16) * 2u + half, nontemp));
                u32 ev4 = wn & 0x0F0F0F0Fu, od4 = (wn >> 4u) & 0x0F0F0F0Fu;
                u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
                u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
                if (eff_sub == 10u) {
                    va1 = {(i32)(u0 << 4u), (i32)(u1 << 4u)};
                } else {
                    va0 = {(i32)(u0 | ((u0 & 0x08080808u) * 0x1Eu)), (i32)(u1 | ((u1 & 0x08080808u) * 0x1Eu))};
                }
            } else if (eff_sub == 1u || eff_sub == 5u) {
                decode_fused_2of4_sparse_va_rdna4<true>(
                    eff_sub, s_edt, va_base_u32, aux_base_u32, nontemp, g, 0u, 0u, va0);
            }
        }
    }
}

// Load-time pre-swizzled GPTQ/AWQ desc_act (.g_idx) pure-integer 256-column chunk GEMV
// using 16-column V_DOT + permlanex16 (N = 1) / single 16x16x16 WMMA (N >= 2), 64-column
// StickyAccI64 -> FP32 rounding, and b64_256_w8_tree pairwise quad + 8-wave tree reduction
// (backed by Rdna4VdotAndFloatTrees.lean::{rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact,
// noncontracted_pairwise_tree_schedule_deterministic_exact}).
template <bool TOK_N1>
static __attribute__((always_inline)) void run_fused_gemv_prequant_gptq_gidx_rdna4(
    __attribute__((address_space(3))) Rdna4FusedGemvPqLds& lds,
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
    u32 tid_init = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid_init >> 5u);
    u32 tok_n = TOK_N1 ? 0u : __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    if ((!TOK_N1 && tok_n >= N) || tile_m * 16u >= M || K == 0u) return;

    u32 v_ep_pack = pack_pq_ep_scalars_rdna4(
        tid_init & 31u, bias_u32, out_u32, ps_sig32, ps_exp_flags,
        __builtin_amdgcn_readfirstlane(dtypes_packed),
        __builtin_amdgcn_readfirstlane(call_flags),
        out_row_stride);

    u32 st_fl0 = mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS];
    bool nontemp = false;
    u32 act_dtype = __builtin_amdgcn_readfirstlane(dtypes_packed & 0xFFu);
    bool direct_exact_i8 = (act_dtype == LSI4_GPU_DTYPE_I8 || act_dtype == LSI4_GPU_DTYPE_NVFP4
        || act_dtype == LSI4_GPU_DTYPE_I4_PACKED || act_dtype == LSI4_GPU_DTYPE_U4_PACKED);
    i32 direct_exp_x8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;
    bool has_csr_0 = ((call_flags & LSI4_MC_CALL_INLINE_CSR) != 0u)
        && ((st_fl0 & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u)
        && (load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO) != nullptr);
    bool has_csr_wg = (__builtin_amdgcn_readfirstlane(has_csr_0 ? 1u : 0u) != 0u);

    u32 n_limbs_max = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    CGPtr<u32> gidx_meta_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_G_IDX_PTR_LO);
    u32 tok_base = TOK_N1 ? 0u : opaque_u32_v(tok_n * K);
    u32 num_b64 = (K + 63u) >> 6u;
    u32 nb256 = (num_b64 + 3u) >> 2u;
    u32 w_acc_f32 = 0u;

    #pragma clang loop unroll(disable)
    for (u32 q = wave_id; q < nb256; q += 8u) {
        u32 blk_beg = q * 4u;
        u32 real_blk_end = ((blk_beg + 4u) < num_b64) ? (blk_beg + 4u) : num_b64;
        u32 b_f32_0 = 0u, b_f32_1 = 0u, b_f32_2 = 0u, b_f32_3 = 0u;

        #pragma clang loop unroll(disable)
        for (u32 blk64 = blk_beg; blk64 < real_blk_end; ++blk64) {
            u32 s24_0 = 0u, s24_1 = 0u;
            i32 exp_0 = 0, exp_1 = 0;
            unpack_pq_act_blk64_rdna4(
                x_nat_raw_u32, tok_base, blk64, K, act_dtype, direct_exact_i8,
                s24_0, exp_0, s24_1, exp_1);
            u32 nz_b64 = direct_exact_i8 ? (s24_0 | s24_1) : ((s24_0 | s24_1) & 0x00FFFFFFu);
            if (__builtin_amdgcn_ballot_w32(nz_b64 != 0u) == 0u) continue;

            u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
            u32 id16 = lane & 15u;
            u32 half = lane >> 4u;
            u32 t_idx = tile_m * num_b64 + blk64;
            i32x2 meta_pair = ((CGPtr<i32x2>)gidx_meta_u32)[t_idx * 16u + id16];
            u32 m_lo = (u32)meta_pair[0];
            u32 m_hi = (u32)meta_pair[1];
            i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
            StickyAccI64 b64_acc = sticky_acc_i64_zero();

            #pragma unroll
            for (u32 s_g = 0u; s_g < 4u; ++s_g) {
                u32 g = __builtin_amdgcn_readfirstlane(s_g);
                u32 cur_s24 = (g < 2u) ? s24_0 : s24_1;
                i32 cur_exp = (g < 2u) ? exp_0 : exp_1;
                if ((g & 1u) != 0u) {
                    cur_s24 = __builtin_amdgcn_permlanex16(cur_s24, cur_s24, 0x76543210u, 0xFEDCBA98u, false, true);
                    cur_exp = (i32)__builtin_amdgcn_permlanex16((u32)cur_exp, (u32)cur_exp, 0x76543210u, 0xFEDCBA98u, false, true);
                }
                u32 nz16 = __builtin_amdgcn_ballot_w32((direct_exact_i8 ? cur_s24 : (cur_s24 & 0x00FFFFFFu)) != 0u) & 0xFFFFu;
                u32 m16 = (g == 0u) ? (m_lo & 0xFFFFu)
                        : ((g == 1u) ? (m_lo >> 16u)
                        : ((g == 2u) ? (m_hi & 0xFFFFu) : (m_hi >> 16u)));
                u32 nz_mask = __builtin_amdgcn_readfirstlane(m16 >> 12u);
                u32 kg16 = blk64 * 64u + g * 16u;
                if (kg16 < K && nz16 != 0u && nz_mask != 0u) {
                    u32 sl_base = (t_idx * 4u + g) * n_limbs_max;
                    u32 eb_enc = m16 & 0xFFFu;
                    #pragma clang loop unroll(disable)
                    for (u32 act_p = 0u; ; ++act_p) {
                        i32x2 act_b2 = {0, 0}, act_b1 = {0, 0}, act_b0 = {0, 0};
                        bool skip_b1 = false, b0_any = false;
                        i32 sx16_e = 0, dummy_sum = 0;
                        u32 wide_rem16 = peel_pq_16lanes_pass_rdna4<false, true>(
                            direct_exact_i8, direct_exp_x8, false, half, cur_s24, cur_exp,
                            act_b2, act_b1, act_b0, skip_b1, b0_any, sx16_e, dummy_sum);
                        i64 row_dot = 0LL;
                        #pragma unroll
                        for (u32 ul = 0u; ul < 4u; ++ul) {
                            if (ul < 2u || ul < n_limbs_max) {
                                if (ul > 0u) row_dot = shl_i64_safe(row_dot, 8u);
                                if ((nz_mask & (1u << ul)) != 0u) {
                                    i32x2 vb = load_wt_i32x2_rdna4(planes_u32, (sl_base + ul) * 64u + lane * 2u, nontemp);
                                    if constexpr (TOK_N1) {
                                        auto vdot_g = [&](bool a_sig, i32x2 va) __attribute__((always_inline)) -> i32 {
                                            i32 d = 0;
                                            if (a_sig) {
                                                if (ul == 0u) {
                                                    d = __builtin_amdgcn_sudot4(true, va[0], true, vb[0], 0, false);
                                                    d = __builtin_amdgcn_sudot4(true, va[1], true, vb[1], d, false);
                                                } else {
                                                    d = __builtin_amdgcn_sudot4(true, va[0], false, vb[0], 0, false);
                                                    d = __builtin_amdgcn_sudot4(true, va[1], false, vb[1], d, false);
                                                }
                                            } else {
                                                if (ul == 0u) {
                                                    d = __builtin_amdgcn_sudot4(false, va[0], true, vb[0], 0, false);
                                                    d = __builtin_amdgcn_sudot4(false, va[1], true, vb[1], d, false);
                                                } else {
                                                    d = __builtin_amdgcn_sudot4(false, va[0], false, vb[0], 0, false);
                                                    d = __builtin_amdgcn_sudot4(false, va[1], false, vb[1], d, false);
                                                }
                                            }
                                            u32 p = __builtin_amdgcn_permlanex16((u32)d, (u32)d, 0x76543210u, 0xFEDCBA98u, false, true);
                                            return d + (i32)p;
                                        };
                                        i32 hi_c = shl_i32_safe(vdot_g(true, act_b2), 8u);
                                        if (!skip_b1) hi_c += vdot_g(false, act_b1);
                                        row_dot += b0_any ? shl_i64_safe((i64)hi_c, 8u) : (i64)hi_c;
                                        if (b0_any) row_dot += (i64)vdot_g(false, act_b0);
                                    } else {
                                        i32x8 c_hi = (ul == 0u)
                                            ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, act_b2, 1, vb, zero_c, 0)
                                            : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, act_b2, 0, vb, zero_c, 0);
                                        i32 hi_c = shl_i32_safe(c_hi[0], 8u);
                                        if (!skip_b1) {
                                            i32x8 c_mid = (ul == 0u)
                                                ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, act_b1, 1, vb, zero_c, 0)
                                                : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, act_b1, 0, vb, zero_c, 0);
                                            hi_c += c_mid[0];
                                        }
                                        row_dot += b0_any ? shl_i64_safe((i64)hi_c, 8u) : (i64)hi_c;
                                        if (b0_any) {
                                            i32x8 c_lo = (ul == 0u)
                                                ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, act_b0, 1, vb, zero_c, 0)
                                                : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, act_b0, 0, vb, zero_c, 0);
                                            row_dot += (i64)c_lo[0];
                                        }
                                    }
                                }
                            }
                        }
                        if (lane < 16u && (tile_m * 16u + lane) < M && eb_enc != 0u && row_dot != 0LL) {
                            i32 re = sx16_e + ((i32)eb_enc - 1024) - (b0_any ? 8 : 0);
                            b64_acc = (b64_acc.acc == 0LL)
                                ? StickyAccI64{row_dot, re}
                                : merge_acc_i64_fused_rdna4(b64_acc, StickyAccI64{row_dot, re});
                        }
                        if (wide_rem16 == 0u || act_p >= 12u) break;
                    }
                }
            }

            if (lane < 16u && (tile_m * 16u + lane) < M && b64_acc.acc != 0LL) {
                u32 p64 = rne_i64_exp2_to_f32_fast_rdna4(b64_acc.acc, b64_acc.exp2);
                u32 b_slot = blk64 - blk_beg;
                if (b_slot == 0u)      b_f32_0 = p64;
                else if (b_slot == 1u) b_f32_1 = p64;
                else if (b_slot == 2u) b_f32_2 = p64;
                else                   b_f32_3 = p64;
            }
        }

        u32 lane_st = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
        if (lane_st < 16u && (tile_m * 16u + lane_st) < M) {
            u32 x0 = b64_256_w8_tree_quad_rdna4(b_f32_0, b_f32_1, b_f32_2, b_f32_3);
            w_acc_f32 = (q == wave_id) ? x0 : ieee_f32_add_rdna4(w_acc_f32, x0);
        }
    }

    u32 lane_c = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
    u32 rm_c = tile_m * 16u + lane_c;
    u32 acc_f32 = b64_256_w8_tree_reduce_rdna4(
        lds.chunk_f32, wave_id, lane_c, lane_c < 16u && rm_c < M, w_acc_f32);
    if (wave_id != 0u) return;

    CGPtr<u32> ep_bi = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
    GPtr<u32> ep_ou = mut_ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ep_pack, 2u), unpack_ep_lane_rdna4(v_ep_pack, 3u));
    u32 ep_dt   = unpack_ep_lane_rdna4(v_ep_pack, 6u);
    u32 ep_fl   = unpack_ep_lane_rdna4(v_ep_pack, 7u);
    u32 ep_rstr = unpack_ep_lane_rdna4(v_ep_pack, 8u);
    u32 out_dtype  = (ep_dt >> 8u) & 0xFFu;
    u32 bias_dtype = (ep_dt >> 16u) & 0xFFu;
    u32 out_odd    = (ep_dt >> 24u) & 1u;
    u32 eff_stride = (ep_rstr >= out_odd + M) ? ep_rstr : (out_odd + M);
    u32 dst_idx    = (TOK_N1 ? 0u : (tok_n * eff_stride)) + out_odd + rm_c;
    bool acc_mode  = (ep_fl & LSI4_MC_CALL_ACCUMULATE) != 0u;

    if (has_csr_wg && lane_c < 16u && rm_c < M) {
        accum_nat_csr_pq_wave0_f32_g_rdna4(
            mc_plan_u32, x_nat_raw_u32, tok_base, act_dtype, direct_exact_i8, direct_exp_x8,
            rm_c, M, K, acc_f32);
    }

    #pragma unroll
    for (u32 s_c = 0u; s_c < 3u; ++s_c) {
        if (lane_c < 16u && rm_c < M) {
            u32 op_fl = 0u, term_f32 = 0u, mul_rhs = 0u;
            if (s_c == 0u) {
                u32 ep_ps_sig = unpack_ep_lane_rdna4(v_ep_pack, 4u);
                u32 ep_ps_ef  = unpack_ep_lane_rdna4(v_ep_pack, 5u);
                u32 ps_f32 = eval_post_scale_f32_bits_pq_rdna4(ep_ps_sig, ep_ps_ef);
                if (ps_f32 != 0x3F800000u) {
                    term_f32 = acc_f32;
                    mul_rhs = ps_f32;
                    op_fl = 1u | 4u;
                }
            } else {
                bool is_bi = (s_c == 1u);
                if (is_bi ? (ep_bi != nullptr && bias_dtype != 0u) : acc_mode) {
                    term_f32 = load_float3_f32_bits_rdna4(
                        is_bi ? ep_bi : (CGPtr<u32>)ep_ou,
                        is_bi ? rm_c : dst_idx,
                        is_bi ? bias_dtype : out_dtype);
                    op_fl = 2u;
                }
            }
            asm volatile("" : "+v"(op_fl), "+v"(term_f32), "+v"(mul_rhs));
            if ((op_fl & 1u) != 0u) term_f32 = ieee_f32_mul_rdna4(term_f32, mul_rhs);
            if ((op_fl & 4u) != 0u) acc_f32 = term_f32;
            if ((op_fl & 2u) != 0u) acc_f32 = ieee_f32_add_rdna4(acc_f32, term_f32);
        }
    }

    if (lane_c < 16u) {
        u32 enc = encode_f32_bits_to_out_rdna4(acc_f32, out_dtype);
        store_out_row16_dpp_g_rdna4(ep_ou, dst_idx, enc, out_dtype, out_odd, acc_mode, lane_c, rm_c, M);
    }
}

// Companion-scaled / discrete pre-quantized path for raw unswizzled weights (IS_RAW, including NVFP4)
// and swizzled FP8 E4M3 weights (IS_FP8_SWIZ).
template <bool IS_RAW, bool IS_FP8_SWIZ, bool TOK_N1>
static __attribute__((always_inline)) void run_fused_gemv_prequant_raw_or_fp8_rdna4(
    __attribute__((address_space(3))) Rdna4FusedGemvPqLds& lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> master_lut_arg,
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
    u32 tid_init = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid_init >> 5u);
    u32 tok_n = TOK_N1 ? 0u : __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    if ((!TOK_N1 && tok_n >= N) || tile_m * 16u >= M || K == 0u) return;

    u32 v_ep_pack = pack_pq_ep_scalars_rdna4(
        tid_init & 31u, bias_u32, out_u32, ps_sig32, ps_exp_flags,
        __builtin_amdgcn_readfirstlane(dtypes_packed),
        __builtin_amdgcn_readfirstlane(call_flags),
        out_row_stride);

    u32 st_fl0 = mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS];
    u32 comp_c0_init = mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG];
    u32 nat_dt0 = mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE] & 0xFFu;
    u32 act_dt0 = dtypes_packed & 0xFFu;
    bool nt0 = false;
    bool hc0 = ((st_fl0 & LSI4_MC_STATIC_HAS_COMPANION) != 0u);
    bool pr0 = hc0 && (((comp_c0_init >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW) && (((comp_c0_init >> 8u) & 0xFFu) == 0u);
    bool s64_0 = hc0 && !pr0;
    bool g16_0 = ((st_fl0 & LSI4_MC_STATIC_GIDX_PER_G16) != 0u);
    bool gkm_0 = ((st_fl0 & LSI4_MC_STATIC_GPTQ_K_MAJOR) != 0u);
    bool dei8_0 = (act_dt0 == LSI4_GPU_DTYPE_I8 || act_dt0 == LSI4_GPU_DTYPE_NVFP4
        || act_dt0 == LSI4_GPU_DTYPE_I4_PACKED || act_dt0 == LSI4_GPU_DTYPE_U4_PACKED);
    bool hcsr_0 = IS_FP8_SWIZ && ((call_flags & LSI4_MC_CALL_INLINE_CSR) != 0u) && ((st_fl0 & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u)
               && (load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO) != nullptr);
    bool hzp_0 = (!IS_FP8_SWIZ) && s64_0 && (((comp_c0_init >> 8u) & 0xFFu) != 0u)
               && (load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_QZEROS_PTR_LO) != nullptr);
    u32 s_pq_cfg = __builtin_amdgcn_readfirstlane(
        (nt0 ? 1u : 0u) | (pr0 ? 2u : 0u) | (s64_0 ? 4u : 0u) | (g16_0 ? 8u : 0u)
        | (gkm_0 ? 16u : 0u) | (dei8_0 ? 32u : 0u) | (hcsr_0 ? 64u : 0u) | (hzp_0 ? 128u : 0u)
        | (act_dt0 << 8u) | (nat_dt0 << 16u));
    asm volatile("" : "+s"(s_pq_cfg));

    if constexpr (IS_RAW) {
        if (((s_pq_cfg >> 16u) & 0xFFu) == LSI4_GPU_DTYPE_F8_E4M3) {
            CGPtr<u32> master_lut = (master_lut_arg != nullptr)
                ? master_lut_arg
                : load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_MASTER_LUT_PTR_LO);
            if (master_lut != nullptr) {
                stage_lut_1burst_rdna4<64u>(lds.lut_pq, master_lut, LSI4_LUT_OFF_FP8_RAW_I32, tid_init);
            }
        }
    } else if constexpr (IS_FP8_SWIZ) {
        u32 nb0 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
        u32 hdr_subfmt_mask = 0u;
        #pragma clang loop unroll(disable)
        for (u32 b = 0u; b < nb0; ++b) {
            u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_HEADER_WORDS + b * LSI4_MC_BUCKET_WORDS + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
            hdr_subfmt_mask |= (1u << (cfg4 & 31u));
        }
        if ((hdr_subfmt_mask & (1u << 25u)) != 0u) {
            CGPtr<u32> master_lut = (master_lut_arg != nullptr)
                ? master_lut_arg
                : load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_MASTER_LUT_PTR_LO);
            if (master_lut != nullptr) {
                stage_lut_1burst_rdna4<32u>(lds.lut_pq, master_lut, LSI4_LUT_OFF_FP8_DELTA_EXP3_I32, tid_init);
            }
        }
    }

    u32 rm_div_bn_col = 0u;
    {
        u32 lane_i = tid_init & 31u;
        u32 rm_i = tile_m * 16u + lane_i;
        if (((comp_c0_init >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_BLOCK2D_INV && lane_i < 16u && rm_i < M) {
            u32 gs_pk = mc_plan_u32[LSI4_MC_WORD_GROUP_SIZE_PACKED];
            u32 gs0 = ((gs_pk & 0xFFFFu) == 0u) ? 16u : (gs_pk & 0xFFFFu);
            u32 bn0 = ((gs_pk >> 16u) == 0u) ? gs0 : (gs_pk >> 16u);
            rm_div_bn_col = udiv32_compact_rdna4(rm_i, bn0) * mc_plan_u32[LSI4_MC_WORD_SCALE_COLS];
        }
    }

    u32 tok_base = TOK_N1 ? 0u : opaque_u32_v(tok_n * K);
    u32 num_b64 = (K + 63u) >> 6u;
    u32 chunk_sh_init = ((num_b64 & 3u) == 0u) ? 2u : (((num_b64 & 1u) == 0u) ? 1u : 0u);
    u32 chunk_b64_init = 1u << chunk_sh_init;
    u32 n_chunks_init = __builtin_amdgcn_readfirstlane((num_b64 + chunk_b64_init - 1u) >> chunk_sh_init);
    writelane_imm_pq_rdna4<9u>(v_ep_pack, n_chunks_init);
    writelane_imm_pq_rdna4<10u>(v_ep_pack, chunk_sh_init);

    u32 v_c_base = opaque_u32_v(0u);
    #pragma clang loop unroll(disable)
    while (true) {
        u32 c_base_top = __builtin_amdgcn_readfirstlane(v_c_base);
        if (c_base_top >= unpack_ep_lane_rdna4(v_ep_pack, 9u)) break;

        u32 v_pq_ph = opaque_u32_v(0u);
        #pragma clang loop unroll(disable)
        while (true) {
            u32 ph_u = __builtin_amdgcn_readfirstlane(v_pq_ph);
            if (ph_u >= 2u) break;
            u32 v_coff = opaque_u32_v((ph_u == 0u) ? wave_id : 0u);

            #pragma clang loop unroll(disable)
            while (true) {
                u32 s_coff = __builtin_amdgcn_readfirstlane(v_coff);
                u32 c_base = __builtin_amdgcn_readfirstlane(v_c_base);
                u32 n_ch_cur = unpack_ep_lane_rdna4(v_ep_pack, 9u);
                u32 batch_chunks_cur = ((n_ch_cur - c_base) < 64u) ? (n_ch_cur - c_base) : 64u;
                u32 coff_end = (ph_u == 0u) ? batch_chunks_cur : 1u;
                if (s_coff >= coff_end) break;

                bool pq_sub64 = (s_pq_cfg & 4u) != 0u;
                u32 pq_nat_dt = (s_pq_cfg >> 16u) & 0xFFu;
                bool use_ks256_sticky = !pq_sub64 && (IS_FP8_SWIZ || pq_nat_dt == LSI4_GPU_DTYPE_F8_E4M3);
                bool use_ks64_sticky = (!IS_FP8_SWIZ) && !pq_sub64 && !use_ks256_sticky;

                u32 c = c_base + s_coff;
                u32 ch_sh_cur = unpack_ep_lane_rdna4(v_ep_pack, 10u);
                u32 ch_b64_cur = 1u << ch_sh_cur;
                u32 blk_beg = (ph_u == 0u) ? (c << ch_sh_cur) : 0u;
                u32 real_blk_end = (ph_u == 0u)
                    ? (((blk_beg + ch_b64_cur) < num_b64) ? (blk_beg + ch_b64_cur) : num_b64) : 1u;
                u32 b64_csr_end = real_blk_end + ((IS_FP8_SWIZ && ph_u == 0u && (s_pq_cfg & 64u) != 0u) ? 1u : 0u);
                u32 b64_lim = b64_csr_end + ((ph_u == 0u && use_ks256_sticky) ? 1u : 0u);
                u32 lane_i0 = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                u32 my_chunk_f32 = 0u;
                StickyAccI64 sticky_acc = sticky_acc_i64_zero();
                if (ph_u == 1u && lane_i0 < 16u && (tile_m * 16u + lane_i0) < M) {
                    my_chunk_f32 = lds.chunk_f32[(use_ks64_sticky || c_base == 0u) ? 0u : 64u][lane_i0];
                }

                #pragma clang loop unroll(disable)
                for (u32 s_b64 = blk_beg; s_b64 < b64_lim; ++s_b64) {
                    u32 blk64 = s_b64;
                    bool is_hot_b64 = (ph_u == 0u) && (s_b64 < real_blk_end);
                    bool is_csr_b64 = IS_FP8_SWIZ && (ph_u == 0u) && !is_hot_b64 && (s_b64 < b64_csr_end);
                    bool is_ks256_flush = (ph_u == 0u) && (s_b64 >= b64_csr_end);
                    bool nontemp = (s_pq_cfg & 1u) != 0u;
                    bool sub64_c_wg = (s_pq_cfg & 4u) != 0u;
                    bool g_idx_per_g16_wg = (s_pq_cfg & 8u) != 0u;
                    bool gptq_k_major_wg = (s_pq_cfg & 16u) != 0u;
                    bool direct_exact_i8 = (s_pq_cfg & 32u) != 0u;
                    u32 act_dtype = (s_pq_cfg >> 8u) & 0xFFu;
                    u32 native_dtype = (s_pq_cfg >> 16u) & 0xFFu;
                    i32 direct_exp_x8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;
                    (void)sub64_c_wg; (void)g_idx_per_g16_wg; (void)gptq_k_major_wg;
                    (void)is_csr_b64; (void)is_ks256_flush;

                    u32 comp_gs_t = 16u, comp_gs_sh_t = 4u;
                    bool comp_gs_pow2_t = true;
                    if (sub64_c_wg && ph_u == 0u) {
                        u32 comp_gs_raw_t = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_GROUP_SIZE_PACKED] & 0xFFFFu);
                        comp_gs_t = (comp_gs_raw_t == 0u) ? 16u : comp_gs_raw_t;
                        comp_gs_pow2_t = (comp_gs_t & (comp_gs_t - 1u)) == 0u;
                        comp_gs_sh_t = comp_gs_pow2_t ? opaque_u32_v((u32)__builtin_ctz(comp_gs_t)) : 0u;
                    }
                    (void)comp_gs_t; (void)comp_gs_pow2_t; (void)comp_gs_sh_t;

                    u32 s_bkt_pk = 0x01000000u | (native_dtype << 16u);
                    u32 va_w_off = 0u, sc_w_off = 0u, aux_w_off = 0u;
                    i32x2 blk_cw_pair = {0, 0};
                    u32 blk_hi1w = 0u;
                    u32 b2_w4 = 0u, b1_w4 = 0u, b0_w4 = 0u, s_act_fl = 0u;
                    i32 sx_l = 0, sum_l = 0;
                    u32 div_q_cur = 0u, div_r_cur = 0u;
                    CGPtr<u32> csr_ck = nullptr;
                    CGPtr<u32> csr_cv = nullptr;
                    u32 csr_beg = 0u, csr_ce = 0u, csr_tmp = 0u;
                    if (is_hot_b64 && use_ks64_sticky) {
                        sticky_acc = sticky_acc_i64_zero();
                    }
                    u32 g_beg = 0u, g_end = (is_hot_b64 && use_ks64_sticky) ? 5u : 4u;

                    if (is_hot_b64) {
                        if constexpr (!IS_RAW) {
                            CGPtr<u32> tile_dir_u32_wg = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                            u32 tile_id = tile_m * num_b64 + blk64;
                            u32 t_idx = tile_id, bucket_idx = 0u;
                            if (tile_dir_u32_wg != nullptr) {
                                t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32_wg[tile_id * 2u + 0u]);
                                u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32_wg[tile_id * 2u + 1u]);
                                bucket_idx = bmeta & 0xFFu;
                                if (((bmeta >> 8u) & 0xFFu) == LSI4_GPU_TILE_SUBFMT_ZERO) continue;
                            }
                            if (bucket_idx >= mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]) continue;
                            u32 s_bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
                            u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                            u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                            u32 e_sub = cfg4 & 0xFFu;
                            u32 scf_0 = (cfg4 >> 8u) & 0xFFu;
                            u32 edt_0 = cfg5 & 0xFFu;
                            u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                            u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                            u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                            u32 sc_stride = (scf_0 == 5u) ? 16u : ((scf_0 == 4u) ? 128u : 0u);
                            va_w_off = opaque_u32_v((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
                            sc_w_off = opaque_u32_v((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
                            aux_w_off = opaque_u32_v((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u);
                            u32 nl_0 = (e_sub == 25u) ? 2u : 1u;
                            s_bkt_pk = __builtin_amdgcn_readfirstlane(e_sub | (scf_0 << 8u) | (edt_0 << 16u) | (nl_0 << 24u));
                            u32 lane_p = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                            preload_fused_gemv_blk64_meta_rdna4<4u>(
                                s_bkt_pk & 0xFFu, ptr_add_g_u32_masked(planes_u32, va_w_off), ptr_add_g_u32_masked(planes_u32, aux_w_off), nontemp, lane_p,
                                blk_cw_pair, blk_hi1w);
                        }
                        s_bkt_pk = __builtin_amdgcn_readfirstlane(s_bkt_pk);
                        asm volatile("" : "+s"(s_bkt_pk));

                        bool need_zp_sum = (!IS_FP8_SWIZ) && (native_dtype != LSI4_GPU_DTYPE_NVFP4)
                            && (((s_pq_cfg & 128u) != 0u) || native_dtype == LSI4_GPU_DTYPE_U4_PACKED);
                        slice_act_inline_k16_per_g_rdna4<true, (!IS_FP8_SWIZ)>(
                            x_nat_raw_u32, tok_base, blk64, K, act_dtype, direct_exact_i8, direct_exp_x8,
                            b2_w4, b1_w4, b0_w4, sx_l, sum_l, s_act_fl, need_zp_sum);
                        if ((s_act_fl >> 5u) == 0xFu) continue;

                        if (!comp_gs_pow2_t && sub64_c_wg) {
                            u32 k64 = blk64 * 64u;
                            div_q_cur = udiv32_compact_rdna4(k64, comp_gs_t);
                            div_r_cur = k64 - div_q_cur * comp_gs_t;
                        }
                    } else if (is_csr_b64) {
                        if constexpr (IS_FP8_SWIZ) {
                            u32 lane_csr = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                            u32 rm_csr = tile_m * 16u + lane_csr;
                            u32 ck0 = blk_beg * 64u, ck1 = real_blk_end * 64u;
                            CGPtr<u32> csr_ro = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO);
                            csr_ck = (csr_ro != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO) : nullptr;
                            csr_cv = (csr_ck != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO) : nullptr;
                            u32 my_cnt = 0u;
                            if (csr_cv != nullptr && lane_csr < 16u && rm_csr < M) {
                                csr_beg = csr_ro[rm_csr];
                                csr_ce = csr_beg;
                                u32 ce0 = csr_ro[rm_csr + 1u];
                                #pragma clang loop unroll(disable)
                                for (u32 it = csr_beg; it < ce0; ++it) {
                                    u32 ck_v = csr_ck[it];
                                    if (ck_v >= ck1) break;
                                    if (ck_v < ck0) ++csr_beg;
                                    ++csr_ce;
                                }
                                my_cnt = csr_ce - csr_beg;
                            }
                            my_cnt = wave32_max16_u32_zero_ds_rdna4(my_cnt);
                            g_end = __builtin_amdgcn_readfirstlane(my_cnt) * 2u;
                        }
                    } else if (is_ks256_flush) {
                        g_beg = 0u;
                        g_end = 1u;
                    } else {
                        // When ks64_ep is active, Wave 0 already reduced all chunks via the
                        // pairwise binary tree into lds.chunk_f32[0], so skip the linear chunk loop
                        // and run only the 5 epilogue sub-steps (row scale, post-scale, bias, accumulate, store).
                        u32 cb_ep = __builtin_amdgcn_readfirstlane(v_c_base);
                        u32 nc_ep = unpack_ep_lane_rdna4(v_ep_pack, 9u);
                        u32 bc_ep = ((nc_ep - cb_ep) < 64u) ? (nc_ep - cb_ep) : 64u;
                        bool last_ep = (cb_ep + 64u >= nc_ep);
                        bool ks64_ep = (!IS_FP8_SWIZ) && ((s_pq_cfg & 4u) == 0u)
                            && (((s_pq_cfg >> 16u) & 0xFFu) != LSI4_GPU_DTYPE_F8_E4M3);
                        g_beg = __builtin_amdgcn_readfirstlane(ks64_ep ? bc_ep : ((cb_ep == 0u) ? 1u : 0u));
                        g_end = __builtin_amdgcn_readfirstlane(last_ep ? (bc_ep + 5u) : bc_ep);
                    }
                    (void)div_q_cur; (void)div_r_cur; (void)csr_ck; (void)csr_cv; (void)csr_beg; (void)csr_ce; (void)csr_tmp;

                    u32 eff_sub = s_bkt_pk & 0xFFu;
                    u32 s_scf = (s_bkt_pk >> 8u) & 0xFFu;
                    u32 s_edt = (s_bkt_pk >> 16u) & 0xFFu;
                    u32 n_limbs = s_bkt_pk >> 24u;
                    bool skip_b1 = (s_act_fl & 1u) != 0u;
                    (void)eff_sub; (void)s_scf; (void)s_edt; (void)n_limbs;

                    #pragma clang loop unroll(disable)
                    for (u32 s_g = g_beg; s_g < g_end; ++s_g) {
                        u32 op_fl = 0u, term_f32 = 0u, mul_rhs = 0u, m_idx = 0u, m_dt = 0u;
                        CGPtr<u32> m_ptr = nullptr;
                        i64 conv_d = 0LL, merge_d = 0LL;
                        i32 conv_e = 0, merge_e = 0;
                        bool do_conv_f32 = false;

                        if (is_hot_b64) {
                            u32 g = __builtin_amdgcn_readfirstlane(s_g);
                            if ((!IS_FP8_SWIZ) && g == 4u) {
                                u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                                if (lane < 16u && (tile_m * 16u + lane) < M && sticky_acc.acc != 0LL) {
                                    conv_d = sticky_acc.acc;
                                    conv_e = sticky_acc.exp2;
                                    do_conv_f32 = true;
                                    op_fl = 2u;
                                }
                            } else {
                                u32 kg16 = blk64 * 64u + g * 16u;
                                u32 s_kg_div_gs_g = comp_gs_pow2_t ? (kg16 >> comp_gs_sh_t) : div_q_cur;
                                if (!comp_gs_pow2_t && sub64_c_wg) {
                                    div_r_cur += 16u;
                                    while (div_r_cur >= comp_gs_t) { div_r_cur -= comp_gs_t; ++div_q_cur; }
                                }

                                if (kg16 < K && (((s_act_fl >> (5u + g)) & 1u) == 0u)) {
                                    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                                    u32 id16 = lane & 15u;
                                    u32 half = lane >> 4u;
                                    bool b0_any = (((s_act_fl >> (1u + g)) & 1u) != 0u);
                                    i32x2 act_b2 = gather_act_va_k16_rdna4(lane, g, b2_w4);
                                    i32x2 act_b1 = skip_b1 ? (i32x2){0, 0} : gather_act_va_k16_rdna4(lane, g, b1_w4);
                                    i32x2 act_b0 = b0_any  ? gather_act_va_k16_rdna4(lane, g, b0_w4) : (i32x2){0, 0};

                                    i32 sx16_e = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_ds_bpermute((i32)(g << 2u), sx_l));
                                    i64 row_dot = 0LL;
                                    u32 row_rem = 0u;
                                    i32x2 va0 = {0, 0}, va1 = {0, 0}, va2 = {0, 0};
                                    u32 sign_w0 = 1u;
                                    u32 n_l_cur = n_limbs;

                                    bool used_vdot8 = false;
                                    if constexpr (IS_RAW && TOK_N1) {
                                        if (direct_exact_i8
                                            && (act_dtype == LSI4_GPU_DTYPE_I4_PACKED || act_dtype == LSI4_GPU_DTYPE_U4_PACKED)
                                            && (native_dtype == LSI4_GPU_DTYPE_I4_PACKED || native_dtype == LSI4_GPU_DTYPE_U4_PACKED)
                                            && !gptq_k_major_wg) {
                                            used_vdot8 = true;
                                            u32 r_ld8 = opaque_u32_v(tile_m * 16u + id16);
                                            bool u4_uns8 = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && !sub64_c_wg);
                                            bool a_sig8 = (act_dtype == LSI4_GPU_DTYPE_I4_PACKED);
                                            u32 pk_w8 = (r_ld8 < M)
                                                ? load_wt_u32_rdna4(planes_u32, r_ld8 * (K >> 3u) + (blk64 * 4u + g) * 2u + half, nontemp)
                                                : 0u;
                                            if (r_ld8 < M && native_dtype == LSI4_GPU_DTYPE_U4_PACKED && sub64_c_wg) {
                                                pk_w8 ^= 0x88888888u;
                                            }
                                            u32 a_ev8 = __builtin_amdgcn_perm((u32)act_b2[1], (u32)act_b2[0], 0x06040200u) & 0x0F0F0F0Fu;
                                            u32 a_od8 = __builtin_amdgcn_perm((u32)act_b2[1], (u32)act_b2[0], 0x07050301u) & 0x0F0F0F0Fu;
                                            u32 pk_a8 = a_ev8 | (a_od8 << 4u);
                                            i32 d8 = 0;
                                            if (a_sig8) {
                                                d8 = u4_uns8
                                                    ? __builtin_amdgcn_sudot8(true, (i32)pk_a8, false, (i32)pk_w8, 0, false)
                                                    : __builtin_amdgcn_sudot8(true, (i32)pk_a8, true, (i32)pk_w8, 0, false);
                                            } else {
                                                d8 = u4_uns8
                                                    ? __builtin_amdgcn_sudot8(false, (i32)pk_a8, false, (i32)pk_w8, 0, false)
                                                    : __builtin_amdgcn_sudot8(false, (i32)pk_a8, true, (i32)pk_w8, 0, false);
                                            }
                                            u32 p8 = __builtin_amdgcn_permlanex16((u32)d8, (u32)d8, 0x76543210u, 0xFEDCBA98u, false, true);
                                            row_dot = (i64)shl_i32_safe(d8 + (i32)p8, 8u);
                                        }
                                    }

                                    if (!used_vdot8) {
                                        if constexpr (IS_RAW) {
                                            u32 r_ld = opaque_u32_v(tile_m * 16u + id16);
                                            bool u4_unsigned = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && !sub64_c_wg);
                                            sign_w0 = (native_dtype == LSI4_GPU_DTYPE_U8 || u4_unsigned) ? 0u : 1u;
                                            n_l_cur = (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? 3u : 1u;
                                            if (r_ld < M) {
                                                if (native_dtype == LSI4_GPU_DTYPE_NVFP4) {
                                                    u32 pk8 = load_wt_u32_rdna4(planes_u32, r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + half, nontemp);
                                                    u32 ev4 = pk8 & 0x0F0F0F0Fu, od4 = (pk8 >> 4u) & 0x0F0F0F0Fu;
                                                    va0[0] = unpack_nvfp4_n4_to_2e2m1_i8x4(__builtin_amdgcn_perm(od4, ev4, 0x05010400u));
                                                    va0[1] = unpack_nvfp4_n4_to_2e2m1_i8x4(__builtin_amdgcn_perm(od4, ev4, 0x07030602u));
                                                } else if (native_dtype == LSI4_GPU_DTYPE_I8 || native_dtype == LSI4_GPU_DTYPE_U8) {
                                                    va0 = load_wt_i32x2_rdna4(planes_u32, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + half * 2u, nontemp);
                                                } else if (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) {
                                                    u32 foff = r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + half * 2u;
                                                    u32 b2_0 = 0u, b1_0 = 0u, b0_0 = 0u, b2_1 = 0u, b1_1 = 0u, b0_1 = 0u;
                                                    #pragma unroll
                                                    for (u32 s_wi = 0u; s_wi < 2u; ++s_wi) {
                                                        u32 wi = __builtin_amdgcn_readfirstlane(s_wi);
                                                        u32 pk = load_wt_u32_rdna4(planes_u32, foff + wi, nontemp);
                                                        u32 z0 = lds.lut_pq[pk & 0xFFu];
                                                        u32 z1 = lds.lut_pq[(pk >> 8u) & 0xFFu];
                                                        u32 z2 = lds.lut_pq[(pk >> 16u) & 0xFFu];
                                                        u32 z3 = lds.lut_pq[pk >> 24u];
                                                        u32 p2 = 0u, p1 = 0u, p0 = 0u;
                                                        pack4_uz24_to_3limbs_perm_rdna4(z0, z1, z2, z3, p2, p1, p0);
                                                        if (wi == 0u) { b2_0 = p2; b1_0 = p1; b0_0 = p0; }
                                                        else          { b2_1 = p2; b1_1 = p1; b0_1 = p0; }
                                                    }
                                                    va0 = {(i32)b2_0, (i32)b2_1};
                                                    va1 = {(i32)b1_0, (i32)b1_1};
                                                    va2 = {(i32)b0_0, (i32)b0_1};
                                                } else {
                                                    u32 w_off = gptq_k_major_wg
                                                        ? (((blk64 * 4u + g) * 2u + half) * M + r_ld)
                                                        : (r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + half);
                                                    u32 wn = opaque_u32_v(load_wt_u32_rdna4(planes_u32, w_off, nontemp));
                                                    u32 ev4 = wn & 0x0F0F0F0Fu, od4 = (wn >> 4u) & 0x0F0F0F0Fu;
                                                    u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
                                                    u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
                                                    if (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && sub64_c_wg) {
                                                        u0 ^= 0x08080808u;
                                                        u1 ^= 0x08080808u;
                                                    }
                                                    if (!u4_unsigned) {
                                                        u0 |= (u0 & 0x08080808u) * 0x1Eu;
                                                        u1 |= (u1 & 0x08080808u) * 0x1Eu;
                                                    }
                                                    va0 = {(i32)u0, (i32)u1};
                                                }
                                            }
                                        } else {
                                            decode_fused_gemv_pq_subblock_rdna4<4u>(
                                                lds.lut_pq, eff_sub, s_edt, ptr_add_g_u32_masked(planes_u32, va_w_off), ptr_add_g_u32_masked(planes_u32, aux_w_off), nontemp,
                                                blk_cw_pair, blk_hi1w, g, lane, va0, va1, va2);
                                        }

                                        #pragma clang loop unroll(disable)
                                        for (u32 s_ul = 0u; s_ul < n_l_cur; ++s_ul) {
                                            u32 ul = __builtin_amdgcn_readfirstlane(s_ul);
                                            bool sw_cur = (ul == 0u) && (!IS_RAW || __builtin_amdgcn_readfirstlane(sign_w0) != 0u);
                                            exec_wmma_or_vdot_16x16_limb_rdna4<TOK_N1>(sw_cur, ul > 0u, va0, act_b2, act_b1, act_b0, skip_b1, b0_any, row_dot, row_rem);
                                            va0 = va1;
                                            va1 = va2;
                                        }
                                    }

                                    i32 sum_q_g = IS_FP8_SWIZ
                                        ? 0 : __builtin_amdgcn_readfirstlane(__builtin_amdgcn_ds_bpermute((i32)(g << 2u), sum_l));

                                    u32 rm = tile_m * 16u + lane;
                                    if (lane < 16u && rm < M) {
                                        i32 base_shift = 0;
                                        if constexpr (IS_RAW) {
                                            base_shift = (native_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : ((native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? -9 : 0);
                                        }
                                        i64 d_val = b0_any ? (shl_i64_safe(row_dot, 8u) + (i64)row_rem) : row_dot;
                                        i32 row_d_exp = sx16_e + base_shift - (b0_any ? 8 : 0);
                                        if constexpr (!IS_RAW) {
                                            if (s_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
                                                CGPtr<u32> sc_base_u32 = ptr_add_g_u32_masked(planes_u32, sc_w_off);
                                                u32 e_top = (sc_base_u32[lane >> 2u] >> ((lane & 3u) << 3u)) & 0xFFu;
                                                if (e_top == 0u) d_val = 0LL;
                                                else row_d_exp += (i32)e_top - ((eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) ? 17 : 141);
                                            }
                                        }

                                        u32 g_col = s_kg_div_gs_g;
                                        u32 comp_c0_l = sub64_c_wg ? opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]) : 0u;
                                        u32 comp_s_mode_l = opaque_u32_v((comp_c0_l >> 16u) & 0xFFu);
                                        u32 sc_cols_l = (!IS_FP8_SWIZ && sub64_c_wg) ? opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_SCALE_COLS]) : 0u;
                                        if constexpr (!IS_FP8_SWIZ) {
                                            if (sub64_c_wg) {
                                                CGPtr<u32> comp_gi_ptr_l = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_G_IDX_PTR_LO);
                                                if (comp_gi_ptr_l != nullptr) {
                                                    g_col = comp_gi_ptr_l[g_idx_per_g16_wg ? (kg16 >> 4u) : kg16];
                                                }
                                            }
                                            bool has_comp_zp = ((s_pq_cfg & 128u) != 0u);
                                            bool u4_shifted_m8 = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED) && sub64_c_wg;
                                            if (sum_q_g != 0 && native_dtype != LSI4_GPU_DTYPE_NVFP4 && (has_comp_zp || u4_shifted_m8)) {
                                                i32 izp = 0;
                                                if (has_comp_zp) {
                                                    CGPtr<u32> comp_qz_ptr_l = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_QZEROS_PTR_LO);
                                                    bool comp_gptq_p1_l = ((comp_c0_l >> 24u) & 1u) != 0u;
                                                    bool is_km_zp = (comp_s_mode_l == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) || comp_gptq_p1_l;
                                                    u32 z_idx = is_km_zp
                                                        ? (g_col * ((M + 7u) & ~7u) + rm)
                                                        : ((comp_s_mode_l == LSI4_GPU_COMP_SCALE_PER_ROW || (comp_s_mode_l == LSI4_GPU_COMP_SCALE_NONE && sc_cols_l <= 1u))
                                                            ? rm : (rm * sc_cols_l + g_col));
                                                    u32 z_dt = is_km_zp ? LSI4_GPU_DTYPE_U4_PACKED : ((comp_c0_l >> 8u) & 0xFFu);
                                                    izp = load_qzero_i32_g_rdna4(comp_qz_ptr_l, z_idx, z_dt) + (comp_gptq_p1_l ? 1 : 0);
                                                }
                                                if (u4_shifted_m8) izp -= 8;
                                                if (izp != 0) {
                                                    i32 uq_exp = sx16_e + (direct_exact_i8 ? 8 : -8);
                                                    i64 z_val = -(i64)izp * (i64)sum_q_g;
                                                    i32 te = (row_d_exp < uq_exp) ? row_d_exp : uq_exp;
                                                    d_val = shl_i64_safe(d_val, (u32)(row_d_exp - te)) + shl_i64_safe(z_val, (u32)(uq_exp - te));
                                                    row_d_exp = te;
                                                }
                                            }
                                        } else {
                                            (void)sum_q_g; (void)g_col; (void)sc_cols_l;
                                        }

                                        if (sub64_c_wg) {
                                            conv_d = d_val;
                                            conv_e = row_d_exp;
                                            do_conv_f32 = true;
                                            op_fl = 2u;
                                            CGPtr<u32> comp_sc_ptr_l = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO);
                                            if (comp_sc_ptr_l != nullptr && comp_s_mode_l != LSI4_GPU_COMP_SCALE_NONE) {
                                                u32 num_b16_l = opaque_u32_v((K + 15u) >> 4u);
                                                bool is_blk16_s = ((0x38u >> (comp_s_mode_l & 31u)) & 1u) != 0u;
                                                u32 li = 0u;
                                                if constexpr (IS_FP8_SWIZ) {
                                                    li = (comp_s_mode_l == LSI4_GPU_COMP_SCALE_BLOCK2D_INV)
                                                        ? (rm_div_bn_col + s_kg_div_gs_g)
                                                        : (is_blk16_s ? (rm * num_b16_l + (kg16 >> 4u)) : 0u);
                                                } else {
                                                    li = (comp_s_mode_l == LSI4_GPU_COMP_SCALE_PER_ROW) ? rm
                                                        : (is_blk16_s ? (rm * num_b16_l + (kg16 >> 4u))
                                                        : ((comp_s_mode_l == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) ? (rm_div_bn_col + s_kg_div_gs_g)
                                                        : ((comp_s_mode_l == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) ? (rm * sc_cols_l + g_col)
                                                        : ((comp_s_mode_l == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) ? (g_col * M + rm) : 0u))));
                                                }
                                                m_ptr = comp_sc_ptr_l;
                                                m_idx = li;
                                                m_dt = comp_c0_l & 0xFFu;
                                                op_fl |= 1u;
                                            }
                                        } else {
                                            merge_d = d_val;
                                            merge_e = row_d_exp;
                                        }
                                    }
                                }
                            }
                        } else if (is_csr_b64) {
                            if constexpr (IS_FP8_SWIZ) {
                                u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                                u32 rm = tile_m * 16u + lane;
                                u32 it = csr_beg + (s_g >> 1u);
                                if (lane < 16u && rm < M && it < csr_ce) {
                                    u32 col_t = csr_ck[it];
                                    if (col_t < K) {
                                        if ((s_g & 1u) == 0u) {
                                            term_f32 = csr_cv[it];
                                            CGPtr<u32> csr_sc_p = sub64_c_wg ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO) : nullptr;
                                            u32 csr_c0 = sub64_c_wg ? opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]) : 0u;
                                            u32 csr_sm = opaque_u32_v((csr_c0 >> 16u) & 0xFFu);
                                            if (sub64_c_wg && csr_sc_p != nullptr && csr_sm != LSI4_GPU_COMP_SCALE_NONE) {
                                                m_ptr = csr_sc_p;
                                                m_dt = csr_c0 & 0xFFu;
                                                m_idx = (csr_sm == LSI4_GPU_COMP_SCALE_BLOCK2D_INV)
                                                    ? (rm_div_bn_col + udiv32_compact_rdna4(col_t, comp_gs_t))
                                                    : ((((0x38u >> (csr_sm & 31u)) & 1u) != 0u)
                                                        ? (rm * opaque_u32_v((K + 15u) >> 4u) + (col_t >> 4u)) : 0u);
                                                op_fl = 1u | 8u;
                                            } else {
                                                csr_tmp = term_f32;
                                            }
                                        } else {
                                            term_f32 = csr_tmp;
                                            m_ptr = x_nat_raw_u32;
                                            m_idx = tok_base + col_t;
                                            m_dt = act_dtype;
                                            op_fl = sub64_c_wg ? (1u | 2u) : 32u;
                                        }
                                    }
                                }
                            }
                        } else if (is_ks256_flush) {
                            u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                            if (lane < 16u && (tile_m * 16u + lane) < M && sticky_acc.acc != 0LL) {
                                conv_d = sticky_acc.acc;
                                conv_e = sticky_acc.exp2;
                                do_conv_f32 = true;
                                op_fl = 4u;
                            }
                        } else {
                            u32 lane_c = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                            u32 rm_c = tile_m * 16u + lane_c;
                            u32 cb_s = __builtin_amdgcn_readfirstlane(v_c_base);
                            u32 nc_s = unpack_ep_lane_rdna4(v_ep_pack, 9u);
                            u32 bc_s = ((nc_s - cb_s) < 64u) ? (nc_s - cb_s) : 64u;
                            if (lane_c < 16u) {
                                if (s_g < bc_s) {
                                    if (rm_c < M) {
                                        term_f32 = lds.chunk_f32[s_g][lane_c];
                                        op_fl = 2u;
                                    }
                                } else {
                                    u32 sub = s_g - bc_s;
                                    if (sub == 0u) {
                                        if (rm_c < M && (s_pq_cfg & 2u) != 0u) {
                                            CGPtr<u32> row_sc_ptr = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO);
                                            if (row_sc_ptr != nullptr) {
                                                term_f32 = my_chunk_f32;
                                                m_ptr = row_sc_ptr;
                                                m_idx = rm_c;
                                                m_dt = mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG] & 0xFFu;
                                                op_fl = 1u | 4u;
                                            }
                                        }
                                    } else if (sub == 1u) {
                                        u32 ep_ps_sig = unpack_ep_lane_rdna4(v_ep_pack, 4u);
                                        u32 ep_ps_ef  = unpack_ep_lane_rdna4(v_ep_pack, 5u);
                                        if (rm_c < M && !(ep_ps_sig == 0x80000000u && ep_ps_ef == 1u)) {
                                            u32 ps_flags = ep_ps_ef >> 16u;
                                            i32 ps_exp2 = unpack_i16_from_lo16(ep_ps_ef & 0xFFFFu);
                                            u32 ps_sgn = ((ps_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 0x80000000u : 0u;
                                            bool is_nan_ps = (ps_flags & LSI4_POST_SCALE_RT_FLAG_NAN) != 0u;
                                            bool is_inf_ps = (ps_flags & LSI4_POST_SCALE_RT_FLAG_INF) != 0u;
                                            bool is_zero_ps = ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u) || (ep_ps_sig == 0u);
                                            if (is_nan_ps || is_inf_ps || is_zero_ps) {
                                                term_f32 = my_chunk_f32;
                                                mul_rhs = is_nan_ps ? 0x7FC00000u : (is_inf_ps ? (0x7F800000u | ps_sgn) : ps_sgn);
                                                op_fl = 16u | 4u;
                                            } else {
                                                conv_d = (ps_sgn != 0u) ? -(i64)(u64)ep_ps_sig : (i64)(u64)ep_ps_sig;
                                                conv_e = ps_exp2 - 32;
                                                do_conv_f32 = true;
                                                mul_rhs = my_chunk_f32;
                                                op_fl = 16u | 4u;
                                            }
                                        }
                                    } else {
                                        CGPtr<u32> ep_bi = ptr_from_g_u32_pair_rdna4(
                                            unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
                                        GPtr<u32> ep_ou = mut_ptr_from_g_u32_pair_rdna4(
                                            unpack_ep_lane_rdna4(v_ep_pack, 2u), unpack_ep_lane_rdna4(v_ep_pack, 3u));
                                        u32 ep_dt   = unpack_ep_lane_rdna4(v_ep_pack, 6u);
                                        u32 ep_fl   = unpack_ep_lane_rdna4(v_ep_pack, 7u);
                                        u32 ep_rstr = unpack_ep_lane_rdna4(v_ep_pack, 8u);
                                        u32 out_dtype  = (ep_dt >> 8u) & 0xFFu;
                                        u32 bias_dtype = (ep_dt >> 16u) & 0xFFu;
                                        u32 out_odd    = (ep_dt >> 24u) & 1u;
                                        u32 eff_stride = (ep_rstr >= out_odd + M) ? ep_rstr : (out_odd + M);
                                        u32 dst_idx    = (TOK_N1 ? 0u : (tok_n * eff_stride)) + out_odd + rm_c;
                                        bool acc_mode  = (ep_fl & LSI4_MC_CALL_ACCUMULATE) != 0u;
                                        if (sub <= 3u) {
                                            bool is_bi = (sub == 2u);
                                            if (rm_c < M && (is_bi ? (ep_bi != nullptr && bias_dtype != 0u) : acc_mode)) {
                                                m_ptr = is_bi ? ep_bi : (CGPtr<u32>)ep_ou;
                                                m_idx = is_bi ? rm_c : dst_idx;
                                                m_dt  = is_bi ? bias_dtype : out_dtype;
                                                op_fl = 64u | 2u;
                                            }
                                        } else {
                                            u32 enc = encode_f32_bits_to_out_rdna4(my_chunk_f32, out_dtype);
                                            store_out_row16_dpp_g_rdna4(ep_ou, dst_idx, enc, out_dtype, out_odd, acc_mode, lane_c, rm_c, M);
                                        }
                                    }
                                }
                            }
                        }

                        if (do_conv_f32) {
                            term_f32 = rne_i64_exp2_to_f32_fast_rdna4(conv_d, conv_e);
                        }
                        asm volatile("" : "+v"(op_fl), "+v"(term_f32), "+v"(mul_rhs));
                        if ((op_fl & 97u) != 0u) {
                            mul_rhs = load_prequant_aux_f32_bits_rdna4(m_ptr, m_idx, m_dt);
                        }
                        if ((op_fl & 64u) != 0u) {
                            term_f32 = mul_rhs;
                        }
                        if constexpr (IS_FP8_SWIZ) {
                            if ((op_fl & 32u) != 0u) {
                                u32 ew_r = opaque_u32_v((term_f32 >> 23u) & 0xFFu);
                                u32 ex_r = opaque_u32_v((mul_rhs  >> 23u) & 0xFFu);
                                u32 mw = ((term_f32 & 0x7FFFFFFFu) == 0u || ew_r == 0xFFu) ? 0u : (((ew_r == 0u) ? 0u : 0x00800000u) | (term_f32 & 0x007FFFFFu));
                                u32 mx = ((mul_rhs  & 0x7FFFFFFFu) == 0u || ex_r == 0xFFu) ? 0u : (((ex_r == 0u) ? 0u : 0x00800000u) | (mul_rhs  & 0x007FFFFFu));
                                u64 p48 = (u64)mw * (u64)mx;
                                if (p48 != 0ULL) {
                                    u32 tz_p = ctz64_fast_rdna4(p48);
                                    u64 odd_p = p48 >> tz_p;
                                    merge_d = (((term_f32 ^ mul_rhs) >> 31u) != 0u) ? -(i64)odd_p : (i64)odd_p;
                                    merge_e = ((ew_r == 0u) ? -149 : ((i32)ew_r - 150)) + ((ex_r == 0u) ? -149 : ((i32)ex_r - 150)) + (i32)tz_p;
                                }
                            }
                        }
                        if (!sub64_c_wg && merge_d != 0LL) {
                            sticky_acc = merge_acc_i64_fused_rdna4(sticky_acc, StickyAccI64{merge_d, merge_e});
                        }
                        if ((op_fl & 17u) != 0u) {
                            term_f32 = ieee_f32_mul_rdna4(term_f32, mul_rhs);
                        }
                        if constexpr (IS_FP8_SWIZ) {
                            if ((op_fl & 8u) != 0u) csr_tmp = term_f32;
                        }
                        if ((op_fl & 4u) != 0u) {
                            my_chunk_f32 = term_f32;
                        }
                        if ((op_fl & 2u) != 0u) {
                            my_chunk_f32 = ieee_f32_add_rdna4(my_chunk_f32, term_f32);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }

                u32 lane_st = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                u32 rm_st = tile_m * 16u + lane_st;
                u32 coff_st = __builtin_amdgcn_readfirstlane(v_coff);
                u32 cb_st = __builtin_amdgcn_readfirstlane(v_c_base);
                u32 nc_st = unpack_ep_lane_rdna4(v_ep_pack, 9u);
                if (lane_st < 16u && rm_st < M) {
                    if (ph_u == 0u) {
                        lds.chunk_f32[coff_st][lane_st] = my_chunk_f32;
                    } else if (cb_st + 64u < nc_st) {
                        lds.chunk_f32[64u][lane_st] = my_chunk_f32;
                    }
                }
                v_coff = opaque_u32_v(coff_st + ((ph_u == 0u) ? 8u : 1u));
            }

            if (ph_u == 0u) {
                _strict_barrier();
                if constexpr (!IS_FP8_SWIZ) {
                    // Reduce row/tensor-scaled integer chunks via the deterministic pairwise binary
                    // tree (b64_seq4_alltree, matching Rdna4VdotAndFloatTrees.lean) before Wave 0
                    // executes the final-batch output epilogue.
                    bool ks64_end = ((s_pq_cfg & 4u) == 0u)
                        && (((s_pq_cfg >> 16u) & 0xFFu) != LSI4_GPU_DTYPE_F8_E4M3);
                    if (ks64_end && wave_id == 0u) {
                        u32 cb_r = __builtin_amdgcn_readfirstlane(v_c_base);
                        u32 nc_r = unpack_ep_lane_rdna4(v_ep_pack, 9u);
                        u32 bc_r = ((nc_r - cb_r) < 64u) ? (nc_r - cb_r) : 64u;
                        bool last_r = (cb_r + 64u >= nc_r);
                        u32 lane_r = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                        bool valid_r = (lane_r < 16u) && ((tile_m * 16u + lane_r) < M);
                        u32 batch_sum = reduce_pq_lds_alltree_rdna4(lds.chunk_f32, bc_r, lane_r, valid_r);
                        u32 b_idx = (cb_r >> 6u) & 15u;
                        if (!last_r) {
                            if (valid_r) {
                                lds.chunk_f32[64u + b_idx][lane_r] = batch_sum;
                            }
                            break;
                        }
                        u32 tot = batch_sum;
                        if (b_idx > 0u) {
                            if (valid_r) {
                                lds.chunk_f32[64u + b_idx][lane_r] = batch_sum;
                            }
                            _wave32_lds_fence();
                            tot = reduce_pq_lds_alltree_rdna4(&lds.chunk_f32[64u], b_idx + 1u, lane_r, valid_r);
                        }
                        if (valid_r) {
                            lds.chunk_f32[0u][lane_r] = tot;
                        }
                        _wave32_lds_fence();
                    }
                }
                if (wave_id != 0u) break;
            }
            v_pq_ph = opaque_u32_v(ph_u + 1u);
        }

        u32 c_base_end = __builtin_amdgcn_readfirstlane(v_c_base);
        if (c_base_end + 64u < unpack_ep_lane_rdna4(v_ep_pack, 9u)) {
            _strict_barrier();
        }
        v_c_base = opaque_u32_v(c_base_end + 64u);
    }
}

// Dedicated unrolled 1-limb subformat 7 (INT8) 256-col chunk GEMV (b64_seq4_alltree + wide_act + COMP_SCALE_PER_ROW).
template <bool TOK_N1>
static __attribute__((always_inline)) void run_fused_gemv_prequant_int_swiz_subfmt7_rdna4(
    __attribute__((address_space(3))) Rdna4FusedGemvPqLds& lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    CGPtr<u32> bias_u32,
    GPtr<u32> out_u32,
    u32 M,
    u32 tok_n,
    u32 K,
    u32 s_pq_cfg,
    u32 v_ep_pack
) {
    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    u32 half = lane >> 4u;
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    u32 rm = tile_m * 16u + lane;
    bool valid_lane = (lane < 16u) && (rm < M);

    bool direct_exact_i8 = (s_pq_cfg & 32u) != 0u;
    u32 act_dtype = (s_pq_cfg >> 8u) & 0xFFu;
    i32 direct_exp_x8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;
    u32 tok_base = TOK_N1 ? 0u : opaque_u32_v(tok_n * K);
    u32 num_b64 = (K + 63u) >> 6u;
    u32 n_chunks = __builtin_amdgcn_readfirstlane((num_b64 + 3u) >> 2u);
    u32 nb_bkt = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);

    u32 acc_f32 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 c_base = 0u; c_base < n_chunks; c_base += 64u) {
        u32 batch_chunks = __builtin_amdgcn_readfirstlane(((n_chunks - c_base) < 64u) ? (n_chunks - c_base) : 64u);
        bool is_last_batch = (c_base + 64u >= n_chunks);

        #pragma clang loop unroll(disable)
        for (u32 s_coff = wave_id; s_coff < batch_chunks; s_coff += 8u) {
            u32 blk_beg = (c_base + s_coff) << 2u;
            u32 real_blk_end = ((blk_beg + 4u) < num_b64) ? (blk_beg + 4u) : num_b64;
            u32 my_chunk_f32 = 0u;

            #pragma clang loop unroll(disable)
            for (u32 blk64 = blk_beg; blk64 < real_blk_end; ++blk64) {
                u32 tile_id = tile_m * num_b64 + blk64;
                u32 t_idx = tile_id, bucket_idx = 0u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                    u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                    bucket_idx = bmeta & 0xFFu;
                    if (((bmeta >> 8u) & 0xFFu) == LSI4_GPU_TILE_SUBFMT_ZERO) continue;
                }
                if (bucket_idx >= nb_bkt) continue;

                u32 s_bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
                u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                if ((cfg4 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_ZERO) continue;
                u32 scf_0 = (cfg4 >> 8u) & 0xFFu;
                u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                u32 sc_stride = (scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16) ? 16u : 0u;
                CGPtr<u32> va_ptr = ptr_add_g_u32_masked(
                    planes_u32,
                    __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
                u32 e_top_m = 141u;
                if (scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16 && lane < 16u) {
                    CGPtr<u32> sc_ptr = ptr_add_g_u32_masked(
                        planes_u32,
                        __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u));
                    e_top_m = (sc_ptr[lane >> 2u] >> ((lane & 3u) << 3u)) & 0xFFu;
                }

                u32 s24_0 = 0u, s24_1 = 0u;
                i32 exp_0 = 0, exp_1 = 0;
                unpack_pq_act_blk64_rdna4(
                    x_nat_raw_u32, tok_base, blk64, K, act_dtype, direct_exact_i8,
                    s24_0, exp_0, s24_1, exp_1);
                u32 nz_b64 = direct_exact_i8 ? (s24_0 | s24_1) : ((s24_0 | s24_1) & 0x00FFFFFFu);
                if (__builtin_amdgcn_ballot_w32(nz_b64 != 0u) == 0u) continue;

                StickyAccI64 sticky_acc = sticky_acc_i64_zero();
                #pragma unroll
                for (u32 s_g = 0u; s_g < 4u; ++s_g) {
                    u32 g = __builtin_amdgcn_readfirstlane(s_g);
                    u32 cur_s24 = (g < 2u) ? s24_0 : s24_1;
                    i32 cur_exp = (g < 2u) ? exp_0 : exp_1;
                    if ((g & 1u) != 0u) {
                        cur_s24 = __builtin_amdgcn_permlanex16(cur_s24, cur_s24, 0x76543210u, 0xFEDCBA98u, false, true);
                        cur_exp = (i32)__builtin_amdgcn_permlanex16((u32)cur_exp, (u32)cur_exp, 0x76543210u, 0xFEDCBA98u, false, true);
                    }
                    u32 nz16 = __builtin_amdgcn_ballot_w32((direct_exact_i8 ? cur_s24 : (cur_s24 & 0x00FFFFFFu)) != 0u) & 0xFFFFu;
                    u32 kg16 = blk64 * 64u + g * 16u;
                    if (kg16 < K && nz16 != 0u) {
                        i32x2 w_va0 = load_wt_i32x2_rdna4(va_ptr, g * 64u + lane * 2u, false);
                        #pragma clang loop unroll(disable)
                        for (u32 act_p = 0u; ; ++act_p) {
                            i32x2 act_b2 = {0, 0}, act_b1 = {0, 0}, act_b0 = {0, 0};
                            bool skip_b1 = false, b0_any = false;
                            i32 sx16_e = 0, dummy_sum = 0;
                            u32 wide_rem16 = peel_pq_16lanes_pass_rdna4<false, true>(
                                direct_exact_i8, direct_exp_x8, false, half, cur_s24, cur_exp,
                                act_b2, act_b1, act_b0, skip_b1, b0_any, sx16_e, dummy_sum);
                            i64 row_dot = 0LL;
                            u32 row_rem = 0u;
                            exec_wmma_or_vdot_16x16_limb_rdna4<TOK_N1>(
                                true, false, w_va0, act_b2, act_b1, act_b0, skip_b1, b0_any, row_dot, row_rem);
                            if (valid_lane && e_top_m != 0u) {
                                i64 d_val = b0_any ? (shl_i64_safe(row_dot, 8u) + (i64)row_rem) : row_dot;
                                if (d_val != 0LL) {
                                    i32 row_d_exp = sx16_e - (b0_any ? 8 : 0)
                                        + ((scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16) ? ((i32)e_top_m - 141) : 0);
                                    sticky_acc = merge_acc_i64_fused_rdna4(sticky_acc, StickyAccI64{d_val, row_d_exp});
                                }
                            }
                            if (wide_rem16 == 0u || act_p >= 12u) break;
                        }
                    }
                }

                if (valid_lane && sticky_acc.acc != 0LL) {
                    u32 term_f32 = rne_i64_exp2_to_f32_fast_rdna4(sticky_acc.acc, sticky_acc.exp2);
                    my_chunk_f32 = ieee_f32_add_rdna4(my_chunk_f32, term_f32);
                }
            }

            if (valid_lane) {
                lds.chunk_f32[s_coff][lane] = my_chunk_f32;
            }
        }

        b64_seq4_alltree_finish_batch_rdna4(
            lds.chunk_f32, wave_id, c_base, batch_chunks, is_last_batch, lane, valid_lane, acc_f32);
    }
    if (wave_id != 0u) return;

    u32 ep_dt   = unpack_ep_lane_rdna4(v_ep_pack, 6u);
    u32 ep_fl   = unpack_ep_lane_rdna4(v_ep_pack, 7u);
    u32 ep_rstr = unpack_ep_lane_rdna4(v_ep_pack, 8u);
    u32 out_dtype  = (ep_dt >> 8u) & 0xFFu;
    u32 bias_dtype = (ep_dt >> 16u) & 0xFFu;
    u32 out_odd    = (ep_dt >> 24u) & 1u;
    u32 eff_stride = (ep_rstr >= out_odd + M) ? ep_rstr : (out_odd + M);
    u32 dst_idx    = (TOK_N1 ? 0u : (tok_n * eff_stride)) + out_odd + rm;
    bool acc_mode  = (ep_fl & LSI4_MC_CALL_ACCUMULATE) != 0u;

    if (valid_lane) {
        if ((s_pq_cfg & 2u) != 0u) {
            CGPtr<u32> row_sc_ptr = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO);
            if (row_sc_ptr != nullptr) {
                u32 sc_dt = mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG] & 0xFFu;
                acc_f32 = ieee_f32_mul_rdna4(acc_f32, load_prequant_aux_f32_bits_rdna4(row_sc_ptr, rm, sc_dt));
            }
        }
        u32 ep_ps_sig = unpack_ep_lane_rdna4(v_ep_pack, 4u);
        u32 ep_ps_ef  = unpack_ep_lane_rdna4(v_ep_pack, 5u);
        if (!(ep_ps_sig == 0x80000000u && ep_ps_ef == 1u)) {
            u32 ps_f32 = eval_post_scale_f32_bits_pq_rdna4(ep_ps_sig, ep_ps_ef);
            acc_f32 = ieee_f32_mul_rdna4(acc_f32, ps_f32);
        }
        if (bias_u32 != nullptr && bias_dtype != 0u) {
            acc_f32 = ieee_f32_add_rdna4(acc_f32, load_prequant_aux_f32_bits_rdna4(bias_u32, rm, bias_dtype));
        }
        if (acc_mode) {
            acc_f32 = ieee_f32_add_rdna4(acc_f32, load_prequant_aux_f32_bits_rdna4((CGPtr<u32>)out_u32, dst_idx, out_dtype));
        }
    }

    if (lane < 16u) {
        u32 enc = encode_f32_bits_to_out_rdna4(acc_f32, out_dtype);
        store_out_row16_dpp_g_rdna4(out_u32, dst_idx, enc, out_dtype, out_odd, acc_mode, lane, rm, M);
    }
}

// Slice or peel 16 activation lanes for swizzled discrete integer and NVFP4 GEMV (PQ_MODE == 1):
//   - For NVFP4 weights (native_dtype == LSI4_GPU_DTYPE_NVFP4), executes single-pass BFP24
//     Round-to-Nearest-Even slicing (m_bits = 22, clamped to min_subnormal_quantum_exp_for_dtype),
//     matching PQ_MODE == 0 (slice_act_inline_k16_per_g_rdna4) bit-for-bit.
//   - For all other discrete integer dtypes, executes multi-pass exact significand peeling.
static __attribute__((always_inline)) u32 slice_or_peel_pq_swiz_16lanes_rdna4(
    bool direct_exact_i8,
    i32 direct_exp_x8,
    bool is_nvfp4_bfp24,
    u32 act_dtype,
    bool need_zp_sum,
    u32 half,
    u32& cur_s24,
    i32& cur_exp,
    i32x2& act_b2,
    i32x2& act_b1,
    i32x2& act_b0,
    bool& skip_b1,
    bool& b0_any,
    i32& sx16_e,
    i32& sum_q_g
) {
    i32 qh = 0;
    if (direct_exact_i8) {
        qh = (i32)cur_s24;
        cur_s24 = 0u;
        sx16_e = direct_exp_x8 - 8;
    } else {
        u32 sig24 = cur_s24 & 0x00FFFFFFu;
        u32 sgn_b = cur_s24 >> 31u;
        i32 bump = (is_nvfp4_bfp24 && sig24 == 0x00FFFFFFu) ? 1 : 0;
        u32 mx16 = wave32_max16_u32_zero_ds_rdna4(
            (sig24 != 0u) ? (u32)(cur_exp + bump + 16384) : 0u);
        if (is_nvfp4_bfp24) {
            i32 ex = exp_x_from_emax_key_int(
                mx16, 22u, min_subnormal_quantum_exp_for_dtype(__builtin_amdgcn_readfirstlane(act_dtype)));
            sx16_e = ex + 8;
            qh = barrel_slice_sig26_rne_int(sgn_b, sig24 << 2u, cur_exp, ex);
            if (qh > 8388607) qh = 8388607;
            if (qh < -8388607) qh = -8388607;
            cur_s24 = 0u;
        } else {
            i32 ex = ((i32)mx16 - 16384) - 22;
            sx16_e = ex + 8;
            u32 rsh = (u32)((23 + ex) - cur_exp);
            if (sig24 != 0u && rsh <= 23u) {
                u32 q_mag = sig24 >> rsh;
                qh = (sgn_b != 0u) ? -(i32)q_mag : (i32)q_mag;
                u32 rem = sig24 & ((1u << rsh) - 1u);
                if (rem == 0u) {
                    cur_s24 = 0u;
                } else {
                    u32 lz_r = (u32)__builtin_clz(rem) - 8u;
                    cur_s24 = (cur_s24 & 0x80000000u) | (rem << lz_r);
                    cur_exp -= (i32)lz_r;
                }
            }
        }
    }
    sum_q_g = need_zp_sum ? wave32_sum16_i32_zero_ds_rdna4(qh) : 0;
    u32 u = direct_exact_i8 ? (u32)shl_i32_safe(qh, 16u) : (u32)qh;
    skip_b1 = ((__builtin_amdgcn_ballot_w32((u & 0x0000FF00u) != 0u) & 0xFFFFu) == 0u);
    b0_any  = ((__builtin_amdgcn_ballot_w32((u & 0x000000FFu) != 0u) & 0xFFFFu) != 0u);
    act_b2 = {0, 0}; act_b1 = {0, 0}; act_b0 = {0, 0};
    #pragma unroll
    for (u32 s_lb = 0u; s_lb < 3u; ++s_lb) {
        u32 lb = __builtin_amdgcn_readfirstlane(s_lb);
        if ((lb == 1u && skip_b1) || (lb == 2u && !b0_any)) continue;
        i32x2 pk = pack_16lanes_limb_to_wmma_va_rdna4(u, (2u - lb) * 8u, half);
        if (lb == 0u) act_b2 = pk;
        else if (lb == 1u) act_b1 = pk;
        else act_b0 = pk;
    }
    return (direct_exact_i8 || is_nvfp4_bfp24)
        ? 0u : (__builtin_amdgcn_ballot_w32((cur_s24 & 0x00FFFFFFu) != 0u) & 0xFFFFu);
}

// Companion-scaled / discrete pre-quantized pure-integer 256-col chunk GEMV dispatcher.
// PQ_MODE: 0 = Raw unswizzled, 1 = Swizzled discrete int / NVFP4 (subformats 0,1,2,5,7,8,10,12,14),
//          2 = Swizzled FP8 E4M3 (subformats 0,7,25 + NAT_CSR), 3 = Pre-swizzled GPTQ/AWQ per-col g_idx.
template <u32 PQ_MODE, bool TOK_N1>
static __attribute__((always_inline)) void run_fused_gemv_prequant_sig24_rdna4(
    __attribute__((address_space(3))) Rdna4FusedGemvPqLds& lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> master_lut_arg,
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
    constexpr bool IS_RAW = (PQ_MODE == 0u);
    constexpr bool IS_FP8_SWIZ = (PQ_MODE == 2u);
    constexpr bool IS_GPTQ_GIDX = (PQ_MODE == 3u);

    if constexpr (IS_GPTQ_GIDX) {
        (void)master_lut_arg;
        run_fused_gemv_prequant_gptq_gidx_rdna4<TOK_N1>(
            lds, planes_u32, mc_plan_u32, x_nat_raw_u32, bias_u32, out_u32,
            ps_sig32, ps_exp_flags, M, N, K, dtypes_packed, call_flags, out_row_stride);
        return;
    }
    if constexpr (IS_RAW || IS_FP8_SWIZ) {
        run_fused_gemv_prequant_raw_or_fp8_rdna4<IS_RAW, IS_FP8_SWIZ, TOK_N1>(
            lds, planes_u32, mc_plan_u32, master_lut_arg, x_nat_raw_u32, bias_u32, out_u32,
            ps_sig32, ps_exp_flags, M, N, K, dtypes_packed, call_flags, out_row_stride);
        return;
    }

    (void)master_lut_arg;
    u32 tid_init = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid_init >> 5u);
    u32 tok_n = TOK_N1 ? 0u : __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    if ((!TOK_N1 && tok_n >= N) || tile_m * 16u >= M || K == 0u) return;

    u32 v_ep_pack = pack_pq_ep_scalars_rdna4(
        tid_init & 31u, bias_u32, out_u32, ps_sig32, ps_exp_flags,
        __builtin_amdgcn_readfirstlane(dtypes_packed),
        __builtin_amdgcn_readfirstlane(call_flags),
        out_row_stride);

    u32 st_fl0 = mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS];
    u32 comp_c0_init = mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG];
    u32 nat_dt0 = mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE] & 0xFFu;
    u32 act_dt0 = dtypes_packed & 0xFFu;
    bool hc0 = ((st_fl0 & LSI4_MC_STATIC_HAS_COMPANION) != 0u);
    bool pr0 = hc0 && (((comp_c0_init >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW) && (((comp_c0_init >> 8u) & 0xFFu) == 0u);
    bool s64_0 = hc0 && !pr0;
    bool g16_0 = ((st_fl0 & LSI4_MC_STATIC_GIDX_PER_G16) != 0u);
    bool dei8_0 = (act_dt0 == LSI4_GPU_DTYPE_I8 || act_dt0 == LSI4_GPU_DTYPE_NVFP4
        || act_dt0 == LSI4_GPU_DTYPE_I4_PACKED || act_dt0 == LSI4_GPU_DTYPE_U4_PACKED);
    bool hzp_0 = s64_0 && (((comp_c0_init >> 8u) & 0xFFu) != 0u)
               && (load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_QZEROS_PTR_LO) != nullptr);
    u32 s_pq_cfg = __builtin_amdgcn_readfirstlane(
        (pr0 ? 2u : 0u) | (s64_0 ? 4u : 0u) | (g16_0 ? 8u : 0u)
        | (dei8_0 ? 32u : 0u) | (hzp_0 ? 128u : 0u)
        | (act_dt0 << 8u) | (nat_dt0 << 16u));
    asm volatile("" : "+s"(s_pq_cfg));

    if (((s_pq_cfg & (4u | 128u)) == 0u) && (((s_pq_cfg >> 16u) & 0xFFu) != LSI4_GPU_DTYPE_U4_PACKED)) {
        u32 nb_chk = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
        bool all_sf7 = (nb_chk > 0u);
        #pragma clang loop unroll(disable)
        for (u32 b = 0u; b < nb_chk; ++b) {
            u32 c4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_HEADER_WORDS + b * LSI4_MC_BUCKET_WORDS + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
            u32 sf = c4 & 0xFFu;
            u32 scf = (c4 >> 8u) & 0xFFu;
            if (!(sf == 0u || (sf == LSI4_GPU_TILE_SUBFMT_DENSE_INT8 && (scf == 0u || scf == LSI4_GPU_TILE_SCALE_EXP8_16)))) {
                all_sf7 = false;
            }
        }
        if (all_sf7) {
            run_fused_gemv_prequant_int_swiz_subfmt7_rdna4<TOK_N1>(
                lds, planes_u32, mc_plan_u32, x_nat_raw_u32, bias_u32, out_u32,
                M, tok_n, K, s_pq_cfg, v_ep_pack);
            return;
        }
    }

    u64 p_xn_init = (u64)x_nat_raw_u32;
    u64 p_pl_init = (u64)planes_u32;
    writelane_imm_pq_rdna4<10u>(v_ep_pack, (u32)p_xn_init);
    writelane_imm_pq_rdna4<11u>(v_ep_pack, (u32)(p_xn_init >> 32u));
    writelane_imm_pq_rdna4<12u>(v_ep_pack, tok_n);
    writelane_imm_pq_rdna4<14u>(v_ep_pack, (u32)p_pl_init);
    writelane_imm_pq_rdna4<15u>(v_ep_pack, (u32)(p_pl_init >> 32u));

    u32 tok_base = TOK_N1 ? 0u : opaque_u32_v(tok_n * K);
    u32 num_b64 = (K + 63u) >> 6u;
    bool use_ks64_sticky = (s_pq_cfg & 4u) == 0u;
    u32 chunk_sh = use_ks64_sticky ? 2u : (((num_b64 & 3u) == 0u) ? 2u : (((num_b64 & 1u) == 0u) ? 1u : 0u));
    u32 chunk_b64 = 1u << chunk_sh;
    u32 n_chunks = __builtin_amdgcn_readfirstlane((num_b64 + chunk_b64 - 1u) >> chunk_sh);

    u32 v_c_base = opaque_u32_v(0u);
    #pragma clang loop unroll(disable)
    while (true) {
        u32 c_base_cur = __builtin_amdgcn_readfirstlane(v_c_base);
        if (c_base_cur >= n_chunks) break;

        u32 v_pq_ph = opaque_u32_v(0u);
        #pragma clang loop unroll(disable)
        while (true) {
            u32 ph_u = __builtin_amdgcn_readfirstlane(v_pq_ph);
            if (ph_u >= 2u) break;
            u32 v_coff = opaque_u32_v((ph_u == 0u) ? wave_id : 0u);

            #pragma clang loop unroll(disable)
            while (true) {
                u32 s_coff = __builtin_amdgcn_readfirstlane(v_coff);
                u32 c_base = __builtin_amdgcn_readfirstlane(v_c_base);
                u32 batch_chunks = ((n_chunks - c_base) < 64u) ? (n_chunks - c_base) : 64u;
                u32 coff_end = (ph_u == 0u) ? batch_chunks : 1u;
                if (s_coff >= coff_end) break;

                u32 c = c_base + s_coff;
                u32 blk_beg = (ph_u == 0u) ? (c << chunk_sh) : 0u;
                u32 b64_lim = (ph_u == 0u)
                    ? (((blk_beg + chunk_b64) < num_b64) ? (blk_beg + chunk_b64) : num_b64) : 1u;
                u32 lane_i0 = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                u32 my_chunk_f32 = 0u;
                StickyAccI64 sticky_acc = sticky_acc_i64_zero();
                u32 v_tree = opaque_u32_v(0u);
                if (ph_u == 1u) {
                    bool valid_i0 = (lane_i0 < 16u) && ((tile_m * 16u + lane_i0) < M);
                    if (use_ks64_sticky) {
                        v_tree = opaque_u32_v(batch_chunks);
                        b64_lim = 16u;
                    } else if (valid_i0) {
                        my_chunk_f32 = lds.chunk_f32[(c_base == 0u) ? 0u : 64u][lane_i0];
                    }
                }
                u32 v_b64_pack = opaque_u32_v(blk_beg | (b64_lim << 16u));

                #pragma clang loop unroll(disable)
                while (true) {
                    u32 b64_pk = __builtin_amdgcn_readfirstlane(v_b64_pack);
                    u32 s_b64 = b64_pk & 0xFFFFu;
                    u32 l_end = b64_pk >> 16u;
                    if (s_b64 >= l_end) break;
                    v_b64_pack = opaque_u32_v((s_b64 + 1u) | (l_end << 16u));

                    u32 blk64 = s_b64;
                    bool is_hot_b64 = (ph_u == 0u);
                    bool sub64_c_wg = (s_pq_cfg & 4u) != 0u;
                    bool g_idx_per_g16_wg = (s_pq_cfg & 8u) != 0u;
                    bool direct_exact_i8 = (s_pq_cfg & 32u) != 0u;
                    u32 act_dtype = (s_pq_cfg >> 8u) & 0xFFu;
                    u32 native_dtype = (s_pq_cfg >> 16u) & 0xFFu;
                    i32 direct_exp_x8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;

                    u32 comp_gs_t = 16u, comp_gs_sh_t = 4u;
                    bool comp_gs_pow2_t = true;
                    if (sub64_c_wg && is_hot_b64) {
                        u32 comp_gs_raw_t = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_GROUP_SIZE_PACKED] & 0xFFFFu);
                        comp_gs_t = (comp_gs_raw_t == 0u) ? 16u : comp_gs_raw_t;
                        comp_gs_pow2_t = (comp_gs_t & (comp_gs_t - 1u)) == 0u;
                        comp_gs_sh_t = comp_gs_pow2_t ? opaque_u32_v((u32)__builtin_ctz(comp_gs_t)) : 0u;
                    }

                    u32 s_bkt_pk = 0x01000000u | (native_dtype << 16u);
                    u32 va_w_off = 0u, sc_w_off = 0u, aux_w_off = 0u;
                    u32 cur_s24 = 0u;
                    i32 cur_exp = 0;
                    u32 v_ap = opaque_u32_v(0u);
                    u32 div_q_cur = 0u, div_r_cur = 0u;
                    u32 v_tree_step = opaque_u32_v(0u);
                    if (is_hot_b64 && use_ks64_sticky) {
                        sticky_acc = sticky_acc_i64_zero();
                    }
                    u32 g_beg = 0u, g_end = (is_hot_b64 && use_ks64_sticky) ? 9u : 8u;

                    if (is_hot_b64) {
                        CGPtr<u32> tile_dir_u32_wg = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                        u32 tile_id = tile_m * num_b64 + blk64;
                        u32 t_idx = tile_id, bucket_idx = 0u;
                        if (tile_dir_u32_wg != nullptr) {
                            t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32_wg[tile_id * 2u + 0u]);
                            u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32_wg[tile_id * 2u + 1u]);
                            bucket_idx = bmeta & 0xFFu;
                            if (((bmeta >> 8u) & 0xFFu) == LSI4_GPU_TILE_SUBFMT_ZERO) continue;
                        }
                        if (bucket_idx >= mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]) continue;
                        u32 s_bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
                        u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                        u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 e_sub = cfg4 & 0xFFu;
                        u32 scf_0 = (cfg4 >> 8u) & 0xFFu;
                        u32 edt_0 = cfg5 & 0xFFu;
                        u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                        u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                        u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                        u32 sc_stride = (scf_0 == 5u) ? 16u : ((scf_0 == 4u) ? 128u : 0u);
                        va_w_off = opaque_u32_v(__builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
                        sc_w_off = opaque_u32_v((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
                        aux_w_off = opaque_u32_v(__builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));
                        u32 nl_0 = (e_sub == 10u || e_sub == 12u) ? 2u : 1u;
                        s_bkt_pk = __builtin_amdgcn_readfirstlane(e_sub | (scf_0 << 8u) | (edt_0 << 16u) | (nl_0 << 24u));
                        asm volatile("" : "+s"(s_bkt_pk));

                        if (!comp_gs_pow2_t && sub64_c_wg) {
                            u32 k64 = blk64 * 64u;
                            div_q_cur = udiv32_compact_rdna4(k64, comp_gs_t);
                            div_r_cur = k64 - div_q_cur * comp_gs_t;
                        }
                    } else {
                        u32 cb_ep = __builtin_amdgcn_readfirstlane(v_c_base);
                        u32 bc_ep = ((n_chunks - cb_ep) < 64u) ? (n_chunks - cb_ep) : 64u;
                        bool last_ep = (cb_ep + 64u >= n_chunks);
                        if (use_ks64_sticky) {
                            u32 lane_tr = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                            bool valid_tr = (lane_tr < 16u) && ((tile_m * 16u + lane_tr) < M);
                            u32 tr_pk = __builtin_amdgcn_readfirstlane(v_tree);
                            u32 tr_len = tr_pk & 0xFFu;
                            bool tr_sum = (tr_pk & 256u) != 0u;
                            if (tr_len <= 1u && !tr_sum) {
                                u32 b_idx = cb_ep >> 6u;
                                if (!last_ep) {
                                    my_chunk_f32 = valid_tr ? lds.chunk_f32[0u][lane_tr] : 0u;
                                    break;
                                } else if (b_idx > 0u && b_idx < 16u) {
                                    if (valid_tr) lds.chunk_f32[64u + b_idx][lane_tr] = lds.chunk_f32[0u][lane_tr];
                                    _wave32_lds_fence();
                                    tr_sum = true;
                                    tr_len = b_idx + 1u;
                                }
                            }
                            if (tr_len > 1u) {
                                u32 nxt_len = (tr_len + 1u) >> 1u;
                                v_tree_step = opaque_u32_v(1u | (tr_len << 8u) | (tr_sum ? 65536u : 0u));
                                v_tree = opaque_u32_v(nxt_len | (tr_sum ? 256u : 0u));
                                g_beg = 0u;
                                g_end = nxt_len;
                            } else {
                                my_chunk_f32 = valid_tr ? lds.chunk_f32[tr_sum ? 64u : 0u][lane_tr] : 0u;
                                g_beg = bc_ep;
                                g_end = bc_ep + 5u;
                                v_b64_pack = opaque_u32_v((s_b64 + 1u) | ((s_b64 + 1u) << 16u));
                            }
                        } else {
                            g_beg = (cb_ep == 0u) ? 1u : 0u;
                            g_end = last_ep ? (bc_ep + 5u) : bc_ep;
                        }
                    }

                    u32 eff_sub = s_bkt_pk & 0xFFu;
                    u32 s_scf = (s_bkt_pk >> 8u) & 0xFFu;
                    u32 s_edt = (s_bkt_pk >> 16u) & 0xFFu;
                    u32 n_limbs = s_bkt_pk >> 24u;

                    #pragma clang loop unroll(disable)
                    for (u32 s_g = g_beg; s_g < g_end; ++s_g) {
                        u32 op_fl = 0u, term_f32 = 0u, mul_rhs = 0u, m_idx = 0u, m_dt = 0u;
                        CGPtr<u32> m_ptr = nullptr;
                        i64 conv_d = 0LL, merge_d = 0LL;
                        i32 conv_e = 0, merge_e = 0;
                        bool do_conv_f32 = false, conv_from_sticky = false;
                        u32 tr_step_s = __builtin_amdgcn_readfirstlane(v_tree_step);

                        if (is_hot_b64) {
                            u32 g2 = __builtin_amdgcn_readfirstlane(s_g);
                            if (g2 == 8u) {
                                u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                                if (lane < 16u && (tile_m * 16u + lane) < M && sticky_acc.acc != 0LL) {
                                    conv_from_sticky = true;
                                    do_conv_f32 = true;
                                    op_fl = 2u;
                                }
                            } else if ((g2 & 1u) == 0u) {
                                u32 g = g2 >> 1u;
                                u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                                u32 kh = blk64 * 64u + g * 16u + lane;
                                cur_s24 = 0u;
                                cur_exp = 0;
                                v_ap = opaque_u32_v(0u);
                                if (sub64_c_wg) sticky_acc = sticky_acc_i64_zero();
                                if (lane < 16u && kh < K) {
                                    CGPtr<u32> xn_ptr = ptr_from_g_u32_pair_rdna4(
                                        unpack_ep_lane_rdna4(v_ep_pack, 10u), unpack_ep_lane_rdna4(v_ep_pack, 11u));
                                    if (direct_exact_i8) {
                                        cur_s24 = (u32)unpack_discrete_act_i8_g_rdna4(xn_ptr, tok_base + kh, act_dtype);
                                    } else {
                                        m_ptr = xn_ptr;
                                        m_idx = tok_base + kh;
                                        m_dt = act_dtype;
                                        op_fl = 128u;
                                    }
                                }
                            } else {
                                u32 g = g2 >> 1u;
                                u32 kg16 = blk64 * 64u + g * 16u;
                                u32 kg_div_gs_v = opaque_u32_v(comp_gs_pow2_t ? (kg16 >> comp_gs_sh_t) : div_q_cur);
                                u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                                u32 half = lane >> 4u;
                                u32 rm = tile_m * 16u + lane;
                                u32 act_p = __builtin_amdgcn_readfirstlane(v_ap);
                                bool repeat_odd_g = false;
                                bool emit_g = false;

                                u32 comp_c0_l = sub64_c_wg ? opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]) : 0u;
                                u32 comp_s_mode_l = opaque_u32_v((comp_c0_l >> 16u) & 0xFFu);
                                u32 sc_cols_l = sub64_c_wg ? opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_SCALE_COLS]) : 0u;
                                u32 g_col = kg_div_gs_v;
                                if (sub64_c_wg && lane < 16u && rm < M) {
                                    CGPtr<u32> comp_gi_ptr_l = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_G_IDX_PTR_LO);
                                    if (comp_gi_ptr_l != nullptr) {
                                        g_col = comp_gi_ptr_l[g_idx_per_g16_wg ? (kg16 >> 4u) : kg16];
                                    }
                                }

                                u32 nz16 = __builtin_amdgcn_ballot_w32((direct_exact_i8 ? cur_s24 : (cur_s24 & 0x00FFFFFFu)) != 0u) & 0xFFFFu;
                                if (kg16 < K && nz16 != 0u) {
                                    i32x2 w_va0 = {0, 0}, w_va1 = {0, 0}, w_va2 = {0, 0};
                                    CGPtr<u32> pl_g = ptr_from_g_u32_pair_rdna4(
                                        unpack_ep_lane_rdna4(v_ep_pack, 14u), unpack_ep_lane_rdna4(v_ep_pack, 15u));
                                    u32 s_va_g = __builtin_amdgcn_readfirstlane(va_w_off);
                                    u32 s_ax_g = __builtin_amdgcn_readfirstlane(aux_w_off);
                                    decode_fused_gemv_pq_subblock_rdna4<3u>(
                                        lds.lut_pq, eff_sub, s_edt, ptr_add_g_u32_masked(pl_g, s_va_g), ptr_add_g_u32_masked(pl_g, s_ax_g), false,
                                        (i32x2){0, 0}, 0u, g, lane, w_va0, w_va1, w_va2);

                                    i32 row_izp = 0;
                                    if (lane < 16u && rm < M) {
                                        bool has_comp_zp = ((s_pq_cfg & 128u) != 0u);
                                        bool u4_shifted_m8 = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED) && (eff_sub == 2u && s_scf == 0u);
                                        bool is_affine14_zp = (eff_sub == 14u && s_scf == LSI4_GPU_TILE_SCALE_F32_AFFINE_16);
                                        if (native_dtype != LSI4_GPU_DTYPE_NVFP4 && (has_comp_zp || u4_shifted_m8 || is_affine14_zp)) {
                                            if (has_comp_zp) {
                                                CGPtr<u32> comp_qz_ptr_l = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_QZEROS_PTR_LO);
                                                bool comp_gptq_p1_l = ((comp_c0_l >> 24u) & 1u) != 0u;
                                                bool is_km_zp = (comp_s_mode_l == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) || comp_gptq_p1_l;
                                                u32 z_idx = is_km_zp
                                                    ? (g_col * ((M + 7u) & ~7u) + rm)
                                                    : ((comp_s_mode_l == LSI4_GPU_COMP_SCALE_PER_ROW || (comp_s_mode_l == LSI4_GPU_COMP_SCALE_NONE && sc_cols_l <= 1u))
                                                        ? rm : (rm * sc_cols_l + g_col));
                                                u32 z_dt = is_km_zp ? LSI4_GPU_DTYPE_U4_PACKED : ((comp_c0_l >> 8u) & 0xFFu);
                                                row_izp = load_qzero_i32_g_rdna4(comp_qz_ptr_l, z_idx, z_dt) + (comp_gptq_p1_l ? 1 : 0);
                                            }
                                            if (u4_shifted_m8) row_izp -= 8;
                                            if (is_affine14_zp) {
                                                u32 zp_bits = load_wt_u32_rdna4(ptr_add_g_u32_masked(pl_g, __builtin_amdgcn_readfirstlane(sc_w_off)), 16u + lane, false);
                                                row_izp -= round_ieee_f32_bits_to_i32_rne_int(zp_bits);
                                            }
                                        }
                                    }

                                    i32 base_shift = (eff_sub == 8u || (eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4)) ? -1 : ((eff_sub == 10u) ? -4 : 0);
                                    bool is_nvfp4_bfp24 = (native_dtype == LSI4_GPU_DTYPE_NVFP4);
                                    bool need_zp_sum = (!is_nvfp4_bfp24)
                                        && (((s_pq_cfg & 128u) != 0u) || native_dtype == LSI4_GPU_DTYPE_U4_PACKED || eff_sub == 14u);
                                    i32x2 act_b2 = {0, 0}, act_b1 = {0, 0}, act_b0 = {0, 0};
                                    bool skip_b1 = false, b0_any = false;
                                    i32 sx16_e = 0, sum_q_g = 0;
                                    u32 wide_rem16 = slice_or_peel_pq_swiz_16lanes_rdna4(
                                        direct_exact_i8, direct_exp_x8, is_nvfp4_bfp24, act_dtype, need_zp_sum, half, cur_s24, cur_exp,
                                        act_b2, act_b1, act_b0, skip_b1, b0_any, sx16_e, sum_q_g);
                                    i64 row_dot = 0LL;
                                    u32 row_rem = 0u;
                                    i32x2 va0 = w_va0;
                                    #pragma clang loop unroll(disable)
                                    for (u32 s_ul = 0u; s_ul < n_limbs; ++s_ul) {
                                        u32 ul = __builtin_amdgcn_readfirstlane(s_ul);
                                        exec_wmma_or_vdot_16x16_limb_rdna4<TOK_N1>(ul == 0u, ul > 0u, va0, act_b2, act_b1, act_b0, skip_b1, b0_any, row_dot, row_rem);
                                        va0 = w_va1;
                                    }
                                    if (lane < 16u && rm < M) {
                                        i64 d_val = b0_any ? (shl_i64_safe(row_dot, 8u) + (i64)row_rem) : row_dot;
                                        i32 row_d_exp = sx16_e + base_shift - (b0_any ? 8 : 0);
                                        if (row_izp != 0 && sum_q_g != 0) {
                                            i32 uq_exp = sx16_e + (direct_exact_i8 ? 8 : -8);
                                            i64 z_val = -(i64)row_izp * (i64)sum_q_g;
                                            i32 te = (row_d_exp < uq_exp) ? row_d_exp : uq_exp;
                                            d_val = shl_i64_safe(d_val, (u32)(row_d_exp - te)) + shl_i64_safe(z_val, (u32)(uq_exp - te));
                                            row_d_exp = te;
                                        }
                                        if (s_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
                                            CGPtr<u32> sc_base_u32 = ptr_add_g_u32_masked(pl_g, __builtin_amdgcn_readfirstlane(sc_w_off));
                                            u32 e_top = (sc_base_u32[lane >> 2u] >> ((lane & 3u) << 3u)) & 0xFFu;
                                            if (e_top == 0u) d_val = 0LL;
                                            else row_d_exp += (i32)e_top - 141;
                                        }
                                        merge_d = d_val;
                                        merge_e = row_d_exp;
                                    }
                                    if (wide_rem16 != 0u && act_p < 12u) {
                                        v_ap = opaque_u32_v(act_p + 1u);
                                        repeat_odd_g = true;
                                    } else {
                                        emit_g = true;
                                    }
                                }

                                if (emit_g && sub64_c_wg && lane < 16u && rm < M) {
                                    conv_from_sticky = true;
                                    do_conv_f32 = true;
                                    op_fl = 2u;
                                    CGPtr<u32> comp_sc_ptr_l = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO);
                                    if (comp_sc_ptr_l != nullptr && comp_s_mode_l != LSI4_GPU_COMP_SCALE_NONE) {
                                        u32 num_b16_l = opaque_u32_v((K + 15u) >> 4u);
                                        bool is_blk16_s = ((0x38u >> (comp_s_mode_l & 31u)) & 1u) != 0u;
                                        m_ptr = comp_sc_ptr_l;
                                        m_idx = (comp_s_mode_l == LSI4_GPU_COMP_SCALE_PER_ROW) ? rm
                                            : (is_blk16_s ? (rm * num_b16_l + (kg16 >> 4u))
                                            : ((comp_s_mode_l == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) ? (rm * sc_cols_l + g_col)
                                            : ((comp_s_mode_l == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) ? (g_col * M + rm) : 0u)));
                                        m_dt = comp_c0_l & 0xFFu;
                                        op_fl |= 1u;
                                    }
                                }

                                if (repeat_odd_g) {
                                    --s_g;
                                } else if (!comp_gs_pow2_t && sub64_c_wg) {
                                    div_r_cur += 16u;
                                    while (div_r_cur >= comp_gs_t) { div_r_cur -= comp_gs_t; ++div_q_cur; }
                                }
                            }
                        } else {
                            u32 lane_c = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                            u32 rm_c = tile_m * 16u + lane_c;
                            u32 cb_s = __builtin_amdgcn_readfirstlane(v_c_base);
                            u32 bc_s = ((n_chunks - cb_s) < 64u) ? (n_chunks - cb_s) : 64u;
                            bool is_tr = (tr_step_s & 1u) != 0u;
                            if (lane_c < 16u && (is_tr || s_g < bc_s)) {
                                if (rm_c < M) {
                                    u32 ti = __builtin_amdgcn_readfirstlane(s_g);
                                    u32 tr_base = ((tr_step_s & 65536u) != 0u) ? 64u : 0u;
                                    if (is_tr) {
                                        my_chunk_f32 = lds.chunk_f32[tr_base + 2u * ti][lane_c];
                                        op_fl = 256u;
                                    }
                                    if (!is_tr || (2u * ti + 1u < ((tr_step_s >> 8u) & 0xFFu))) {
                                        term_f32 = lds.chunk_f32[is_tr ? (tr_base + 2u * ti + 1u) : ti][lane_c];
                                        op_fl |= 2u;
                                    }
                                }
                            } else if (lane_c < 16u) {
                                u32 sub = s_g - bc_s;
                                if (sub == 0u) {
                                    if (rm_c < M && (s_pq_cfg & 2u) != 0u) {
                                        CGPtr<u32> row_sc_ptr = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO);
                                        if (row_sc_ptr != nullptr) {
                                            term_f32 = my_chunk_f32;
                                            m_ptr = row_sc_ptr;
                                            m_idx = rm_c;
                                            m_dt = mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG] & 0xFFu;
                                            op_fl = 1u | 4u;
                                        }
                                    }
                                } else if (sub == 1u) {
                                    u32 ep_ps_sig = unpack_ep_lane_rdna4(v_ep_pack, 4u);
                                    u32 ep_ps_ef  = unpack_ep_lane_rdna4(v_ep_pack, 5u);
                                    if (rm_c < M && !(ep_ps_sig == 0x80000000u && ep_ps_ef == 1u)) {
                                        u32 ps_flags = ep_ps_ef >> 16u;
                                        i32 ps_exp2 = unpack_i16_from_lo16(ep_ps_ef & 0xFFFFu);
                                        u32 ps_sgn = ((ps_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 0x80000000u : 0u;
                                        bool is_nan_ps = (ps_flags & LSI4_POST_SCALE_RT_FLAG_NAN) != 0u;
                                        bool is_inf_ps = (ps_flags & LSI4_POST_SCALE_RT_FLAG_INF) != 0u;
                                        bool is_zero_ps = ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u) || (ep_ps_sig == 0u);
                                        if (is_nan_ps || is_inf_ps || is_zero_ps) {
                                            term_f32 = my_chunk_f32;
                                            mul_rhs = is_nan_ps ? 0x7FC00000u : (is_inf_ps ? (0x7F800000u | ps_sgn) : ps_sgn);
                                            op_fl = 16u | 4u;
                                        } else {
                                            conv_d = (ps_sgn != 0u) ? -(i64)(u64)ep_ps_sig : (i64)(u64)ep_ps_sig;
                                            conv_e = ps_exp2 - 32;
                                            do_conv_f32 = true;
                                            mul_rhs = my_chunk_f32;
                                            op_fl = 16u | 4u;
                                        }
                                    }
                                } else {
                                    CGPtr<u32> ep_bi = ptr_from_g_u32_pair_rdna4(
                                        unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
                                    GPtr<u32> ep_ou = mut_ptr_from_g_u32_pair_rdna4(
                                        unpack_ep_lane_rdna4(v_ep_pack, 2u), unpack_ep_lane_rdna4(v_ep_pack, 3u));
                                    u32 ep_dt   = unpack_ep_lane_rdna4(v_ep_pack, 6u);
                                    u32 ep_fl   = unpack_ep_lane_rdna4(v_ep_pack, 7u);
                                    u32 ep_rstr = unpack_ep_lane_rdna4(v_ep_pack, 8u);
                                    u32 ep_tok  = TOK_N1 ? 0u : unpack_ep_lane_rdna4(v_ep_pack, 12u);
                                    u32 out_dtype  = (ep_dt >> 8u) & 0xFFu;
                                    u32 bias_dtype = (ep_dt >> 16u) & 0xFFu;
                                    u32 out_odd    = (ep_dt >> 24u) & 1u;
                                    u32 eff_stride = (ep_rstr >= out_odd + M) ? ep_rstr : (out_odd + M);
                                    u32 dst_idx    = (TOK_N1 ? 0u : (ep_tok * eff_stride)) + out_odd + rm_c;
                                    bool acc_mode  = (ep_fl & LSI4_MC_CALL_ACCUMULATE) != 0u;
                                    if (sub <= 3u) {
                                        bool is_bi = (sub == 2u);
                                        if (rm_c < M && (is_bi ? (ep_bi != nullptr && bias_dtype != 0u) : acc_mode)) {
                                            m_ptr = is_bi ? ep_bi : (CGPtr<u32>)ep_ou;
                                            m_idx = is_bi ? rm_c : dst_idx;
                                            m_dt  = is_bi ? bias_dtype : out_dtype;
                                            op_fl = 64u | 2u;
                                        }
                                    } else {
                                        u32 enc = encode_f32_bits_to_out_rdna4(my_chunk_f32, out_dtype);
                                        store_out_row16_dpp_g_rdna4(ep_ou, dst_idx, enc, out_dtype, out_odd, acc_mode, lane_c, rm_c, M);
                                    }
                                }
                            }
                        }

                        if (merge_d != 0LL) {
                            sticky_acc = merge_acc_i64_fused_rdna4(sticky_acc, StickyAccI64{merge_d, merge_e});
                        }
                        if (conv_from_sticky) {
                            conv_d = sticky_acc.acc;
                            conv_e = sticky_acc.exp2;
                        }
                        if (do_conv_f32) {
                            term_f32 = rne_i64_exp2_to_f32_fast_rdna4(conv_d, conv_e);
                        }
                        asm volatile("" : "+v"(op_fl), "+v"(term_f32), "+v"(mul_rhs));
                        if ((op_fl & 225u) != 0u) {
                            mul_rhs = load_prequant_aux_f32_bits_rdna4(m_ptr, m_idx, m_dt);
                        }
                        if ((op_fl & 128u) != 0u) {
                            u32 e = opaque_u32_v((mul_rhs >> 23u) & 0xFFu);
                            u32 m = opaque_u32_v(mul_rhs & 0x007FFFFFu);
                            if ((mul_rhs & 0x7FFFFFFFu) != 0u && e < 0xFFu) {
                                u32 m_in = (e == 0u) ? m : (0x00800000u | m);
                                u32 lz = (u32)__builtin_clz(m_in | 1u) - 8u;
                                cur_s24 = (mul_rhs & 0x80000000u) | (m_in << lz);
                                cur_exp = (i32)((e == 0u) ? 1u : e) - 127 - (i32)lz;
                            }
                        }
                        if ((op_fl & 64u) != 0u) {
                            term_f32 = mul_rhs;
                        }
                        if ((op_fl & 17u) != 0u) {
                            term_f32 = ieee_f32_mul_rdna4(term_f32, mul_rhs);
                        }
                        if ((op_fl & 4u) != 0u) {
                            my_chunk_f32 = term_f32;
                        }
                        if ((op_fl & 2u) != 0u) {
                            my_chunk_f32 = ieee_f32_add_rdna4(my_chunk_f32, term_f32);
                        }
                        if ((op_fl & 256u) != 0u) {
                            u32 tr_base = ((tr_step_s & 65536u) != 0u) ? 64u : 0u;
                            lds.chunk_f32[tr_base + __builtin_amdgcn_readfirstlane(s_g)][opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 15u)] = my_chunk_f32;
                        }
                        if ((tr_step_s & 1u) != 0u) {
                            _wave32_lds_fence();
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }

                u32 lane_st = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                u32 rm_st = tile_m * 16u + lane_st;
                if (lane_st < 16u && rm_st < M) {
                    if (ph_u == 0u) {
                        lds.chunk_f32[s_coff][lane_st] = my_chunk_f32;
                    } else if (c_base + 64u < n_chunks) {
                        u32 b_slot_st = 64u + (use_ks64_sticky ? ((c_base >> 6u) & 15u) : 0u);
                        lds.chunk_f32[b_slot_st][lane_st] = my_chunk_f32;
                    }
                }
                v_coff = opaque_u32_v(s_coff + ((ph_u == 0u) ? 8u : 1u));
            }

            if (ph_u == 0u) {
                _strict_barrier();
                if (wave_id != 0u) break;
            }
            v_pq_ph = opaque_u32_v(ph_u + 1u);
        }

        u32 c_base_end = __builtin_amdgcn_readfirstlane(v_c_base);
        if (c_base_end + 64u < n_chunks) {
            _strict_barrier();
        }
        v_c_base = opaque_u32_v(c_base_end + 64u);
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// Multi-token (N > 1) raw unswizzled pre-quantized Matrix-Core decode GEMV (INT8, INT4, NVFP4, FP8).
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_prequant_sig24_rdna4<0u, false>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_prequant_raw(
    CGPtr<u32> __restrict__ p,
    CGPtr<u32> __restrict__ mp,
    CGPtr<u32> __restrict__ lut,
    CGPtr<u32> __restrict__ xn,
    CGPtr<u32> __restrict__ bi,
    GPtr<u32> __restrict__ ou,
    u32 ps_sig,
    u32 ps_ef,
    u32 M,
    u32 N,
    u32 K,
    u32 dt,
    u32 cf,
    u32 rstr
) {
    __lds Rdna4FusedGemvPqLds lds;
    run_fused_gemv_prequant_sig24_rdna4<0u, false>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Multi-token (N > 1) swizzled discrete integer / NVFP4 Matrix-Core decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_prequant_sig24_rdna4<1u, false>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_prequant_int_swiz(
    CGPtr<u32> __restrict__ p,
    CGPtr<u32> __restrict__ mp,
    CGPtr<u32> __restrict__ lut,
    CGPtr<u32> __restrict__ xn,
    CGPtr<u32> __restrict__ bi,
    GPtr<u32> __restrict__ ou,
    u32 ps_sig,
    u32 ps_ef,
    u32 M,
    u32 N,
    u32 K,
    u32 dt,
    u32 cf,
    u32 rstr
) {
    __lds Rdna4FusedGemvPqLds lds;
    run_fused_gemv_prequant_sig24_rdna4<1u, false>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Multi-token (N > 1) swizzled FP8 E4M3 Matrix-Core decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_prequant_sig24_rdna4<2u, false>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_prequant_fp8_swiz(
    CGPtr<u32> __restrict__ p,
    CGPtr<u32> __restrict__ mp,
    CGPtr<u32> __restrict__ lut,
    CGPtr<u32> __restrict__ xn,
    CGPtr<u32> __restrict__ bi,
    GPtr<u32> __restrict__ ou,
    u32 ps_sig,
    u32 ps_ef,
    u32 M,
    u32 N,
    u32 K,
    u32 dt,
    u32 cf,
    u32 rstr
) {
    __lds Rdna4FusedGemvPqLds lds;
    run_fused_gemv_prequant_sig24_rdna4<2u, false>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Multi-token (N > 1) pre-swizzled GPTQ/AWQ desc_act (.g_idx) Matrix-Core decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_prequant_sig24_rdna4<3u, false>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_prequant_gptq_gidx(
    CGPtr<u32> __restrict__ p,
    CGPtr<u32> __restrict__ mp,
    CGPtr<u32> __restrict__ lut,
    CGPtr<u32> __restrict__ xn,
    CGPtr<u32> __restrict__ bi,
    GPtr<u32> __restrict__ ou,
    u32 ps_sig,
    u32 ps_ef,
    u32 M,
    u32 N,
    u32 K,
    u32 dt,
    u32 cf,
    u32 rstr
) {
    __lds Rdna4FusedGemvPqLds lds;
    run_fused_gemv_prequant_sig24_rdna4<3u, false>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Single-token (N = 1) raw unswizzled pre-quantized 1-cycle V_DOT decode GEMV (sudot8 / sudot4).
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_prequant_sig24_rdna4<0u, true>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_prequant_raw_n1(
    CGPtr<u32> __restrict__ p,
    CGPtr<u32> __restrict__ mp,
    CGPtr<u32> __restrict__ lut,
    CGPtr<u32> __restrict__ xn,
    CGPtr<u32> __restrict__ bi,
    GPtr<u32> __restrict__ ou,
    u32 ps_sig,
    u32 ps_ef,
    u32 M,
    u32 N,
    u32 K,
    u32 dt,
    u32 cf,
    u32 rstr
) {
    __lds Rdna4FusedGemvPqLds lds;
    run_fused_gemv_prequant_sig24_rdna4<0u, true>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Single-token (N = 1) swizzled discrete integer / NVFP4 1-cycle V_DOT decode GEMV (sudot4).
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_prequant_sig24_rdna4<1u, true>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_prequant_int_swiz_n1(
    CGPtr<u32> __restrict__ p,
    CGPtr<u32> __restrict__ mp,
    CGPtr<u32> __restrict__ lut,
    CGPtr<u32> __restrict__ xn,
    CGPtr<u32> __restrict__ bi,
    GPtr<u32> __restrict__ ou,
    u32 ps_sig,
    u32 ps_ef,
    u32 M,
    u32 N,
    u32 K,
    u32 dt,
    u32 cf,
    u32 rstr
) {
    __lds Rdna4FusedGemvPqLds lds;
    run_fused_gemv_prequant_sig24_rdna4<1u, true>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Single-token (N = 1) swizzled FP8 E4M3 1-cycle V_DOT decode GEMV (sudot4).
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_prequant_sig24_rdna4<2u, true>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_prequant_fp8_swiz_n1(
    CGPtr<u32> __restrict__ p,
    CGPtr<u32> __restrict__ mp,
    CGPtr<u32> __restrict__ lut,
    CGPtr<u32> __restrict__ xn,
    CGPtr<u32> __restrict__ bi,
    GPtr<u32> __restrict__ ou,
    u32 ps_sig,
    u32 ps_ef,
    u32 M,
    u32 N,
    u32 K,
    u32 dt,
    u32 cf,
    u32 rstr
) {
    __lds Rdna4FusedGemvPqLds lds;
    run_fused_gemv_prequant_sig24_rdna4<2u, true>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Single-token (N = 1) pre-swizzled GPTQ/AWQ desc_act (.g_idx) 1-cycle V_DOT decode GEMV (sudot4).
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_prequant_sig24_rdna4<3u, true>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_prequant_gptq_gidx_n1(
    CGPtr<u32> __restrict__ p,
    CGPtr<u32> __restrict__ mp,
    CGPtr<u32> __restrict__ lut,
    CGPtr<u32> __restrict__ xn,
    CGPtr<u32> __restrict__ bi,
    GPtr<u32> __restrict__ ou,
    u32 ps_sig,
    u32 ps_ef,
    u32 M,
    u32 N,
    u32 K,
    u32 dt,
    u32 cf,
    u32 rstr
) {
    __lds Rdna4FusedGemvPqLds lds;
    run_fused_gemv_prequant_sig24_rdna4<3u, true>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

#pragma clang diagnostic pop
