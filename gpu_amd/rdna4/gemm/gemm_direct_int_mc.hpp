// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/gemm/gemm_direct_int_mc.hpp — Stage 2A (RDNA 4 Wave32): Pure-Integer 32-Bit
// Matrix-Core Horner Accumulators, Coalesced LDS Sticky-I64 / Sticky-U128 Epilogue Helpers, and
// Fourteen Template-Specialized Decode (N <= 16) & Prefill (N > 16) Raw, Direct-Load, Sparse, and
// Companion-Scaled Tiled GEMM Entrypoints.
//
// What this module computes:
//   1. GEMM K-step merge and Matrix-Core Horner accumulators (merge_step_lds_acc_rdna4,
//      accum_wmma_iu4_k32_i64_rdna4, accum_swmmac_iu4_k64_i64_rdna4, accum_swmmac_iu8_k32_i64_rdna4)
//      plus single-VGPR epilogue scalar stashing and sticky-integer RNE output epilogues
//      (pack_mc_ep_scalars_rdna4, unpack_mc_ep_scalar_rdna4, finish_mc_spec_epilogue_rdna4).
//   2. Fourteen RDNA 4 (gfx1201, gfx1200, Wave32) pure-integer Matrix-Core GEMM entrypoints
//      specialized across Decode (N <= 16, 1 Wave32/WG, 0 barriers) vs Prefill (N > 16,
//      4 Wave32s/WG, stride-36 cooperative LDS activation staging) and disjoint format families:
//        - lsi4_v3_raw_mc_{gemm,prefill}_f32: Raw INT8, UINT8, INT4, UINT4, NVFP4, FP8 (E4M3).
//        - lsi4_v3_direct_mc_{gemm,prefill}_f32: Direct multi-slice subformats 10, 12, 14, 20 (i64).
//        - lsi4_v3_direct_fp32_{dec,pre}_f32: Direct 24..32-bit subformats 13, 15, 17 (FP32 u128).
//        - lsi4_v3_sparse_mc_{gemm,prefill}_f32: 4-bit sparse / dense subformats 1, 2, 3, 4, 6 (i64).
//        - lsi4_v3_spi8_mc_{dec,pre}_f32: 8-bit sparse / NVFP4 / hybrid subformats 5, 7, 8, 9, 11 (i64).
//        - lsi4_v3_comp_mc_{dec,pre}_f32: Sub-64 companion dense subformats 2, 7, 8, 10, 12, 13, 15, 17, 25 (u128).
//        - lsi4_v3_csp_mc_{dec,pre}_f32: Sub-64 companion 2-of-4 sparse subformats 1, 9, 20 (u128).
//
// Why its math is exact:
//   Every inner dot product executes on pure 32-bit integer Matrix-Core instructions
//   (v_wmma_i32_16x16x16_iu8, v_wmma_i32_16x16x32_iu4, v_swmmac_i32_16x16x64_iu4,
//   v_swmmac_i32_16x16x32_iu8) with zero True16 (.l/.h) sub-register ops and zero floating-point
//   FMA/division instructions. Multi-limb slices combine via exact radix-256 shifts in 64-bit
//   integers and merge into StickyAccI64 (62-bit) or StickySuperAccI128 (126-bit) before a single
//   IEEE-754 ties-to-even output conversion.
//
// Used by:
//   - Included by gpu_amd/rdna4/gemm/gemm_dyadic_strict_fallback.hpp and gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/linear_executor.rs.
//
// Calls:
//   - Shared RDNA 4 primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp (which transitively
//     imports raw_act_loaders.hpp, vop3p_float_unpack.hpp, and vdot_and_wmma_ops.hpp).

#include "../common/fp32_u128_epilogue.hpp"

// ============================================================================
// 1. Shared Pure-Integer GEMM K-Step LDS Merge, Horner Accumulators & Epilogue
// ============================================================================

// Scalar-field 8-element u64 struct (avoids LLVM ext_vector_type extractelement/insertelement -> 0 v_movrel).
struct Rdna4AccHi8 {
    u64 e0, e1, e2, e3, e4, e5, e6, e7;
};

static __attribute__((always_inline)) i64 select_i64x8_elem_rdna4(const i64x8& v, u32 idx) {
    u32 iv = opaque_u32_v(idx);
    i64 e01 = ((iv & 1u) != 0u) ? v[1] : v[0];
    i64 e23 = ((iv & 1u) != 0u) ? v[3] : v[2];
    i64 e45 = ((iv & 1u) != 0u) ? v[5] : v[4];
    i64 e67 = ((iv & 1u) != 0u) ? v[7] : v[6];
    i64 e03 = ((iv & 2u) != 0u) ? e23 : e01;
    i64 e47 = ((iv & 2u) != 0u) ? e67 : e45;
    return ((iv & 4u) != 0u) ? e47 : e03;
}

static __attribute__((always_inline)) u64 read_acc_hi8_rdna4(const Rdna4AccHi8& a, u32 idx) {
    u32 iv = opaque_u32_v(idx);
    u64 e01 = ((iv & 1u) != 0u) ? a.e1 : a.e0;
    u64 e23 = ((iv & 1u) != 0u) ? a.e3 : a.e2;
    u64 e45 = ((iv & 1u) != 0u) ? a.e5 : a.e4;
    u64 e67 = ((iv & 1u) != 0u) ? a.e7 : a.e6;
    u64 e03 = ((iv & 2u) != 0u) ? e23 : e01;
    u64 e47 = ((iv & 2u) != 0u) ? e67 : e45;
    return ((iv & 4u) != 0u) ? e47 : e03;
}

static __attribute__((always_inline)) void write_acc_hi8_rdna4(Rdna4AccHi8& a, u32 idx, u64 val) {
    u32 iv = opaque_u32_v(idx);
    a.e0 = (iv == 0u) ? val : a.e0;
    a.e1 = (iv == 1u) ? val : a.e1;
    a.e2 = (iv == 2u) ? val : a.e2;
    a.e3 = (iv == 3u) ? val : a.e3;
    a.e4 = (iv == 4u) ? val : a.e4;
    a.e5 = (iv == 5u) ? val : a.e5;
    a.e6 = (iv == 6u) ? val : a.e6;
    a.e7 = (iv == 7u) ? val : a.e7;
}

// Template-specialized K-step merge into coalesced LDS accumulators:
//   - HAS_TILE_SCALE == false eliminates tile scale loading on raw passthrough.
//   - HAS_SUB64_COMP == false eliminates companion scale/qzeros code on standard kernels.
//   - USE_U128 == true uses 128-bit (2 x u64) StickySuperAccI128 for FP32 accumulation.
template <bool IS_PREFILL, bool USE_U128, bool HAS_TILE_SCALE, bool HAS_SUB64_COMP, bool DOT_LOCAL_IDX = false, bool DEC_R4_LDS_HI = false>
static __attribute__((always_inline)) void merge_step_lds_acc_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* mc_plan_u32,
    u32 tid,
    u32 r_beg,
    i64x8 dot_a,
    u32 rem_lo4,
    u32 rem_hi4,
    bool b0_any,
    bool tok_valid,
    bool sx_zero,
    i32 sx16_exp,
    i32 base_shift,
    const u32* sc_base_u32,
    u32 scale_fmt,
    u32 subfmt_id,
    u32 native_dtype,
    u32 sc_slot,
    bool sub64_comp_rt,
    u32 kg16,
    i32 sum_q_g,
    i32 unit_q_exp,
    u32 tile_m,
    u32 half,
    u32 M,
    u32 K,
    bool u4_shift8_adj,
    Rdna4AccHi8* acc_hi_dec_ptr = nullptr
) {
    bool do_sub64 = HAS_SUB64_COMP && sub64_comp_rt;
    u32 comp_sc_cols = 1u;
    u32 s_mode = 0u, s_dt = 0u, z_dt = 0u, gs = 16u, bn = 16u, g_col = 0u;
    bool gptq_p1 = false, use_qz_w8 = false;
    u32 s_safe_kg = __builtin_amdgcn_readfirstlane((kg16 < K) ? kg16 : 0u);
    u32 num_blks16 = __builtin_amdgcn_readfirstlane((K + 15u) >> 4u);
    u32 s_kg_div_gs = 0u;

    if constexpr (HAS_SUB64_COMP) {
        if (do_sub64) {
            const u32* mp_mg = mc_plan_u32;
            asm volatile("" : "+s"(mp_mg) :: "memory");
            const u32* comp_gi_u32 = load_desc_ptr_u32_v3(mp_mg, 6u);
            u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(mp_mg[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
            u32 comp_gs_pk = __builtin_amdgcn_readfirstlane(mp_mg[LSI4_MC_WORD_GROUP_SIZE_PACKED]);
            comp_sc_cols = __builtin_amdgcn_readfirstlane(mp_mg[LSI4_MC_WORD_SCALE_COLS]);
            bool g_idx_per_g16 = (__builtin_amdgcn_readfirstlane(mp_mg[LSI4_MC_WORD_STATIC_FLAGS]) & LSI4_MC_STATIC_GIDX_PER_G16) != 0u;
            s_mode = (comp_cfg0 >> 16u) & 0xFFu;
            s_dt = comp_cfg0 & 0xFFu;
            z_dt = (comp_cfg0 >> 8u) & 0xFFu;
            gptq_p1 = ((comp_cfg0 >> 24u) & 1u) != 0u;
            gs = comp_gs_pk & 0xFFFFu;
            if (gs == 0u) gs = 16u;
            bn = comp_gs_pk >> 16u;
            if (bn == 0u) bn = gs;
            s_kg_div_gs = (s_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV || (comp_gi_u32 == nullptr && (s_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ || s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ)))
                ? div_u32_pure_int(s_safe_kg, gs)
                : 0u;
            g_col = (comp_gi_u32 != nullptr)
                ? __builtin_amdgcn_readfirstlane(g_idx_per_g16 ? comp_gi_u32[s_safe_kg >> 4u] : comp_gi_u32[s_safe_kg])
                : s_kg_div_gs;
            use_qz_w8 = z_dt != 0u
                && (s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ || gptq_p1)
                && ((tile_m * 16u + half * 8u) < M);
        }
    } else {
        (void)mc_plan_u32;
    }

    constexpr u32 R_CNT = (!IS_PREFILL && DEC_R4_LDS_HI) ? 4u : rdna4_mc_r_step<IS_PREFILL, USE_U128>();
    #pragma clang loop unroll(disable)
    for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
        u32 r = r_beg + r_loc;
        u32 r16 = half * 8u + r;
        u32 rm = tile_m * 16u + r16;
        if constexpr (HAS_SUB64_COMP) {
            if (do_sub64 && (rm >= M || kg16 >= K)) {
                continue;
            }
        }
        u32 dot_idx = DOT_LOCAL_IDX ? r_loc : r;
        u32 rem_r = (dot_idx < 4u) ? ((rem_lo4 >> (dot_idx * 8u)) & 0xFFu) : ((rem_hi4 >> ((dot_idx - 4u) * 8u)) & 0xFFu);

        if constexpr (USE_U128) {
            StickySuperAccI128 dg = (!tok_valid || sx_zero)
                ? sticky_superacc_i128_zero()
                : horner_i64_rem8_to_u128_rdna4(select_i64x8_elem_rdna4(dot_a, dot_idx), rem_r, b0_any, sx16_exp, base_shift);
            if constexpr (HAS_TILE_SCALE) {
                if ((dg.hi | dg.lo) != 0ULL && scale_fmt != LSI4_GPU_TILE_SCALE_NONE) {
                    if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = (sc_base_u32[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu;
                        if (e_top == 0u) {
                            dg = sticky_superacc_i128_zero();
                        } else {
                            dg.exp2 += (i32)e_top - exp8_16_bias_for_subfmt_rdna4(subfmt_id, native_dtype);
                        }
                    } else if constexpr (!HAS_SUB64_COMP) {
                        dg = scale_u128_f32_bits_compact(dg, load_tile_scale_bits_at(sc_base_u32, scale_fmt, r16, sc_slot));
                    }
                }
            }
            if constexpr (HAS_SUB64_COMP) {
                #pragma clang loop unroll(disable)
                for (u32 sub_op = 0u; sub_op < 2u; ++sub_op) {
                    u32 sc_b = 0x3F800000u;
                    if (sub_op == 0u) {
                        if constexpr (HAS_TILE_SCALE) {
                            if ((dg.hi | dg.lo) != 0ULL
                                && scale_fmt != LSI4_GPU_TILE_SCALE_NONE
                                && scale_fmt != LSI4_GPU_TILE_SCALE_EXP8_16) {
                                sc_b = load_tile_scale_bits_at(sc_base_u32, scale_fmt, r16, sc_slot);
                            }
                        }
                    } else {
                        const u32* mp_sc = mc_plan_u32;
                        asm volatile("" : "+s"(mp_sc));
                        const u32* comp_sc_u32 = load_desc_ptr_u32_v3(mp_sc, 2u);
                        if (do_sub64 && comp_sc_u32 != nullptr && s_mode != LSI4_GPU_COMP_SCALE_NONE && (dg.hi | dg.lo) != 0ULL) {
                            u32 s_idx = 0u;
                            if (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW) s_idx = rm;
                            else if (s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16 || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4 || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) s_idx = rm * num_blks16 + (s_safe_kg >> 4u);
                            else if (s_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) {
                                u32 rm_h = __builtin_amdgcn_readfirstlane(tile_m * 16u + r);
                                s_idx = div_u32_pure_int(opaque_u32_v(rm_h + (half << 3u)), bn) * comp_sc_cols + s_kg_div_gs;
                            }
                            else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) s_idx = rm * comp_sc_cols + g_col;
                            else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) s_idx = g_col * M + rm;
                            sc_b = load_any_f32_bits_rdna4(comp_sc_u32, s_idx, s_dt);
                        }
                    }
                    if (sc_b != 0x3F800000u && (dg.hi | dg.lo) != 0ULL) {
                        dg = scale_u128_f32_bits_compact(dg, sc_b);
                    }
                    StickySuperAccI128 lhs_m = sticky_superacc_i128_zero();
                    bool do_merge = false;
                    if (sub_op == 0u) {
                        if (do_sub64) {
                            const u32* mp_qz = mc_plan_u32;
                            asm volatile("" : "+s"(mp_qz));
                            const u32* comp_qz_u32 = load_desc_ptr_u32_v3(mp_qz, 4u);
                            bool qz_row = use_qz_w8 && comp_qz_u32 != nullptr;
                            if (native_dtype != LSI4_GPU_DTYPE_NVFP4 && (qz_row || (comp_qz_u32 != nullptr && z_dt != 0u) || u4_shift8_adj)) {
                                i32 izp = 0;
                                if (qz_row) {
                                    u32 qz_w8_row = comp_qz_u32[g_col * ((M + 7u) >> 3u) + (tile_m * 2u + half)];
                                    izp = (i32)opaque_u32_v((qz_w8_row >> (r * 4u)) & 0xFu) + (gptq_p1 ? 1 : 0);
                                } else if (comp_qz_u32 != nullptr && z_dt != 0u) {
                                    u32 z_idx = (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW || (s_mode == LSI4_GPU_COMP_SCALE_NONE && comp_sc_cols <= 1u))
                                              ? rm : (rm * comp_sc_cols + g_col);
                                    izp = load_qzero_i32_rdna4(comp_qz_u32, z_idx, z_dt);
                                }
                                if (u4_shift8_adj) izp -= 8;
                                lhs_m = sticky_superacc_i128_from_i64(-(i64)izp * (i64)sum_q_g, unit_q_exp);
                                do_merge = ((lhs_m.hi | lhs_m.lo) != 0ULL);
                            }
                        }
                    } else if ((dg.hi | dg.lo) != 0ULL || sc_b == 0u) {
                        u32 cur_s = 0u; i32 cur_e = 0;
                        u64 cur_hi = 0ULL;
                        if constexpr (IS_PREFILL) {
                            unpack_u128_se(lds.acc_se[r_loc][tid], cur_s, cur_e);
                            cur_hi = lds.acc_hi[r_loc][tid];
                        } else {
                            unpack_u128_se16_slot(lds.acc_se_pk[r_loc >> 1u][tid], r_loc & 1u, cur_s, cur_e);
                            cur_hi = DEC_R4_LDS_HI ? lds.acc_lo[4u + r_loc][tid] : read_acc_hi8_rdna4(*acc_hi_dec_ptr, r_loc);
                        }
                        lhs_m = StickySuperAccI128{cur_s, 0u, cur_hi, lds.acc_lo[r_loc][tid], cur_e};
                        do_merge = true;
                    }
                    if (do_merge && (sub_op == 0u || (dg.hi | dg.lo) != 0ULL)) {
                        dg = sticky_superacc_i128_merge(lhs_m, dg);
                        if (sub_op == 1u) {
                            lds.acc_lo[r_loc][tid] = dg.lo;
                            if constexpr (IS_PREFILL) {
                                lds.acc_hi[r_loc][tid] = dg.hi;
                                lds.acc_se[r_loc][tid] = pack_u128_se(dg.sign, dg.exp2);
                            } else {
                                if constexpr (DEC_R4_LDS_HI) lds.acc_lo[4u + r_loc][tid] = dg.hi;
                                else write_acc_hi8_rdna4(*acc_hi_dec_ptr, r_loc, dg.hi);
                                lds.acc_se_pk[r_loc >> 1u][tid] = write_u128_se16_slot(
                                    lds.acc_se_pk[r_loc >> 1u][tid], r_loc & 1u, dg.sign, dg.exp2);
                            }
                        }
                    }
                }
            } else {
                if ((dg.hi | dg.lo) != 0ULL) {
                    u32 cur_s = 0u; i32 cur_e = 0;
                    u64 cur_hi = 0ULL;
                    if constexpr (IS_PREFILL) {
                        (void)acc_hi_dec_ptr;
                        unpack_u128_se(lds.acc_se[r_loc][tid], cur_s, cur_e);
                        cur_hi = lds.acc_hi[r_loc][tid];
                    } else {
                        unpack_u128_se16_slot(lds.acc_se_pk[r_loc >> 1u][tid], r_loc & 1u, cur_s, cur_e);
                        cur_hi = DEC_R4_LDS_HI ? lds.acc_lo[4u + r_loc][tid] : read_acc_hi8_rdna4(*acc_hi_dec_ptr, r_loc);
                    }
                    StickySuperAccI128 cur{cur_s, 0u, cur_hi, lds.acc_lo[r_loc][tid], cur_e};
                    StickySuperAccI128 m = sticky_superacc_i128_merge(cur, dg);
                    lds.acc_lo[r_loc][tid] = m.lo;
                    if constexpr (IS_PREFILL) {
                        lds.acc_hi[r_loc][tid] = m.hi;
                        lds.acc_se[r_loc][tid] = pack_u128_se(m.sign, m.exp2);
                    } else {
                        if constexpr (DEC_R4_LDS_HI) lds.acc_lo[4u + r_loc][tid] = m.hi;
                        else write_acc_hi8_rdna4(*acc_hi_dec_ptr, r_loc, m.hi);
                        lds.acc_se_pk[r_loc >> 1u][tid] = write_u128_se16_slot(
                            lds.acc_se_pk[r_loc >> 1u][tid], r_loc & 1u, m.sign, m.exp2);
                    }
                }
            }
        } else {
            (void)acc_hi_dec_ptr;
            StickyAccI64 dg = (!tok_valid || sx_zero)
                ? sticky_acc_i64_zero()
                : horner_i64_rem8_to_sticky_rdna4(select_i64x8_elem_rdna4(dot_a, dot_idx), rem_r, b0_any, sx16_exp, base_shift);
            if constexpr (HAS_TILE_SCALE) {
                if (dg.acc != 0LL && scale_fmt != LSI4_GPU_TILE_SCALE_NONE) {
                    if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = (sc_base_u32[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu;
                        if (e_top == 0u) {
                            dg = sticky_acc_i64_zero();
                        } else {
                            dg.exp2 += (i32)e_top - exp8_16_bias_for_subfmt_rdna4(subfmt_id, native_dtype);
                        }
                    } else if constexpr (!HAS_SUB64_COMP) {
                        dg = scale_sticky_f32_bits_compact(dg, load_tile_scale_bits_at(sc_base_u32, scale_fmt, r16, sc_slot));
                    }
                }
            }

            if constexpr (HAS_SUB64_COMP) {
                #pragma clang loop unroll(disable)
                for (u32 sub_op = 0u; sub_op < 2u; ++sub_op) {
                    u32 sc_b = 0x3F800000u;
                    StickyAccI64 lhs_m = sticky_acc_i64_zero();
                    bool do_merge = false;
                    if (sub_op == 0u) {
                        if constexpr (HAS_TILE_SCALE) {
                            if (dg.acc != 0LL && scale_fmt != LSI4_GPU_TILE_SCALE_NONE && scale_fmt != LSI4_GPU_TILE_SCALE_EXP8_16) {
                                sc_b = load_tile_scale_bits_at(sc_base_u32, scale_fmt, r16, sc_slot);
                            }
                        }
                        if (do_sub64) {
                            const u32* mp_qz = mc_plan_u32;
                            asm volatile("" : "+s"(mp_qz));
                            const u32* comp_qz_u32 = load_desc_ptr_u32_v3(mp_qz, 4u);
                            bool qz_row = use_qz_w8 && comp_qz_u32 != nullptr;
                            if (native_dtype != LSI4_GPU_DTYPE_NVFP4 && (qz_row || (comp_qz_u32 != nullptr && z_dt != 0u) || u4_shift8_adj)) {
                                i32 izp = 0;
                                if (qz_row) {
                                    u32 qz_w8_row = comp_qz_u32[g_col * ((M + 7u) >> 3u) + (tile_m * 2u + half)];
                                    izp = (i32)opaque_u32_v((qz_w8_row >> (r * 4u)) & 0xFu) + (gptq_p1 ? 1 : 0);
                                } else if (comp_qz_u32 != nullptr && z_dt != 0u) {
                                    u32 z_idx = (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW || (s_mode == LSI4_GPU_COMP_SCALE_NONE && comp_sc_cols <= 1u))
                                              ? rm : (rm * comp_sc_cols + g_col);
                                    izp = load_qzero_i32_rdna4(comp_qz_u32, z_idx, z_dt);
                                }
                                if (u4_shift8_adj) izp -= 8;
                                lhs_m = sticky_acc_i64_from_i64(-(i64)izp * (i64)sum_q_g, unit_q_exp);
                                do_merge = (lhs_m.acc != 0LL);
                            }
                        }
                    } else {
                        const u32* mp_sc = mc_plan_u32;
                        asm volatile("" : "+s"(mp_sc));
                        const u32* comp_sc_u32 = load_desc_ptr_u32_v3(mp_sc, 2u);
                        if (do_sub64 && comp_sc_u32 != nullptr && s_mode != LSI4_GPU_COMP_SCALE_NONE && dg.acc != 0LL) {
                            u32 s_idx = 0u;
                            if (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW) s_idx = rm;
                            else if (s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16 || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4 || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) s_idx = rm * num_blks16 + (s_safe_kg >> 4u);
                            else if (s_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) {
                                u32 rm_h = __builtin_amdgcn_readfirstlane(tile_m * 16u + r);
                                s_idx = div_u32_pure_int(opaque_u32_v(rm_h + (half << 3u)), bn) * comp_sc_cols + s_kg_div_gs;
                            }
                            else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) s_idx = rm * comp_sc_cols + g_col;
                            else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) s_idx = g_col * M + rm;
                            sc_b = load_any_f32_bits_rdna4(comp_sc_u32, s_idx, s_dt);
                        }
                        if (dg.acc != 0LL || sc_b == 0u) {
                            lhs_m = StickyAccI64{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                            do_merge = true;
                        }
                    }
                    if (sc_b != 0x3F800000u && dg.acc != 0LL) {
                        dg = scale_sticky_f32_bits_compact(dg, sc_b);
                    }
                    if (do_merge && (sub_op == 0u || dg.acc != 0LL)) {
                        dg = sticky_acc_i64_merge(lhs_m, dg);
                        if (sub_op == 1u) {
                            lds.acc_sig[r_loc][tid] = dg.acc;
                            lds.acc_exp_pk[r_loc >> 1u][tid] = write_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u, dg.exp2);
                        }
                    }
                }
            } else {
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

// Compact low-VGPR 32-column dense 4-bit Matrix-Core Horner accumulator (unified 2-pass loop).
static __attribute__((always_inline)) void accum_wmma_iu4_k32_i64_rdna4(
    i64x8& dst_dot,
    u32 sign_w,
    i32x2 va_s,
    const u32* act_rec,
    u32 s,
    u32 half,
    bool any_n2,
    bool use_24b,
    bool tok_valid,
    u32 p_shl,
    i64 u4_bias_aligned
) {
    u32 w_active_s = __builtin_amdgcn_ballot_w32((va_s[0] | va_s[1]) != 0);
    if (w_active_s == 0u && u4_bias_aligned == 0LL) {
        return;
    }
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
    u32 idx = s * 2u + half;
    u32 n_passes = use_24b ? 2u : 1u;
    #pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < n_passes; ++pass) {
        u32 sl_beg = pass * 4u;
        u32 sl_end = (pass == 0u) ? 4u : 6u;
        i32x8 acc = zero_c;
        #pragma clang loop unroll(disable)
        for (u32 sl = sl_beg; sl < sl_end; ++sl) {
            if (sl > sl_beg) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) acc[r] = shl_i32_safe(acc[r], 4u);
            }
            if (sl != 3u || any_n2) {
                i32x2 vns = tok_valid ? ((const i32x2*)ptr_add_u32_masked(act_rec, LSI4_RDNA4_ACT_IU4_N5_OFF + sl * 8u))[idx] : (i32x2){0, 0};
                if (sl == 0u) {
                    acc = (sign_w != 0u)
                        ? __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(1, va_s, 1, vns, acc, 0)
                        : __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(0, va_s, 1, vns, acc, 0);
                } else {
                    acc = (sign_w != 0u)
                        ? __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(1, va_s, 0, vns, acc, 0)
                        : __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(0, va_s, 0, vns, acc, 0);
                }
            }
        }
        u32 cur_shl = p_shl + ((pass == 0u && use_24b) ? 8u : 0u);
        i64 b_add = (pass == 0u) ? u4_bias_aligned : 0LL;
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            dst_dot[r] += shl_i64_safe((i64)acc[r], cur_shl) + b_add;
        }
    }
}

// Low-VGPR 64-column sparse/even-odd 4-bit SWMMAC accumulator (unified 2-pass loop).
static __attribute__((always_inline)) void accum_swmmac_iu4_k64_i64_rdna4(
    i64x8& dst_dot,
    u32 sign_w,
    i32x2 va,
    i32 vidx,
    const u32* act_rec,
    u32 p_shl,
    u32 half,
    bool any_n2,
    bool use_24b,
    bool tok_valid,
    u32 w_active_s
) {
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
    u32 n_passes = use_24b ? 2u : 1u;
    #pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < n_passes; ++pass) {
        u32 sl_beg = pass * 4u;
        u32 sl_end = (pass == 0u) ? 4u : 6u;
        i32x8 acc = zero_c;
        #pragma clang loop unroll(disable)
        for (u32 sl = sl_beg; sl < sl_end; ++sl) {
            if (sl > sl_beg) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) acc[r] = shl_i32_safe(acc[r], 4u);
            }
            if (sl != 3u || any_n2) {
                i32x4 vns = tok_valid ? ((const i32x4*)ptr_add_u32_masked(act_rec, LSI4_RDNA4_ACT_IU4_N5_OFF + sl * 8u))[half] : (i32x4){0, 0, 0, 0};
                if (sl == 0u) {
                    acc = (sign_w != 0u)
                        ? swmmac_iu4_s1b1_cond_asm(va, vns, acc, vidx, w_active_s)
                        : swmmac_iu4_s0b1_cond_asm(va, vns, acc, vidx, w_active_s);
                } else {
                    acc = (sign_w != 0u)
                        ? swmmac_iu4_s1b0_cond_asm(va, vns, acc, vidx, w_active_s)
                        : swmmac_iu4_s0b0_cond_asm(va, vns, acc, vidx, w_active_s);
                }
            }
        }
        u32 cur_shl = p_shl + ((pass == 0u && use_24b) ? 8u : 0u);
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            dst_dot[r] += shl_i64_safe((i64)acc[r], cur_shl);
        }
    }
}

// Low-VGPR 2-of-4 sparse 8-bit SWMMAC accumulator (accumulates each pass directly into dst_dot).
template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) void accum_swmmac_iu8_k32_i64_rdna4(
    i64x8& dst_dot,
    const i32x2* va_v2,
    const u32* aux_base_u32,
    __attribute__((address_space(3))) const Rdna4McSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* act_gmem,
    u32 sl_sp,
    u32 lane,
    u32 id16,
    u32 half,
    bool use_coop_lds,
    bool tok_valid,
    bool skip_b1,
    bool use_24b
) {
    u32 shift16 = (lane & 1u) << 4u;
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
    i32x4 z4 = {0, 0, 0, 0};
    u32 ho = half * 4u;
    u32 n_passes = use_24b ? 3u : (skip_b1 ? 1u : 2u);
    #pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < n_passes; ++pass) {
        if (pass == 1u && skip_b1) {
            continue;
        }
        i32x8 cur = zero_c;
        u32 act_off = pass * 16u;
        #pragma unroll
        for (u32 s = 0u; s < 2u; ++s) {
            i32x2 va_s = *ptr_add_u32_masked(va_v2, (sl_sp + s) * 32u + lane);
            u32 aux_w = opaque_u32_v(*ptr_add_u32_masked(aux_base_u32, s * 16u + (lane >> 1u)));
            i32 vidx_s = (i32)opaque_u32_v((aux_w >> shift16) & 0xFFFFu);
            i32x4 xb = z4;
            if (tok_valid) {
                if constexpr (IS_PREFILL) {
                    if (use_coop_lds && pass < 2u) {
                        u32 bo = act_off + s * 8u + ho;
                        xb = (i32x4){(i32)lds.act[id16][bo], (i32)lds.act[id16][bo + 1u],
                                     (i32)lds.act[id16][bo + 2u], (i32)lds.act[id16][bo + 3u]};
                    } else {
                        xb = ((const i32x4*)ptr_add_u32_masked(act_gmem, act_off))[s * 2u + half];
                    }
                } else {
                    (void)lds; (void)id16; (void)use_coop_lds; (void)ho;
                    xb = ((const i32x4*)ptr_add_u32_masked(act_gmem, act_off))[s * 2u + half];
                }
            }
            cur = (pass == 0u)
                ? __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(1, va_s, 1, xb, cur, vidx_s, 0)
                : __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(1, va_s, 0, xb, cur, vidx_s, 0);
        }
        u32 p_sh = ((pass == 0u) ? 8u : 0u) + ((use_24b && pass < 2u) ? 8u : 0u);
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            dst_dot[r] += shl_i64_safe((i64)cur[r], p_sh);
        }
    }
}

// Single-VGPR lane-multiplexed epilogue scalar stash (eliminates 14 live SGPRs across K-loop).
// Must be packed on wave-uniform EXEC = -1 and unpacked BEFORE any lane-divergent (tok_out < N) branch.
static __attribute__((always_inline)) u32 pack_mc_ep_scalars_rdna4(
    u32 lane,
    const u32* x_nat,
    const f32* x_h64,
    const u32* bias,
    u32* out,
    u32 ps_sig,
    u32 ps_ef,
    u32 dtypes,
    u32 call_flags,
    u32 out_rstr,
    u32 static_flags,
    bool per_row_comp_only
) {
    u64 p_xn = (u64)x_nat;
    u64 p_xh = (u64)x_h64;
    u64 p_bi = (u64)bias;
    u64 p_ou = (u64)out;
    u32 v = (lane == 0u) ? (u32)p_xn
          : ((lane == 1u) ? (u32)(p_xn >> 32u)
          : ((lane == 2u) ? (u32)p_xh
          : ((lane == 3u) ? (u32)(p_xh >> 32u)
          : ((lane == 4u) ? (u32)p_bi
          : ((lane == 5u) ? (u32)(p_bi >> 32u)
          : ((lane == 6u) ? (u32)p_ou
          : ((lane == 7u) ? (u32)(p_ou >> 32u)
          : ((lane == 8u) ? ps_sig
          : ((lane == 9u) ? ps_ef
          : ((lane == 10u) ? dtypes
          : ((lane == 11u) ? call_flags
          : ((lane == 12u) ? out_rstr
          : ((lane == 13u) ? static_flags
          : ((lane == 14u) ? (u32)per_row_comp_only : 0u))))))))))))));
    asm volatile("" : "+v"(v));
    return v;
}

static __attribute__((always_inline)) u32 unpack_mc_ep_scalar_rdna4(u32 v_ep_pack, u32 slot) {
    return unpack_ep_lane_rdna4(v_ep_pack, slot);
}

// Compact single-site pure-integer GEMM epilogue:
//   - Split-K / part active: writes StickySplitKPartI64 (non-FP32) or StickySplitKPartU128 (FP32).
//   - Split-K == 1: inline CSR + 56-bit integer post-scale + NaN/Inf/-0.0-safe RNE + strided store.
template <bool IS_PREFILL, bool USE_U128, bool HAS_PER_ROW_SC, bool DEC_R4_LDS_HI = false>
static __attribute__((always_inline)) void finish_mc_spec_epilogue_rdna4(
    __attribute__((address_space(3))) const Rdna4McSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* mc_plan_u32,
    const u32* ep_x_nat_u32,
    const u32* ep_x_h64_u32,
    const u32* ep_bias_u32,
    u32* ep_out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 dtypes_packed,
    u32 ep_flags,
    u32 tid,
    u32 r_beg,
    u32 static_flags,
    bool per_row_comp_only,
    u32 M,
    u32 N,
    u32 K,
    u32 num_b64,
    u32 tile_m,
    u32 half,
    u32 tok_n,
    u32 out_row_stride,
    const Rdna4AccHi8* acc_hi_dec_ptr = nullptr
) {
    u32 dt_ep = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 fl_ep = __builtin_amdgcn_readfirstlane(ep_flags);
    asm volatile("" : "+s"(dt_ep), "+s"(fl_ep) :: "memory");
    u32 sig_ep = opaque_u32_v(ps_sig32);
    u32 pef_ep = opaque_u32_v(ps_exp_flags);

    u32 raw_out_dt = (dt_ep >> 8u) & 0xFFu;
    u32 bias_dtype = (dt_ep >> 16u) & 0xFFu;
    u32 out_odd    = (dt_ep >> 24u) & 1u;
    u32 ep_kz      = __builtin_amdgcn_workgroup_id_z();

    bool is_splitk = ((fl_ep >> LSI4_MC_CALL_SPLITK_SHIFT) > 1u)
                  || ((fl_ep & LSI4_MC_CALL_WRITE_SPLITK_PART) != 0u);
    bool acc_mode = (fl_ep & LSI4_MC_CALL_ACCUMULATE) != 0u;
    bool write_rowmajor_typed = (fl_ep & LSI4_MC_CALL_WRITE_ROWMAJOR_TYPED) != 0u;
    bool part_u128 = USE_U128 || ((fl_ep & LSI4_MC_CALL_SPLITK_U128) != 0u);
    u32 out_dtype = write_rowmajor_typed ? raw_out_dt : LSI4_GPU_DTYPE_F32;
    bool is_f32_out = (out_dtype == LSI4_GPU_DTYPE_F32);
    bool is_f16_out = (out_dtype == LSI4_GPU_DTYPE_F16);
    u32 e_bits = is_f16_out ? 5u : 8u;
    u32 p_bits = is_f32_out ? 23u : (is_f16_out ? 10u : 7u);
    i32 rne_bias = is_f16_out ? 15 : 127;
    i32 rne_max_ne = is_f16_out ? 30 : 254;
    u32 sign_pos = is_f32_out ? 0x80000000u : 0x8000u;

    u32 rstr_v = opaque_u32_v(out_row_stride);
    u32 eff_stride = (rstr_v >= out_odd + M) ? rstr_v : (out_odd + M);
    u32 row_base = tile_m * 16u + half * 8u;
    u32 out_row_base = tok_n * eff_stride + out_odd + row_base;

    const u32* row_sc_u32 = nullptr;
    u32 row_sc_dt = 0u;
    if constexpr (HAS_PER_ROW_SC) {
        const u32* mp_ep = mc_plan_u32;
        asm volatile("" : "+s"(mp_ep) :: "memory");
        if (per_row_comp_only) {
            row_sc_u32 = load_desc_ptr_u32_v3(mp_ep, 2u);
            row_sc_dt = __builtin_amdgcn_readfirstlane(mp_ep[LSI4_MC_WORD_COMPANION_DTYPE_CFG]) & 0xFFu;
        }
    } else {
        (void)per_row_comp_only;
    }
    u32 prev_lo16 = 0u;

    constexpr u32 R_CNT = (!IS_PREFILL && DEC_R4_LDS_HI) ? 4u : rdna4_mc_r_step<IS_PREFILL, USE_U128>();
    #pragma clang loop unroll(disable)
    for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
        u32 r = r_beg + r_loc;
        u32 rm = row_base + r;
        if (rm >= M) continue;

        StickyAccI64 v = sticky_acc_i64_zero();
        StickySuperAccI128 v128 = sticky_superacc_i128_zero();
        if constexpr (USE_U128) {
            u32 cs = 0u; i32 ce = 0;
            u64 chi = 0ULL;
            if constexpr (IS_PREFILL) {
                (void)acc_hi_dec_ptr;
                unpack_u128_se(lds.acc_se[r_loc][tid], cs, ce);
                chi = lds.acc_hi[r_loc][tid];
            } else {
                unpack_u128_se16_slot(lds.acc_se_pk[r_loc >> 1u][tid], r_loc & 1u, cs, ce);
                chi = DEC_R4_LDS_HI ? lds.acc_lo[4u + r_loc][tid] : read_acc_hi8_rdna4(*acc_hi_dec_ptr, r_loc);
            }
            v128 = StickySuperAccI128{cs, 0u, chi, lds.acc_lo[r_loc][tid], ce};
        } else {
            (void)acc_hi_dec_ptr;
            v = StickyAccI64{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
        }

        if (is_splitk) {
            u32 part_idx = (ep_kz * N + tok_n) * M + rm;
            if constexpr (USE_U128) {
                ((StickySplitKPartU128*)ep_out_u32)[part_idx] = StickySplitKPartU128{v128.hi, v128.lo, v128.exp2, v128.sign & 1u, 0u, 0u};
            } else {
                u32 w_off = part_idx * (part_u128 ? 8u : 4u);
                *((StickySplitKPartI64*)(ep_out_u32 + w_off)) = StickySplitKPartI64{v.acc, v.exp2, 0u};
            }
            continue;
        }

        u32 nonfin_bits = 0u;
        u32 zero_neg = 0u;
        u32 rsc_bits = 0x3F800000u;

        if ((fl_ep & LSI4_MC_CALL_INLINE_CSR) != 0u && mc_plan_u32 != nullptr) {
            const u32* mp_csr = mc_plan_u32;
            asm volatile("" : "+s"(mp_csr) :: "memory");
            u32 x_dt_csr = dt_ep & 0xFFu;
            #pragma clang loop unroll(disable)
            for (u32 dom = 0u; dom < 2u; ++dom) {
                bool is_h64_dom = (dom == 0u);
                u32 req_bit = is_h64_dom ? LSI4_MC_STATIC_HAS_H64_CSR : LSI4_MC_STATIC_HAS_NAT_CSR;
                const u32* x_src = is_h64_dom ? ep_x_h64_u32 : ep_x_nat_u32;
                if ((static_flags & req_bit) == 0u || x_src == nullptr) continue;
                u32 ro_w = is_h64_dom ? LSI4_MC_WORD_H64_CSR_ROW_OFF_PTR_LO : LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO;
                const u32* csr_ro = load_vptr_u32_v3(mp_csr, ro_w);
                const u32* csr_ck = load_vptr_u32_v3(mp_csr, ro_w + 2u);
                const u32* csr_cv = load_vptr_u32_v3(mp_csr, ro_w + 4u);
                if (csr_ro == nullptr || csr_ck == nullptr || csr_cv == nullptr) continue;
                u32 x_str = is_h64_dom ? (num_b64 * 64u) : K;
                u32 x_dt  = is_h64_dom ? LSI4_GPU_DTYPE_F32 : x_dt_csr;
                u32 beg = csr_ro[rm];
                u32 end = csr_ro[rm + 1u];
                #pragma clang loop unroll(disable)
                for (u32 it = beg; it < end; ++it) {
                    u32 col = csr_ck[it];
                    if (col >= x_str) continue;
                    u32 xb = load_act_any_dtype_f32_bits_int(x_src, tok_n * x_str + col, x_dt);
                    u32 wb = csr_cv[it];
                    u32 xmag = xb & 0x7FFFFFFFu;
                    if (xmag >= 0x7F800000u) {
                        u32 tnf = ((wb & 0x7FFFFFFFu) == 0u) ? 0x7FC00000u
                                : ((xb ^ (wb & 0x80000000u)) | ((xmag > 0x7F800000u) ? 0x00400000u : 0u));
                        nonfin_bits = (nonfin_bits == 0u) ? tnf : ieee_nonfin_add_bits_int(nonfin_bits, tnf);
                    } else {
                        StickyAccI64 xs = unpack_ieee_f32_bits_to_sticky_i64(xb);
                        StickyAccI64 ws = unpack_ieee_f32_bits_to_sticky_i64(wb);
                        if (xs.acc != 0LL && ws.acc != 0LL) {
                            i64 prod = ws.acc * xs.acc;
                            i32 pexp = ws.exp2 + xs.exp2;
                            if constexpr (USE_U128) {
                                v128 = sticky_superacc_i128_merge(v128, sticky_superacc_i128_from_i64(prod, pexp));
                            } else {
                                v = sticky_acc_i64_merge(v, sticky_acc_i64_from_i64(prod, pexp));
                            }
                        }
                    }
                }
            }
        }

        // Unified 4-step epilogue loop (0: row_sc, 1: 56-bit post-scale, 2: bias, 3: acc_mode out):
        #pragma clang loop unroll(disable)
        for (u32 step = 0u; step < 4u; ++step) {
            if constexpr (!HAS_PER_ROW_SC) {
                if (step == 0u) continue;
            }
            if (step == 1u) {
                u64 comb_sig56 = 0ULL; i32 comb_exp = 0;
                u32 neg_sc = 0u, zero_sc = 0u, nf_sc = 0u;
                combine_post_sig32_and_row_sc_int(
                    sig_ep, pef_ep, HAS_PER_ROW_SC && (row_sc_u32 != nullptr), rsc_bits,
                    comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc);
                u32 s_zero = USE_U128 ? (((v128.hi | v128.lo) == 0ULL) ? 1u : 0u) : ((v.acc == 0LL) ? 1u : 0u);
                u32 s_neg  = USE_U128 ? (v128.sign & 1u) : ((v.acc < 0LL) ? 1u : 0u);
                if (nf_sc != 0u || nonfin_bits != 0u) {
                    u32 lhs = (nonfin_bits != 0u) ? nonfin_bits : ((s_zero != 0u) ? (s_neg << 31u) : ((s_neg << 31u) | 0x3F800000u));
                    u32 rhs = (nf_sc != 0u) ? nf_sc : ((zero_sc != 0u ? 0u : 0x3F800000u) | (neg_sc << 31u));
                    nonfin_bits = ieee_nonfin_mul_bits_int(lhs, rhs);
                    if constexpr (USE_U128) v128 = sticky_superacc_i128_zero();
                    else v = sticky_acc_i64_zero();
                } else if (zero_sc != 0u || s_zero != 0u) {
                    if constexpr (USE_U128) v128 = sticky_superacc_i128_zero();
                    else v = sticky_acc_i64_zero();
                    zero_neg = (s_neg ^ neg_sc) & 1u;
                } else {
                    if constexpr (USE_U128) v128 = apply_int_post_scale_sig56_u128(v128, comb_sig56, comb_exp, neg_sc);
                    else v = apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc);
                }
                continue;
            }

            bool en = (step == 0u) ? (HAS_PER_ROW_SC && row_sc_u32 != nullptr)
                    : ((step == 2u) ? (write_rowmajor_typed && ep_bias_u32 != nullptr && bias_dtype != 0u) : acc_mode);
            if (!en) continue;
            const u32* ld_ptr = (step == 0u) ? row_sc_u32 : ((step == 2u) ? ep_bias_u32 : ep_out_u32);
            u32 ld_dt  = (step == 0u) ? row_sc_dt  : ((step == 2u) ? bias_dtype  : out_dtype);
            u32 ld_idx = (step == 3u) ? (out_row_base + r) : rm;
            u32 fbits = 0u;
            if constexpr (USE_U128 || !HAS_PER_ROW_SC) {
                u32 sdt = __builtin_amdgcn_readfirstlane(ld_dt);
                if (sdt == LSI4_GPU_DTYPE_F32) fbits = ld_ptr[ld_idx];
                else {
                    u32 h = (ld_ptr[ld_idx >> 1u] >> ((ld_idx & 1u) << 4u)) & 0xFFFFu;
                    fbits = (sdt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
                }
            } else {
                fbits = load_any_f32_bits_rdna4(ld_ptr, ld_idx, ld_dt);
            }
            if (step == 0u) {
                rsc_bits = fbits;
                continue;
            }
            u32 fmag = fbits & 0x7FFFFFFFu;
            bool cur_z = USE_U128 ? ((v128.hi | v128.lo) == 0ULL) : (v.acc == 0LL);
            bool cur_n = USE_U128 ? (v128.sign != 0u) : (v.acc < 0LL);
            if (nonfin_bits != 0u || fmag >= 0x7F800000u) {
                u32 lhs = (nonfin_bits != 0u) ? nonfin_bits : (cur_z ? (zero_neg << 31u) : (cur_n ? 0xBF800000u : 0x3F800000u));
                nonfin_bits = ieee_nonfin_add_bits_int(lhs, fbits);
            } else if (fmag == 0u) {
                if (cur_z) zero_neg &= (fbits >> 31u);
            } else {
                StickyAccI64 term = unpack_ieee_f32_bits_to_sticky_i64(fbits);
                if constexpr (USE_U128) {
                    v128 = sticky_superacc_i128_merge(v128, sticky_superacc_i128_from_i64(term.acc, term.exp2));
                    if ((v128.hi | v128.lo) == 0ULL) zero_neg = 0u;
                } else {
                    v = sticky_acc_i64_merge(v, term);
                    if (v.acc == 0LL) zero_neg = 0u;
                }
            }
        }

        if constexpr (USE_U128) {
            v = sticky_superacc_i128_to_sticky_i64(v128);
        }

        u32 sb = (v.acc == 0LL) ? ((zero_neg != 0u) ? sign_pos : 0u) : ((v.acc < 0LL) ? sign_pos : 0u);
        u32 enc_fin = (v.acc == 0LL)
            ? sb
            : rne_u64_exp2_to_ieee_bits(sb, u64_abs_i64(v.acc), v.exp2, e_bits, p_bits, rne_bias, rne_max_ne);
        bool is_nan = (nonfin_bits & 0x7FFFFFFFu) > 0x7F800000u;
        u32 enc_nf = is_f32_out ? nonfin_bits
            : (is_f16_out ? (((nonfin_bits >> 16u) & 0x8000u) | (is_nan ? 0x7E00u : 0x7C00u))
                          : (((nonfin_bits >> 16u) & 0xFFFFu) | (is_nan ? 0x0040u : 0u)));
        u32 enc = (nonfin_bits != 0u) ? enc_nf : enc_fin;

        u32 dst_idx = out_row_base + r;
        if (is_f32_out) {
            ep_out_u32[dst_idx] = enc;
        } else if (!acc_mode && ((out_row_base & 1u) == 0u) && ((rm | 1u) < M)) {
            if ((r & 1u) == 0u) prev_lo16 = enc;
            else ep_out_u32[(dst_idx - 1u) >> 1u] = pack_u16_pair_perm_07060302(prev_lo16, enc);
        } else {
            atomic_write_u16_slot_v3(ep_out_u32, dst_idx, enc);
        }
    }
}

// ============================================================================
// 2. Template Body 1: Raw Passthrough (INT8, UINT8, INT4, UINT4, NVFP4, FP8_E4M3)
// ============================================================================

template <bool IS_PREFILL>
static __attribute__((always_inline)) void run_raw_mc_gemm_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<IS_PREFILL, true>& lds,
    const u32* planes_u32,
    const u32* mc_plan_u32,
    const u32* act_nat_tiles_u32,
    const u32* x_nat_raw_u32,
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
    if constexpr (!IS_PREFILL) {
        if (tile_m * 16u >= M) return;
    }

    u32 static_flags = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    bool has_companion = (static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u;
    bool gptq_k_major = (static_flags & LSI4_MC_STATIC_GPTQ_K_MAJOR) != 0u;
    u32 native_dtype = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 comp_cfg0_init = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = has_companion
        && (((comp_cfg0_init >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (((comp_cfg0_init >> 8u) & 0xFFu) == 0u);
    bool sub64_comp = has_companion && !per_row_comp_only;
    u32 raw_sk = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 split_k = (raw_sk > 1u) ? raw_sk : 1u;

    u32 num_b64 = (K + 63u) >> 6u;
    u32 kz_init = __builtin_amdgcn_workgroup_id_z();
    u32 chunk_b64 = (split_k > 1u) ? div_u32_pure_int(num_b64 + split_k - 1u, split_k) : num_b64;
    u32 blk_start = kz_init * chunk_b64;
    u32 blk_end = blk_start + chunk_b64;
    if (blk_end > num_b64) blk_end = num_b64;
    u32 v_ep_pack = pack_mc_ep_scalars_rdna4(
        lane, x_nat_raw_u32, nullptr, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, dtypes_packed, call_flags, out_row_stride,
        static_flags, per_row_comp_only);

    constexpr u32 R_STEP = IS_PREFILL ? 2u : 4u;
    constexpr u32 N_RGRP = 8u / R_STEP;
    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = r_grp * R_STEP;
        zero_rdna4_mc_spec_lds_acc<IS_PREFILL, true>(lds, tid);

        #pragma clang loop unroll(disable)
        for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
            if constexpr (IS_PREFILL) {
                stage_rdna4_prefill_act_stride36<true>(lds, act_nat_tiles_u32, tile_n, N, num_b64, blk64, wave_id, lane);
            }

            if (tile_m * 16u < M) {
                u32 id16 = lane & 15u;
                u32 half = lane >> 4u;
                u32 tok_n = tile_n * 16u + id16;
                bool tok_valid = (tok_n < N);
                const u32* act_gmem = ptr_add_u32_masked(act_nat_tiles_u32, ((tok_valid ? tok_n : 0u) * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                u32 mx_bits = tok_valid ? load_act_meta_word_rdna4<IS_PREFILL, true>(lds, act_gmem, IS_PREFILL, id16, 34u, LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD) : 0u;

                if (__builtin_amdgcn_ballot_w32(mx_bits != 0u) != 0u) {
                    u32 act_flags = tok_valid ? load_act_meta_word_rdna4<IS_PREFILL, true>(lds, act_gmem, IS_PREFILL, id16, 35u, LSI4_RDNA4_ACT_FLAGS_WORD) : 0u;
                    bool skip_b1 = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & 8u) == 0u)) == 0u);
                    const u32* planes_s = planes_u32;
                    u32 r_ld = opaque_u32_v(tile_m * 16u + id16);
                    u32 n_iu8_limbs = (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? 3u : 1u;
                    i32 base_shift = (native_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1
                                   : ((native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? -9 : 0);

                    #pragma clang loop unroll(disable)
                    for (u32 g = 0u; g < 4u; ++g) {
                        i64x8 dot_a = {0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL};
                        u32 rem_lo4 = 0u, rem_hi4 = 0u;
                        bool any_g = sub64_comp;
                        bool b0_any = (__builtin_amdgcn_ballot_w32((act_flags & (1u << (8u + g))) != 0u) != 0u);
                        u32 kg16 = blk64 * 64u + g * 16u;

                        #pragma clang loop unroll(disable)
                        for (u32 limb = 0u; limb < n_iu8_limbs; ++limb) {
                            if constexpr (IS_PREFILL) {
                                shift_dot_a_rem8_rdna4<true>(dot_a, rem_lo4, rem_hi4);
                            } else {
                                #pragma unroll
                                for (u32 r = 0u; r < 4u; ++r) {
                                    dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)((rem_lo4 >> (r * 8u)) & 0xFFu);
                                }
                                rem_lo4 = 0u;
                            }
                            bool u4_unsigned = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && !sub64_comp);
                            u32 sign_w = (native_dtype == LSI4_GPU_DTYPE_U8 || u4_unsigned) ? 0u : ((limb == 0u) ? 1u : 0u);
                            i32x2 va_g = {0, 0};
                            if (r_ld < M && kg16 < K) {
                                if (native_dtype == LSI4_GPU_DTYPE_NVFP4) {
                                    u32 pk8 = *ptr_add_u32_masked(planes_s, r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + half);
                                    u32 ev4 = pk8 & 0x0F0F0F0Fu;
                                    u32 od4 = (pk8 >> 4u) & 0x0F0F0F0Fu;
                                    va_g[0] = unpack_nvfp4_n4_to_2e2m1_i8x4(__builtin_amdgcn_perm(od4, ev4, 0x05010400u));
                                    va_g[1] = unpack_nvfp4_n4_to_2e2m1_i8x4(__builtin_amdgcn_perm(od4, ev4, 0x07030602u));
                                } else if (native_dtype == LSI4_GPU_DTYPE_I8 || native_dtype == LSI4_GPU_DTYPE_U8) {
                                    va_g = *(const i32x2*)ptr_add_u32_masked(planes_s, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + half * 2u);
                                } else if (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) {
                                    const u32* rp = ptr_add_u32_masked(planes_s, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + half * 2u);
                                    u32 byte_idx = 2u - limb;
                                    #pragma unroll
                                    for (u32 wi = 0u; wi < 2u; ++wi) {
                                        u32 fw = rp[wi], cw = 0u;
                                        #pragma unroll
                                        for (u32 jb = 0u; jb < 4u; ++jb) {
                                            u32 bv = (fw >> (jb * 8u)) & 0xFFu;
                                            u32 mag7 = bv & 0x7Fu;
                                            u32 exp4 = mag7 >> 3u;
                                            u32 nz = (exp4 != 0u) ? 1u : 0u;
                                            i32 u_int = (mag7 == 0x7Fu) ? 0 : (i32)(((mag7 & 7u) | (nz << 3u)) << (exp4 - nz));
                                            i32 z = ((bv & 0x80u) != 0u) ? -u_int : u_int;
                                            cw |= ((((u32)z >> (byte_idx * 8u)) & 0xFFu) << (jb * 8u));
                                        }
                                        va_g[wi] = (i32)cw;
                                    }
                                } else {
                                    u32 w_off = gptq_k_major
                                        ? (((blk64 * 4u + g) * 2u + half) * M + r_ld)
                                        : (r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + half);
                                    u32 wn = opaque_u32_v(*ptr_add_u32_masked(planes_s, w_off));
                                    u32 b0 = 0u, b1 = 0u;
                                    u32 xor8 = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && sub64_comp) ? 8u : 0u;
                                    #pragma unroll
                                    for (u32 j = 0u; j < 4u; ++j) {
                                        u32 nl = ((wn >> (j * 4u)) & 0xFu) ^ xor8;
                                        u32 nh = ((wn >> ((j + 4u) * 4u)) & 0xFu) ^ xor8;
                                        u32 vl = u4_unsigned ? nl : ((u32)sign_extend_i4(nl) & 0xFFu);
                                        u32 vh = u4_unsigned ? nh : ((u32)sign_extend_i4(nh) & 0xFFu);
                                        b0 |= (vl << (j * 8u));
                                        b1 |= (vh << (j * 8u));
                                    }
                                    va_g = {(i32)b0, (i32)b1};
                                }
                            }

                            if (__builtin_amdgcn_ballot_w32((va_g[0] | va_g[1]) != 0) != 0u) {
                                any_g = true;
                                i32x2 vb2 = {0, 0}, vb1 = {0, 0};
                                #pragma clang loop unroll(disable)
                                for (u32 bi_limb = 0u; bi_limb < (skip_b1 ? 1u : 2u); ++bi_limb) {
                                    if (tok_valid) {
                                        i32x2 vp = load_act_iu8_pair_rdna4<IS_PREFILL, true>(lds, act_gmem, IS_PREFILL, id16, g, half, bi_limb);
                                        if (bi_limb == 0u) vb2 = vp;
                                        else vb1 = vp;
                                    }
                                }
                                i32x8 h_g = exec_wmma_iu8_dual_hi16<true>(sign_w, va_g, vb2, vb1, skip_b1);
                                u32 rg_v = opaque_u32_v(r_grp);
                                if constexpr (IS_PREFILL) {
                                    add_i32x8_to_i64x8_rdna4<true>(dot_a, h_g);
                                } else {
                                    #pragma unroll
                                    for (u32 r = 0u; r < 4u; ++r) {
                                        dot_a[r] += (i64)((rg_v == 0u) ? h_g[r] : h_g[4u + r]);
                                    }
                                }
                                if (b0_any) {
                                    i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
                                    i32x2 vb0 = tok_valid ? ((const i32x2*)ptr_add_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half] : (i32x2){0, 0};
                                    i32x8 l_g = (sign_w != 0u)
                                        ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vb0, z8, 0)
                                        : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 0, vb0, z8, 0);
                                    if constexpr (IS_PREFILL) {
                                        accum_b0_divmod256_rdna4<true>(dot_a, rem_lo4, rem_hi4, l_g);
                                    } else {
                                        #pragma unroll
                                        for (u32 r = 0u; r < 4u; ++r) {
                                            i32 l_quo = 0; u32 l_rem = 0u;
                                            split_i32_divmod256_rdna4((rg_v == 0u) ? l_g[r] : l_g[4u + r], l_quo, l_rem);
                                            dot_a[r] += (i64)l_quo;
                                            rem_lo4 |= (l_rem << (r * 8u));
                                        }
                                    }
                                }
                            }
                        }

                        if (any_g) {
                            u32 sx16_g_bits = tok_valid ? act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                            bool sx_zero = false;
                            i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                            u32 tier_m = (act_flags >> 4u) & 3u;
                            i32 unit_q_exp = sx16_exp + ((tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8 : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0));
                            i32 sum_q_g = (tok_valid && !sx_zero) ? (i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + g] : 0;

                            merge_step_lds_acc_rdna4<IS_PREFILL, true, false, true, !IS_PREFILL, !IS_PREFILL>(
                                lds, mc_plan_u32, tid, r_beg, dot_a, rem_lo4, IS_PREFILL ? rem_hi4 : 0u, b0_any, tok_valid, sx_zero,
                                sx16_exp, base_shift, nullptr, 0u, 0u, native_dtype, 0u, sub64_comp,
                                kg16, sum_q_g, unit_q_exp, tile_m, half, M, K,
                                native_dtype == LSI4_GPU_DTYPE_U4_PACKED && sub64_comp, nullptr);
                        }
                    }
                }
            }
            if constexpr (IS_PREFILL) {
                _strict_barrier();
            }
        }

        if (tile_m * 16u < M) {
            const u32* ep_xn = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 1u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 0u));
            const u32* ep_bi = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 5u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 4u));
            u32* ep_ou       = (u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 7u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 6u));
            u32 ep_ps_sig    = unpack_mc_ep_scalar_rdna4(v_ep_pack, 8u);
            u32 ep_ps_ef     = unpack_mc_ep_scalar_rdna4(v_ep_pack, 9u);
            u32 ep_dt        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 10u);
            u32 ep_cf        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 11u);
            u32 ep_rstr      = unpack_mc_ep_scalar_rdna4(v_ep_pack, 12u);
            u32 ep_sf        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 13u);
            bool ep_prc      = unpack_mc_ep_scalar_rdna4(v_ep_pack, 14u) != 0u;
            u32 tok_out = tile_n * 16u + (lane & 15u);
            if (tok_out < N) {
                finish_mc_spec_epilogue_rdna4<IS_PREFILL, true, true, !IS_PREFILL>(
                    lds, mc_plan_u32, ep_xn, nullptr, ep_bi, ep_ou,
                    ep_ps_sig, ep_ps_ef, ep_dt, ep_cf,
                    tid, r_beg, ep_sf, ep_prc, M, N, K, num_b64, tile_m, lane >> 4u, tok_out,
                    ep_rstr, nullptr);
            }
        }
    }
}

// ============================================================================
// 3. Template Body 2: Direct-Load Multi-Slice (i64: 10, 12, 14, 20; u128: 13, 15, 17)
// ============================================================================

template <bool USE_U128>
static __attribute__((always_inline)) bool match_direct_subfmt_rdna4(u32 sub) {
    if constexpr (USE_U128) {
        return sub == 13u || sub == 15u || sub == 17u;
    } else {
        return sub == 10u || sub == 12u || sub == 14u || sub == 20u;
    }
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) void run_direct_mc_gemm_rdna4(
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
    bool use_coop_lds = IS_PREFILL && (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr);
    if (!use_coop_lds && tile_m * 16u >= M) return;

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

    constexpr u32 R_STEP = IS_PREFILL ? (USE_U128 ? 2u : 4u) : 8u;
    constexpr u32 N_RGRP = 8u / R_STEP;
    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = IS_PREFILL ? (r_grp * R_STEP) : 0u;
        Rdna4AccHi8 acc_hi_dec = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        zero_rdna4_mc_spec_lds_acc<IS_PREFILL, USE_U128>(lds, tid);

        #pragma clang loop unroll(disable)
        for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
            if constexpr (IS_PREFILL) {
                if (use_coop_lds) {
                    stage_rdna4_prefill_act_stride36<USE_U128>(
                        lds, (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32,
                        tile_n, N, num_b64, blk64, wave_id, lane);
                }
            }

            if (tile_m * 16u < M) {
                const u32* tile_dir_u32 = load_desc_ptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
                u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = USE_U128 ? 15u : 20u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                    u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                    bucket_idx = bmeta & 0xFFu;
                    dir_sub = (bmeta >> 8u) & 0xFFu;
                }
                if (bucket_idx < (u32)__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])
                    && (tile_dir_u32 == nullptr || match_direct_subfmt_rdna4<USE_U128>(dir_sub))) {
                    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                    u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                    u32 s_sub = cfg4 & 0xFFu;
                    if (match_direct_subfmt_rdna4<USE_U128>(s_sub)) {
                        u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                        u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 s_scf = (cfg4 >> 8u) & 0xFFu;
                        u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                        u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                        u32 s_h64 = (cfg5 >> 8u) & 1u;
                        u32 sc_stride = tile_scale_byte_stride(s_scf);
                        const i32x2* va_v2      = (const i32x2*)ptr_add_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
                        const u32* sc_base_u32  = ptr_add_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u));
                        const u32* aux_base_u32 = ptr_add_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));

                        u32 id16 = lane & 15u;
                        u32 half = lane >> 4u;
                        u32 tok_n = tile_n * 16u + id16;
                        bool tok_valid = (tok_n < N);
                        const u32* act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                        const u32* act_gmem = ptr_add_u32_masked(act_src_buf, ((tok_valid ? tok_n : 0u) * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                        u32 mx_bits = tok_valid ? load_act_meta_word_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD) : 0u;

                        if (__builtin_amdgcn_ballot_w32(mx_bits != 0u) != 0u) {
                            u32 act_flags = tok_valid ? load_act_meta_word_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_RDNA4_ACT_FLAGS_WORD) : 0u;
                            bool skip_b1 = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & 8u) == 0u)) == 0u);
                            bool use_24b = (__builtin_amdgcn_ballot_w32((act_flags & 1u) != 0u) != 0u);
                            bool any_n2  = (__builtin_amdgcn_ballot_w32((act_flags & 2u) != 0u) != 0u);
                            u32 tier_m   = (act_flags >> 4u) & 3u;
                            i32 tier_off = (tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8 : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0);

                            u32 n_iu8_limbs = USE_U128
                                ? ((s_sub == 17u) ? 4u : 3u)
                                : ((s_sub == 10u || s_sub == 20u) ? 1u : ((s_sub == 12u) ? 2u : 0u));
                            u32 total_steps = (s_scf == LSI4_GPU_TILE_SCALE_F32_AFFINE_16) ? 6u : 5u;

                            #pragma clang loop unroll(disable)
                            for (u32 step = 0u; step < total_steps; ++step) {
                                if (step < 4u && n_iu8_limbs == 0u) continue;
                                if (step == 4u && (USE_U128 ? (s_sub != 15u) : (s_sub == 12u))) continue;

                                i64x8 dot_a = {0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL};
                                u32 rem_lo4 = 0u, rem_hi4 = 0u;
                                bool any_step = false, b0_any = false, sx_zero = false;
                                i32 sx16_exp = 0, base_shift = 0;
                                u32 sc_slot = 0u;

                                if (step < 4u) {
                                    u32 g = step;
                                    base_shift = USE_U128
                                        ? ((s_sub == 15u) ? 4 : 0)
                                        : ((s_sub == 20u) ? 8 : ((s_sub == 10u) ? 4 : 0));
                                    b0_any = (__builtin_amdgcn_ballot_w32((act_flags & (1u << (8u + g))) != 0u) != 0u);
                                    i32x2 vb2_dec = (!IS_PREFILL && tok_valid) ? load_act_iu8_pair_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, g, half, 0u) : (i32x2){0, 0};
                                    i32x2 vb1_dec = (!IS_PREFILL && tok_valid && !skip_b1) ? load_act_iu8_pair_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, g, half, 1u) : (i32x2){0, 0};
                                    i32x2 vb0_dec = (!IS_PREFILL && tok_valid && b0_any) ? ((const i32x2*)ptr_add_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half] : (i32x2){0, 0};
                                    #pragma clang loop unroll(disable)
                                    for (u32 limb = 0u; limb < n_iu8_limbs; ++limb) {
                                        shift_dot_a_rem8_rdna4<true>(dot_a, rem_lo4, rem_hi4);
                                        i32x2 va_g = *ptr_add_u32_masked(va_v2, (limb * 4u + g) * 32u + lane);
                                        u32 sign_w = (limb == 0u) ? 1u : 0u;
                                        if (__builtin_amdgcn_ballot_w32((va_g[0] | va_g[1]) != 0) != 0u) {
                                            any_step = true;
                                            i32x2 vb2 = vb2_dec, vb1 = vb1_dec;
                                            if constexpr (IS_PREFILL) {
                                                #pragma clang loop unroll(disable)
                                                for (u32 bi_limb = 0u; bi_limb < (skip_b1 ? 1u : 2u); ++bi_limb) {
                                                    if (tok_valid) {
                                                        i32x2 vp = load_act_iu8_pair_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, g, half, bi_limb);
                                                        if (bi_limb == 0u) vb2 = vp;
                                                        else vb1 = vp;
                                                    }
                                                }
                                            }
                                            i32x8 h_g = exec_wmma_iu8_dual_hi16<true>(sign_w, va_g, vb2, vb1, skip_b1);
                                            add_i32x8_to_i64x8_rdna4<true>(dot_a, h_g);
                                            if (b0_any) {
                                                i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
                                                i32x2 vb0 = IS_PREFILL
                                                    ? (tok_valid ? ((const i32x2*)ptr_add_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half] : (i32x2){0, 0})
                                                    : vb0_dec;
                                                i32x8 l_g = (sign_w != 0u)
                                                    ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vb0, z8, 0)
                                                    : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 0, vb0, z8, 0);
                                                accum_b0_divmod256_rdna4<true>(dot_a, rem_lo4, rem_hi4, l_g);
                                            }
                                        }
                                    }
                                    u32 sx16_g_bits = tok_valid ? act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                                    sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                                } else {
                                    u32 sx16_blk_bits = load_act_meta_word_rdna4<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 33u, LSI4_RDNA4_ACT_SCALE_X16_WORD);
                                    i32 sx16_blk_exp = ieee_pow2_bits_to_exp2_int(sx16_blk_bits, sx_zero);
                                    if (step == 4u) {
                                        sx16_exp = use_24b ? (sx16_blk_exp - 8) : sx16_blk_exp;
                                        any_step = true;
                                        u32 sl_base = USE_U128 ? 12u : ((s_sub == 14u) ? 0u : 4u);
                                        u32 sign_w = (!USE_U128 && s_sub == 14u) ? 1u : 0u;
                                        u32 b_shl = (!USE_U128 && s_sub == 20u) ? 4u : 0u;
                                        #pragma unroll
                                        for (u32 s = 0u; s < 2u; ++s) {
                                            i32x2 va_s = *ptr_add_u32_masked(va_v2, (sl_base + s) * 32u + lane);
                                            accum_wmma_iu4_k32_i64_rdna4(
                                                dot_a, sign_w, va_s, act_gmem, s, half, any_n2, use_24b,
                                                tok_valid && !sx_zero, b_shl, 0LL);
                                        }
                                        if constexpr (!USE_U128) {
                                            if (s_sub == 20u) {
                                                i32x2 va_lo4 = *ptr_add_u32_masked(va_v2, 6u * 32u + lane);
                                                i32 vidx_lo4 = (i32)*ptr_add_u32_masked(aux_base_u32, lane);
                                                u32 act_lo4_s = __builtin_amdgcn_ballot_w32((va_lo4[0] | va_lo4[1]) != 0);
                                                if (act_lo4_s != 0u) {
                                                    accum_swmmac_iu4_k64_i64_rdna4(
                                                        dot_a, 0u, va_lo4, vidx_lo4, act_gmem, 0u, half,
                                                        any_n2, use_24b, tok_valid && !sx_zero, act_lo4_s);
                                                }
                                            }
                                        }
                                    } else {
                                        sc_slot = 2u;
                                        sx16_exp = sx16_blk_exp + tier_off;
                                        i64 sum64_q = (tok_valid && !sx_zero)
                                            ? ((i64)(i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + 0u]
                                             + (i64)(i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + 1u]
                                             + (i64)(i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + 2u]
                                             + (i64)(i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + 3u])
                                            : 0LL;
                                        #pragma unroll
                                        for (u32 r = 0u; r < 8u; ++r) dot_a[r] = sum64_q;
                                        any_step = true;
                                    }
                                }

                                if (any_step) {
                                    merge_step_lds_acc_rdna4<IS_PREFILL, USE_U128, true, false>(
                                        lds, mc_plan_u32, tid, r_beg, dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                        sx16_exp, base_shift, sc_base_u32, s_scf, s_sub, native_dtype, sc_slot,
                                        false, 0u, 0, 0, tile_m, half, M, K, false, &acc_hi_dec);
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

        if (tile_m * 16u < M) {
            const u32* ep_xn = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 1u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 0u));
            const u32* ep_xh = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 3u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 2u));
            const u32* ep_bi = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 5u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 4u));
            u32* ep_ou       = (u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 7u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 6u));
            u32 ep_ps_sig    = unpack_mc_ep_scalar_rdna4(v_ep_pack, 8u);
            u32 ep_ps_ef     = unpack_mc_ep_scalar_rdna4(v_ep_pack, 9u);
            u32 ep_dt        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 10u);
            u32 ep_cf        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 11u);
            u32 ep_rstr      = unpack_mc_ep_scalar_rdna4(v_ep_pack, 12u);
            u32 ep_sf        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 13u);
            bool ep_prc      = unpack_mc_ep_scalar_rdna4(v_ep_pack, 14u) != 0u;
            u32 tok_out = tile_n * 16u + (lane & 15u);
            if (tok_out < N) {
                finish_mc_spec_epilogue_rdna4<IS_PREFILL, USE_U128, true>(
                    lds, mc_plan_u32, ep_xn, ep_xh, ep_bi, ep_ou,
                    ep_ps_sig, ep_ps_ef, ep_dt, ep_cf,
                    tid, r_beg, ep_sf, ep_prc, M, N, K, num_b64, tile_m, lane >> 4u, tok_out,
                    ep_rstr, &acc_hi_dec);
            }
        }
    }
}

// ============================================================================
// 4. Template Body 3: Disjoint Sparse/Low-Bit Families (IS_SPI8 == false: 1,2,3,4,6; IS_SPI8 == true: 5,7,8,9,11)
// ============================================================================

template <bool IS_SPI8>
static __attribute__((always_inline)) bool match_sparse_subfmt_rdna4(u32 sub) {
    if constexpr (IS_SPI8) {
        return sub == 5u || sub == 7u || sub == 8u || sub == 9u || sub == 11u;
    } else {
        return sub == 1u || sub == 2u || sub == 3u || sub == 4u || sub == 6u;
    }
}

template <bool IS_PREFILL, bool IS_SPI8>
static __attribute__((always_inline)) void run_sparse_mc_gemm_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<IS_PREFILL, false>& lds,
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
    bool use_coop_lds = IS_PREFILL && (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr);
    if (!use_coop_lds && tile_m * 16u >= M) return;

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

    constexpr u32 R_STEP = IS_PREFILL ? 4u : 8u;
    constexpr u32 N_RGRP = 8u / R_STEP;
    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = IS_PREFILL ? (r_grp * R_STEP) : 0u;
        zero_rdna4_mc_spec_lds_acc<IS_PREFILL, false>(lds, tid);

        #pragma clang loop unroll(disable)
        for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
            if constexpr (IS_PREFILL) {
                if (use_coop_lds) {
                    stage_rdna4_prefill_act_stride36<false>(
                        lds, (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32,
                        tile_n, N, num_b64, blk64, wave_id, lane);
                }
            }

            if (tile_m * 16u < M) {
                const u32* tile_dir_u32 = load_desc_ptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
                u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = IS_SPI8 ? 7u : 1u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                    u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                    bucket_idx = bmeta & 0xFFu;
                    dir_sub = (bmeta >> 8u) & 0xFFu;
                }
                if (bucket_idx < (u32)__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])
                    && (tile_dir_u32 == nullptr || match_sparse_subfmt_rdna4<IS_SPI8>(dir_sub))) {
                    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                    u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                    u32 s_sub = cfg4 & 0xFFu;
                    if (match_sparse_subfmt_rdna4<IS_SPI8>(s_sub)) {
                        u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                        u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 s_scf = (cfg4 >> 8u) & 0xFFu;
                        u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                        u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                        u32 s_edt = cfg5 & 0xFFu;
                        u32 s_h64 = (cfg5 >> 8u) & 1u;
                        u32 sc_stride = tile_scale_byte_stride(s_scf);
                        const u32* va_base_u32  = ptr_add_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
                        const u32* sc_base_u32  = ptr_add_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u));
                        const u32* aux_base_u32 = ptr_add_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));
                        const i32x2* va_v2      = (const i32x2*)va_base_u32;

                        u32 id16 = lane & 15u;
                        u32 half = lane >> 4u;
                        u32 tok_n = tile_n * 16u + id16;
                        bool tok_valid = (tok_n < N);
                        const u32* act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                        const u32* act_gmem = ptr_add_u32_masked(act_src_buf, ((tok_valid ? tok_n : 0u) * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                        u32 mx_bits = tok_valid ? load_act_meta_word_rdna4<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD) : 0u;

                        if (__builtin_amdgcn_ballot_w32(mx_bits != 0u) != 0u) {
                            u32 act_flags = tok_valid ? load_act_meta_word_rdna4<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_RDNA4_ACT_FLAGS_WORD) : 0u;
                            bool skip_b1 = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & 8u) == 0u)) == 0u);
                            bool use_24b = (__builtin_amdgcn_ballot_w32((act_flags & 1u) != 0u) != 0u);
                            bool any_n2  = (__builtin_amdgcn_ballot_w32((act_flags & 2u) != 0u) != 0u);
                            u32 tier_blk = (act_flags >> 4u) & 3u;

                            if constexpr (IS_SPI8) {
                                #pragma clang loop unroll(disable)
                                for (u32 step = 0u; step < 5u; ++step) {
                                    if (step < 4u && s_sub == 5u) continue;
                                    if (step == 4u && (s_sub == 7u || s_sub == 8u)) continue;

                                    i64x8 dot_a = {0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL};
                                    u32 rem_lo4 = 0u, rem_hi4 = 0u;
                                    bool any_step = false, b0_any = false, sx_zero = false;
                                    i32 sx16_exp = 0, base_shift = 0;

                                    if (step < 4u) {
                                        u32 g = step;
                                        base_shift = (s_sub == 8u) ? -1 : ((s_sub == 9u) ? 4 : ((s_sub == 11u) ? 8 : 0));
                                        b0_any = (__builtin_amdgcn_ballot_w32((act_flags & (1u << (8u + g))) != 0u) != 0u);
                                        i32x2 va_g = {0, 0};
                                        if (s_sub == 8u) {
                                            u32 pk = *ptr_add_u32_masked(va_base_u32, g * 32u + lane);
                                            va_g[0] = unpack_nvfp4_n4_to_2e2m1_i8x4(pk & 0x0F0F0F0Fu);
                                            va_g[1] = unpack_nvfp4_n4_to_2e2m1_i8x4((pk >> 4u) & 0x0F0F0F0Fu);
                                        } else {
                                            va_g = *ptr_add_u32_masked(va_v2, g * 32u + lane);
                                        }
                                        if (__builtin_amdgcn_ballot_w32((va_g[0] | va_g[1]) != 0) != 0u) {
                                            any_step = true;
                                            i32x2 vb2 = tok_valid ? load_act_iu8_pair_rdna4<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, g, half, 0u) : (i32x2){0, 0};
                                            i32x2 vb1 = (tok_valid && !skip_b1) ? load_act_iu8_pair_rdna4<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, g, half, 1u) : (i32x2){0, 0};
                                            i32x8 h_g = exec_wmma_iu8_dual_hi16(1u, va_g, vb2, vb1, skip_b1);
                                            #pragma unroll
                                            for (u32 r = 0u; r < 8u; ++r) dot_a[r] = (i64)h_g[r];
                                            if (b0_any) {
                                                i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
                                                i32x2 vb0 = tok_valid ? ((const i32x2*)ptr_add_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half] : (i32x2){0, 0};
                                                i32x8 l_g = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vb0, z8, 0);
                                                #pragma unroll
                                                for (u32 r = 0u; r < 8u; ++r) {
                                                    i32 l_quo = 0; u32 l_rem = 0u;
                                                    split_i32_divmod256_rdna4(l_g[r], l_quo, l_rem);
                                                    dot_a[r] += (i64)l_quo;
                                                    if (r < 4u) rem_lo4 |= (l_rem << (r * 8u));
                                                    else rem_hi4 |= (l_rem << ((r - 4u) * 8u));
                                                }
                                            }
                                        }
                                        u32 sx16_g_bits = tok_valid ? act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                                        sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                                    } else {
                                        u32 sx16_blk_bits = load_act_meta_word_rdna4<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 33u, LSI4_RDNA4_ACT_SCALE_X16_WORD);
                                        i32 sx16_blk_exp = ieee_pow2_bits_to_exp2_int(sx16_blk_bits, sx_zero);
                                        sx16_exp = use_24b ? (sx16_blk_exp - 8) : sx16_blk_exp;
                                        if (s_sub == 9u) {
                                            i32x2 va_p = *ptr_add_u32_masked(va_v2, 4u * 32u + lane);
                                            i32 vidx_p = (i32)*ptr_add_u32_masked(aux_base_u32, lane);
                                            u32 act_s = __builtin_amdgcn_ballot_w32((va_p[0] | va_p[1]) != 0);
                                            if (act_s != 0u) {
                                                any_step = true;
                                                accum_swmmac_iu4_k64_i64_rdna4(
                                                    dot_a, 1u, va_p, vidx_p, act_gmem, 0u, half,
                                                    any_n2, use_24b, tok_valid && !sx_zero, act_s);
                                            }
                                        } else {
                                            any_step = true;
                                            accum_swmmac_iu8_k32_i64_rdna4<IS_PREFILL, false>(
                                                dot_a, va_v2, aux_base_u32, lds, act_gmem, (s_sub == 11u) ? 4u : 0u,
                                                lane, id16, half, use_coop_lds, tok_valid && !sx_zero, skip_b1, use_24b);
                                        }
                                    }

                                    if (any_step) {
                                        merge_step_lds_acc_rdna4<IS_PREFILL, false, true, false>(
                                            lds, mc_plan_u32, tid, r_beg, dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                            sx16_exp, base_shift, sc_base_u32, s_scf, s_sub, native_dtype, 0u,
                                            false, 0u, 0, 0, tile_m, half, M, K, false);
                                    }
                                }
                            } else {
                                (void)skip_b1;
                                u32 sx16_blk_bits = load_act_meta_word_rdna4<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 33u, LSI4_RDNA4_ACT_SCALE_X16_WORD);
                                bool sx_zero = false;
                                i32 sx16_blk_exp = ieee_pow2_bits_to_exp2_int(sx16_blk_bits, sx_zero);
                                i32 base_sx_exp = use_24b ? (sx16_blk_exp - 8) : sx16_blk_exp;
                                u32 n_steps = (s_sub == 4u) ? 2u : 1u;

                                #pragma clang loop unroll(disable)
                                for (u32 st = 0u; st < n_steps; ++st) {
                                    i64x8 dot_a = {0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL};
                                    bool any_step = false;
                                    i32 sx16_exp = base_sx_exp - ((st == 0u && s_sub == 1u && s_edt == 10u) ? 1 : 0);
                                    if (st == 0u && s_sub == 2u) {
                                        any_step = true;
                                        u32 unit_align_sh = (use_24b ? 8u : 0u) + ((tier_blk == LSI4_GPU_PREC_W8A8_I32_I64) ? 8u : 0u);
                                        u32 tier2_shr = (!use_24b && tier_blk == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 8u : 0u;
                                        #pragma unroll
                                        for (u32 s = 0u; s < 2u; ++s) {
                                            i32x2 va_s = *ptr_add_u32_masked(va_v2, s * 32u + lane);
                                            i64 u4_bias_al = 0LL;
                                            if (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && s_scf == 0u && tok_valid && !sx_zero) {
                                                i64 sum32_q = (i64)(i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + 2u * s]
                                                            + (i64)(i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + 2u * s + 1u];
                                                u4_bias_al = shl_i64_safe(sum32_q >> tier2_shr, 3u + unit_align_sh);
                                            }
                                            accum_wmma_iu4_k32_i64_rdna4(
                                                dot_a, 1u, va_s, act_gmem, s, half, any_n2, use_24b,
                                                tok_valid && !sx_zero, 0u, u4_bias_al);
                                        }
                                    } else {
                                        u32 p_beg = (st == 1u) ? 2u : 0u;
                                        u32 p_end = (st == 1u) ? 3u
                                                  : ((s_sub == 1u) ? ((s_edt == 10u) ? 2u : 1u)
                                                  : ((s_sub == 3u || s_sub == 4u) ? 2u : 4u));
                                        #pragma clang loop unroll(disable)
                                        for (u32 p = p_beg; p < p_end; ++p) {
                                            i32x2 va_p = {0, 0};
                                            i32 vidx_p = (i32)0x44444444u;
                                            u32 sign_w = 1u, p_shl = 0u;
                                            if (s_sub == 1u && s_edt == 10u) {
                                                i32x2 raw_sp = *ptr_add_u32_masked(va_v2, lane);
                                                u32 qa0 = 0u, qb0 = 0u, qa1 = 0u, qb1 = 0u;
                                                unpack_nvfp4_u32_to_dual_i4((u32)raw_sp[0], qa0, qb0);
                                                unpack_nvfp4_u32_to_dual_i4((u32)raw_sp[1], qa1, qb1);
                                                va_p = (p == 0u) ? (i32x2){(i32)qa0, (i32)qa1} : (i32x2){(i32)qb0, (i32)qb1};
                                                vidx_p = (i32)*ptr_add_u32_masked(aux_base_u32, lane);
                                            } else if (s_sub == 1u || (s_sub == 4u && p == 2u)) {
                                                u32 sl = (p == 2u) ? 2u : 0u;
                                                va_p = *ptr_add_u32_masked(va_v2, sl * 32u + lane);
                                                vidx_p = (i32)*ptr_add_u32_masked(aux_base_u32, lane);
                                            } else {
                                                va_p = *ptr_add_u32_masked(va_v2, p * 32u + lane);
                                                vidx_p = ((p & 1u) == 0u) ? (i32)0x44444444u : (i32)0xEEEEEEEEu;
                                                if (s_sub == 6u) {
                                                    sign_w = (p < 2u) ? 1u : 0u;
                                                    p_shl = (p < 2u) ? 4u : 0u;
                                                }
                                            }
                                            u32 act_s = __builtin_amdgcn_ballot_w32((va_p[0] | va_p[1]) != 0);
                                            if (act_s != 0u) {
                                                any_step = true;
                                                accum_swmmac_iu4_k64_i64_rdna4(
                                                    dot_a, sign_w, va_p, vidx_p, act_gmem, p_shl, half,
                                                    any_n2, use_24b, tok_valid && !sx_zero, act_s);
                                            }
                                        }
                                    }

                                    if (any_step) {
                                        merge_step_lds_acc_rdna4<IS_PREFILL, false, true, false>(
                                            lds, mc_plan_u32, tid, r_beg, dot_a, 0u, 0u, false, tok_valid, sx_zero,
                                            sx16_exp, 0, sc_base_u32, s_scf, s_sub, native_dtype, st,
                                            false, 0u, 0, 0, tile_m, half, M, K, false);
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

        if (tile_m * 16u < M) {
            const u32* ep_xn = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 1u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 0u));
            const u32* ep_xh = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 3u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 2u));
            const u32* ep_bi = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 5u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 4u));
            u32* ep_ou       = (u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 7u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 6u));
            u32 ep_ps_sig    = unpack_mc_ep_scalar_rdna4(v_ep_pack, 8u);
            u32 ep_ps_ef     = unpack_mc_ep_scalar_rdna4(v_ep_pack, 9u);
            u32 ep_dt        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 10u);
            u32 ep_cf        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 11u);
            u32 ep_rstr      = unpack_mc_ep_scalar_rdna4(v_ep_pack, 12u);
            u32 ep_sf        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 13u);
            bool ep_prc      = unpack_mc_ep_scalar_rdna4(v_ep_pack, 14u) != 0u;
            u32 tok_out = tile_n * 16u + (lane & 15u);
            if (tok_out < N) {
                finish_mc_spec_epilogue_rdna4<IS_PREFILL, false, true>(
                    lds, mc_plan_u32, ep_xn, ep_xh, ep_bi, ep_ou,
                    ep_ps_sig, ep_ps_ef, ep_dt, ep_cf,
                    tid, r_beg, ep_sf, ep_prc, M, N, K, num_b64, tile_m, lane >> 4u, tok_out,
                    ep_rstr);
            }
        }
    }
}

// ============================================================================
// 5. Template Body 4: Disjoint Sub-64 Companion Swizzled Families
//    IS_CSP == false: Dense companion swizzled subformats 2, 7, 8, 10, 12, 13, 15, 17, 25
//    IS_CSP == true:  2-of-4 sparse companion swizzled subformats 1, 9, 20
// ============================================================================

template <bool IS_CSP>
static __attribute__((always_inline)) bool match_comp_swiz_subfmt_rdna4(u32 s) {
    if constexpr (IS_CSP) {
        return s == 1u || s == 9u || s == 20u;
    } else {
        return s == 2u || s == 7u || s == 8u || s == 10u || s == 12u || s == 13u || s == 15u || s == 17u
            || s == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT;
    }
}

template <bool IS_PREFILL, bool IS_CSP>
static __attribute__((always_inline)) void run_comp_mc_gemm_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<IS_PREFILL, true>& lds,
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
    bool use_coop_lds = IS_PREFILL && (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr);
    if (!use_coop_lds && tile_m * 16u >= M) return;

    u32 static_flags = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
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
        static_flags, false);

    constexpr u32 R_STEP = IS_PREFILL ? 2u : 4u;
    constexpr u32 N_RGRP = 8u / R_STEP;
    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        zero_rdna4_mc_spec_lds_acc<IS_PREFILL, true>(lds, tid);

        #pragma clang loop unroll(disable)
        for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
            if constexpr (IS_PREFILL) {
                if (use_coop_lds) {
                    stage_rdna4_prefill_act_stride36<true>(
                        lds, (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32,
                        tile_n, N, num_b64, blk64, wave_id, lane);
                }
            }

            if (tile_m * 16u < M) {
                const u32* tile_dir_u32 = load_desc_ptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
                u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = IS_CSP ? 1u : 8u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                    u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                    bucket_idx = bmeta & 0xFFu;
                    dir_sub = (bmeta >> 8u) & 0xFFu;
                }
                if (bucket_idx < (u32)__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])
                    && (tile_dir_u32 == nullptr || match_comp_swiz_subfmt_rdna4<IS_CSP>(dir_sub))) {
                    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                    u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                    u32 s_sub = cfg4 & 0xFFu;
                    if (match_comp_swiz_subfmt_rdna4<IS_CSP>(s_sub)) {
                        u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                        u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 s_scf = (cfg4 >> 8u) & 0xFFu;
                        u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                        u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                        u32 s_h64 = (cfg5 >> 8u) & 1u;
                        u32 sc_stride = tile_scale_byte_stride(s_scf);
                        u32 s_va_dw  = __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
                        u32 s_sc_dw  = __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
                        u32 s_aux_dw = (IS_CSP || s_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT)
                            ? __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u)
                            : 0u;

                        u32 id16 = lane & 15u;
                        u32 half = lane >> 4u;
                        u32 tok_n = tile_n * 16u + id16;
                        bool tok_valid = (tok_n < N);
                        u32 mx_bits = 0u, act_flags_chk = 0u;
                        {
                            const u32* act_src_hdr = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                            const u32* act_gmem_hdr = ptr_add_u32_masked(act_src_hdr, ((tok_valid ? tok_n : 0u) * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                            if (tok_valid) {
                                mx_bits = load_act_meta_word_rdna4<IS_PREFILL, true>(lds, act_gmem_hdr, use_coop_lds, id16, 34u, LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD);
                                act_flags_chk = load_act_meta_word_rdna4<IS_PREFILL, true>(lds, act_gmem_hdr, use_coop_lds, id16, 35u, LSI4_RDNA4_ACT_FLAGS_WORD);
                            }
                        }

                        if (__builtin_amdgcn_ballot_w32(mx_bits != 0u) != 0u) {
                            bool skip_b1 = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags_chk & 8u) == 0u)) == 0u);
                            u32 n_iu8_limbs = IS_CSP ? 1u
                                : ((s_sub == 12u || s_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) ? 2u
                                : ((s_sub == 13u || s_sub == 15u) ? 3u : ((s_sub == 17u) ? 4u : 1u)));
                            bool has_fine4 = IS_CSP ? (s_sub != 1u) : (s_sub == 10u || s_sub == 15u);

                            #pragma clang loop unroll(disable)
                            for (u32 g = 0u; g < 4u; ++g) {
                                bool b0_any = (__builtin_amdgcn_ballot_w32((act_flags_chk & (1u << (8u + g))) != 0u) != 0u);
                                i64 dot_p0 = 0LL, dot_p1 = 0LL;
                                u32 rem_p2 = 0u;
                                i64x8 dot_a = {0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL};
                                u32 rem_lo4 = 0u;
                                i32 base_shift = IS_CSP
                                    ? ((s_sub == 1u) ? -1 : ((s_sub == 9u) ? -4 : 0))
                                    : ((s_sub == 8u) ? -1 : (has_fine4 ? -4 : 0));
                                u32 total_l = n_iu8_limbs + (has_fine4 ? 1u : 0u);
                                u32 r_beg_pre = r_grp * R_STEP;

                                #pragma clang loop unroll(disable)
                                for (u32 limb = 0u; limb < total_l; ++limb) {
                                    if constexpr (IS_PREFILL) {
                                        dot_p0 = shl_i64_safe(dot_p0, 8u) + (i64)(rem_p2 & 0xFFu);
                                        dot_p1 = shl_i64_safe(dot_p1, 8u) + (i64)((rem_p2 >> 8u) & 0xFFu);
                                        rem_p2 = 0u;
                                    } else {
                                        #pragma unroll
                                        for (u32 r = 0u; r < 4u; ++r) {
                                            dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)((rem_lo4 >> (r * 8u)) & 0xFFu);
                                        }
                                        rem_lo4 = 0u;
                                    }

                                    i32x2 va_g = {0, 0};
                                    u32 sign_w = (limb == 0u) ? 1u : 0u;
                                    bool is_fine = (limb >= n_iu8_limbs);
                                    const u32* va_base_u32 = ptr_add_u32_masked(planes_u32, s_va_dw);
                                    const i32x2* va_v2 = (const i32x2*)va_base_u32;

                                    if constexpr (IS_CSP) {
                                        (void)aux_stride;
                                        if (!is_fine && s_sub != 1u) {
                                            va_g = *ptr_add_u32_masked(va_v2, g * 32u + lane);
                                        } else {
                                            u32 b_lo = 0u, b_hi = 0u;
                                            if (is_fine && s_sub == 20u) {
                                                i32x2 va_src = *ptr_add_u32_masked(va_v2, (4u + (g >> 1u)) * 32u + (((g & 1u) << 4u) | id16));
                                                u32 wn = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
                                                #pragma unroll
                                                for (u32 j = 0u; j < 4u; ++j) {
                                                    b_lo |= ((((wn >> (j * 4u)) & 0xFu) << 4u) << (j * 8u));
                                                    b_hi |= ((((wn >> ((j + 4u) * 4u)) & 0xFu) << 4u) << (j * 8u));
                                                }
                                            }
                                            const u32* aux_sp_u32 = ptr_add_u32_masked(planes_u32, s_aux_dw);
                                            u32 sp_sl = (s_sub == 1u) ? 0u : ((s_sub == 20u) ? 6u : 4u);
                                            i32 src_peer = (i32)((((g >> 1u) << 4u) | id16) << 2u);
                                            u32 pay16 = 0u;
                                            {
                                                u32 va_sp_w = *ptr_add_u32_masked(va_base_u32, (sp_sl * 32u + lane) * 2u + (g & 1u));
                                                u32 src_va = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, (i32)va_sp_w));
                                                pay16 = opaque_u32_v((half == 0u) ? (src_va & 0xFFFFu) : (src_va >> 16u));
                                            }
                                            u32 sel8 = 0u;
                                            {
                                                u32 vidx_sp = *ptr_add_u32_masked(aux_sp_u32, lane);
                                                u32 src_vx = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, (i32)vidx_sp));
                                                u32 sel_h = opaque_u32_v(((g & 1u) != 0u) ? (src_vx >> 16u) : (src_vx & 0xFFFFu));
                                                sel8 = opaque_u32_v((half == 0u) ? (sel_h & 0xFFu) : (sel_h >> 8u));
                                            }
                                            if (is_fine) sign_w = (s_sub == 9u) ? 1u : 0u;
                                            #pragma unroll
                                            for (u32 qs = 0u; qs < 2u; ++qs) {
                                                u32 pb = opaque_u32_v((pay16 >> (qs * 8u)) & 0xFFu);
                                                u32 sl = opaque_u32_v((sel8 >> (qs * 4u)) & 0xFu);
                                                u32 l0 = sl & 3u, l1 = (sl >> 2u) & 3u, qw = 0u;
                                                if (l0 != l1) {
                                                    u32 n0 = pb & 0xFu, n1 = (pb >> 4u) & 0xFu;
                                                    u32 v0b = (s_sub == 1u) ? ((u32)decode_e2m1_twice_i32(n0) & 0xFFu)
                                                            : ((s_sub == 9u) ? (((u32)sign_extend_i4(n0) << 4u) & 0xFFu) : n0);
                                                    u32 v1b = (s_sub == 1u) ? ((u32)decode_e2m1_twice_i32(n1) & 0xFFu)
                                                            : ((s_sub == 9u) ? (((u32)sign_extend_i4(n1) << 4u) & 0xFFu) : n1);
                                                    qw = (v0b << (l0 * 8u)) | (v1b << (l1 * 8u));
                                                }
                                                if (qs == 0u) b_lo |= qw; else b_hi |= qw;
                                            }
                                            va_g = {(i32)b_lo, (i32)b_hi};
                                        }
                                    } else {
                                        (void)aux_stride;
                                        if (s_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) {
                                            va_g = unpack_prelim1_fp8_1limb_rdna4(va_base_u32, ptr_add_u32_masked(planes_u32, s_aux_dw), g, lane, limb);
                                        } else if (!is_fine && s_sub == 8u) {
                                            u32 pk = *ptr_add_u32_masked(va_base_u32, g * 32u + lane);
                                            va_g[0] = unpack_nvfp4_n4_to_2e2m1_i8x4(pk & 0x0F0F0F0Fu);
                                            va_g[1] = unpack_nvfp4_n4_to_2e2m1_i8x4((pk >> 4u) & 0x0F0F0F0Fu);
                                        } else if (!is_fine && s_sub != 2u) {
                                            va_g = *ptr_add_u32_masked(va_v2, (limb * 4u + g) * 32u + lane);
                                        } else {
                                            u32 sl_b = (!is_fine) ? 0u : ((s_sub == 15u) ? 12u : 4u);
                                            i32x2 va_src = *ptr_add_u32_masked(va_v2, (sl_b + (g >> 1u)) * 32u + (((g & 1u) << 4u) | id16));
                                            u32 wn = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
                                            u32 b_lo = 0u, b_hi = 0u;
                                            #pragma unroll
                                            for (u32 j = 0u; j < 4u; ++j) {
                                                u32 nl = (wn >> (j * 4u)) & 0xFu;
                                                u32 nh = (wn >> ((j + 4u) * 4u)) & 0xFu;
                                                u32 vl = (!is_fine) ? ((u32)sign_extend_i4(nl) & 0xFFu) : (nl << 4u);
                                                u32 vh = (!is_fine) ? ((u32)sign_extend_i4(nh) & 0xFFu) : (nh << 4u);
                                                b_lo |= (vl << (j * 8u));
                                                b_hi |= (vh << (j * 8u));
                                            }
                                            va_g = {(i32)b_lo, (i32)b_hi};
                                        }
                                    }

                                    if (__builtin_amdgcn_ballot_w32((va_g[0] | va_g[1]) != 0) != 0u) {
                                        const u32* act_src_wm = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                                        const u32* act_gm_wm = ptr_add_u32_masked(act_src_wm, ((tok_valid ? tok_n : 0u) * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                                        if constexpr (IS_PREFILL) {
                                            u32 n_bi = b0_any ? 3u : (skip_b1 ? 1u : 2u);
                                            #pragma clang loop unroll(disable)
                                            for (u32 bi_limb = 0u; bi_limb < n_bi; ++bi_limb) {
                                                if (bi_limb == 1u && skip_b1) continue;
                                                i32x2 vb = {0, 0};
                                                if (tok_valid) {
                                                    vb = (bi_limb < 2u)
                                                        ? load_act_iu8_pair_rdna4<true, true>(lds, act_gm_wm, use_coop_lds, id16, g, half, bi_limb)
                                                        : ((const i32x2*)ptr_add_u32_masked(act_gm_wm, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half];
                                                }
                                                i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
                                                u32 sign_b = (bi_limb == 0u) ? 1u : 0u;
                                                i32x8 c_b = (sign_w != 0u)
                                                    ? ((sign_b != 0u)
                                                        ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 1, vb, z8, 0)
                                                        : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vb, z8, 0))
                                                    : ((sign_b != 0u)
                                                        ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 1, vb, z8, 0)
                                                        : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 0, vb, z8, 0));
                                                u32 rg_v = opaque_u32_v(r_grp);
                                                i32 cb0 = ((rg_v & 2u) != 0u)
                                                    ? (((rg_v & 1u) != 0u) ? c_b[6] : c_b[4])
                                                    : (((rg_v & 1u) != 0u) ? c_b[2] : c_b[0]);
                                                i32 cb1 = ((rg_v & 2u) != 0u)
                                                    ? (((rg_v & 1u) != 0u) ? c_b[7] : c_b[5])
                                                    : (((rg_v & 1u) != 0u) ? c_b[3] : c_b[1]);
                                                if (bi_limb < 2u) {
                                                    u32 sh_bi = (bi_limb == 0u) ? 8u : 0u;
                                                    dot_p0 += shl_i64_safe((i64)cb0, sh_bi);
                                                    dot_p1 += shl_i64_safe((i64)cb1, sh_bi);
                                                } else {
                                                    i32 q0 = 0, q1 = 0; u32 rm0 = 0u, rm1 = 0u;
                                                    split_i32_divmod256_rdna4(cb0, q0, rm0);
                                                    split_i32_divmod256_rdna4(cb1, q1, rm1);
                                                    dot_p0 += (i64)q0;
                                                    dot_p1 += (i64)q1;
                                                    rem_p2 = rm0 | (rm1 << 8u);
                                                }
                                            }
                                        } else {
                                            i32x2 vb2 = tok_valid ? load_act_iu8_pair_rdna4<false, true>(lds, act_gm_wm, false, id16, g, half, 0u) : (i32x2){0, 0};
                                            i32x2 vb1 = (tok_valid && !skip_b1) ? load_act_iu8_pair_rdna4<false, true>(lds, act_gm_wm, false, id16, g, half, 1u) : (i32x2){0, 0};
                                            i32x8 h_g = exec_wmma_iu8_dual_hi16<true>(sign_w, va_g, vb2, vb1, skip_b1);
                                            u32 rg_v = opaque_u32_v(r_grp);
                                            #pragma unroll
                                            for (u32 r = 0u; r < 4u; ++r) {
                                                dot_a[r] += (i64)((rg_v == 0u) ? h_g[r] : h_g[4u + r]);
                                            }
                                            if (b0_any) {
                                                i32x2 vb0 = tok_valid ? ((const i32x2*)ptr_add_u32_masked(act_gm_wm, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half] : (i32x2){0, 0};
                                                i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
                                                i32x8 l_g = (sign_w != 0u)
                                                    ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vb0, z8, 0)
                                                    : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 0, vb0, z8, 0);
                                                #pragma unroll
                                                for (u32 r = 0u; r < 4u; ++r) {
                                                    i32 l_quo = 0; u32 l_rem = 0u;
                                                    split_i32_divmod256_rdna4((rg_v == 0u) ? l_g[r] : l_g[4u + r], l_quo, l_rem);
                                                    dot_a[r] += (i64)l_quo;
                                                    rem_lo4 |= (l_rem << (r * 8u));
                                                }
                                            }
                                        }
                                    }
                                }

                                u32 sx16_g_bits = 0u;
                                i32 sum_q_g = 0;
                                if (tok_valid) {
                                    const u32* act_src_ep = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                                    const u32* act_gm_ep = ptr_add_u32_masked(act_src_ep, (tok_n * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                                    sx16_g_bits = act_gm_ep[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g];
                                    if ((sx16_g_bits & 0x7FFFFFFFu) != 0u) {
                                        sum_q_g = (i32)act_gm_ep[LSI4_RDNA4_ACT_SUM16_OFF + g];
                                    }
                                }
                                bool sx_zero = false;
                                i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                                if (sx_zero) sum_q_g = 0;
                                u32 tier_m_g = (act_flags_chk >> 4u) & 3u;
                                i32 unit_q_exp = sx16_exp + ((tier_m_g == LSI4_GPU_PREC_W8A8_I32_I64) ? 8 : ((tier_m_g == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0));
                                if constexpr (IS_PREFILL) {
                                    dot_a[0] = dot_p0;
                                    dot_a[1] = dot_p1;
                                    rem_lo4 = rem_p2 & 0xFFFFu;
                                }
                                u32 s_nat_dt = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
                                const u32* sc_base_u32 = ptr_add_u32_masked(planes_u32, s_sc_dw);

                                merge_step_lds_acc_rdna4<IS_PREFILL, true, true, true, true, !IS_PREFILL>(
                                    lds, mc_plan_u32, tid, r_beg_pre, dot_a, rem_lo4, 0u, b0_any, tok_valid, sx_zero,
                                    sx16_exp, base_shift, sc_base_u32, s_scf, s_sub, s_nat_dt, 0u,
                                    true, blk64 * 64u + g * 16u, sum_q_g, unit_q_exp, tile_m, half, M, K,
                                    !IS_CSP && s_nat_dt == LSI4_GPU_DTYPE_U4_PACKED && s_sub == 2u && s_scf == 0u,
                                    nullptr);
                            }
                        }
                    }
                }
            }
            if constexpr (IS_PREFILL) {
                if (use_coop_lds) _strict_barrier();
            }
        }

        if (tile_m * 16u < M) {
            const u32* ep_xn = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 1u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 0u));
            const u32* ep_xh = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 3u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 2u));
            const u32* ep_bi = (const u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 5u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 4u));
            u32* ep_ou       = (u32*)(((u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 7u) << 32u) | (u64)unpack_mc_ep_scalar_rdna4(v_ep_pack, 6u));
            u32 ep_ps_sig    = unpack_mc_ep_scalar_rdna4(v_ep_pack, 8u);
            u32 ep_ps_ef     = unpack_mc_ep_scalar_rdna4(v_ep_pack, 9u);
            u32 ep_dt        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 10u);
            u32 ep_cf        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 11u);
            u32 ep_rstr      = unpack_mc_ep_scalar_rdna4(v_ep_pack, 12u);
            u32 ep_sf        = unpack_mc_ep_scalar_rdna4(v_ep_pack, 13u);
            u32 tok_out = tile_n * 16u + (lane & 15u);
            if (tok_out < N) {
                finish_mc_spec_epilogue_rdna4<IS_PREFILL, true, false, !IS_PREFILL>(
                    lds, mc_plan_u32, ep_xn, ep_xh, ep_bi, ep_ou,
                    ep_ps_sig, ep_ps_ef, ep_dt, ep_cf,
                    tid, r_grp * R_STEP, ep_sf, false, M, N, K, num_b64, tile_m, lane >> 4u, tok_out,
                    ep_rstr, nullptr);
            }
        }
    }
}

// ============================================================================
// 6. Fourteen Exported RDNA 4 Wave32 Pure-Integer Matrix-Core GEMM Entrypoints
// ============================================================================

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_raw_mc_gemm_rdna4<false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32), amdgpu_num_vgpr(96)))
void lsi4_v3_raw_mc_gemm_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    (void)ah; (void)xh;
    __lds Rdna4McSpecLds<false, true> lds;
    run_raw_mc_gemm_rdna4<false>(lds, p, mp, an, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_raw_mc_gemm_rdna4<true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128), amdgpu_num_vgpr(96)))
void lsi4_v3_raw_mc_prefill_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    (void)ah; (void)xh;
    __lds Rdna4McSpecLds<true, true> lds;
    run_raw_mc_gemm_rdna4<true>(lds, p, mp, an, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}
#pragma clang diagnostic pop

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_direct_mc_gemm_rdna4<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_v3_direct_mc_gemm_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<false, false> lds;
    run_direct_mc_gemm_rdna4<false, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_direct_mc_gemm_rdna4<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_v3_direct_mc_prefill_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<true, false> lds;
    run_direct_mc_gemm_rdna4<true, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_direct_mc_gemm_rdna4<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_v3_direct_fp32_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<false, true> lds;
    run_direct_mc_gemm_rdna4<false, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_direct_mc_gemm_rdna4<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_v3_direct_fp32_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<true, true> lds;
    run_direct_mc_gemm_rdna4<true, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_sparse_mc_gemm_rdna4<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_v3_sparse_mc_gemm_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<false, false> lds;
    run_sparse_mc_gemm_rdna4<false, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_sparse_mc_gemm_rdna4<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_v3_sparse_mc_prefill_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<true, false> lds;
    run_sparse_mc_gemm_rdna4<true, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_sparse_mc_gemm_rdna4<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_v3_spi8_mc_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<false, false> lds;
    run_sparse_mc_gemm_rdna4<false, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_sparse_mc_gemm_rdna4<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_v3_spi8_mc_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<true, false> lds;
    run_sparse_mc_gemm_rdna4<true, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_comp_mc_gemm_rdna4<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32), amdgpu_num_vgpr(96)))
void lsi4_v3_comp_mc_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<false, true> lds;
    run_comp_mc_gemm_rdna4<false, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_comp_mc_gemm_rdna4<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_v3_comp_mc_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<true, true> lds;
    run_comp_mc_gemm_rdna4<true, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_comp_mc_gemm_rdna4<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32), amdgpu_num_vgpr(96)))
void lsi4_v3_csp_mc_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<false, true> lds;
    run_comp_mc_gemm_rdna4<false, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}
#pragma clang diagnostic pop

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_comp_mc_gemm_rdna4<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_v3_csp_mc_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds Rdna4McSpecLds<true, true> lds;
    run_comp_mc_gemm_rdna4<true, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}
