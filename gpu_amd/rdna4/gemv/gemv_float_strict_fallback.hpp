// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/gemv/gemv_float_strict_fallback.hpp — RDNA 4 (gfx1201, gfx1200, Wave32) Exact
// 5-Limb FP32 StickySuperAccI128 Decode GEMV Kernels and Cold Rolled Strict-Bitwise (Kulisch896)
// / Mixed-Subformat General BF16 & FP16 Fallback Decode GEMV Kernels.
//
// What this module computes:
//   Six single-launch 256-thread (8 Wave32s/workgroup) decode GEMV entrypoints preserving the
//   canonical 14-parameter C ABI:
//     1. lsi4_rdna4_fused_gemv_bf16 & lsi4_rdna4_fused_gemv_bf16_n1: Cold strict-bitwise
//        (StickyAccI64 Kulisch parity when call_flags bit 3 == 0) and general mixed-subformat
//        BF16 fallback over subformats 0, 1, 2, 5, 7, 10, 12, 13, 16, 20, 21, and 22 using rolled
//        (UNROLL_K = false) 32-bit VGPR VOP3P 2x16-bit and 2-octave unpackers plus VGPR scalar
//        stashing so .text stays well below 32,768 bytes with zero register spills.
//     2. lsi4_rdna4_fused_gemv_fp16 & lsi4_rdna4_fused_gemv_fp16_n1: Cold strict-bitwise
//        (StickyAccI64 Kulisch parity when call_flags bit 3 == 0) and general mixed-subformat
//        FP16 fallback over subformats 0, 1, 2, 5, 7, 10, 12, 13, 19, 20, and 23 enforcing the
//        0-ULP subformat 19 F32_16 scale invariant.
//     3. lsi4_rdna4_fused_gemv_fp32 & lsi4_rdna4_fused_gemv_fp32_n1: Exact single-pass 1..5-limb
//        pure-integer BFP24 Matrix-Core FP32 decode GEMV over subformats 0, 1, 2, 5, 7, 12, 13,
//        15, 17, 18, and 24 accumulating into 128-bit StickySuperAccI128 with zero floating-point
//        instructions and single-step round-to-nearest-even conversion.
//
// Why its math is exact:
//   FP32 tiles unpack lossless 1..5-limb signed/unsigned 8-bit slices and BFP24 activation limbs
//   onto v_wmma_i32_16x16x16_iu8, merging exact radix-256 products into 126-bit StickySuperAccI128
//   before one final IEEE-754 ties-to-even rounding step. Strict-bitwise BF16/FP16 fallback tiles
//   normalize subnormal activations by exact powers of two (2^8 / 2^10), split multi-octave dyadic
//   weights into 3 non-overlapping mantissa bands so every 16-element dot product is exact in FP32,
//   and merge partials into StickyAccI64.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp (compiled into gpu_amd/bin/gfx120{0,1}.hsaco).
//   - Dispatched by engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/{vdot_and_wmma_ops, vop3p_float_unpack,
//     raw_act_loaders, ieee754_chunk_epilogue}.hpp.

#include "../common/fp32_u128_epilogue.hpp"

template <u32 DTYPE_MODE>
struct __attribute__((aligned(16))) Rdna4FusedGemvFloatLds {
    union {
        f32 red_f32[8][16];             // [0..512):  8 waves x 16 rows FP32 reduction
        struct {
            i64 sig[8][16];             // [0..1024): 8 waves x 16 rows StickyAccI64 significand
            i32 exp[8][16];             // [1024..1536): 8 waves x 16 rows StickyAccI64 exp2
            u32 nf[8][16];              // [1536..2048): 8 waves x 16 rows non-finite/-0 state
        } red64;
    };
};

template <>
struct __attribute__((aligned(16))) Rdna4FusedGemvFloatLds<2u> {
    struct {
        u64 hi[8][16];                  // [0..1024): 8 waves x 16 rows StickySuperAccI128 hi
        u64 lo[8][16];                  // [1024..2048): 8 waves x 16 rows StickySuperAccI128 lo
        u32 se[8][16];                  // [2048..2560): 8 waves x 16 rows packed sign+exp2
        u32 nf[8][16];                  // [2560..3072): 8 waves x 16 rows non-finite/-0 state
    } red128;
};

static_assert(sizeof(Rdna4FusedGemvFloatLds<0u>) <= 8192u, "BF16 fallback LDS must stay <= 8,192 bytes");
static_assert(sizeof(Rdna4FusedGemvFloatLds<1u>) <= 8192u, "FP16 fallback LDS must stay <= 8,192 bytes");
static_assert(sizeof(Rdna4FusedGemvFloatLds<2u>) <= 8192u, "FP32 u128 LDS must stay <= 8,192 bytes");

// Rolled cold Strict-Bitwise (Kulisch896 StickyAccI64) & mixed-subformat general fallback for BF16/FP16 GEMV.
template <u32 DTYPE_MODE, bool TOK_N1>
static __attribute__((always_inline)) void run_fused_gemv_float_fallback_rdna4(
    __attribute__((address_space(3))) Rdna4FusedGemvFloatLds<DTYPE_MODE>& lds,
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
    (void)master_lut_arg;
    constexpr bool IS_BF16 = (DTYPE_MODE == 0u);
    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 tok_n = TOK_N1 ? 0u : __builtin_amdgcn_workgroup_id_x();
    bool multi4 = (!TOK_N1) && (M >= 8192u) && ((M & 63u) == 0u);
    u32 wg_y = __builtin_amdgcn_workgroup_id_y();
    if ((!TOK_N1 && tok_n >= N) || (wg_y * (multi4 ? 64u : 16u)) >= M || K == 0u) return;

    u32 v_ep_pack = pack_pq_ep_scalars_rdna4(
        lane, bias_u32, out_u32, ps_sig32, ps_exp_flags,
        __builtin_amdgcn_readfirstlane(dtypes_packed),
        __builtin_amdgcn_readfirstlane(call_flags),
        __builtin_amdgcn_readfirstlane(out_row_stride));
    u64 p_pl_u64 = (u64)planes_u32;
    u64 p_xn_u64 = (u64)x_nat_raw_u32;
    writelane_imm_pq_rdna4<10u>(v_ep_pack, (u32)p_pl_u64);
    writelane_imm_pq_rdna4<11u>(v_ep_pack, (u32)(p_pl_u64 >> 32u));
    writelane_imm_pq_rdna4<12u>(v_ep_pack, (u32)p_xn_u64);
    writelane_imm_pq_rdna4<13u>(v_ep_pack, (u32)(p_xn_u64 >> 32u));
    if constexpr (!TOK_N1) {
        writelane_imm_pq_rdna4<14u>(v_ep_pack, tok_n);
    }

    u32 r_sub_tile = multi4 ? __builtin_amdgcn_readfirstlane(wave_id >> 1u) : 0u;
    u32 kw_id = multi4 ? __builtin_amdgcn_readfirstlane(wave_id & 1u) : wave_id;
    u32 n_kw = multi4 ? 2u : 8u;
    u32 tile_m = wg_y * (multi4 ? 4u : 1u) + r_sub_tile;
    u32 rm = tile_m * 16u + id16;

    u32 s_dt_init = unpack_ep_lane_rdna4(v_ep_pack, 6u);
    u32 s_cf_init = unpack_ep_lane_rdna4(v_ep_pack, 7u);
    u32 act_dt = s_dt_init & 0xFFu;
    bool fast_f32_mode = (s_cf_init & LSI4_MC_CALL_FAST_F32_ACCUM) != 0u;
    bool inline_csr_en = (s_cf_init & LSI4_MC_CALL_INLINE_CSR) != 0u;
    u32 tok_base = TOK_N1 ? 0u : opaque_u32_v(tok_n * K);
    u32 num_b_tot = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    u32 num_b64 = (K + 63u) >> 6u;
    CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    bool has_csr_wg = inline_csr_en
        && ((__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]) & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u);

    f32 my_sum = 0.0f;
    StickyAccI64 my_acc = sticky_acc_i64_zero();
    u32 nf_state = 0u;

    #pragma clang loop unroll(disable)
    for (u32 blk64 = kw_id; blk64 < num_b64; blk64 += n_kw) {
        u32 tile_id = tile_m * num_b64 + blk64;
        u32 t_idx = tile_id, bucket_idx = 0u;
        if (tile_dir_u32 != nullptr) {
            t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
            u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
            bucket_idx = bmeta & 0xFFu;
            if (((bmeta >> 8u) & 0xFFu) == LSI4_GPU_TILE_SUBFMT_ZERO) continue;
        }
        if (bucket_idx >= num_b_tot) continue;

        u32 s_bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
        u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
        u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
        u32 raw_sub = cfg4 & 0xFFu;
        if (raw_sub == LSI4_GPU_TILE_SUBFMT_ZERO) continue;
        u32 va_slices = (cfg4 >> 16u) & 0xFFu;
        u32 eff_sub = (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8)
            ? ((va_slices == 7u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7 : LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8)
            : raw_sub;
        u32 scf_0 = (cfg4 >> 8u) & 0xFFu;
        u32 s_edt = cfg5 & 0xFFu;

        u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
        u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_PLANE_OFF]);
        u32 sc_stride = tile_scale_byte_stride(scf_0);

        CGPtr<u32> pl_ptr = ptr_from_g_u32_pair_rdna4(
            unpack_ep_lane_rdna4(v_ep_pack, 10u), unpack_ep_lane_rdna4(v_ep_pack, 11u));
        CGPtr<u32> xn_ptr = ptr_from_g_u32_pair_rdna4(
            unpack_ep_lane_rdna4(v_ep_pack, 12u), unpack_ep_lane_rdna4(v_ep_pack, 13u));

        CGPtr<u32> va_base_u32  = ptr_add_g_u32_masked(pl_ptr, (p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
        CGPtr<u32> sc_base_u32  = ptr_add_g_u32_masked(pl_ptr, (p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
        CGPtr<u32> aux_base_u32 = ptr_add_g_u32_masked(pl_ptr, (p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u);

        bool sc_exp8 = (scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16);
        bool sc_none = (scf_0 == LSI4_GPU_TILE_SCALE_NONE);
        bool is_dy = (IS_BF16 && (eff_sub == 22u || eff_sub == 21u || eff_sub == 16u))
                  || (!IS_BF16 && (eff_sub == 23u || eff_sub == 19u));
        bool needs_ts21 = dyadic_1wmma_needs_ts_postscale21_rdna4(eff_sub, scf_0);
        u32 et = sc_exp8 ? ((sc_base_u32[id16 >> 2u] >> ((id16 & 3u) << 3u)) & 0xFFu) : 1u;
        u32 ts = (!sc_exp8 && !sc_none)
            ? load_tile_scale_bits_g_at_rdna4(sc_base_u32, scf_0, id16, 0u) : 0x3F800000u;
        u32 et_eff = is_dy ? resolve_dyadic_1wmma_etop_rdna4<IS_BF16>(eff_sub, scf_0, sc_base_u32, id16) : et;
        if (needs_ts21 && (ts & 0x7FFFFFFFu) == 0u) et_eff = 0u;
        bool row_ps = is_dy ? dyadic_1wmma_row_prescaled_rdna4<IS_BF16>(eff_sub, et_eff) : false;
        bool direct_f32 = fast_f32_mode && is_dy && (!needs_ts21)
                       && ((__builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu) == 0u);

        i32x2 blk_cw_pair = {0, 0};
        u32 blk_hi1w = 0u;
        preload_fused_gemv_blk64_meta_rdna4<DTYPE_MODE>(
            eff_sub, va_base_u32, aux_base_u32, false, lane, blk_cw_pair, blk_hi1w);

        i32 pre_exp = is_dy ? 0 : ((eff_sub == 13u) ? -12 : ((eff_sub == 10u || eff_sub == 12u || eff_sub == 20u) ? -4 : 0));
        f32 tile_f32 = 0.0f;
        StickyAccI64 tile_acc = sticky_acc_i64_zero();

        #pragma clang loop unroll(disable)
        for (u32 g = 0u; g < 4u; ++g) {
            u32 kg16 = blk64 * 64u + g * 16u;
            if (kg16 >= K) continue;
            i32x4 act_v4 = load_raw_act_vec8_ptr_rdna4<IS_BF16>(xn_ptr, tok_base, kg16 + half * 8u, K, act_dt);
            i32 act_exp_adj = 0;
            if (!fast_f32_mode) {
                normalize_act_vec8_subnorm_rdna4<IS_BF16>(act_v4, act_exp_adj);
            }

            if (is_dy) {
                i32x2 w0_p = load_wt_i32x2_rdna4(va_base_u32, g * 64u + lane * 2u, false);
                u32 cw_u = (g < 2u) ? (u32)blk_cw_pair[0] : (u32)blk_cw_pair[1];
                u32 cw16 = (cw_u >> ((g & 1u) * 16u)) & 0xFFFFu;
                u32 hi8 = (blk_hi1w >> (g * 8u)) & 0xFFu;
                u32 nw = (IS_BF16 && eff_sub == 22u)
                    ? 0u : load_wt_u32_rdna4(va_base_u32, 256u + (g >> 1u) * 64u + lane * 2u + (g & 1u), false);
                u32 n_sp = (!fast_f32_mode && (eff_sub == 21u || eff_sub == 16u || eff_sub == 19u)) ? 3u : 1u;
                float8 zero_f8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma clang loop unroll(disable)
                for (u32 sp_i = 0u; sp_i < n_sp; ++sp_i) {
                    u32 sp_part = (n_sp == 1u) ? 0u : (sp_i + 1u);
                    f32 d0 = 0.0f;
                    if constexpr (IS_BF16) {
                        short8 wt_s8 = (eff_sub == 22u)
                            ? unpack_bf16_subfmt22_short8_rdna4<false>(et_eff, w0_p, cw16, hi8)
                            : unpack_bf16_subfmt21_or_16_short8_rdna4<false>(eff_sub, et_eff, w0_p, nw, sp_part);
                        if constexpr (TOK_N1) {
                            d0 = sum_halves_f32_permlanex16_rdna4(fdot2_short8_rdna4(act_v4, wt_s8, 0.0f));
                        } else {
                            d0 = wmma_f32_16x16x16_bf16_rdna4(__builtin_bit_cast(short8, act_v4), wt_s8, zero_f8)[0];
                        }
                    } else {
                        half8 wt_h8 = (eff_sub == 23u)
                            ? unpack_fp16_subfmt23_half8_rdna4<false>(et_eff, w0_p, nw, cw16)
                            : unpack_fp16_subfmt19_half8_rdna4<false>(et_eff, w0_p, nw, cw16, hi8, sp_part);
                        if constexpr (TOK_N1) {
                            d0 = sum_halves_f32_permlanex16_rdna4(fdot2_half8_rdna4(act_v4, wt_h8, 0.0f));
                        } else {
                            d0 = wmma_f32_16x16x16_f16_rdna4(__builtin_bit_cast(half8, act_v4), wt_h8, zero_f8)[0];
                        }
                    }
                    if (fast_f32_mode) {
                        if (direct_f32) my_sum += d0;
                        else tile_f32 += d0;
                    } else {
                        u32 db = f32_to_u32_bits(d0);
                        if (lane < 16u && rm < M && (db & 0x7FFFFFFFu) != 0u) {
                            StickyAccI64 dg = unpack_ieee_f32_bits_to_sticky_i64(db);
                            dg.exp2 += act_exp_adj + (row_ps ? (IS_BF16 ? -8 : -10) : 0);
                            tile_acc = merge_acc_i64_fused_rdna4(tile_acc, dg);
                        }
                    }
                }
            } else {
                i32x2 va0 = {0, 0}, va1 = {0, 0}, va2 = {0, 0};
                decode_fused_gemv_nondyadic_3limb_rdna4(
                    eff_sub, s_edt, va_base_u32, aux_base_u32, g, lane, va0, va1, va2);
                bool has_l1 = (eff_sub == 10u || eff_sub == 12u || eff_sub == 13u || eff_sub == 20u);
                bool has_l2 = (eff_sub == 13u);
                u32 hp0 = 0u, hp1 = 0u, hp2 = 0u, hp3 = 0u;
                u32 lp0 = 0u, lp1 = 0u, lp2 = 0u, lp3 = 0u;
                bool any_lo = pack_3limb_to_1wmma_hi_lo_rdna4<IS_BF16, false>(
                    va0, va1, va2, has_l1, has_l2, pre_exp,
                    hp0, hp1, hp2, hp3, lp0, lp1, lp2, lp3);
                u32 n_hl = (__builtin_amdgcn_ballot_w32(any_lo) != 0u) ? 2u : 1u;
                #pragma clang loop unroll(disable)
                for (u32 hl = 0u; hl < n_hl; ++hl) {
                    u32 p0 = (hl == 0u) ? hp0 : lp0;
                    u32 p1 = (hl == 0u) ? hp1 : lp1;
                    u32 p2 = (hl == 0u) ? hp2 : lp2;
                    u32 p3 = (hl == 0u) ? hp3 : lp3;
                    f32 d_hl = wmma_16x16x16_gemv_row0_rdna4<IS_BF16, TOK_N1>(act_v4, p0, p1, p2, p3);
                    if (fast_f32_mode) {
                        tile_f32 += d_hl;
                    } else {
                        u32 db = f32_to_u32_bits(d_hl);
                        if (lane < 16u && rm < M && (db & 0x7FFFFFFFu) != 0u) {
                            StickyAccI64 dg = unpack_ieee_f32_bits_to_sticky_i64(db);
                            dg.exp2 += act_exp_adj;
                            tile_acc = merge_acc_i64_fused_rdna4(tile_acc, dg);
                        }
                    }
                }
            }
        }

        if (fast_f32_mode) {
            if (!direct_f32 && lane < 16u) {
                f32 row_mul = 0.0f;
                if (is_dy) {
                    row_mul = needs_ts21
                        ? (((ts & 0x7FFFFFFFu) == 0u || (ts & 0x7FFFFFFFu) >= 0x7F800000u)
                            ? 0.0f : __builtin_amdgcn_ldexpf(u32_to_f32(ts), 21))
                        : (row_ps ? (IS_BF16 ? 0.00390625f : 0.0009765625f) : 1.0f);
                } else {
                    i32 base_shift = (eff_sub == 10u) ? -4 : 0;
                    i32 adj_exp = base_shift - pre_exp;
                    if (sc_exp8) {
                        i32 e_bias = (!IS_BF16 && eff_sub == 20u) ? 29 : 141;
                        row_mul = (et == 0u) ? 0.0f : __builtin_amdgcn_ldexpf(1.0f, ((i32)et - e_bias) + adj_exp);
                    } else if (sc_none) {
                        row_mul = __builtin_amdgcn_ldexpf(1.0f, adj_exp);
                    } else if ((ts & 0x7FFFFFFFu) != 0u && (ts & 0x7FFFFFFFu) < 0x7F800000u) {
                        row_mul = __builtin_amdgcn_ldexpf(u32_to_f32(ts), adj_exp);
                    }
                }
                my_sum = __builtin_fmaf(tile_f32, row_mul, my_sum);
            }
        } else if (lane < 16u && rm < M && tile_acc.acc != 0LL) {
            if (is_dy) {
                // 0-ULP subformat 19 guard: only BF16 subformat 16 scales by ts * 2^21.
                if (needs_ts21) {
                    u32 tmag = ts & 0x7FFFFFFFu, tsgn = ts >> 31u;
                    if (tmag == 0u || tmag >= 0x7F800000u) {
                        tile_acc = sticky_acc_i64_zero();
                    } else {
                        u32 te = tmag >> 23u;
                        u32 sc_sig = (te == 0u) ? (tmag & 0x7FFFFFu) : (0x800000u | (tmag & 0x7FFFFFu));
                        i32 sc_exp = ((te == 0u) ? -149 : ((i32)te - 150)) + 21;
                        tile_acc = scale_i64_by_u32_rdna4(tile_acc, sc_sig, sc_exp, tsgn);
                    }
                }
            } else {
                i32 base_shift = (eff_sub == 10u) ? -4 : 0;
                i32 adj_exp = base_shift - pre_exp;
                if (sc_exp8) {
                    if (et == 0u) tile_acc = sticky_acc_i64_zero();
                    else tile_acc.exp2 += ((i32)et - ((!IS_BF16 && eff_sub == 20u) ? 29 : 141)) + adj_exp;
                } else if (sc_none) {
                    tile_acc.exp2 += adj_exp;
                } else {
                    u32 tmag = ts & 0x7FFFFFFFu, tsgn = ts >> 31u;
                    if (tmag == 0u || tmag >= 0x7F800000u) {
                        tile_acc = sticky_acc_i64_zero();
                    } else {
                        u32 te = tmag >> 23u;
                        u32 sc_sig = (te == 0u) ? (tmag & 0x7FFFFFu) : (0x800000u | (tmag & 0x7FFFFFu));
                        i32 sc_exp = ((te == 0u) ? -149 : ((i32)te - 150)) + adj_exp;
                        tile_acc = scale_i64_by_u32_rdna4(tile_acc, sc_sig, sc_exp, tsgn);
                    }
                }
            }
            if (tile_acc.acc != 0LL) {
                my_acc = merge_acc_i64_fused_rdna4(my_acc, tile_acc);
            }
        }
    }

    CGPtr<u32> xn_csr = ptr_from_g_u32_pair_rdna4(
        unpack_ep_lane_rdna4(v_ep_pack, 12u), unpack_ep_lane_rdna4(v_ep_pack, 13u));

    if (fast_f32_mode) {
        if (has_csr_wg && lane < 16u) {
            accum_nat_csr_f32_strided_g_rdna4(
                mc_plan_u32, xn_csr, tok_base, act_dt, rm, M, K, kw_id, n_kw, my_sum);
        }
        if (lane < 16u) {
            lds.red_f32[wave_id][lane] = my_sum;
        }
        _strict_barrier();
        if (kw_id != 0u) return;

        if (lane < 16u && rm < M) {
            f32 acc = 0.0f;
            u32 w_base = r_sub_tile * n_kw;
            if (multi4) {
                acc = lds.red_f32[w_base][lane] + lds.red_f32[w_base + 1u][lane];
            } else {
                #pragma clang loop unroll(disable)
                for (u32 w = 0u; w < 8u; ++w) {
                    acc += lds.red_f32[w][lane];
                }
            }
            CGPtr<u32> ep_bi = ptr_from_g_u32_pair_rdna4(
                unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
            GPtr<u32> ep_ou = mut_ptr_from_g_u32_pair_rdna4(
                unpack_ep_lane_rdna4(v_ep_pack, 2u), unpack_ep_lane_rdna4(v_ep_pack, 3u));
            u32 ep_ps_sig = unpack_ep_lane_rdna4(v_ep_pack, 4u);
            u32 ep_ps_ef  = unpack_ep_lane_rdna4(v_ep_pack, 5u);
            u32 ep_dt     = unpack_ep_lane_rdna4(v_ep_pack, 6u);
            u32 ep_cf     = unpack_ep_lane_rdna4(v_ep_pack, 7u);
            u32 ep_rstr   = unpack_ep_lane_rdna4(v_ep_pack, 8u);
            u32 ep_tok    = TOK_N1 ? 0u : unpack_ep_lane_rdna4(v_ep_pack, 14u);
            apply_post_scale_bias_and_store_row16_f32_rdna4(
                acc, ep_bi, ep_ou, ep_ps_sig, ep_ps_ef,
                ep_dt, ep_cf, ep_tok, ep_rstr, lane, rm, M);
        }
        return;
    }

    if (has_csr_wg && lane < 16u) {
        accum_nat_csr_sticky_i64_strided_g_rdna4(
            mc_plan_u32, xn_csr, tok_base, act_dt, rm, M, K, kw_id, n_kw, my_acc, nf_state);
    }

    if (lane < 16u) {
        lds.red64.sig[wave_id][lane] = my_acc.acc;
        lds.red64.exp[wave_id][lane] = my_acc.exp2;
        lds.red64.nf[wave_id][lane]  = nf_state;
    }
    _strict_barrier();
    if (kw_id != 0u) return;

    if (lane < 16u && rm < M) {
        my_acc = sticky_acc_i64_zero();
        nf_state = 0u;
        #pragma clang loop unroll(disable)
        for (u32 w = 0u; w < n_kw; ++w) {
            u32 w_idx = r_sub_tile * n_kw + w;
            u32 wnf = lds.red64.nf[w_idx][lane];
            if (wnf > 1u) {
                u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                u32 lhs = (cur_nf != 0u) ? cur_nf
                    : ((my_acc.acc == 0LL) ? ((nf_state & 1u) << 31u)
                    : ((my_acc.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                nf_state = ieee_nonfin_add_bits_int(lhs, wnf);
                my_acc = sticky_acc_i64_zero();
            } else if (nf_state <= 1u) {
                i64 sw = lds.red64.sig[w_idx][lane];
                if (sw != 0LL) {
                    my_acc = merge_acc_i64_fused_rdna4(my_acc, StickyAccI64{sw, lds.red64.exp[w_idx][lane]});
                }
            }
        }

        CGPtr<u32> ep_bi = ptr_from_g_u32_pair_rdna4(
            unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
        GPtr<u32> ep_ou = mut_ptr_from_g_u32_pair_rdna4(
            unpack_ep_lane_rdna4(v_ep_pack, 2u), unpack_ep_lane_rdna4(v_ep_pack, 3u));
        u32 ep_ps_sig = unpack_ep_lane_rdna4(v_ep_pack, 4u);
        u32 ep_ps_ef  = unpack_ep_lane_rdna4(v_ep_pack, 5u);
        u32 ep_dt     = unpack_ep_lane_rdna4(v_ep_pack, 6u);
        u32 ep_cf     = unpack_ep_lane_rdna4(v_ep_pack, 7u);
        u32 ep_rstr   = unpack_ep_lane_rdna4(v_ep_pack, 8u);
        u32 ep_tok    = TOK_N1 ? 0u : unpack_ep_lane_rdna4(v_ep_pack, 14u);

        apply_post_scale_sticky_i64_nf_rdna4(my_acc, nf_state, ep_ps_sig, ep_ps_ef);

        u32 out_dtype  = (ep_dt >> 8u) & 0xFFu;
        u32 bi_dt      = (ep_dt >> 16u) & 0xFFu;
        u32 out_odd    = (ep_dt >> 24u) & 1u;
        u32 eff_stride = (ep_rstr >= out_odd + M) ? ep_rstr : (out_odd + M);
        u32 dst_idx    = (TOK_N1 ? 0u : (ep_tok * eff_stride)) + out_odd + rm;
        bool acc_mode  = (ep_cf & LSI4_MC_CALL_ACCUMULATE) != 0u;

        merge_bias_and_acc_sticky_i64_g_rdna4(
            my_acc, nf_state, ep_bi, bi_dt, rm, (CGPtr<u32>)ep_ou, out_dtype, dst_idx, acc_mode);

        u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
        u32 enc = rne_sticky_to_out_fused_rdna4(my_acc, cur_nf, nf_state & 1u, out_dtype);
        store_out_row16_dpp_g_rdna4(ep_ou, dst_idx, enc, out_dtype, out_odd, acc_mode, lane, rm, M);
    }
}

// Pure-integer 5-limb BFP24 Matrix-Core StickySuperAccI128 FP32 decode GEMV (zero float instructions).
template <bool TOK_N1>
static __attribute__((always_inline)) void run_fused_gemv_fp32_u128_rdna4(
    __attribute__((address_space(3))) Rdna4FusedGemvFloatLds<2u>& lds,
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
    (void)master_lut_arg;
    u32 tid_init = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid_init >> 5u);
    u32 tok_n = TOK_N1 ? 0u : __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    if ((!TOK_N1 && tok_n >= N) || (tile_m * 16u) >= M || K == 0u) return;

    u32 kw_id = wave_id;
    constexpr u32 n_kw = 8u;

    u32 v_ep_pack = pack_pq_ep_scalars_rdna4(
        tid_init & 31u, bias_u32, out_u32, ps_sig32, ps_exp_flags,
        __builtin_amdgcn_readfirstlane(dtypes_packed),
        __builtin_amdgcn_readfirstlane(call_flags),
        out_row_stride);

    u32 act_dt = __builtin_amdgcn_readfirstlane(dtypes_packed & 0xFFu);
    bool nontemp = false;
    bool inline_csr_en = ((call_flags & LSI4_MC_CALL_INLINE_CSR) != 0u);
    u32 tok_base = TOK_N1 ? 0u : opaque_u32_v(tok_n * K);
    u32 num_b_tot = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);

    StickySuperAccI128 my_acc128 = sticky_superacc_i128_zero();
    u32 nf_state = 0u;
    u32 num_b64 = (K + 63u) >> 6u;
    CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    bool has_csr_wg = inline_csr_en && ((mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS] & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u);

    #pragma clang loop unroll(disable)
    for (u32 outer_ph = 0u; outer_ph < 3u; ++outer_ph) {
        u32 ph_u = __builtin_amdgcn_readfirstlane(outer_ph);
        u32 lane_ep = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
        u32 r0_tile = tile_m * 16u;
        u32 r1_tile = ((r0_tile + 16u) < M) ? (r0_tile + 16u) : M;
        CGPtr<u32> csr_ro_wg = nullptr;
        CGPtr<u32> csr_ck_wg = nullptr;
        CGPtr<u32> csr_cv_wg = nullptr;
        u32 s_csr_span = 0u;
        if (ph_u == 1u && has_csr_wg && r0_tile < M) {
            csr_ro_wg = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO);
            if (csr_ro_wg != nullptr) {
                csr_ck_wg = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO);
                csr_cv_wg = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO);
                if (csr_ck_wg != nullptr && csr_cv_wg != nullptr) {
                    u32 r_chk = r0_tile + (lane_ep & 15u);
                    u32 r_safe = (r_chk < M) ? r_chk : (M - 1u);
                    u32 row_nnz = (r_chk < r1_tile) ? (csr_ro_wg[r_safe + 1u] - csr_ro_wg[r_safe]) : 0u;
                    #pragma unroll
                    for (u32 o = 8u; o >= 1u; o >>= 1u) {
                        u32 pn = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane_ep ^ o) << 2u), (i32)row_nnz);
                        if (pn > row_nnz) row_nnz = pn;
                    }
                    s_csr_span = __builtin_amdgcn_readfirstlane(row_nnz);
                }
            }
        }
        u32 s_it_beg  = __builtin_amdgcn_readfirstlane((ph_u < 2u) ? kw_id : 0u);
        u32 s_it_end  = __builtin_amdgcn_readfirstlane((ph_u == 0u) ? num_b64 : ((ph_u == 1u) ? s_csr_span : (n_kw + 4u)));
        u32 s_it_step = __builtin_amdgcn_readfirstlane((ph_u < 2u) ? n_kw : 1u);
        u32 sub_tm    = 0u;
        u32 step_this = s_it_step;

        #pragma clang loop unroll(disable)
        for (u32 s_it = s_it_beg; s_it < s_it_end; s_it += step_this) {
            step_this = s_it_step;
            u32 s_bkt_pk = 0u, e_top_row = 1u, ts_bits_row = 0x3F800000u;
            i32 base_shift = 0, e_ref = 0;
            u64 t128_hi = 0ULL, t128_lo = 0ULL;

            if (ph_u == 0u) {
                u32 blk64 = s_it;
                u32 tile_id = tile_m * num_b64 + blk64;
                u32 t_idx = tile_id, bucket_idx = 0u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                    u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                    bucket_idx = bmeta & 0xFFu;
                    if (((bmeta >> 8u) & 0xFFu) == LSI4_GPU_TILE_SUBFMT_ZERO) continue;
                }
                if (bucket_idx >= num_b_tot) continue;

                u32 s_bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
                u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                u32 raw_sub = cfg4 & 0xFFu;
                u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                u32 e_sub = (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8)
                    ? ((va_slices == 14u) ? 18u : ((va_slices == 7u) ? 19u : 16u)) : raw_sub;
                u32 scf_0 = (cfg4 >> 8u) & 0xFFu;
                u32 edt_0 = cfg5 & 0xFFu;

                u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                u32 sc_stride = tile_scale_byte_stride(scf_0);
                u32 va_w_off = opaque_u32_v((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
                u32 sc_w_off = opaque_u32_v((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
                u32 aux_w_off = opaque_u32_v((p_off + mc_plan_u32[s_bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u);
                CGPtr<u32> sc_base_u32 = ptr_add_g_u32_masked(planes_u32, sc_w_off);

                u32 bit_e = 1u << e_sub;
                constexpr u32 L4 = (1u << 15u) | (1u << 17u) | (1u << 24u);
                u32 nl_0 = (e_sub == 18u) ? 5u
                         : (((bit_e & L4) != 0u) ? 4u : ((e_sub == 13u) ? 3u : ((e_sub == 12u) ? 2u : 1u)));
                s_bkt_pk = __builtin_amdgcn_readfirstlane(e_sub | (scf_0 << 8u) | (edt_0 << 16u) | (nl_0 << 24u));
                asm volatile("" : "+s"(s_bkt_pk));
                base_shift = (e_sub == 15u) ? -4 : 0;

                u32 b2_w4 = 0u, b1_w4 = 0u, b0_w4 = 0u, s_act_fl = 0u;
                i32 sx_l = 0, dummy_sum = 0;
                slice_act_inline_k16_per_g_rdna4<false, false>(
                    x_nat_raw_u32, tok_base, blk64, K, act_dt, false, 0,
                    b2_w4, b1_w4, b0_w4, sx_l, dummy_sum, s_act_fl);
                if ((s_act_fl >> 5u) == 0xFu) continue;

                u32 lane_t = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                CGPtr<u32> va_base_u32 = ptr_add_g_u32_masked(planes_u32, va_w_off);
                CGPtr<u32> aux_base_u32 = ptr_add_g_u32_masked(planes_u32, aux_w_off);
                i32x2 blk_cw_pair = {0, 0};
                u32 blk_hi1w = 0u;
                preload_fused_gemv_blk64_meta_rdna4<2u>(
                    s_bkt_pk & 0xFFu, va_base_u32, aux_base_u32, nontemp, lane_t,
                    blk_cw_pair, blk_hi1w);

                u32 id16_t = lane_t & 15u;
                if (scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16) {
                    e_top_row = (sc_base_u32[id16_t >> 2u] >> ((id16_t & 3u) << 3u)) & 0xFFu;
                } else if (scf_0 != LSI4_GPU_TILE_SCALE_NONE) {
                    ts_bits_row = (scf_0 == LSI4_GPU_TILE_SCALE_F32_16)
                        ? sc_base_u32[id16_t]
                        : ((opaque_u32_v(sc_base_u32[id16_t >> 1u]) >> ((id16_t & 1u) << 4u)) << 16u);
                }

                i32 sx0 = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_ds_bpermute(0,  sx_l)) - (((s_act_fl >> 1u) & 1u) ? 8 : 0);
                i32 sx1 = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_ds_bpermute(4,  sx_l)) - (((s_act_fl >> 2u) & 1u) ? 8 : 0);
                i32 sx2 = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_ds_bpermute(8,  sx_l)) - (((s_act_fl >> 3u) & 1u) ? 8 : 0);
                i32 sx3 = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_ds_bpermute(12, sx_l)) - (((s_act_fl >> 4u) & 1u) ? 8 : 0);
                i32 mn = 0x3FFFFFFF, mx = -0x3FFFFFFF;
                if (((s_act_fl >> 5u) & 1u) == 0u) { mn = sx0; mx = sx0; }
                if (((s_act_fl >> 6u) & 1u) == 0u) { if (sx1 < mn) mn = sx1; if (sx1 > mx) mx = sx1; }
                if (((s_act_fl >> 7u) & 1u) == 0u) { if (sx2 < mn) mn = sx2; if (sx2 > mx) mx = sx2; }
                if (((s_act_fl >> 8u) & 1u) == 0u) { if (sx3 < mn) mn = sx3; if (sx3 > mx) mx = sx3; }
                i32 s_emin = __builtin_amdgcn_readfirstlane(mn);
                i32 s_emax = __builtin_amdgcn_readfirstlane(mx);
                bool fast_tile = ((s_emax - s_emin) <= 54);
                u32 cur_tm = __builtin_amdgcn_readfirstlane(sub_tm);
                u32 g_beg = __builtin_amdgcn_readfirstlane(fast_tile ? 0u : cur_tm);
                u32 g_end = __builtin_amdgcn_readfirstlane(fast_tile ? 4u : (cur_tm + 1u));
                if (!fast_tile && cur_tm < 3u) {
                    step_this = 0u;
                    sub_tm = __builtin_amdgcn_readfirstlane(cur_tm + 1u);
                } else {
                    sub_tm = 0u;
                }
                e_ref = fast_tile ? s_emin : ((g_beg == 0u) ? sx0 : ((g_beg == 1u) ? sx1 : ((g_beg == 2u) ? sx2 : sx3)));
                u32 eff_sub = s_bkt_pk & 0xFFu;
                u32 s_edt = (s_bkt_pk >> 16u) & 0xFFu;
                u32 n_limbs = s_bkt_pk >> 24u;
                bool skip_b1 = (s_act_fl & 1u) != 0u;

                #pragma clang loop unroll(disable)
                for (u32 s_g = g_beg; s_g < g_end; ++s_g) {
                    u32 g = __builtin_amdgcn_readfirstlane(s_g);
                    if (((s_act_fl >> (5u + g)) & 1u) == 0u) {
                        u32 lane_g = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                        bool b0_any = (((s_act_fl >> (1u + g)) & 1u) != 0u);
                        i32x2 act_b2 = gather_act_va_k16_rdna4(lane_g, g, b2_w4);
                        i32x2 act_b1 = skip_b1 ? (i32x2){0, 0} : gather_act_va_k16_rdna4(lane_g, g, b1_w4);
                        i32x2 act_b0 = b0_any  ? gather_act_va_k16_rdna4(lane_g, g, b0_w4) : (i32x2){0, 0};

                        i64 row_dot = 0LL;
                        u32 row_rem = 0u;
                        i32x2 va0 = {0, 0}, va1 = {0, 0}, va2 = {0, 0}, va3 = {0, 0}, va4 = {0, 0};
                        decode_fused_gemv_fp32_5limb_rdna4(
                            eff_sub, s_edt, va_base_u32, aux_base_u32, nontemp,
                            blk_cw_pair, blk_hi1w, g, lane_g, va0, va1, va2, va3, va4);
                        #pragma clang loop unroll(disable)
                        for (u32 s_ul = 0u; s_ul < n_limbs; ++s_ul) {
                            u32 ul = __builtin_amdgcn_readfirstlane(s_ul);
                            exec_wmma_16x16_limb_loop_rdna4(ul == 0u, ul > 0u, va0, act_b2, act_b1, act_b0, skip_b1, b0_any, row_dot, row_rem);
                            va0 = va1; va1 = va2; va2 = va3; va3 = va4;
                        }

                        i32 sxg = (g == 0u) ? sx0 : ((g == 1u) ? sx1 : ((g == 2u) ? sx2 : sx3));
                        u32 sh_g = fast_tile ? (u32)(sxg - s_emin) : 0u;
                        u64 d_lo = b0_any ? (((u64)row_dot << 8u) | (u64)row_rem) : (u64)row_dot;
                        u64 d_hi = b0_any ? (u64)(row_dot >> 56) : ((row_dot < 0LL) ? ~0ULL : 0ULL);
                        if (sh_g > 0u) {
                            d_hi = (d_hi << sh_g) | (d_lo >> (64u - sh_g));
                            d_lo <<= sh_g;
                        }
                        add_u128_pair(t128_hi, t128_lo, d_hi, d_lo, t128_hi, t128_lo);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }

            u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
            u32 rm = tile_m * 16u + lane;
            bool lane_ok = (lane < 16u) && (rm < M) && (e_top_row != 0u);
            u32 rhs_nf = 0u;
            StickySuperAccI128 rhs128 = sticky_superacc_i128_zero();
            bool is_fadd = false, do_sc_mul = false, need_w_unpack = false;
            u32 sc_sig = 0u, sc_neg = 0u, w_unpack_bits = 0u;
            i32 sc_exp = 0;

            if (lane_ok) {
                if (ph_u == 0u) {
                    if ((t128_hi | t128_lo) == 0ULL) {
                        lane_ok = false;
                    } else {
                        u32 tsgn = (u32)(t128_hi >> 63u);
                        u64 mh = t128_hi, ml = t128_lo;
                        if (tsgn != 0u) sub_u128_pair(0ULL, 0ULL, mh, ml, mh, ml);
                        rhs128 = StickySuperAccI128{tsgn, 0u, mh, ml, e_ref + base_shift};
                        u32 s_scf = (s_bkt_pk >> 8u) & 0xFFu;
                        if (s_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
                            u32 es = s_bkt_pk & 0xFFu;
                            i32 e_bias = (es == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT) ? 157 : 141;
                            rhs128.exp2 += (i32)e_top_row - e_bias;
                        } else if (s_scf != LSI4_GPU_TILE_SCALE_NONE) {
                            u32 tmag = ts_bits_row & 0x7FFFFFFFu;
                            u32 tsgn_s = ts_bits_row >> 31u;
                            if (tmag == 0u || tmag >= 0x7F800000u) {
                                lane_ok = false;
                            } else if ((tmag & 0x007FFFFFu) == 0u && tmag >= 0x00800000u) {
                                rhs128.sign ^= tsgn_s;
                                rhs128.exp2 += (i32)(tmag >> 23u) - 127;
                            } else {
                                w_unpack_bits = ts_bits_row;
                                need_w_unpack = true;
                            }
                        }
                    }
                } else if (ph_u == 2u && s_it == n_kw) {
                    u32 ep_ps_sig = unpack_ep_lane_rdna4(v_ep_pack, 4u);
                    u32 ep_ps_ef  = unpack_ep_lane_rdna4(v_ep_pack, 5u);
                    if (ep_ps_sig == 0x80000000u && ep_ps_ef == 1u && nf_state == 0u) {
                        lane_ok = false;
                    } else {
                        u32 ps_fl = ep_ps_ef >> 16u;
                        i32 ps_ex = unpack_i16_from_lo16(ep_ps_ef);
                        u32 neg_sc = ((ps_fl & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
                        bool ps_nan = (ps_fl & LSI4_POST_SCALE_RT_FLAG_NAN) != 0u;
                        bool ps_inf = (ps_fl & LSI4_POST_SCALE_RT_FLAG_INF) != 0u;
                        bool ps_z = ((ps_fl & LSI4_POST_SCALE_FLAG_ZERO) != 0u) || (!ps_nan && !ps_inf && ep_ps_sig == 0u);
                        u32 nf_sc = ps_nan ? 0x7FC00000u : (ps_inf ? ((neg_sc << 31u) | 0x7F800000u) : 0u);
                        u32 s_z = ((my_acc128.hi | my_acc128.lo) == 0ULL) ? 1u : 0u;
                        u32 s_n = my_acc128.sign & 1u;
                        if (nf_sc != 0u || nf_state > 1u) {
                            u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                            u32 lhs_n = (cur_nf != 0u) ? (cur_nf >> 31u) : s_n;
                            bool any_nan = ((cur_nf & 0x7FFFFFFFu) > 0x7F800000u) || ps_nan
                                         || (cur_nf != 0u && ps_z) || (nf_sc != 0u && s_z != 0u);
                            nf_state = any_nan ? 0x7FC00000u : (((lhs_n ^ neg_sc) << 31u) | 0x7F800000u);
                            my_acc128 = sticky_superacc_i128_zero();
                            lane_ok = false;
                        } else if (ps_z || s_z != 0u) {
                            nf_state = (s_n ^ neg_sc) & 1u;
                            my_acc128 = sticky_superacc_i128_zero();
                            lane_ok = false;
                        } else {
                            rhs128 = my_acc128;
                            my_acc128 = sticky_superacc_i128_zero();
                            do_sc_mul = true;
                            sc_sig = ep_ps_sig; sc_exp = ps_ex - 32; sc_neg = neg_sc;
                        }
                    }
                } else if (ph_u == 2u && s_it < n_kw) {
                    u32 wnf = lds.red128.nf[s_it][lane];
                    if (wnf > 1u) {
                        rhs_nf = wnf;
                    } else {
                        u64 hw = lds.red128.hi[s_it][lane], lw = lds.red128.lo[s_it][lane];
                        if ((hw | lw) != 0ULL) {
                            u32 ws = 0u; i32 we = 0;
                            unpack_u128_se(lds.red128.se[s_it][lane], ws, we);
                            rhs128 = StickySuperAccI128{ws, 0u, hw, lw, we};
                        }
                    }
                } else {
                    bool is_csr = (ph_u == 1u);
                    is_fadd = !is_csr;
                    CGPtr<u32> l_ptr = nullptr;
                    u32 l_idx = 0u, l_dt = 0u, wbits = 0x3F800000u;
                    bool load_ok = true;
                    if (is_csr) {
                        u32 c_idx = csr_ro_wg[rm] + s_it;
                        if (c_idx >= csr_ro_wg[rm + 1u]) {
                            load_ok = false;
                        } else {
                            u32 col = csr_ck_wg[c_idx];
                            if (col >= K) load_ok = false;
                            else { l_ptr = x_nat_raw_u32; l_idx = tok_base + col; l_dt = act_dt; wbits = csr_cv_wg[c_idx]; }
                        }
                    } else {
                        GPtr<u32> ep_ou = mut_ptr_from_g_u32_pair_rdna4(
                            unpack_ep_lane_rdna4(v_ep_pack, 2u), unpack_ep_lane_rdna4(v_ep_pack, 3u));
                        u32 ep_dt   = unpack_ep_lane_rdna4(v_ep_pack, 6u);
                        u32 ep_fl   = unpack_ep_lane_rdna4(v_ep_pack, 7u);
                        u32 ep_rstr = unpack_ep_lane_rdna4(v_ep_pack, 8u);
                        u32 out_dtype = (ep_dt >> 8u) & 0xFFu;
                        u32 bi_dt = (ep_dt >> 16u) & 0xFFu;
                        u32 out_odd = (ep_dt >> 24u) & 1u;
                        u32 eff_stride = (ep_rstr >= out_odd + M) ? ep_rstr : (out_odd + M);
                        u32 dst_idx = (TOK_N1 ? 0u : (tok_n * eff_stride)) + out_odd + rm;
                        bool acc_mode = (ep_fl & LSI4_MC_CALL_ACCUMULATE) != 0u;
                        u32 sub_ph = s_it - n_kw - 1u;
                        if (sub_ph == 2u) {
                            u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                            u32 zneg = nf_state & 1u;
                            u32 enc = cur_nf;
                            if (cur_nf == 0u) {
                                bool hi_z = (my_acc128.hi == 0ULL);
                                u64 top = hi_z ? my_acc128.lo : my_acc128.hi;
                                if (top == 0ULL) {
                                    enc = (zneg != 0u) ? 0x80000000u : 0u;
                                } else {
                                    u32 lz = clz64_fast_rdna4(top);
                                    u64 m64 = hi_z ? (my_acc128.lo << lz) : ((my_acc128.hi << lz) | ((lz != 0u) ? (my_acc128.lo >> (64u - lz)) : 0ULL));
                                    u32 tail = (!hi_z && ((my_acc128.lo << lz) != 0ULL)) ? 1u : 0u;
                                    u32 m31 = (u32)(m64 >> 33u) | (((m64 & 0x1FFFFFFFFULL) != 0ULL) ? 1u : tail);
                                    i32 e_norm = my_acc128.exp2 + (hi_z ? 190 : 254) - (i32)lz;
                                    u32 s = 7u + (u32)__builtin_elementwise_min(__builtin_elementwise_max(1 - e_norm, 0), 24);
                                    u32 rne_bias = ((1u << (s - 1u)) - 1u) + ((m31 >> s) & 1u);
                                    u32 q = (e_norm <= -24) ? 0u : ((m31 + rne_bias) >> s);
                                    u32 base_exp = (e_norm >= 1) ? ((u32)(e_norm - 1) << 23u) : 0u;
                                    u32 comb = base_exp + q;
                                    u32 clamped = (e_norm > 254 || comb >= 0x7F800000u) ? 0x7F800000u : comb;
                                    enc = (my_acc128.sign << 31u) | clamped;
                                }
                            }
                            ep_ou[dst_idx] = enc;
                            load_ok = false;
                        } else {
                            CGPtr<u32> ep_bi = ptr_from_g_u32_pair_rdna4(
                                unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
                            bool do_t = (sub_ph == 0u) ? (ep_bi != nullptr && bi_dt != 0u) : acc_mode;
                            if (!do_t) load_ok = false;
                            else {
                                l_ptr = (sub_ph == 0u) ? ep_bi : (CGPtr<u32>)ep_ou;
                                l_idx = (sub_ph == 0u) ? rm : dst_idx;
                                l_dt  = (sub_ph == 0u) ? bi_dt : out_dtype;
                            }
                        }
                    }

                    if (!load_ok) {
                        lane_ok = false;
                    } else {
                        u32 fbits = load_float3_f32_bits_rdna4(l_ptr, l_idx, l_dt);
                        u32 fmag = fbits & 0x7FFFFFFFu;
                        u32 wmag = wbits & 0x7FFFFFFFu;
                        if (fmag >= 0x7F800000u || (is_csr && wmag >= 0x7F800000u)) {
                            rhs_nf = is_csr
                                ? (((wmag == 0u) || (fmag == 0u)) ? 0x7FC00000u
                                    : ((fmag > 0x7F800000u || wmag > 0x7F800000u) ? 0x7FC00000u : (0x7F800000u | ((fbits ^ wbits) & 0x80000000u))))
                                : fbits;
                        } else if (fmag == 0u || (is_csr && wmag == 0u)) {
                            if (is_fadd && nf_state <= 1u && ((my_acc128.hi | my_acc128.lo) == 0ULL)) {
                                nf_state &= (fbits >> 31u);
                            }
                            lane_ok = false;
                        } else if (nf_state <= 1u) {
                            u32 fe = (fmag >> 23u) & 0xFFu;
                            u32 s0 = (fe == 0u) ? (fmag & 0x007FFFFFu) : (0x00800000u | (fmag & 0x007FFFFFu));
                            i32 e0 = (fe == 0u) ? -149 : ((i32)fe - 150);
                            u32 n0 = fbits >> 31u;
                            rhs128 = StickySuperAccI128{n0, 0u, 0ULL, (u64)s0, e0};
                            if (is_csr) {
                                w_unpack_bits = wbits;
                                need_w_unpack = true;
                            }
                        }
                    }
                }
            }

            if (lane_ok) {
                u32 join_fl = (do_sc_mul ? 1u : 0u) | (is_fadd ? 2u : 0u) | (need_w_unpack ? 4u : 0u);
                asm volatile("" : "+v"(join_fl), "+v"(rhs_nf));
                if ((join_fl & 4u) != 0u) {
                    u32 wm = w_unpack_bits & 0x7FFFFFFFu;
                    u32 we = (wm >> 23u) & 0xFFu;
                    sc_sig = (we == 0u) ? (wm & 0x007FFFFFu) : (0x00800000u | (wm & 0x007FFFFFu));
                    sc_exp = (we == 0u) ? -149 : ((i32)we - 150);
                    sc_neg = w_unpack_bits >> 31u;
                    join_fl |= 1u;
                }
                if ((join_fl & 1u) != 0u) {
                    rhs128 = scale_u128_by_u32_rdna4(rhs128, sc_sig, sc_exp, sc_neg);
                }

                if (rhs_nf != 0u) {
                    bool cz = ((my_acc128.hi | my_acc128.lo) == 0ULL);
                    bool cn = (my_acc128.sign != 0u);
                    u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                    u32 lhs = (cur_nf != 0u) ? cur_nf : (cz ? ((nf_state & 1u) << 31u) : (cn ? 0xBF800000u : 0x3F800000u));
                    nf_state = ieee_nonfin_add_bits_int(lhs, rhs_nf);
                } else if (nf_state <= 1u && (rhs128.hi | rhs128.lo) != 0ULL) {
                    my_acc128 = merge_superacc_i128_fused_rdna4(my_acc128, rhs128);
                    if (((join_fl & 2u) != 0u) && (my_acc128.hi | my_acc128.lo) == 0ULL) nf_state = 0u;
                }
            }
        }

        if (ph_u == 1u) {
            _strict_barrier();
            if (lane_ep < 16u) {
                lds.red128.hi[wave_id][lane_ep] = my_acc128.hi;
                lds.red128.lo[wave_id][lane_ep] = my_acc128.lo;
                lds.red128.se[wave_id][lane_ep] = pack_u128_se(my_acc128.sign, my_acc128.exp2);
                lds.red128.nf[wave_id][lane_ep] = nf_state;
            }
            _strict_barrier();
            if (kw_id != 0u) return;
            my_acc128 = sticky_superacc_i128_zero();
            nf_state = 0u;
        }
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// Multi-token (2 <= N <= 4) cold strict-bitwise (StickyAccI64) & mixed-subformat BF16 decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_float_fallback_rdna4<0u, false>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_bf16(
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
    __lds Rdna4FusedGemvFloatLds<0u> lds;
    run_fused_gemv_float_fallback_rdna4<0u, false>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Multi-token (2 <= N <= 4) cold strict-bitwise (StickyAccI64) & mixed-subformat FP16 decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_float_fallback_rdna4<1u, false>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_fp16(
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
    __lds Rdna4FusedGemvFloatLds<1u> lds;
    run_fused_gemv_float_fallback_rdna4<1u, false>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Multi-token (2 <= N <= 4) exact 5-limb BFP24 Matrix-Core StickySuperAccI128 FP32 decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_fp32_u128_rdna4<false>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_fp32(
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
    __lds Rdna4FusedGemvFloatLds<2u> lds;
    run_fused_gemv_fp32_u128_rdna4<false>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Single-token (N = 1) cold strict-bitwise (StickyAccI64) & mixed-subformat BF16 decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_float_fallback_rdna4<0u, true>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_bf16_n1(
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
    __lds Rdna4FusedGemvFloatLds<0u> lds;
    run_fused_gemv_float_fallback_rdna4<0u, true>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Single-token (N = 1) cold strict-bitwise (StickyAccI64) & mixed-subformat FP16 decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_float_fallback_rdna4<1u, true>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_fp16_n1(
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
    __lds Rdna4FusedGemvFloatLds<1u> lds;
    run_fused_gemv_float_fallback_rdna4<1u, true>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Single-token (N = 1) exact 5-limb BFP24 Matrix-Core StickySuperAccI128 FP32 decode GEMV.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_fp32_u128_rdna4<true>.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_fp32_n1(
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
    __lds Rdna4FusedGemvFloatLds<2u> lds;
    run_fused_gemv_fp32_u128_rdna4<true>(
        lds, p, mp, lut, xn, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

#pragma clang diagnostic pop
