// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/moe/moe_int_vdot.hpp — Dedicated RDNA 4 (gfx1201, gfx1200, Wave32) Single-Token
// (N = 1) 8-Wave32 K-Parallel 1-Cycle v_dot4_i32_iu8 + permlanex16 Pure-Integer & Pre-Quantized
// Mixture-of-Experts Kernels (INT8, INT4, GPTQ, AWQ, NVFP4, FP8, and Non-FP32 Swizzled Subformats).
//
// What this module computes:
//   1. Shared 256-thread (8 Wave32 wavefronts/workgroup) K-parallel pure-integer dot-product tile
//      evaluator (eval_moe_int_n1_vdot_tile_rdna4) streaming each raw or swizzled [16 x 64] weight
//      tile once across all 8 Wave32s (eliminating the 2x N_RGRP weight re-read and 15/16 wasted
//      Matrix-Core columns of the 128-thread multi-token WMMA kernels, as well as multi-family
//      re-launches) and reducing 64-bit StickyAccI64 partials across the 8 Wave32s in 2,192 bytes
//      of Local Data Share.
//   2. Launch 2 single-token integer/pre-quantized fused gate + up + SwiGLU + intermediate
//      Rdna4ActTile slicer (lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot, block = 256,
//      grid.x = ceil(inter_dim / 64)).
//   3. Launch 3 single-token pure-integer grouped down-projection / single-projection / separate
//      gate-up kernel (lsi4_rdna4_moe_grouped_down_int_n1_vdot, block = 256,
//      grid.x = ceil(out_dim / 16) when 16-row aligned or +1 when unaligned, 0 floating-point ops).
//
// Why its math is exact:
//   Each [16 x 64] raw weight tile (NVFP4, INT8, UINT8, FP8 E4M3, INT4, UINT4, GPTQ) or swizzled
//   tile (subformats 1..12, 13, 14, 15, 17, 20, and 25) is unpacked once in registers with zero
//   ds_bpermute cross-lane permutes and contracted against BFP16 / BFP24 / INT8 Rdna4ActTile slices
//   via 1-cycle v_dot4_i32_iu8 + permlanex16
//   (proofs/LosslessSparseInt4/Rdna4VdotAndFloatTrees.lean::rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact),
//   scaled by exact integer tile/companion scales and zero-points, accumulated without intermediate
//   rounding in the 62-bit StickyAccI64 dynamic window (38 guard bits above 24-bit IEEE-754 FP32,
//   proofs/LosslessSparseInt4/DirectMatrixCoreAndSuperacc.lean:1443::sticky_i64_dtype_matched_rne_exact),
//   and rounded once via IEEE-754 Round-to-Nearest-Even (0-ULP bit-identical to moe_int_mc.hpp,
//   0 True16 .l/.h ops, 0 v_movrel, 0 flat_*, 0 ds_bpermute, and 0 register spills).
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp after moe_bucket_and_swiglu_slice.hpp
//     (compiled into gpu_amd/bin/gfx120{0,1}.hsaco).
//   - Dispatched at n_tokens == 1 by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/moe_executor.rs.
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp (and transitive common headers)
//     and u128-free MoE helpers declared earlier in gpu_amd/rdna4/moe/moe_bucket_and_swiglu_slice.hpp.

#include "../common/ieee754_chunk_epilogue.hpp"

// ============================================================================
// 1. Bounded <= 8-KB LDS Layouts & Non-FP32 Subformat Family Filter
// ============================================================================

constexpr u32 MOE_INT_VDOT_CACHED_BUCKETS = 4u;
constexpr u32 MOE_INT_VDOT_MC_CACHE_WORDS =
    LSI4_MC_HEADER_WORDS + MOE_INT_VDOT_CACHED_BUCKETS * LSI4_MC_BUCKET_WORDS;
static_assert(MOE_INT_VDOT_MC_CACHE_WORDS == 64u, "mc_hdr cache must span 64 u32 words (2 Wave32s)");

struct __attribute__((aligned(16))) Rdna4MoeIntN1WaveRedLds {
    i64 acc[8][16];
    i32 exp2[8][16];
    u32 wave_meta[8][8];
    u32 mc_hdr[MOE_INT_VDOT_MC_CACHE_WORDS];
    u32 eval_args[16];
    u32 down_args[20];
};

static_assert(sizeof(Rdna4MoeIntN1WaveRedLds) == 2192u, "8-Wave32 StickyAccI64 LDS must equal 2,192 bytes");

struct __attribute__((aligned(16))) Rdna4MoeIntN1GateUpLds {
    Rdna4MoeIntN1WaveRedLds red;
    u32 gate_f32[64];
    i32 s_q24_inter[68];
    u32 wg_args[20];
};

static_assert(sizeof(Rdna4MoeIntN1GateUpLds) <= 8192u, "Fused Gate+Up INT V_DOT LDS must stay <= 8,192 bytes");

static __attribute__((always_inline)) bool match_moe_int_vdot_subfmt_rdna4(
    u32 eff_sub,
    u32 fam_mask,
    bool actual_sub64
) {
    if (fam_mask == 0u) {
        if (actual_sub64) {
            return eff_sub == 1u || eff_sub == 2u || eff_sub == 7u || eff_sub == 8u
                || eff_sub == 9u || eff_sub == 10u || eff_sub == 12u || eff_sub == 13u
                || eff_sub == 15u || eff_sub == 17u || eff_sub == 20u
                || eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT;
        }
        return (eff_sub >= 1u && eff_sub <= 12u)
            || eff_sub == 14u || eff_sub == 20u
            || eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT;
    }
    if ((fam_mask & LSI4_MC_CALL_RAW_MODE) != 0u) {
        return false;
    }
    bool ok = false;
    if (!actual_sub64) {
        if ((fam_mask & LSI4_MC_CALL_FAM_DIRECT) != 0u) {
            ok |= (eff_sub == 7u || eff_sub == 10u || eff_sub == 12u || eff_sub == 14u || eff_sub == 20u);
        }
        if ((fam_mask & LSI4_MC_CALL_FAM_SPARSE) != 0u) {
            ok |= (eff_sub >= 1u && eff_sub <= 4u) || eff_sub == 6u;
        }
        if ((fam_mask & LSI4_MC_CALL_FAM_SPARSE_INT8) != 0u) {
            ok |= (eff_sub == 5u || eff_sub == 7u || eff_sub == 8u || eff_sub == 9u || eff_sub == 11u);
        }
    } else {
        if ((fam_mask & LSI4_MC_CALL_FAM_SUB64_COMP) != 0u) {
            ok |= (eff_sub == 2u || eff_sub == 7u || eff_sub == 8u || eff_sub == 10u
                || eff_sub == 12u || eff_sub == 13u || eff_sub == 15u || eff_sub == 17u
                || eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT);
        }
        if ((fam_mask & LSI4_MC_CALL_FAM_SUB64_CSP) != 0u) {
            ok |= (eff_sub == 1u || eff_sub == 9u || eff_sub == 20u);
        }
    }
    return ok;
}

// ============================================================================
// 2. Zero-ds_bpermute Swizzled Integer Limb Unpacker & 8-Wave32 V_DOT Evaluator
// ============================================================================

static __attribute__((always_inline)) void unpack_moe_int_v3_limb_zero_ds_rdna4(
    u32 eff_sub_in,
    u32 s_edt_in,
    CGPtr<u32> s_planes,
    u32 va_w_off,
    u32 aux_w_off,
    u32 g,
    u32 limb,
    u32 n_iu8_limbs,
    u32 lane,
    i32x2& va_g,
    u32& sign_w
) {
    u32 eff_sub = __builtin_amdgcn_readfirstlane(opaque_u32_v(eff_sub_in));
    u32 s_edt = __builtin_amdgcn_readfirstlane(opaque_u32_v(s_edt_in));
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    sign_w = (limb == 0u) ? 1u : 0u;
    bool is_fine = (limb >= n_iu8_limbs);

    if (!is_fine && eff_sub == 8u) {
        u32 pk = load_wt_u32_rdna4(s_planes, va_w_off + g * 32u + lane, false);
        va_g = {
            unpack_nvfp4_n4_to_2e2m1_i8x4(pk & 0x0F0F0F0Fu),
            unpack_nvfp4_n4_to_2e2m1_i8x4((pk >> 4u) & 0x0F0F0F0Fu)
        };
        return;
    }
    if (!is_fine && eff_sub >= 7u) {
        va_g = load_wt_i32x2_rdna4(s_planes, va_w_off + (limb * 4u + g) * 64u + lane * 2u, false);
        return;
    }

    u32 b_lo = 0u;
    u32 b_hi = 0u;
    if (eff_sub == 2u || eff_sub == 3u || (eff_sub == 4u && !is_fine)
        || eff_sub == 6u || eff_sub == 10u || eff_sub == 14u || eff_sub == 15u || eff_sub == 20u) {
        u32 p32 = 0u;
        if (eff_sub == 3u || (eff_sub == 4u && !is_fine) || eff_sub == 6u) {
            u32 sl_ev = (eff_sub == 6u && limb == 1u) ? 2u : 0u;
            u32 peer_off = (((g >> 1u) << 4u) | id16) * 2u + (g & 1u);
            u32 ev32 = load_wt_u32_rdna4(s_planes, va_w_off + sl_ev * 64u + peer_off, false);
            u32 od32 = load_wt_u32_rdna4(s_planes, va_w_off + (sl_ev + 1u) * 64u + peer_off, false);
            u32 ev16 = (half == 0u) ? (ev32 & 0xFFFFu) : (ev32 >> 16u);
            u32 od16 = (half == 0u) ? (od32 & 0xFFFFu) : (od32 >> 16u);
            p32 = __builtin_amdgcn_perm(od16, ev16, 0x05010400u);
        } else {
            u32 sl_b = (eff_sub == 2u || eff_sub == 14u) ? 0u : ((eff_sub == 15u) ? 12u : 4u);
            p32 = load_wt_u32_rdna4(
                s_planes, va_w_off + (sl_b + (g >> 1u)) * 64u + (((g & 1u) << 4u) | id16) * 2u + half, false);
        }
        u32 ev4 = p32 & 0x0F0F0F0Fu;
        u32 od4 = (p32 >> 4u) & 0x0F0F0F0Fu;
        u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
        u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
        bool is_u4_hi = (limb > 0u);
        sign_w = is_u4_hi ? 0u : 1u;
        b_lo = is_u4_hi ? (u0 << 4u) : (u0 | ((u0 & 0x08080808u) * 0x1Eu));
        b_hi = is_u4_hi ? (u1 << 4u) : (u1 | ((u1 & 0x08080808u) * 0x1Eu));
        if (eff_sub != 20u) {
            va_g = {(i32)b_lo, (i32)b_hi};
            return;
        }
    }

    bool sp_i8 = (eff_sub == 5u || eff_sub == 11u);
    u32 sp_sl = sp_i8
        ? (((eff_sub == 11u) ? 4u : 0u) + (g >> 1u))
        : ((eff_sub == 1u) ? 0u : ((eff_sub == 4u) ? 2u : ((eff_sub == 9u) ? 4u : 6u)));
    u32 sp_row_idx = ((g & 1u) << 4u) | id16;
    u32 peer = ((g >> 1u) << 4u) | id16;
    u32 raw_va = load_wt_u32_rdna4(
        s_planes, va_w_off + sp_sl * 64u + (sp_i8 ? (sp_row_idx * 2u + half) : (peer * 2u + (g & 1u))), false);
    u32 raw_ax = load_wt_u32_rdna4(
        s_planes, aux_w_off + (sp_i8 ? ((g >> 1u) * 16u + (sp_row_idx >> 1u)) : peer), false);
    u32 pay32 = sp_i8 ? raw_va : ((half == 0u) ? (raw_va & 0xFFFFu) : (raw_va >> 16u));
    u32 sel16 = ((sp_i8 ? (id16 & 1u) : (g & 1u)) != 0u) ? (raw_ax >> 16u) : (raw_ax & 0xFFFFu);
    u32 sel8 = (half == 0u) ? (sel16 & 0xFFu) : (sel16 >> 8u);
    bool is_nvfp4_sp = (eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4);
    sign_w = (eff_sub == 20u) ? 0u : 1u;

    #pragma clang loop unroll(disable)
    for (u32 s_qs = 0u; s_qs < 2u; ++s_qs) {
        u32 qs = __builtin_amdgcn_readfirstlane(s_qs);
        u32 sl = opaque_u32_v((sel8 >> (qs * 4u)) & 0xFu);
        u32 l0 = sl & 3u;
        u32 l1 = (sl >> 2u) & 3u;
        u32 pb16 = opaque_u32_v((pay32 >> (qs * (sp_i8 ? 16u : 8u))) & 0xFFFFu);
        u32 n_pair = (pb16 & 0xFu) | (((pb16 >> 4u) & 0xFu) << 8u);
        u32 dec_pair = sp_i8
            ? pb16
            : ((eff_sub == 20u)
                ? n_pair
                : (is_nvfp4_sp
                    ? (u32)unpack_nvfp4_n4_to_2e2m1_i8x4(n_pair)
                    : ((eff_sub == 9u)
                        ? (n_pair << 4u)
                        : (n_pair | ((n_pair & 0x0808u) * 0x1Eu)))));
        u32 v0b = dec_pair & 0xFFu;
        u32 v1b = (dec_pair >> 8u) & 0xFFu;
        u32 qw = (l0 != l1) ? ((v0b << (l0 * 8u)) | (v1b << (l1 * 8u))) : 0u;
        if (qs == 0u) b_lo |= qw; else b_hi |= qw;
    }
    va_g = {(i32)b_lo, (i32)b_hi};
}

static __attribute__((always_inline)) StickyAccI64 eval_moe_int_n1_vdot_tile_rdna4(
    __attribute__((address_space(3))) Rdna4MoeIntN1WaveRedLds& red_lds,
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
    if (wave_id < 2u) {
        u32 w_idx = wave_id * 32u + lane;
        u32 val_w = 0u;
        if (mc_plan_u32 != nullptr && K != 0u && tile_m * 16u < M_total) {
            u32 st0 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
            u32 nb0 = ((st0 & LSI4_MC_STATIC_RAW_MODE) != 0u)
                ? 0u
                : __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
            u32 cap_b = (nb0 < MOE_INT_VDOT_CACHED_BUCKETS) ? nb0 : MOE_INT_VDOT_CACHED_BUCKETS;
            u32 plan_words = LSI4_MC_HEADER_WORDS + cap_b * LSI4_MC_BUCKET_WORDS;
            if (w_idx < plan_words) {
                val_w = mc_plan_u32[w_idx];
            }
        }
        red_lds.mc_hdr[w_idx] = val_w;
    }
    if (wave_id == 0u && lane == 0u) {
        u32 valid = 0u;
        u32 cfg_pk = 0u;
        if (mc_plan_u32 != nullptr && K != 0u && tile_m * 16u < M_total
            && (act_nat_tiles_u32 != nullptr || act_h64_tiles_u32 != nullptr)) {
            u32 st_fl = mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS];
            u32 nat_dt = mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE] & 0xFFu;
            u32 nbkt = mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT];
            u32 c0 = mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG];
            bool has_c = (st_fl & LSI4_MC_STATIC_HAS_COMPANION) != 0u;
            bool pr_only = has_c
                && (((c0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
                && (((c0 >> 8u) & 0xFFu) == 0u);
            bool raw_p = (st_fl & LSI4_MC_STATIC_RAW_MODE) != 0u;
            bool s64_c = has_c && !pr_only;
            bool gptq_km = raw_p && ((st_fl & LSI4_MC_STATIC_GPTQ_K_MAJOR) != 0u);
            bool gi_g16 = (st_fl & LSI4_MC_STATIC_GIDX_PER_G16) != 0u;
            bool ok = false;
            if (raw_p) {
                ok = (fam_mask == 0u || (fam_mask & LSI4_MC_CALL_RAW_MODE) != 0u)
                    && (act_nat_tiles_u32 != nullptr);
            } else if ((fam_mask & LSI4_MC_CALL_RAW_MODE) == 0u && nbkt != 0u) {
                if (fam_mask == 0u) {
                    ok = true;
                } else {
                    bool mw = (fam_mask & (LSI4_MC_CALL_FAM_SUB64_COMP | LSI4_MC_CALL_FAM_SUB64_CSP)) != 0u;
                    ok = (s64_c == mw);
                }
            }
            if (ok) {
                valid = 1u;
                cfg_pk = (raw_p ? 1u : 0u)
                    | (s64_c ? 2u : 0u)
                    | (gptq_km ? 4u : 0u)
                    | (gi_g16 ? 8u : 0u)
                    | (nat_dt << 8u);
            }
        }
        u64 pl64 = (u64)planes_u32;
        u64 mp64 = (u64)mc_plan_u32;
        u64 an64 = (u64)act_nat_tiles_u32;
        u64 ah64 = (u64)act_h64_tiles_u32;
        red_lds.eval_args[0]  = (u32)pl64;
        red_lds.eval_args[1]  = (u32)(pl64 >> 32u);
        red_lds.eval_args[2]  = (u32)mp64;
        red_lds.eval_args[3]  = (u32)(mp64 >> 32u);
        red_lds.eval_args[4]  = (u32)an64;
        red_lds.eval_args[5]  = (u32)(an64 >> 32u);
        red_lds.eval_args[6]  = (u32)ah64;
        red_lds.eval_args[7]  = (u32)(ah64 >> 32u);
        red_lds.eval_args[8]  = my_act_row;
        red_lds.eval_args[9]  = tile_m;
        red_lds.eval_args[10] = M_total;
        red_lds.eval_args[11] = K;
        red_lds.eval_args[12] = fam_mask;
        red_lds.eval_args[13] = cfg_pk;
        red_lds.eval_args[14] = valid;
    }
    _strict_barrier();

    StickyAccI64 my_acc64 = sticky_acc_i64_zero();
    if (__builtin_amdgcn_readfirstlane(red_lds.eval_args[14]) == 0u) {
        return my_acc64;
    }

    if (lane == 0u) {
        red_lds.wave_meta[wave_id][7] = wave_id;
    }
    _wave32_lds_fence();

    #pragma clang loop unroll(disable)
    while (true) {
        u32 blk64 = __builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][7]);
        u32 s_K0 = __builtin_amdgcn_readfirstlane(red_lds.eval_args[11]);
        u32 num_b64 = (s_K0 + 63u) >> 6u;
        if (blk64 >= num_b64) {
            break;
        }
        if (lane == 0u) {
            red_lds.wave_meta[wave_id][7] = blk64 + 8u;
        }
        _wave32_lds_fence();

        u32 s_cfg = __builtin_amdgcn_readfirstlane(red_lds.eval_args[13]);
        bool is_raw_plan = (s_cfg & 1u) != 0u;
        bool sub64_comp  = (s_cfg & 2u) != 0u;
        u32 native_dtype = (s_cfg >> 8u) & 0xFFu;

        u32 va_w_off = 0u;
        u32 sc_w_off = 0u;
        u32 aux_w_off = 0u;
        u32 bkt_pk = ((native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? 3u : 1u) << 24u;
        u32 use_h64_act = 0u;

        if (!is_raw_plan) {
            CGPtr<u32> tile_dir_u32 = uniform_const_g_ptr_u32_rdna4(
                red_lds.mc_hdr[LSI4_MC_WORD_TILE_DIR_PTR_LO],
                red_lds.mc_hdr[LSI4_MC_WORD_TILE_DIR_PTR_LO + 1u]);
            u32 s_tm0 = __builtin_amdgcn_readfirstlane(red_lds.eval_args[9]);
            u32 tile_id = __builtin_amdgcn_readfirstlane(s_tm0 * num_b64 + blk64);
            u32 t_idx = tile_id;
            u32 bucket_idx = 0u;
            u32 dir_sub = 7u;
            if (tile_dir_u32 != nullptr) {
                t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                bucket_idx = bmeta & 0xFFu;
                dir_sub = (bmeta >> 8u) & 0xFFu;
            }
            if (dir_sub == LSI4_GPU_TILE_SUBFMT_ZERO
                || dir_sub == LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64
                || bucket_idx >= __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[LSI4_MC_WORD_BUCKET_COUNT])) {
                continue;
            }

            u32 bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
            u32 cfg4 = 0u, cfg5 = 0u, p_off = 0u, va_rel = 0u, sc_rel = 0u, ax_rel = 0u;
            if (bucket_idx < MOE_INT_VDOT_CACHED_BUCKETS) {
                cfg4   = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                cfg5   = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                p_off  = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                va_rel = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
                sc_rel = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF]);
                ax_rel = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[bbase + LSI4_MC_BUCKET_AUX_REL_OFF]);
            } else {
                CGPtr<u32> s_mc_plan = uniform_const_g_ptr_u32_rdna4(red_lds.eval_args[2], red_lds.eval_args[3]);
                cfg4   = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                cfg5   = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                p_off  = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                va_rel = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
                sc_rel = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF]);
                ax_rel = __builtin_amdgcn_readfirstlane(s_mc_plan[bbase + LSI4_MC_BUCKET_AUX_REL_OFF]);
            }
            u32 e_sub = cfg4 & 0xFFu;
            u32 s_scf0 = (cfg4 >> 8u) & 0xFFu;
            u32 va_slices = (cfg4 >> 16u) & 0xFFu;
            u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
            u32 s_edt0 = cfg5 & 0xFFu;
            use_h64_act = (cfg5 >> 8u) & 1u;
            u32 s_fmask = __builtin_amdgcn_readfirstlane(red_lds.eval_args[12]);
            if (!match_moe_int_vdot_subfmt_rdna4(e_sub, s_fmask, sub64_comp)) {
                continue;
            }

            u32 sc_stride = tile_scale_byte_stride(s_scf0);
            va_w_off  = (p_off + va_rel + t_idx * va_slices * 256u) >> 2u;
            sc_w_off  = (p_off + sc_rel + t_idx * sc_stride) >> 2u;
            aux_w_off = (p_off + ax_rel + t_idx * aux_stride) >> 2u;

            u32 n_iu8 = (e_sub == 17u) ? 4u
                : ((e_sub == 13u || e_sub == 15u) ? 3u
                : ((e_sub == 12u || e_sub == 6u || e_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) ? 2u
                : ((e_sub == 1u || e_sub == 5u || e_sub == 14u) ? 0u : 1u)));
            u32 h_fine = (e_sub == 1u || e_sub == 5u || e_sub == 9u || e_sub == 10u
                || e_sub == 11u || e_sub == 14u || e_sub == 15u || e_sub == 20u) ? 1u : 0u;
            bkt_pk = e_sub | (s_scf0 << 8u) | (s_edt0 << 16u) | (n_iu8 << 24u) | (h_fine << 28u);
        }

        CGPtr<u32> act_src_buf = (use_h64_act != 0u
            && (red_lds.eval_args[6] | red_lds.eval_args[7]) != 0u)
            ? uniform_const_g_ptr_u32_rdna4(red_lds.eval_args[6], red_lds.eval_args[7])
            : uniform_const_g_ptr_u32_rdna4(red_lds.eval_args[4], red_lds.eval_args[5]);
        if (act_src_buf == nullptr) {
            continue;
        }
        u32 s_act_row = __builtin_amdgcn_readfirstlane(red_lds.eval_args[8]);
        u32 act_tile_off = (s_act_row * num_b64 + blk64) * ACT_TILE_U32_STRIDE;
        if (__builtin_amdgcn_readfirstlane(act_src_buf[act_tile_off + LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD]) == 0u) {
            continue;
        }
        u32 act_fl0 = __builtin_amdgcn_readfirstlane(act_src_buf[act_tile_off + LSI4_RDNA4_ACT_FLAGS_WORD]);
        if (lane == 0u) {
            red_lds.wave_meta[wave_id][0] = va_w_off;
            red_lds.wave_meta[wave_id][1] = sc_w_off;
            red_lds.wave_meta[wave_id][2] = aux_w_off;
            red_lds.wave_meta[wave_id][3] = bkt_pk;
            red_lds.wave_meta[wave_id][4] = act_fl0;
            red_lds.wave_meta[wave_id][5] = act_tile_off;
            red_lds.wave_meta[wave_id][6] = use_h64_act;
        }
        _wave32_lds_fence();

        u32 v_step = opaque_u32_v(0u);
        #pragma clang loop unroll(disable)
        while (true) {
            u32 step = __builtin_amdgcn_readfirstlane(v_step);
            u32 bpk = __builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][3]);
            u32 cfg = __builtin_amdgcn_readfirstlane(red_lds.eval_args[13]);
            bool raw_m = (cfg & 1u) != 0u;
            bool s64_m = (cfg & 2u) != 0u;
            u32 nat_dt = __builtin_amdgcn_readfirstlane(opaque_u32_v((cfg >> 8u) & 0xFFu));
            u32 eff_sub = __builtin_amdgcn_readfirstlane(opaque_u32_v(bpk & 0xFFu));
            u32 s_scf = __builtin_amdgcn_readfirstlane(opaque_u32_v((bpk >> 8u) & 0xFFu));
            u32 s_edt = __builtin_amdgcn_readfirstlane(opaque_u32_v((bpk >> 16u) & 0xFFu));
            u32 n_iu8_limbs = (bpk >> 24u) & 0xFu;
            u32 total_l = n_iu8_limbs + ((bpk >> 28u) & 1u);
            bool d_s4 = (!raw_m && !s64_m && eff_sub == 4u);
            bool h_azp = (!raw_m && !s64_m
                && (eff_sub == 13u || eff_sub == 14u)
                && s_scf == LSI4_GPU_TILE_SCALE_F32_AFFINE_16);
            u32 lim_steps = (d_s4 || h_azp) ? 8u : 4u;
            if (step >= lim_steps) {
                break;
            }
            v_step = opaque_u32_v(step + 1u);

            u32 g = step & 3u;
            u32 st4 = (d_s4 && step >= 4u) ? 1u : 0u;
            bool is_zp_pass = (h_azp && step >= 4u);
            u32 s_b64_cur = __builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][7]) - 8u;
            u32 kg16 = s_b64_cur * 64u + g * 16u;
            u32 s_K = __builtin_amdgcn_readfirstlane(red_lds.eval_args[11]);
            if (raw_m && kg16 >= s_K) {
                continue;
            }

            CGPtr<u32> a_base = (__builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][6]) != 0u
                && (red_lds.eval_args[6] | red_lds.eval_args[7]) != 0u)
                ? uniform_const_g_ptr_u32_rdna4(red_lds.eval_args[6], red_lds.eval_args[7])
                : uniform_const_g_ptr_u32_rdna4(red_lds.eval_args[4], red_lds.eval_args[5]);
            CGPtr<u32> act_gmem = a_base + __builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][5]);
            u32 sx16_g_bits = __builtin_amdgcn_readfirstlane(act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g]);
            bool sx_zero = false;
            i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
            if (sx_zero) {
                continue;
            }
            u32 act_flags = __builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][4]);
            u32 tier_m = __builtin_amdgcn_readfirstlane(opaque_u32_v((act_flags >> 4u) & 3u));
            i32 tier_off = (tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8
                         : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0);
            i32 unit_q_exp = sx16_exp + tier_off;
            i32 sum_q_g = __builtin_amdgcn_readfirstlane((i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + g]);

            i64 row_dot = 0LL;
            u32 row_rem = 0u;
            bool b0_any = false;
            i32 base_shift = 0;
            u32 sc_slot = st4;
            u32 id16 = lane & 15u;
            u32 half = lane >> 4u;

            if (is_zp_pass) {
                sc_slot = 2u;
                sx16_exp = unit_q_exp;
                row_dot = (i64)sum_q_g;
            } else {
                bool skip_b1 = (act_flags & 8u) != 0u;
                b0_any = (act_flags & (1u << (8u + g))) != 0u;
                base_shift = raw_m
                    ? ((nat_dt == LSI4_GPU_DTYPE_NVFP4) ? -1
                        : ((nat_dt == LSI4_GPU_DTYPE_F8_E4M3) ? -9 : 0))
                    : ((eff_sub == 8u || (eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4)) ? -1
                        : ((eff_sub == 6u || eff_sub == 9u || eff_sub == 10u || eff_sub == 15u) ? -4 : 0));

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

                CGPtr<u32> s_planes = uniform_const_g_ptr_u32_rdna4(red_lds.eval_args[0], red_lds.eval_args[1]);
                u32 s_tm = __builtin_amdgcn_readfirstlane(red_lds.eval_args[9]);
                u32 s_M  = __builtin_amdgcn_readfirstlane(red_lds.eval_args[10]);
                u32 r_ld = s_tm * 16u + id16;

                i32x2 f8_raw = {0, 0};
                if (raw_m && nat_dt == LSI4_GPU_DTYPE_F8_E4M3 && r_ld < s_M) {
                    f8_raw = *(CGPtr<i32x2>)ptr_add_g_u32_masked(
                        s_planes, r_ld * (s_K >> 2u) + (s_b64_cur * 4u + g) * 4u + half * 2u);
                }

                u32 cur_n_iu8 = (st4 == 1u) ? 0u : n_iu8_limbs;
                u32 cur_tot_l = (st4 == 1u) ? 1u : total_l;
                u32 s_va_off  = __builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][0]);
                u32 s_aux_off = __builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][2]);

                i32x2 va_fp8_hi = {0, 0};
                i32x2 va_fp8_lo = {0, 0};
                if (!raw_m && eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) {
                    u32 nw = load_wt_u32_rdna4(s_planes, s_va_off + (g >> 1u) * 64u + lane * 2u + (g & 1u), false);
                    u32 cw = load_wt_u32_rdna4(s_planes, s_va_off + 128u + lane * 2u + (g >> 1u), false);
                    u32 hi1w = load_wt_u32_rdna4(s_planes, s_aux_off + lane, false);
                    u32 b1_lo = 0u, b1_hi = 0u, b0_lo = 0u, b0_hi = 0u;
                    #pragma clang loop unroll(disable)
                    for (u32 s_wi = 0u; s_wi < 2u; ++s_wi) {
                        u32 wi = __builtin_amdgcn_readfirstlane(s_wi);
                        u32 p1 = 0u, p0 = 0u;
                        #pragma unroll
                        for (u32 qb = 0u; qb < 4u; ++qb) {
                            u32 jb = wi * 4u + qb;
                            u32 sm4 = (nw >> (jb * 4u)) & 0xFu;
                            u32 sgn = (sm4 >> 3u) & 1u;
                            u32 mant3 = sm4 & 0x7u;
                            u32 de_lo2 = (cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u;
                            u32 de_hi1 = (hi1w >> (g * 8u + jb)) & 1u;
                            u32 de3 = (de_hi1 << 2u) | de_lo2;
                            u32 mag = (sm4 == 0u && de3 == 7u) ? 0u : ((8u | mant3) << (7u - de3));
                            u32 uz = (u32)((sgn != 0u) ? -(i32)mag : (i32)mag);
                            u32 sh8 = qb * 8u;
                            p1 |= (((uz >> 8u) & 0xFFu) << sh8);
                            p0 |= ((uz & 0xFFu) << sh8);
                        }
                        if (wi == 0u) { b1_lo = p1; b0_lo = p0; }
                        else { b1_hi = p1; b0_hi = p0; }
                    }
                    va_fp8_hi = {(i32)b1_lo, (i32)b1_hi};
                    va_fp8_lo = {(i32)b0_lo, (i32)b0_hi};
                }

                #pragma clang loop unroll(disable)
                for (u32 s_ul = 0u; s_ul < cur_tot_l; ++s_ul) {
                    u32 limb = __builtin_amdgcn_readfirstlane(s_ul);
                    i32x2 va_g = {0, 0};
                    u32 sign_w = 1u;
                    if (raw_m) {
                        bool u4_unsigned = (nat_dt == LSI4_GPU_DTYPE_U4_PACKED && !s64_m);
                        sign_w = (nat_dt == LSI4_GPU_DTYPE_U8 || u4_unsigned || limb > 0u) ? 0u : 1u;
                        if (r_ld < s_M) {
                            if (nat_dt == LSI4_GPU_DTYPE_NVFP4) {
                                u32 pk8 = *ptr_add_g_u32_masked(
                                    s_planes, r_ld * (s_K >> 3u) + (s_b64_cur * 4u + g) * 2u + half);
                                u32 ev4 = pk8 & 0x0F0F0F0Fu;
                                u32 od4 = (pk8 >> 4u) & 0x0F0F0F0Fu;
                                va_g = {
                                    unpack_nvfp4_n4_to_2e2m1_i8x4(__builtin_amdgcn_perm(od4, ev4, 0x05010400u)),
                                    unpack_nvfp4_n4_to_2e2m1_i8x4(__builtin_amdgcn_perm(od4, ev4, 0x07030602u))
                                };
                            } else if (nat_dt == LSI4_GPU_DTYPE_I8 || nat_dt == LSI4_GPU_DTYPE_U8) {
                                va_g = *(CGPtr<i32x2>)ptr_add_g_u32_masked(
                                    s_planes, r_ld * (s_K >> 2u) + (s_b64_cur * 4u + g) * 4u + half * 2u);
                            } else if (nat_dt == LSI4_GPU_DTYPE_F8_E4M3) {
                                u32 byte_idx = 2u - limb;
                                i32 cw0 = 0;
                                i32 cw1 = 0;
                                #pragma clang loop unroll(disable)
                                for (u32 s_wi = 0u; s_wi < 2u; ++s_wi) {
                                    u32 wi = __builtin_amdgcn_readfirstlane(s_wi);
                                    u32 fw = (u32)((wi == 0u) ? f8_raw[0] : f8_raw[1]);
                                    u32 cw = 0u;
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
                                    if (wi == 0u) cw0 = (i32)cw; else cw1 = (i32)cw;
                                }
                                va_g = {cw0, cw1};
                            } else {
                                bool gptq_km = (cfg & 4u) != 0u;
                                u32 w_off = gptq_km
                                    ? (((s_b64_cur * 4u + g) * 2u + half) * s_M + r_ld)
                                    : (r_ld * (s_K >> 3u) + (s_b64_cur * 4u + g) * 2u + half);
                                u32 wn = *ptr_add_g_u32_masked(s_planes, w_off);
                                if (nat_dt == LSI4_GPU_DTYPE_U4_PACKED && s64_m) {
                                    wn ^= 0x88888888u;
                                }
                                u32 ev4 = wn & 0x0F0F0F0Fu;
                                u32 od4 = (wn >> 4u) & 0x0F0F0F0Fu;
                                u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
                                u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
                                va_g = u4_unsigned
                                    ? (i32x2){(i32)u0, (i32)u1}
                                    : (i32x2){
                                        (i32)(u0 | ((u0 & 0x08080808u) * 0x1Eu)),
                                        (i32)(u1 | ((u1 & 0x08080808u) * 0x1Eu))
                                    };
                            }
                        }
                    } else if (eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) {
                        va_g = (limb == 0u) ? va_fp8_hi : va_fp8_lo;
                        sign_w = (limb == 0u) ? 1u : 0u;
                    } else {
                        unpack_moe_int_v3_limb_zero_ds_rdna4(
                            eff_sub, s_edt, s_planes, s_va_off, s_aux_off,
                            g, (st4 == 1u) ? 1u : limb, cur_n_iu8, lane, va_g, sign_w);
                    }
                    exec_wmma_or_vdot_16x16_limb_rdna4<true>(
                        sign_w != 0u, limb > 0u, va_g, act_b2, act_b1, act_b0,
                        skip_b1, b0_any, row_dot, row_rem);
                }
            }

            bool do_sub64 = (!is_zp_pass) && s64_m;
            u32 s_tm_ep = __builtin_amdgcn_readfirstlane(red_lds.eval_args[9]);
            u32 s_M_ep  = __builtin_amdgcn_readfirstlane(red_lds.eval_args[10]);
            u32 rm = s_tm_ep * 16u + lane;
            u32 s_safe_kg = 0u;
            u32 s_kg_div_gs = 0u;
            u32 g_col = 0u;
            u32 comp_cfg0 = 0u;
            u32 comp_gs_pk = 0u;
            u32 comp_sc_cols = 0u;
            if (do_sub64 && kg16 < s_K) {
                comp_cfg0    = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
                comp_gs_pk   = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[LSI4_MC_WORD_GROUP_SIZE_PACKED]);
                comp_sc_cols = __builtin_amdgcn_readfirstlane(red_lds.mc_hdr[LSI4_MC_WORD_SCALE_COLS]);
                u32 s_mode0 = (comp_cfg0 >> 16u) & 0xFFu;
                u32 gs = comp_gs_pk & 0xFFFFu;
                if (gs == 0u) gs = 16u;
                s_safe_kg = __builtin_amdgcn_readfirstlane(kg16);
                CGPtr<u32> comp_gi_u32 = uniform_const_g_ptr_u32_rdna4(red_lds.mc_hdr[6u], red_lds.mc_hdr[7u]);
                if (s_mode0 == LSI4_GPU_COMP_SCALE_BLOCK2D_INV
                    || (comp_gi_u32 == nullptr
                        && (s_mode0 == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ
                            || s_mode0 == LSI4_GPU_COMP_SCALE_GROUP_KMAJ))) {
                    s_kg_div_gs = ((gs & (gs - 1u)) == 0u)
                        ? (s_safe_kg >> (u32)__builtin_ctz(gs))
                        : div_u32_pure_int(s_safe_kg, gs);
                }
                bool gi_g16 = (cfg & 8u) != 0u;
                g_col = (comp_gi_u32 != nullptr)
                    ? __builtin_amdgcn_readfirstlane(
                        gi_g16 ? comp_gi_u32[s_safe_kg >> 4u] : comp_gi_u32[s_safe_kg])
                    : s_kg_div_gs;
            }
            if (lane >= 16u || (do_sub64 && (rm >= s_M_ep || kg16 >= s_K))) {
                continue;
            }

            StickyAccI64 dg = horner_i64_rem8_to_sticky_rdna4(
                row_dot, row_rem, b0_any, sx16_exp, base_shift);
            if (!raw_m && dg.acc != 0LL && s_scf != LSI4_GPU_TILE_SCALE_NONE) {
                CGPtr<u32> sc_ptr = uniform_const_g_ptr_u32_rdna4(red_lds.eval_args[0], red_lds.eval_args[1])
                    + __builtin_amdgcn_readfirstlane(red_lds.wave_meta[wave_id][1]);
                if (s_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
                    u32 e_top = (sc_ptr[lane >> 2u] >> ((lane & 3u) << 3u)) & 0xFFu;
                    if (e_top == 0u) {
                        dg = sticky_acc_i64_zero();
                    } else {
                        dg.exp2 += (i32)e_top - exp8_16_bias_for_subfmt_rdna4(eff_sub, nat_dt);
                    }
                } else {
                    u32 ts_b = load_tile_scale_bits_g_at_rdna4(sc_ptr, s_scf, lane, sc_slot);
                    if (ts_b != 0x3F800000u) {
                        dg = scale_sticky_f32_bits_compact(dg, ts_b);
                    }
                }
            }

            bool u4_sh8_v3 = !raw_m && !is_zp_pass
                && (nat_dt == LSI4_GPU_DTYPE_U4_PACKED)
                && (eff_sub == 2u)
                && (s_scf == 0u);
            if (do_sub64) {
                u32 s_mode = (comp_cfg0 >> 16u) & 0xFFu;
                u32 s_dt   = comp_cfg0 & 0xFFu;
                u32 z_dt   = (comp_cfg0 >> 8u) & 0xFFu;
                bool gptq_p1 = ((comp_cfg0 >> 24u) & 1u) != 0u;
                CGPtr<u32> comp_qz_u32 = uniform_const_g_ptr_u32_rdna4(red_lds.mc_hdr[4u], red_lds.mc_hdr[5u]);
                bool u4_shift8_adj = u4_sh8_v3 || (raw_m && nat_dt == LSI4_GPU_DTYPE_U4_PACKED);
                bool use_qz_w8 = (z_dt != 0u) && (s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ || gptq_p1);
                bool qz_row = use_qz_w8 && (comp_qz_u32 != nullptr);
                if (nat_dt != LSI4_GPU_DTYPE_NVFP4
                    && (qz_row || (comp_qz_u32 != nullptr && z_dt != 0u) || u4_shift8_adj)) {
                    i32 izp = 0;
                    if (qz_row) {
                        u32 qz_w8_row = comp_qz_u32[g_col * ((s_M_ep + 7u) >> 3u) + (rm >> 3u)];
                        izp = (i32)((qz_w8_row >> ((lane & 7u) * 4u)) & 0xFu) + (gptq_p1 ? 1 : 0);
                    } else if (comp_qz_u32 != nullptr && z_dt != 0u) {
                        u32 z_idx = (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW
                            || (s_mode == LSI4_GPU_COMP_SCALE_NONE && comp_sc_cols <= 1u))
                            ? rm
                            : (rm * comp_sc_cols + g_col);
                        izp = load_qzero_i32_g_rdna4(comp_qz_u32, z_idx, z_dt);
                    }
                    if (u4_shift8_adj) {
                        izp -= 8;
                    }
                    StickyAccI64 zp_term = sticky_acc_i64_from_i64(-(i64)izp * (i64)sum_q_g, unit_q_exp);
                    if (zp_term.acc != 0LL) {
                        dg = sticky_acc_i64_merge(zp_term, dg);
                    }
                }
                CGPtr<u32> comp_sc_u32 = uniform_const_g_ptr_u32_rdna4(red_lds.mc_hdr[2u], red_lds.mc_hdr[3u]);
                if (comp_sc_u32 != nullptr && s_mode != LSI4_GPU_COMP_SCALE_NONE && dg.acc != 0LL) {
                    u32 s_idx = 0u;
                    if (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW) {
                        s_idx = rm;
                    } else if (s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16
                        || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4
                        || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) {
                        s_idx = rm * ((s_K + 15u) >> 4u) + (s_safe_kg >> 4u);
                    } else if (s_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) {
                        u32 bn = comp_gs_pk >> 16u;
                        if (bn == 0u) {
                            u32 gs_fb = comp_gs_pk & 0xFFFFu;
                            bn = (gs_fb == 0u) ? 16u : gs_fb;
                        }
                        u32 r_blk = ((bn & (bn - 1u)) == 0u)
                            ? (rm >> (u32)__builtin_ctz(bn))
                            : div_u32_pure_int(rm, bn);
                        s_idx = r_blk * comp_sc_cols + s_kg_div_gs;
                    } else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) {
                        s_idx = rm * comp_sc_cols + g_col;
                    } else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) {
                        s_idx = g_col * s_M_ep + rm;
                    }
                    u32 sc_b = load_moe_aux_f32_bits_rdna4(comp_sc_u32, s_idx, s_dt);
                    if (sc_b != 0x3F800000u) {
                        dg = scale_sticky_f32_bits_compact(dg, sc_b);
                    }
                }
            } else if (u4_sh8_v3 && sum_q_g != 0) {
                dg = sticky_acc_i64_merge(
                    sticky_acc_i64_from_i64(8LL * (i64)sum_q_g, unit_q_exp), dg);
            }

            if (dg.acc != 0LL) {
                my_acc64 = sticky_acc_i64_merge(my_acc64, dg);
            }
        }
    }

    if (lane < 16u) {
        red_lds.acc[wave_id][lane] = my_acc64.acc;
        red_lds.exp2[wave_id][lane] = my_acc64.exp2;
    }
    _strict_barrier();

    if (wave_id == 0u && lane < 16u) {
        #pragma clang loop unroll(disable)
        for (u32 w = 1u; w < 8u; ++w) {
            i64 w_acc = red_lds.acc[w][lane];
            if (w_acc != 0LL) {
                my_acc64 = sticky_acc_i64_merge(
                    my_acc64, StickyAccI64{w_acc, red_lds.exp2[w][lane]});
            }
        }
    }
    _strict_barrier();
    return my_acc64;
}

// ============================================================================
// 3. Launch 2: Single-Token (N = 1) Integer Fused Gate + Up + SwiGLU + Slicer
// ============================================================================

static __attribute__((always_inline)) u32 finish_moe_gate_up_row_i64_f32_bits_compact(
    StickyAccI64 v64,
    CGPtr<u32> exp_w,
    u32 s_pidx,
    u32 rg,
    u32 rm_local
) {
    CGPtr<u32> pw = uniform_g_ptr_u32_rdna4(exp_w + s_pidx * LSI4_MOE_PROJ_U32_WORDS);
    CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw, LSI4_MOE_PROJ_MC_PLAN_LO));
    u32 static_flags = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool per_row_comp = ((static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u)
        && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    CGPtr<u32> row_sc_u32 = per_row_comp ? load_desc_ptr_g_u32_v3(mc_plan_u32, 2u) : nullptr;
    CGPtr<u32> bias_u32 = load_desc_ptr_g_u32_v3(pw, LSI4_MOE_PROJ_BIAS_LO);
    u32 bias_dtype = __builtin_amdgcn_readfirstlane((exp_w[LSI4_MOE_EXP_FLAGS_WORD] >> (8u + s_pidx * 8u)) & 0xFFu);

    u32 row_sc_bits = 0x3F800000u;
    u32 bias_bits = 0u;
    #pragma unroll
    for (u32 aux_i = 0u; aux_i < 2u; ++aux_i) {
        CGPtr<u32> ap = (aux_i == 0u) ? row_sc_u32 : bias_u32;
        u32 adt = __builtin_amdgcn_readfirstlane((aux_i == 0u) ? (comp_cfg0 & 0xFFu) : bias_dtype);
        if (ap != nullptr && (aux_i == 0u || adt != 0u)) {
            u32 val_b = load_moe_aux_f32_bits_rdna4(ap, (aux_i == 0u) ? rg : rm_local, adt);
            if (aux_i == 0u) row_sc_bits = val_b; else bias_bits = val_b;
        }
    }

    u32 ps_sig32 = opaque_u32_v(pw[LSI4_MOE_PROJ_POST_SCALE_SIG24]) << 8u;
    u32 ps_ef_raw = opaque_u32_v(pw[LSI4_MOE_PROJ_POST_SCALE_EXP_FLAGS]);
    u64 comb_sig56 = 0ULL;
    i32 comb_exp = 0;
    u32 neg_sc = 0u;
    u32 zero_sc = 0u;
    u32 nf_sc_bits = 0u;
    combine_post_sig32_and_row_sc_int(
        ps_sig32, ps_ef_raw, row_sc_u32 != nullptr, row_sc_bits,
        comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc_bits);

    bool cur_nz = (v64.acc != 0LL);
    u32 cur_sgn = (v64.acc < 0LL) ? 1u : 0u;
    u32 bmag = bias_bits & 0x7FFFFFFFu;
    if (cur_nz && nf_sc_bits != 0u) {
        u32 pnf = (nf_sc_bits == 0x7FC00000u) ? 0x7FC00000u : (nf_sc_bits ^ (cur_sgn << 31u));
        return (bmag >= 0x7F800000u) ? ieee_nonfin_add_bits_int(pnf, bias_bits) : pnf;
    }
    if (bmag >= 0x7F800000u) {
        return bias_bits | ((bmag > 0x7F800000u) ? 0x00400000u : 0u);
    }
    v64 = sticky_acc_i64_canonicalize(
        apply_int_post_scale_sig56_sticky_i64(v64, comb_sig56, comb_exp, neg_sc));
    if (bmag != 0u) {
        v64 = sticky_acc_i64_merge(v64, unpack_ieee_f32_bits_to_sticky_i64(bias_bits));
    }
    return rne_sticky_i64_to_f32_bits(v64);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_moe_gate_up_swiglu_mc (n_tokens == 1).
// Calls: eval_moe_int_n1_vdot_tile_rdna4, finish_moe_gate_up_row_i64_f32_bits_compact,
//   eval_swiglu_rounded_f32_bits_rdna4, pack_moe_swiglu_inter_iu8_tile_rdna4<false>.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot(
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
    __lds Rdna4MoeIntN1GateUpLds lds;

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
        lds.wg_args[18] = 0u;
    }
    _strict_barrier();

    #pragma clang loop unroll(disable)
    while (true) {
        u32 s_cloc = __builtin_amdgcn_readfirstlane(lds.wg_args[18]);
        u32 s_rcnt = __builtin_amdgcn_readfirstlane(lds.wg_args[10]);
        if (s_cloc >= s_rcnt) {
            break;
        }
        if (tid == 0u) {
            lds.wg_args[18] = s_cloc + 1u;
            lds.wg_args[19] = 0u;
        }
        _strict_barrier();

        #pragma clang loop unroll(disable)
        while (true) {
            u32 gu_sub = __builtin_amdgcn_readfirstlane(lds.wg_args[19]);
            if (gu_sub >= 8u) {
                break;
            }
            if (tid == 0u) {
                lds.wg_args[19] = gu_sub + 1u;
            }
            _strict_barrier();

            u32 s_gu = gu_sub >> 2u;
            u32 s_rsub = gu_sub & 3u;
            u32 s_inter_d = __builtin_amdgcn_readfirstlane(lds.wg_args[7]);
            u32 s_blk64_in = __builtin_amdgcn_readfirstlane(lds.wg_args[8]);
            u32 col64_base = s_blk64_in * 64u + s_rsub * 16u;
            if (col64_base >= s_inter_d) {
                if (wave_id == 0u && lane < 16u) {
                    lds.gate_f32[s_rsub * 16u + lane] = 0u;
                }
                continue;
            }

            StickyAccI64 row_acc;
            {
                CGPtr<u32> exp_w_k = uniform_const_g_ptr_u32_rdna4(lds.wg_args[0], lds.wg_args[1]);
                CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w_k + s_gu * LSI4_MOE_PROJ_U32_WORDS);
                CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_PLANES_LO));
                CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_MC_PLAN_LO));
                u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
                u32 M_total = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_M_TOTAL_ROWS]);
                u32 tile_m = (row_off + col64_base) >> 4u;
                CGPtr<u32> sr_ptr = uniform_const_g_ptr_u32_rdna4(lds.wg_args[12], lds.wg_args[13]);
                u32 r_pos = __builtin_amdgcn_readfirstlane(lds.wg_args[9]) + (__builtin_amdgcn_readfirstlane(lds.wg_args[18]) - 1u);
                u32 my_act_row = __builtin_amdgcn_readfirstlane(sr_ptr[r_pos * 2u + 0u]);
                CGPtr<u32> an_ptr = uniform_const_g_ptr_u32_rdna4(lds.wg_args[14], lds.wg_args[15]);
                CGPtr<u32> ah_ptr = uniform_const_g_ptr_u32_rdna4(lds.wg_args[16], lds.wg_args[17]);
                u32 s_hid_d = __builtin_amdgcn_readfirstlane(lds.wg_args[11]);
                u32 fam_mask = __builtin_amdgcn_readfirstlane(lds.wg_args[6])
                    & (LSI4_MC_CALL_FAM_MASK | LSI4_MC_CALL_RAW_MODE);
                row_acc = eval_moe_int_n1_vdot_tile_rdna4(
                    lds.red, planes_u32, mc_plan_u32, an_ptr, ah_ptr,
                    my_act_row, tile_m, M_total, s_hid_d, fam_mask, wave_id, lane);
            }

            if (wave_id == 0u && lane < 16u) {
                u32 gu_cur = __builtin_amdgcn_readfirstlane(lds.wg_args[19]) - 1u;
                u32 gu_i = gu_cur >> 2u;
                u32 rs_i = gu_cur & 3u;
                u32 s_id2 = __builtin_amdgcn_readfirstlane(lds.wg_args[7]);
                u32 s_b64_2 = __builtin_amdgcn_readfirstlane(lds.wg_args[8]);
                u32 rm_local = s_b64_2 * 64u + rs_i * 16u + lane;
                u32 out_b = 0u;
                if (rm_local < s_id2) {
                    CGPtr<u32> exp_w_k = uniform_const_g_ptr_u32_rdna4(lds.wg_args[0], lds.wg_args[1]);
                    CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w_k + gu_i * LSI4_MOE_PROJ_U32_WORDS);
                    u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
                    u32 cur_b = finish_moe_gate_up_row_i64_f32_bits_compact(
                        row_acc, exp_w_k, gu_i, row_off + rm_local, rm_local);
                    if (gu_i == 0u) {
                        out_b = cur_b;
                    } else {
                        u32 s_idt = __builtin_amdgcn_readfirstlane(lds.wg_args[5]);
                        out_b = eval_swiglu_rounded_f32_bits_rdna4(
                            lds.gate_f32[rs_i * 16u + lane], cur_b, s_idt);
                    }
                }
                lds.gate_f32[rs_i * 16u + lane] = out_b;
            }
        }
        _strict_barrier();

        u32 cloc_done = __builtin_amdgcn_readfirstlane(lds.wg_args[18]) - 1u;
        if (wave_id == 0u) {
            GPtr<u32> s_inter_nat = uniform_mut_g_ptr_u32_rdna4(lds.wg_args[2], lds.wg_args[3]);
            u32 s_dinv_bits = __builtin_amdgcn_readfirstlane(lds.wg_args[4]);
            u32 s_idt = __builtin_amdgcn_readfirstlane(lds.wg_args[5]);
            u32 s_idt_raw = s_idt & 0xFFu;
            u32 s_dpf = __builtin_amdgcn_readfirstlane(lds.wg_args[6]);
            u32 s_inter_d = __builtin_amdgcn_readfirstlane(lds.wg_args[7]);
            u32 s_blk64_in = __builtin_amdgcn_readfirstlane(lds.wg_args[8]);
            u32 r_pos = __builtin_amdgcn_readfirstlane(lds.wg_args[9]) + cloc_done;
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
        if (cloc_done + 1u < __builtin_amdgcn_readfirstlane(lds.wg_args[10])) {
            _strict_barrier();
        }
    }
}
#pragma clang diagnostic pop

// ============================================================================
// 4. Launch 3: Single-Token (N = 1) Pure-Integer Grouped Down / Gate / Up
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_moe_grouped_down_mc (n_tokens == 1).
// Calls: eval_moe_int_n1_vdot_tile_rdna4 and sticky_acc_i64_merge (0 floating-point ops).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_moe_grouped_down_int_n1_vdot(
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
    __lds Rdna4MoeIntN1WaveRedLds red_lds;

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

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;

    if (tid == 0u) {
        u64 pl64 = (u64)planes_u32;
        u64 mp64 = (u64)mc_plan_u32;
        u64 an64 = (u64)d_act_nat_tiles_u32;
        u64 ah64 = (u64)d_act_h64_tiles_u32;
        u64 sr64 = (u64)d_sorted_routes_u32;
        u64 ro64 = (u64)d_route_sticky_out_u32;
        red_lds.down_args[0]  = (u32)pl64;
        red_lds.down_args[1]  = (u32)(pl64 >> 32u);
        red_lds.down_args[2]  = (u32)mp64;
        red_lds.down_args[3]  = (u32)(mp64 >> 32u);
        red_lds.down_args[4]  = (u32)an64;
        red_lds.down_args[5]  = (u32)(an64 >> 32u);
        red_lds.down_args[6]  = (u32)ah64;
        red_lds.down_args[7]  = (u32)(ah64 >> 32u);
        red_lds.down_args[8]  = (u32)sr64;
        red_lds.down_args[9]  = (u32)(sr64 >> 32u);
        red_lds.down_args[10] = (u32)ro64;
        red_lds.down_args[11] = (u32)(ro64 >> 32u);
        red_lds.down_args[12] = route_start;
        red_lds.down_args[13] = route_count;
        red_lds.down_args[14] = tile_m;
        red_lds.down_args[15] = M_total;
        red_lds.down_args[16] = k_dim;
        red_lds.down_args[17] = out_dim;
        red_lds.down_args[18] = row_off;
        red_lds.down_args[19] = down_flags;
    }
    _strict_barrier();

    u32 v_cloc = opaque_u32_v(0u);
    #pragma clang loop unroll(disable)
    while (true) {
        u32 c_loc = __builtin_amdgcn_readfirstlane(v_cloc);
        if (c_loc >= __builtin_amdgcn_readfirstlane(red_lds.down_args[13])) {
            break;
        }
        v_cloc = opaque_u32_v(c_loc + 1u);

        u32 r_pos = __builtin_amdgcn_readfirstlane(red_lds.down_args[12]) + c_loc;
        CGPtr<u32> sr_ptr = uniform_const_g_ptr_u32_rdna4(red_lds.down_args[8], red_lds.down_args[9]);
        u32 fl0 = __builtin_amdgcn_readfirstlane(red_lds.down_args[19]);
        bool index_by_tok = (fl0 & LSI4_MOE_DOWN_ACT_INDEXED_BY_TOKEN) != 0u;
        u32 my_act_row = __builtin_amdgcn_readfirstlane(index_by_tok ? sr_ptr[r_pos * 2u + 0u] : r_pos);
        u32 fam_mask = fl0 & (LSI4_MC_CALL_FAM_MASK | LSI4_MC_CALL_RAW_MODE);

        StickyAccI64 row_acc = eval_moe_int_n1_vdot_tile_rdna4(
            red_lds,
            uniform_const_g_ptr_u32_rdna4(red_lds.down_args[0], red_lds.down_args[1]),
            uniform_const_g_ptr_u32_rdna4(red_lds.down_args[2], red_lds.down_args[3]),
            uniform_const_g_ptr_u32_rdna4(red_lds.down_args[4], red_lds.down_args[5]),
            uniform_const_g_ptr_u32_rdna4(red_lds.down_args[6], red_lds.down_args[7]),
            my_act_row,
            __builtin_amdgcn_readfirstlane(red_lds.down_args[14]),
            __builtin_amdgcn_readfirstlane(red_lds.down_args[15]),
            __builtin_amdgcn_readfirstlane(red_lds.down_args[16]),
            fam_mask,
            wave_id,
            lane);

        if (wave_id == 0u && lane < 16u) {
            u32 cloc_done = __builtin_amdgcn_readfirstlane(v_cloc) - 1u;
            u32 r_pos_ep = __builtin_amdgcn_readfirstlane(red_lds.down_args[12]) + cloc_done;
            CGPtr<u32> sr_ep = uniform_const_g_ptr_u32_rdna4(red_lds.down_args[8], red_lds.down_args[9]);
            u32 r_slot = __builtin_amdgcn_readfirstlane(sr_ep[r_pos_ep * 2u + 1u]);
            GPtr<u32> s_rout = uniform_mut_g_ptr_u32_rdna4(red_lds.down_args[10], red_lds.down_args[11]);
            u32 s_odim = __builtin_amdgcn_readfirstlane(red_lds.down_args[17]);
            u32 s_roff = __builtin_amdgcn_readfirstlane(red_lds.down_args[18]);
            u32 s_fl   = __builtin_amdgcn_readfirstlane(red_lds.down_args[19]);
            u32 s_tm   = __builtin_amdgcn_readfirstlane(red_lds.down_args[14]);
            bool acc_partial = (s_fl & LSI4_MOE_DOWN_ACCUMULATE_PARTIAL) != 0u;

            u32 rg = s_tm * 16u + lane;
            if (rg >= s_roff && rg < s_roff + s_odim) {
                u32 dst_idx = r_slot * s_odim + (rg - s_roff);
                if (acc_partial) {
                    StickySplitKPartI64 prev = ((CGPtr<StickySplitKPartI64>)s_rout)[dst_idx];
                    row_acc = sticky_acc_i64_merge(StickyAccI64{prev.acc, prev.exp2}, row_acc);
                }
                ((GPtr<StickySplitKPartI64>)s_rout)[dst_idx] =
                    StickySplitKPartI64{row_acc.acc, row_acc.exp2, 0u};
            }
        }
    }
}
#pragma clang diagnostic pop
