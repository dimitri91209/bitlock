// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/moe/moe_bucket_and_swiglu_slice.hpp — RDNA 4 (gfx1201, gfx1200, Wave32)
// Deterministic Grouped Mixture-of-Experts Route Bucketing, Input Activation Tile Slicing,
// Division-Hazard-Free SwiGLU Evaluation, and Intermediate Activation Tile Slicing.
//
// What this module computes:
//   1. Shared grouped Mixture-of-Experts (MoE) ABI constants, Matrix-Core family enumerators,
//      auxiliary scale/bias readers, division-hazard-free SwiGLU (silu(gate) * up) evaluation
//      with optional PyTorch per-stage BF16/FP16 Round-to-Nearest-Even matching (OlmoeExperts),
//      intermediate BFP16/BFP24 + raw BF16/FP16 Rdna4ActTile packing, and cooperative Local Data
//      Share (LDS) 16-bit activation staging / inline Compressed Sparse Row outlier helpers.
//   2. Launch 1 (lsi4_rdna4_moe_bucket_and_slice_act): Deterministic GPU (token, expert) route
//      bucketing into 16-token Lsi4MoeTileWorkItem worklists paired with shared pure-integer
//      input activation slicing (1-limb INT8, 2-limb BFP16, or 3-limb BFP24, plus raw BF16/FP16).
//   3. Multi-family / orthogonal-transform intermediate slicer (lsi4_rdna4_moe_swiglu_slice_from_sticky):
//      Single-rounding StickySplitKPartI64 / StickySplitKPartU128 gate + up completion, SwiGLU,
//      optional 64-point Walsh-Hadamard / 16-point Kronecker rotation, and Rdna4ActTile packing.
//
// Why its math is exact:
//   Bucketing preserves ascending route order per expert deterministically; pure-integer 26-bit
//   sticky barrel-slicing preserves single-step ties-to-even rounding; and SwiGLU evaluates exp(-x)
//   and Newton-Raphson reciprocal refinement using FMA and v_ldexp_f32 with zero v_rcp_f32 or
//   v_div_scale_f32 hazards and zero True16 (.l/.h) sub-register instructions.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp and gpu_amd/rdna4/moe/{moe_int_mc,
//     moe_bf16_fast_mc, moe_fp16_fast_mc, moe_dyadic_strict_fallback}.hpp.
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/moe_executor.rs.
//
// Calls:
//   - Canonical primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp (and transitive
//     common/{raw_act_loaders, vop3p_float_unpack, vdot_and_wmma_ops}.hpp headers).

#include "../common/fp32_u128_epilogue.hpp"

// ============================================================================
// 1. Grouped MoE Matrix-Core Family Identifiers (ABI flags/offsets in lsi4_gpu_abi.h)
// ============================================================================

// Disjoint RDNA 4 Matrix-Core MoE families matching plan_binder.rs::mc_family_bit_for_bucket.
enum Rdna4MoeMcFamily : u32 {
    RDNA4_MOE_FAM_RAW         = 0u, // Raw INT8, UINT8, INT4, UINT4, NVFP4, FP8 E4M3, GPTQ
    RDNA4_MOE_FAM_DIRECT      = 1u, // Subformats 10, 12, 14, 20 (plus 7 fallback)
    RDNA4_MOE_FAM_DIRECT_FP32 = 2u, // Subformats 13, 15, 17 (StickySuperAccI128)
    RDNA4_MOE_FAM_SPARSE      = 3u, // Subformats 1, 2, 3, 4, 6
    RDNA4_MOE_FAM_SPI8        = 4u, // Subformats 5, 7, 8, 9, 11
    RDNA4_MOE_FAM_SUB64_COMP  = 5u, // Subformats 2, 7, 8, 10, 12, 13, 15, 17, 25 + sub-64 companion
    RDNA4_MOE_FAM_SUB64_CSP   = 6u, // Subformats 1, 9, 20 + sub-64 companion
    RDNA4_MOE_FAM_DYADIC      = 7u, // Subformats 16, 19, 21, 22, 23, 25
    RDNA4_MOE_FAM_DYADIC_FP32 = 8u  // Subformats 18, 24 (StickySuperAccI128)
};

template <u32 FAM>
static constexpr bool moe_fam_uses_u128_rdna4() {
    return FAM == RDNA4_MOE_FAM_DIRECT_FP32 || FAM == RDNA4_MOE_FAM_DYADIC_FP32;
}

// ============================================================================
// 2. Shared MoE Companion Scale/Bias Readers, SwiGLU & Intermediate Tile Packers
// ============================================================================

// Scalar-dtype-guarded companion scale / bias loader in global address_space(1) (0 flat_*, 0 .l/.h).
static __attribute__((always_inline)) u32 load_moe_aux_f32_bits_rdna4(
    CGPtr<u32> ptr_u32,
    u32 idx,
    u32 dtype_in
) {
    return load_prequant_aux_f32_bits_rdna4(ptr_u32, idx, dtype_in);
}

static __attribute__((always_inline)) u32 sign_flip_bit_g_rdna4(
    CGPtr<u32> sign_mask_u32,
    u64 sign_seed_u64,
    u32 k_idx
) {
    return sign_flip_bit(sign_mask_u32, sign_seed_u64, k_idx);
}

static __attribute__((always_inline)) ActDyadicElem unpack_moe_act_elem_dyadic_g_rdna4(
    CGPtr<u32> x_u32,
    u32 idx,
    u32 act_dtype_in
) {
    return unpack_act_elem_dyadic_int(x_u32, idx, __builtin_amdgcn_readfirstlane(act_dtype_in));
}

// Compact (<600 B) division-hazard-free SwiGLU (silu(g) * u) rounded to inter_dtype (BF16 / FP16 / FP32).
// When LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE is set on inter_dtype_in (e.g., OlmoeExperts BF16), shares
// one rolled round_f32_bits_to_dtype_f32_bits_int call across g, u, silu(g), and final output.
static __attribute__((always_inline)) u32 eval_swiglu_rounded_f32_bits_rdna4(
    u32 g_bits,
    u32 u_bits,
    u32 inter_dtype_in
) {
    u32 raw_idt = __builtin_amdgcn_readfirstlane(inter_dtype_in);
    u32 inter_dtype = __builtin_amdgcn_readfirstlane(raw_idt & 0xFFu);
    bool stage_rne = (raw_idt & LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE) != 0u;
    if ((g_bits & 0x7FFFFFFFu) > 0x7F800000u || (u_bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    u32 val_v = 0u, res_b = 0u;
    f32 g = 0.0f, u = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 ph = 0u; ph < 4u; ++ph) {
        u32 cand = (ph == 0u) ? g_bits : ((ph == 1u) ? u_bits : val_v);
        u32 rnd = (ph == 3u || stage_rne)
            ? round_f32_bits_to_dtype_f32_bits_int(cand, inter_dtype)
            : cand;
        if (ph == 0u) {
            g = u32_to_f32(rnd);
        } else if (ph == 1u) {
            u = u32_to_f32(rnd);
            f32 silu = 0.0f;
            if (g > -88.722839f) {
                if (g >= 18.0f) {
                    silu = g;
                } else {
                    f32 x = -g;
                    f32 kf = __builtin_rint(x * 1.4426950408889634f);
                    i32 k = (i32)kf;
                    f32 r = __builtin_fmaf(-kf, 1.428606765330187045e-6f, __builtin_fmaf(-kf, 0.693145751953125f, x));
                    f32 p = 0.00019841270113829523f;
                    p = __builtin_fmaf(p, r, 0.0013888889225199819f);
                    p = __builtin_fmaf(p, r, 0.008333333767950535f);
                    p = __builtin_fmaf(p, r, 0.0416666679084301f);
                    p = __builtin_fmaf(p, r, 0.1666666716337204f);
                    p = __builtin_fmaf(p, r, 0.5f);
                    p = __builtin_fmaf(p, r, 1.0f);
                    p = __builtin_fmaf(p, r, 1.0f);
                    f32 denom = 1.0f + __builtin_amdgcn_ldexpf(p, k);
                    i32 ed = (i32)((f32_to_u32_bits(denom) >> 23u) & 0xFFu) - 127;
                    f32 d_s = __builtin_amdgcn_ldexpf(denom, -ed);
                    f32 g_s = __builtin_amdgcn_ldexpf(g, -ed);
                    f32 r0 = __builtin_fmaf(-0.47058824f, d_s, 1.4117647f);
                    r0 = __builtin_fmaf(r0, __builtin_fmaf(-d_s, r0, 1.0f), r0);
                    r0 = __builtin_fmaf(r0, __builtin_fmaf(-d_s, r0, 1.0f), r0);
                    f32 r1 = __builtin_fmaf(r0, __builtin_fmaf(-d_s, r0, 1.0f), r0);
                    f32 q0 = g_s * r1;
                    silu = __builtin_fmaf(__builtin_fmaf(q0, -d_s, g_s), r1, q0);
                }
            }
            val_v = f32_to_u32_bits(silu);
        } else if (ph == 2u) {
            u32 pb = f32_to_u32_bits(u32_to_f32(rnd) * u);
            u32 pmag = pb & 0x7FFFFFFFu;
            if (pmag == 0u) {
                res_b = 0u;
                break;
            }
            if (pmag > 0x7F800000u) {
                res_b = 0x7FC00000u;
                break;
            }
            val_v = pb;
        } else {
            res_b = ((rnd & 0x7FFFFFFFu) == 0u) ? 0u : rnd;
        }
    }
    return res_b;
}

// Single-rounding conversion of StickySuperAccI128 + Lsi4MoeProjDesc -> FP32 bits
// (merges bias directly inside StickySuperAccI128 before the single RNE step; 0 float ops, 0 flat_*).
static __attribute__((always_inline)) u32 finish_moe_gate_up_row_u128_f32_bits_compact(
    StickySuperAccI128 v128,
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
    u32 neg_sc = 0u, zero_sc = 0u, nf_sc_bits = 0u;
    combine_post_sig32_and_row_sc_int(
        ps_sig32, ps_ef_raw, row_sc_u32 != nullptr, row_sc_bits,
        comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc_bits);

    bool cur_nz = ((v128.hi | v128.lo) != 0ULL);
    u32 cur_sgn = v128.sign & 1u;
    u32 bmag = bias_bits & 0x7FFFFFFFu;
    if (cur_nz && nf_sc_bits != 0u) {
        u32 pnf = (nf_sc_bits == 0x7FC00000u) ? 0x7FC00000u : (nf_sc_bits ^ (cur_sgn << 31u));
        return (bmag >= 0x7F800000u) ? ieee_nonfin_add_bits_int(pnf, bias_bits) : pnf;
    }
    if (bmag >= 0x7F800000u) {
        return bias_bits | ((bmag > 0x7F800000u) ? 0x00400000u : 0u);
    }
    v128 = sticky_superacc_i128_canonicalize(apply_int_post_scale_sig56_u128(v128, comb_sig56, comb_exp, neg_sc));
    if (bmag != 0u) {
        StickyAccI64 bt = unpack_ieee_f32_bits_to_sticky_i64(bias_bits);
        v128 = sticky_superacc_i128_merge(v128, sticky_superacc_i128_from_i64(bt.acc, bt.exp2));
    }
    return rne_sticky_i64_to_f32_bits(sticky_superacc_i128_to_sticky_i64(v128));
}

// Compact (<750 B) exact Wave32 BFP16/BFP24 + raw BF16/FP16 slicer into Rdna4ActTile ACT_VIEW_IU8 (0 flat_*, 0 ds_bpermute).
template <bool UNROLL_EP = true>
static __attribute__((always_inline)) void pack_moe_swiglu_inter_iu8_tile_rdna4(
    GPtr<u32> rec,
    u32 b0_f32,
    u32 b1_f32,
    u32 lane,
    u32 prec_tier_in,
    i32 e_quantum_min,
    u32 pre_scale_bits,
    __attribute__((address_space(3))) i32* s_q24
) {
    u32 prec_tier = __builtin_amdgcn_readfirstlane(prec_tier_in);
    bool is_bfp24 = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128);
    u32 m_bits = is_bfp24 ? 22u : 14u;
    i32 max_mag = is_bfp24 ? 8388607 : 32767;
    u32 align_sh = is_bfp24 ? 0u : 8u;
    i32 sx16_off = is_bfp24 ? 8 : 0;
    u32 ovf_thresh = is_bfp24 ? 0xFFFFFFu : 0xFFFF00u;

    u32 sig0 = 0u, sig1 = 0u, sgn0 = 0u, sgn1 = 0u;
    i32 et0 = 0, et1 = 0;
    u32 mx64 = 0u, nf_loc = 0u;
    #pragma clang loop unroll_count(UNROLL_EP ? 2 : 1)
    for (u32 h = 0u; h < 2u; ++h) {
        u32 u = (h == 0u) ? b0_f32 : b1_f32;
        ActDyadicElem el = scale_act_dyadic_elem_int(unpack_f32_bits_to_dyadic_int(u), pre_scale_bits);
        nf_loc |= el.nonfin;
        if (el.sig24 != 0u) {
            u32 kh = (u32)(el.exp_top + 16384 + ((el.sig24 >= ovf_thresh) ? 1 : 0));
            if (kh > mx64) mx64 = kh;
        }
        if (h == 0u) { sig0 = el.sig24; et0 = el.exp_top; sgn0 = el.sign; }
        else { sig1 = el.sig24; et1 = el.exp_top; sgn1 = el.sign; }
    }

    u32 any_nonfin = (__builtin_amdgcn_ballot_w32(nf_loc != 0u) != 0u) ? 1u : 0u;
    mx64 = wave32_max16_u32_zero_ds_rdna4(mx64);
    mx64 = __builtin_elementwise_max(mx64, permlanex16_u32_rdna4(mx64));

    if (mx64 == 0u && any_nonfin == 0u) {
        rec[lane] = 0u;
        rec[48u + lane] = 0u;
        if (lane < 16u) {
            rec[LSI4_RDNA4_ACT_IU8_B0_OFF + lane] = 0u;
            rec[LSI4_RDNA4_ACT_SCALE_X24_WORD + lane] = (lane == 3u) ? (prec_tier << 4u) : 0u;
        }
        return;
    }
    if (mx64 == 0u) mx64 = 16384u;

    i32 exp_x = ((i32)mx64 - 16384) - (i32)m_bits;
    if (exp_x < e_quantum_min) exp_x = e_quantum_min;
    u32 sx16_b = pow2_exp_to_ieee_f32_bits_int(exp_x + sx16_off);
    u32 sx24_b = pow2_exp_to_ieee_f32_bits_int(exp_x + sx16_off - 8);

    i32 q0 = 0, q1 = 0;
    #pragma clang loop unroll_count(UNROLL_EP ? 2 : 1)
    for (u32 h = 0u; h < 2u; ++h) {
        u32 sig = (h == 0u) ? sig0 : sig1;
        i32 et = (h == 0u) ? et0 : et1;
        u32 s = (h == 0u) ? sgn0 : sgn1;
        i32 rsh = 23 + exp_x - et;
        i32 qh = 0;
        if (sig != 0u && rsh < 26) {
            u32 ur = opaque_u32_v((u32)rsh);
            u32 qm = sig >> ur;
            u32 hw = 1u << (ur - 1u);
            u32 rem = sig & ((hw << 1u) - 1u);
            if (rem > hw || (rem == hw && (qm & 1u) != 0u)) ++qm;
            if ((i32)qm > max_mag) qm = (u32)max_mag;
            qh = (s != 0u) ? -(i32)qm : (i32)qm;
        }
        s_q24[lane + h * 32u] = shl_i32_safe(qh, align_sh);
        if (h == 0u) q0 = qh; else q1 = qh;
    }
    _wave32_lds_fence();

    u32 b1_w = 0u, b0_w = 0u;
    if (lane < 16u) {
        u32 base = lane * 4u;
        u32 u0 = (u32)s_q24[base + 0u], u1 = (u32)s_q24[base + 1u];
        u32 u2 = (u32)s_q24[base + 2u], u3 = (u32)s_q24[base + 3u];
        #pragma clang loop unroll_count(UNROLL_EP ? 3 : 1)
        for (u32 lb = 0u; lb < 3u; ++lb) {
            u32 sh = (2u - lb) * 8u;
            u32 pw = (!is_bfp24 && lb == 2u) ? 0u
                : (((u0 >> sh) & 0xFFu) | (((u1 >> sh) & 0xFFu) << 8u)
                 | (((u2 >> sh) & 0xFFu) << 16u) | (((u3 >> sh) & 0xFFu) << 24u));
            rec[lb * 16u + lane] = pw;
            if (lb == 1u) b1_w = pw;
            if (lb == 2u) b0_w = pw;
        }
    }

    u32 raw16_tag = 0u;
    if (e_quantum_min == -133 || e_quantum_min == -24) {
        bool is_bf = (e_quantum_min == -133);
        _wave32_lds_fence();
        #pragma clang loop unroll_count(UNROLL_EP ? 2 : 1)
        for (u32 h = 0u; h < 2u; ++h) {
            u32 src_b = (h == 0u) ? b0_f32 : b1_f32;
            u32 fb = (pre_scale_bits == 0x3F800000u) ? src_b : ieee_f32_mul_bits_int(src_b, pre_scale_bits);
            u32 hb = is_bf ? f32_bits_to_bf16_u16_rdna4(fb) : f32_bits_to_f16_u16_rdna4(fb);
            s_q24[lane + h * 32u] = (i32)hb;
        }
        _wave32_lds_fence();
        rec[48u + lane] = ((u32)s_q24[2u * lane] & 0xFFFFu) | (((u32)s_q24[2u * lane + 1u] & 0xFFFFu) << 16u);
        raw16_tag = is_bf ? (1u << 12u) : (1u << 13u);
    }

    u32 b1_m = __builtin_amdgcn_ballot_w32(lane < 16u && b1_w != 0u);
    u32 b0_m = is_bfp24 ? __builtin_amdgcn_ballot_w32(lane < 16u && b0_w != 0u) : 0u;
    u32 is_s8 = ((b1_m | b0_m) == 0u) ? 1u : 0u;
    u32 b0_gf = (((b0_m & 0x000Fu) != 0u) ? (1u << 8u) : 0u)
              | (((b0_m & 0x00F0u) != 0u) ? (1u << 9u) : 0u)
              | (((b0_m & 0x0F00u) != 0u) ? (1u << 10u) : 0u)
              | (((b0_m & 0xF000u) != 0u) ? (1u << 11u) : 0u);

    i32 s16_a = wave32_sum16_i32_zero_ds_rdna4(q0);
    i32 s16_b = wave32_sum16_i32_zero_ds_rdna4(q1);
    i32 sum1 = permlanex16_i32_rdna4(s16_a);
    i32 sum3 = permlanex16_i32_rdna4(s16_b);

    u32 flags_lo = ((b0_m != 0u) ? 1u : 0u) | (any_nonfin << 2u) | (is_s8 << 3u) | (prec_tier << 4u) | b0_gf | raw16_tag;
    i32 mxe = ((i32)mx64 - 16384) + 150;
    u32 mx_w = (any_nonfin != 0u) ? 0x7F800000u : ((mxe <= 1) ? 1u : ((mxe >= 0x7F7FFFFF) ? 0x7F7FFFFFu : (u32)mxe));

    if (lane == 0u) {
        rec[LSI4_RDNA4_ACT_SCALE_X24_WORD] = sx24_b;
        rec[LSI4_RDNA4_ACT_SCALE_X16_WORD] = sx16_b;
        rec[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] = mx_w;
        rec[LSI4_RDNA4_ACT_FLAGS_WORD] = pack_u16_lo_i16_hi(flags_lo, exp_x);
        rec[LSI4_RDNA4_ACT_SUM16_OFF + 0u] = (u32)s16_a;
        rec[LSI4_RDNA4_ACT_SUM16_OFF + 1u] = (u32)sum1;
        rec[LSI4_RDNA4_ACT_SUM16_OFF + 2u] = (u32)s16_b;
        rec[LSI4_RDNA4_ACT_SUM16_OFF + 3u] = (u32)sum3;
    }
    if (lane < 4u) {
        rec[LSI4_RDNA4_ACT_GROUP_SCALE_X24_OFF + lane] = sx24_b;
        rec[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + lane] = sx16_b;
    }
}

template <bool USE_U128>
union Rdna4MoeGateUpLds {
    struct {
        Rdna4McSpecLds<true, USE_U128> mc;
        u32 wg_args[10];
    } k;
    i32 s_q24_inter[4][68];
};

// ============================================================================
// 3. Shared Fast-Inference 1-WMMA BF16/FP16 Cooperative LDS & Inline CSR Helpers
// ============================================================================

struct __attribute__((aligned(16))) Rdna4MoeFastActLds {
    u32 act16[16][36];
    u32 wave_nz[4];
};

struct __attribute__((aligned(16))) Rdna4MoeFastGateUpLds {
    union {
        Rdna4MoeFastActLds act_stage;
        u32 swiglu_f32[16][68];
    };
    i32 s_q24_inter[4][68];
    u32 wg_args[8];
};

template <bool TARGET_BF16>
static __attribute__((always_inline)) u32 convert_moe_bfp_pair_to_raw16_rdna4(
    CGPtr<u32> g_rec,
    u32 lane
) {
    u32 w_idx = lane >> 1u;
    u32 sh_base = (lane & 1u) * 16u;
    f32 sx_f = u32_to_f32(g_rec[LSI4_RDNA4_ACT_GROUP_SCALE_X24_OFF + (lane >> 3u)]);
    u32 w2 = g_rec[w_idx];
    u32 w1 = g_rec[16u + w_idx];
    u32 w0 = g_rec[32u + w_idx];
    u32 out_p = 0u;
    #pragma unroll
    for (u32 hi = 0u; hi < 2u; ++hi) {
        u32 s8 = sh_base + hi * 8u;
        i32 q24 = (sign_extend_i8((w2 >> s8) & 0xFFu) << 16)
                | (i32)(((w1 >> s8) & 0xFFu) << 8u)
                | (i32)((w0 >> s8) & 0xFFu);
        u32 fb = f32_to_u32_bits((f32)q24 * sx_f);
        u32 h16 = TARGET_BF16 ? f32_bits_to_bf16_u16_rdna4(fb) : f32_bits_to_f16_u16_rdna4(fb);
        out_p |= (h16 << (hi * 16u));
    }
    return out_p;
}

// Cooperatively stage 16-route [16 x 64] BF16 or FP16 raw halfwords into bank-conflict-free LDS
// (stride 36 u32 words = 144 bytes per route, 16-byte aligned for ds_load_b128).
template <bool TARGET_BF16>
static __attribute__((always_inline)) bool stage_moe_fast_act16_lds_rdna4(
    __attribute__((address_space(3))) Rdna4MoeFastActLds& act_lds,
    CGPtr<u32> d_act_nat_tiles_u32,
    CGPtr<u32> d_sorted_routes_u32,
    u32 route_start,
    u32 route_count,
    bool index_by_tok,
    u32 num_b64,
    u32 blk64,
    u32 wave_id,
    u32 lane
) {
    constexpr u32 EXPECTED_TAG = TARGET_BF16 ? (1u << 12u) : (1u << 13u);
    constexpr u32 OTHER_TAG    = TARGET_BF16 ? (1u << 13u) : (1u << 12u);
    u32 my_nz = 0u;
    #pragma clang loop unroll(disable)
    for (u32 c_sub = 0u; c_sub < 4u; ++c_sub) {
        u32 c_loc = wave_id * 4u + c_sub;
        u32 pk16 = 0u;
        if (c_loc < route_count) {
            u32 r_pos = route_start + c_loc;
            u32 act_row = __builtin_amdgcn_readfirstlane(
                index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos);
            CGPtr<u32> g_rec = uniform_g_ptr_u32_rdna4(
                ptr_add_g_u32_masked(d_act_nat_tiles_u32, (act_row * num_b64 + blk64) * ACT_TILE_U32_STRIDE));
            u32 mx_b = __builtin_amdgcn_readfirstlane(g_rec[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD]);
            if (mx_b != 0u) {
                my_nz = 1u;
                u32 act_fl = __builtin_amdgcn_readfirstlane(g_rec[LSI4_RDNA4_ACT_FLAGS_WORD]);
                if ((act_fl & EXPECTED_TAG) != 0u) {
                    pk16 = g_rec[48u + lane];
                } else if ((act_fl & OTHER_TAG) != 0u) {
                    u32 raw = g_rec[48u + lane];
                    u32 h0 = raw & 0xFFFFu, h1 = raw >> 16u;
                    u32 f0 = TARGET_BF16 ? f16_to_f32_bits_int(h0) : (h0 << 16u);
                    u32 f1 = TARGET_BF16 ? f16_to_f32_bits_int(h1) : (h1 << 16u);
                    u32 o0 = TARGET_BF16 ? f32_bits_to_bf16_u16_rdna4(f0) : f32_bits_to_f16_u16_rdna4(f0);
                    u32 o1 = TARGET_BF16 ? f32_bits_to_bf16_u16_rdna4(f1) : f32_bits_to_f16_u16_rdna4(f1);
                    pk16 = o0 | (o1 << 16u);
                } else {
                    pk16 = convert_moe_bfp_pair_to_raw16_rdna4<TARGET_BF16>(g_rec, lane);
                }
            }
        }
        act_lds.act16[c_loc][lane] = pk16;
    }
    if (lane == 0u) {
        act_lds.wave_nz[wave_id] = my_nz;
    }
    _strict_barrier();
    return (act_lds.wave_nz[0] | act_lds.wave_nz[1] | act_lds.wave_nz[2] | act_lds.wave_nz[3]) != 0u;
}

static __attribute__((always_inline)) f32 load_moe_fast_act_elem_f32_rdna4(
    CGPtr<u32> d_act_nat_tiles_u32,
    u32 my_act_row,
    u32 num_b64,
    u32 col
) {
    CGPtr<u32> rec = ptr_add_g_u32_masked(
        d_act_nat_tiles_u32,
        (my_act_row * num_b64 + (col >> 6u)) * ACT_TILE_U32_STRIDE);
    if (rec[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] == 0u) {
        return 0.0f;
    }
    u32 fl = rec[LSI4_RDNA4_ACT_FLAGS_WORD];
    u32 in64 = col & 63u;
    if ((fl & ((1u << 12u) | (1u << 13u))) != 0u) {
        u32 pk = rec[48u + (in64 >> 1u)];
        u32 h = (pk >> ((in64 & 1u) * 16u)) & 0xFFFFu;
        u32 fb = ((fl & (1u << 12u)) != 0u) ? (h << 16u) : f16_to_f32_bits_int(h);
        return u32_to_f32(fb);
    }
    u32 w_idx = in64 >> 2u;
    u32 s8 = (in64 & 3u) * 8u;
    i32 q24 = (sign_extend_i8((rec[w_idx] >> s8) & 0xFFu) << 16)
            | (i32)(((rec[16u + w_idx] >> s8) & 0xFFu) << 8u)
            | (i32)((rec[32u + w_idx] >> s8) & 0xFFu);
    f32 sx_f = u32_to_f32(rec[LSI4_RDNA4_ACT_GROUP_SCALE_X24_OFF + (in64 >> 4u)]);
    return (f32)q24 * sx_f;
}

// Inline natural Compressed Sparse Row outlier residual accumulator over 8 output rows per lane
// using shift-down registers (0 v_movrel, 0 flat_*, 0 extra kernel launches).
static __attribute__((always_inline)) void accum_moe_fast_inline_nat_csr_row8_rdna4(
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> d_act_nat_tiles_u32,
    u32 my_act_row,
    u32 num_b64,
    u32 K,
    u32 tile_m,
    u32 half,
    u32 M_total,
    float8& c_acc
) {
    CGPtr<u32> ro = pin_const_g_ptr_rdna4(load_vptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO));
    CGPtr<u32> ck = pin_const_g_ptr_rdna4(load_vptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO));
    CGPtr<u32> cv = pin_const_g_ptr_rdna4(load_vptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO));
    if (ro == nullptr || ck == nullptr || cv == nullptr) {
        return;
    }
    f32 c0 = c_acc[0], c1 = c_acc[1], c2 = c_acc[2], c3 = c_acc[3];
    f32 c4 = c_acc[4], c5 = c_acc[5], c6 = c_acc[6], c7 = c_acc[7];
    #pragma clang loop unroll(disable)
    for (u32 r = 0u; r < 8u; ++r) {
        f32 cur = c0;
        u32 rg = tile_m * 16u + half * 8u + r;
        if (rg < M_total) {
            u32 beg = ro[rg];
            u32 end = ro[rg + 1u];
            #pragma clang loop unroll(disable)
            for (u32 it = beg; it < end; ++it) {
                u32 col = ck[it];
                if (col < K) {
                    f32 xv = load_moe_fast_act_elem_f32_rdna4(d_act_nat_tiles_u32, my_act_row, num_b64, col);
                    cur += u32_to_f32(cv[it]) * xv;
                }
            }
        }
        c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7; c7 = cur;
    }
    c_acc = {c0, c1, c2, c3, c4, c5, c6, c7};
}

// Shared Launch-2 tail across fast BF16 and FP16 MoE Gate+Up+SwiGLU kernels: packs LDS SwiGLU
// FP32 intermediates into global Rdna4ActTile records for the subsequent down-projection launch.
template <typename LdsT>
static __attribute__((always_inline)) void finish_moe_fast_swiglu_inter_pack_rdna4(
    LdsT& lds,
    u32 route_start,
    u32 route_count,
    u32 s_inter_dim,
    u32 s_blk64_inter,
    u32 s_idt,
    u32 wave_id,
    u32 lane
) {
    GPtr<u32> s_inter_nat = uniform_mut_g_ptr_u32_rdna4(lds.wg_args[2], lds.wg_args[3]);
    u32 s_dinv_bits = __builtin_amdgcn_readfirstlane(lds.wg_args[4]);
    u32 s_idt_raw = s_idt & 0xFFu;
    bool scale_is_unit = (s_dinv_bits == 0x3F800000u);
    i32 base_qmin = scale_is_unit
        ? ((s_idt_raw == LSI4_GPU_DTYPE_BF16) ? -133 : ((s_idt_raw == LSI4_GPU_DTYPE_F16) ? -24 : -149))
        : -149;
    u32 inter_tier = (s_idt_raw == LSI4_GPU_DTYPE_F32 || s_idt_raw == LSI4_GPU_DTYPE_F16 || (s_idt & (1u << 9u)) != 0u)
        ? LSI4_GPU_PREC_BFP24_STICKY_I128
        : LSI4_GPU_PREC_BFP16_STICKY_I64;

    u32 num_b64_inter = (s_inter_dim + 63u) >> 6u;
    __attribute__((address_space(3))) i32* s_q24 = lds.s_q24_inter[wave_id];
    u32 k0 = s_blk64_inter * 64u + lane;
    u32 k1 = k0 + 32u;

    #pragma clang loop unroll(disable)
    for (u32 sub_t = 0u; sub_t < 4u; ++sub_t) {
        u32 tok_loc = wave_id * 4u + sub_t;
        if (tok_loc >= route_count) {
            break;
        }
        u32 r_pos = route_start + tok_loc;
        GPtr<u32> rec_ptr = s_inter_nat + (r_pos * num_b64_inter + s_blk64_inter) * ACT_TILE_U32_STRIDE;
        u32 b0_f32 = (k0 < s_inter_dim) ? lds.swiglu_f32[tok_loc][lane] : 0u;
        u32 b1_f32 = (k1 < s_inter_dim) ? lds.swiglu_f32[tok_loc][lane + 32u] : 0u;
        pack_moe_swiglu_inter_iu8_tile_rdna4(rec_ptr, b0_f32, b1_f32, lane, inter_tier, base_qmin, s_dinv_bits, s_q24);
        _wave32_lds_fence();
    }
}

// Shared Launch-3 tail across fast BF16 and FP16 MoE down-projection kernels: converts 8 WMMA
// FP32 output rows per lane into StickySplitKPartI64 or StickySplitKPartU128 route partial slots
// (using shift-register peeling with zero v_movrel).
static __attribute__((always_inline)) void store_moe_fast_down_sticky_routes_rdna4(
    float8 c_acc,
    CGPtr<u32> d_sorted_routes_u32,
    u32 route_start,
    u32 id16,
    u32 half,
    u32 tile_m,
    u32 v_out_lo,
    u32 v_out_hi,
    u32 v_out_dim,
    u32 v_row_off,
    u32 s_fl
) {
    u32 r_slot = d_sorted_routes_u32[(route_start + id16) * 2u + 1u];
    GPtr<u32> s_rout = uniform_mut_g_ptr_u32_rdna4(v_out_lo, v_out_hi);
    u32 s_odim = __builtin_amdgcn_readfirstlane(v_out_dim);
    u32 s_roff = __builtin_amdgcn_readfirstlane(v_row_off);
    bool acc_partial = (s_fl & LSI4_MOE_DOWN_ACCUMULATE_PARTIAL) != 0u;
    bool part_u128 = (s_fl & LSI4_MC_CALL_SPLITK_U128) != 0u;

    f32 c0 = c_acc[0], c1 = c_acc[1], c2 = c_acc[2], c3 = c_acc[3];
    f32 c4 = c_acc[4], c5 = c_acc[5], c6 = c_acc[6], c7 = c_acc[7];
    #pragma clang loop unroll(disable)
    for (u32 r = 0u; r < 8u; ++r) {
        f32 cr = c0;
        c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7;
        u32 rg = tile_m * 16u + half * 8u + r;
        if (rg >= s_roff && rg < s_roff + s_odim) {
            u32 dst_idx = r_slot * s_odim + (rg - s_roff);
            StickyAccI64 v64 = unpack_ieee_f32_bits_to_sticky_i64(f32_to_u32_bits(cr));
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
                ((GPtr<StickySplitKPartI64>)s_rout)[dst_idx] = StickySplitKPartI64{v64.acc, v64.exp2, 0u};
            }
        }
    }
}

// ============================================================================
// 4. Launch 1: Deterministic GPU Bucketing + Shared Integer Activation Slicing
// ============================================================================

union Rdna4MoeBucketSliceLds {
    struct {
        u32 s_counts[512];
        u32 s_cursors[512];
        u32 s_chunk_eid[128];
    } bkt;
    i32 s_q24_all[4][68];
};

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_moe_bucket_and_slice_act.
// Calls: unpack_moe_act_elem_dyadic_g_rdna4, scale_act_dyadic_elem_int, wave32_transform_dyadic_pair_int,
//   pack_act_tile_record_iu8_g_rdna4, _strict_barrier.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_rdna4_moe_bucket_and_slice_act(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ expert_ptrs,
    CGPtr<i32> __restrict__ expert_ids_i32,
    CGPtr<u32> __restrict__ expert_weights_u32,
    CGPtr<u32> __restrict__ x_in_u32,
    CGPtr<u32> __restrict__ sign_mask_u32,
    u64 sign_seed_u64,
    GPtr<u32> __restrict__ d_expert_counts_u32,
    GPtr<u32> __restrict__ d_sorted_routes_u32,
    GPtr<Lsi4MoeTileWorkItem> __restrict__ d_worklist,
    GPtr<u32> __restrict__ d_counters_u32,
    GPtr<u32> __restrict__ out_act_nat_tiles_u32,
    GPtr<u32> __restrict__ out_act_h64_tiles_u32,
    f32 input_scale_inv,
    u32 num_experts,
    u32 n_tokens,
    u32 top_k,
    u32 K,
    u32 act_dtype,
    u32 transform_kind,
    u32 bucket_flags
) {
    __lds Rdna4MoeBucketSliceLds lds;

    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 bz = __builtin_amdgcn_workgroup_id_z();
    CGPtr<u32> exp_table_u32 = (CGPtr<u32>)expert_ptrs;

    if (bz == 0u) {
        if (__builtin_amdgcn_workgroup_id_x() != 0u || __builtin_amdgcn_workgroup_id_y() != 0u) {
            return;
        }
        bool use_lds_hist = (num_experts <= 512u);

        #pragma clang loop unroll(disable)
        for (u32 e = tid; e < num_experts; e += 128u) {
            if (use_lds_hist) lds.bkt.s_counts[e] = 0u;
            else d_expert_counts_u32[e] = 0u;
        }
        if (!use_lds_hist) {
            asm volatile("s_wait_storecnt 0" ::: "memory");
        }
        _strict_barrier();

        u32 total_r = n_tokens * top_k;
        bool skip_native = (bucket_flags & LSI4_MOE_BUCKET_SKIP_NATIVE_HIPBLASLT) != 0u;

        #pragma clang loop unroll(disable)
        for (u32 r = tid; r < total_r; r += 128u) {
            i32 eid = expert_ids_i32[r];
            u32 ew_b = (expert_weights_u32 != nullptr) ? expert_weights_u32[r] : 0x3F800000u;
            bool ok = (eid >= 0 && (u32)eid < num_experts && (ew_b & 0x7FFFFFFFu) != 0u);
            if (ok && skip_native && exp_table_u32 != nullptr) {
                u32 ef = exp_table_u32[(u32)eid * LSI4_MOE_EXPERT_U32_WORDS + LSI4_MOE_EXP_FLAGS_WORD];
                ok = (ef & LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT) == 0u;
            }
            if (ok) {
                if (use_lds_hist) {
                    __atomic_fetch_add(&lds.bkt.s_counts[(u32)eid], 1u, __ATOMIC_RELAXED);
                } else {
                    __atomic_fetch_add(&d_expert_counts_u32[(u32)eid], 1u, __ATOMIC_RELAXED);
                }
            }
        }
        if (!use_lds_hist) {
            asm volatile("s_wait_loadcnt 0\n\ts_wait_storecnt 0" ::: "memory");
        }
        _strict_barrier();

        if (tid == 0u) {
            u32 cur_r = 0u;
            u32 cur_t = 0u;
            #pragma clang loop unroll(disable)
            for (u32 e = 0u; e < num_experts; ++e) {
                u32 c = use_lds_hist ? lds.bkt.s_counts[e] : d_expert_counts_u32[e];
                if (use_lds_hist) lds.bkt.s_cursors[e] = cur_r;
                else d_expert_counts_u32[num_experts + e] = cur_r;
                u32 te = (c + 15u) >> 4u;
                #pragma clang loop unroll(disable)
                for (u32 ti = 0u; ti < te; ++ti) {
                    u32 rem = c - ti * 16u;
                    d_worklist[cur_t + ti] = Lsi4MoeTileWorkItem{
                        e,
                        cur_r + ti * 16u,
                        (rem < 16u) ? rem : 16u,
                        0u
                    };
                }
                cur_r += c;
                cur_t += te;
            }
            d_counters_u32[0] = cur_t;
            d_counters_u32[1] = cur_r;
        }
        if (!use_lds_hist) {
            asm volatile("s_wait_storecnt 0" ::: "memory");
        }
        _strict_barrier();

        if (top_k == 0u || total_r == 0u) {
            return;
        }

        u32 tok_iter = 0u;
        u32 slot_rem = tid;
        #pragma clang loop unroll(disable)
        while (slot_rem >= top_k) {
            slot_rem -= top_k;
            ++tok_iter;
        }

        #pragma clang loop unroll(disable)
        for (u32 r_base = 0u; r_base < total_r; r_base += 128u) {
            u32 r = r_base + tid;
            u32 my_eid = 0xFFFFFFFFu;
            if (r < total_r) {
                i32 eid = expert_ids_i32[r];
                u32 ew_b = (expert_weights_u32 != nullptr) ? expert_weights_u32[r] : 0x3F800000u;
                bool ok = (eid >= 0 && (u32)eid < num_experts && (ew_b & 0x7FFFFFFFu) != 0u);
                if (ok && skip_native && exp_table_u32 != nullptr) {
                    u32 ef = exp_table_u32[(u32)eid * LSI4_MOE_EXPERT_U32_WORDS + LSI4_MOE_EXP_FLAGS_WORD];
                    ok = (ef & LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT) == 0u;
                }
                if (ok) {
                    my_eid = (u32)eid;
                }
            }
            lds.bkt.s_chunk_eid[tid] = my_eid;
            _strict_barrier();

            u32 base_pos = 0u;
            u32 rank = 0u;
            bool is_last = false;
            if (my_eid != 0xFFFFFFFFu) {
                base_pos = use_lds_hist ? lds.bkt.s_cursors[my_eid] : d_expert_counts_u32[num_experts + my_eid];
                #pragma clang loop unroll(disable)
                for (u32 j = 0u; j < tid; ++j) {
                    if (lds.bkt.s_chunk_eid[j] == my_eid) {
                        ++rank;
                    }
                }
                is_last = true;
                #pragma clang loop unroll(disable)
                for (u32 j = tid + 1u; j < 128u; ++j) {
                    if (lds.bkt.s_chunk_eid[j] == my_eid) {
                        is_last = false;
                        break;
                    }
                }
                u32 dst = base_pos + rank;
                d_sorted_routes_u32[dst * 2u + 0u] = tok_iter;
                d_sorted_routes_u32[dst * 2u + 1u] = r;
            }
            _strict_barrier();
            if (my_eid != 0xFFFFFFFFu && is_last) {
                if (use_lds_hist) {
                    lds.bkt.s_cursors[my_eid] = base_pos + rank + 1u;
                } else {
                    d_expert_counts_u32[num_experts + my_eid] = base_pos + rank + 1u;
                    asm volatile("s_wait_storecnt 0" ::: "memory");
                }
            }
            _strict_barrier();

            slot_rem += 128u;
            #pragma clang loop unroll(disable)
            while (slot_rem >= top_k) {
                slot_rem -= top_k;
                ++tok_iter;
            }
        }
        return;
    }

    if ((bucket_flags & LSI4_MOE_BUCKET_SLICE_INPUT_ACTS) == 0u) {
        return;
    }

    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 blk64 = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    u32 num_b64 = (K + 63u) >> 6u;
    if (tok >= n_tokens || blk64 >= num_b64) {
        return;
    }

    __attribute__((address_space(3))) i32* s_q24 = lds.s_q24_all[wave_id];
    u32 rec_off = (tok * num_b64 + blk64) * ACT_TILE_U32_STRIDE;
    u32 k0 = blk64 * 64u + lane;
    u32 k1 = k0 + 32u;

    u32 scale_bits = f32_to_u32_bits(input_scale_inv);
    bool scale_is_unit = (scale_bits == 0x3F800000u);

    ActDyadicElem el0 = (k0 < K)
        ? scale_act_dyadic_elem_int(unpack_moe_act_elem_dyadic_g_rdna4(x_in_u32, tok * K + k0, act_dtype), scale_bits)
        : act_dyadic_zero();
    ActDyadicElem el1 = (k1 < K)
        ? scale_act_dyadic_elem_int(unpack_moe_act_elem_dyadic_g_rdna4(x_in_u32, tok * K + k1, act_dtype), scale_bits)
        : act_dyadic_zero();

    u32 k16_anchor = (transform_kind >> 8u) & 1u;
    bool single_tok = (n_tokens == 1u);
    u32 tk = transform_kind & LSI4_GPU_TRANSFORM_KIND_MASK;
    bool is_rot = (tk != LSI4_GPU_TRANSFORM_NONE);
    i32 base_qmin = scale_is_unit ? min_subnormal_quantum_exp_for_dtype(act_dtype) : -149;
    i32 direct_exp8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;

    bool nat_direct_i8 = false;
    u32 nat_tier = select_rdna4_act_prec_tier(act_dtype, transform_kind, false, scale_is_unit, nat_direct_i8);
    i32 di0_base = (nat_direct_i8 && k0 < K) ? unpack_discrete_act_i8_g_rdna4(x_in_u32, tok * K + k0, act_dtype) : 0;
    i32 di1_base = (nat_direct_i8 && k1 < K) ? unpack_discrete_act_i8_g_rdna4(x_in_u32, tok * K + k1, act_dtype) : 0;

    Rdna4SliceLaneInt rot_in0 = rdna4_slice_lane_from_dyadic(el0, di0_base);
    Rdna4SliceLaneInt rot_in1 = rdna4_slice_lane_from_dyadic(el1, di1_base);
    i32 rot_qmin = base_qmin;

    if (out_act_h64_tiles_u32 != nullptr && is_rot) {
        ActDyadicElem r0 = el0;
        ActDyadicElem r1 = el1;
        if (k0 < K && r0.sig24 != 0u && sign_flip_bit_g_rdna4(sign_mask_u32, sign_seed_u64, k0) != 0u) {
            r0.sign ^= 1u;
        }
        if (k1 < K && r1.sig24 != 0u && sign_flip_bit_g_rdna4(sign_mask_u32, sign_seed_u64, k1) != 0u) {
            r1.sign ^= 1u;
        }
        StickyAccI64 sa0, sa1;
        u32 nf0 = 0u, nf1 = 0u;
        wave32_transform_dyadic_pair_int(r0, r1, lane, tk, false, sa0, sa1, nf0, nf1);
        rot_in0 = rdna4_slice_lane_from_sticky_i64(sa0, nf0);
        rot_in1 = rdna4_slice_lane_from_sticky_i64(sa1, nf1);
        rot_qmin = base_qmin - ((tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4) ? 2 : 3);
        if (rot_qmin < -149) rot_qmin = -149;
    }

    bool h64_direct_i8 = false;
    u32 h64_tier = select_rdna4_act_prec_tier(act_dtype, transform_kind, is_rot, scale_is_unit, h64_direct_i8);

    #pragma unroll
    for (u32 pass = 0u; pass < 2u; ++pass) {
        GPtr<u32> dst_tiles = (pass == 0u) ? out_act_nat_tiles_u32 : out_act_h64_tiles_u32;
        if (dst_tiles == nullptr) {
            continue;
        }
        if (pass == 1u && out_act_nat_tiles_u32 != nullptr) {
            _wave32_lds_fence();
        }
        Rdna4SliceLaneInt p_in0 = (pass == 0u) ? rdna4_slice_lane_from_dyadic(el0, di0_base) : rot_in0;
        Rdna4SliceLaneInt p_in1 = (pass == 0u) ? rdna4_slice_lane_from_dyadic(el1, di1_base) : rot_in1;
        pack_act_tile_record_iu8_g_rdna4(
            dst_tiles + rec_off,
            p_in0,
            p_in1,
            lane,
            (pass == 0u) ? k16_anchor : 0u,
            (pass == 0u) ? nat_tier : h64_tier,
            (pass == 0u) ? nat_direct_i8 : h64_direct_i8,
            direct_exp8,
            (pass == 0u) ? base_qmin : rot_qmin,
            single_tok,
            s_q24
        );
        if (pass == 0u && scale_is_unit && (act_dtype == LSI4_GPU_DTYPE_BF16 || act_dtype == LSI4_GPU_DTYPE_F16)) {
            u32 col_ev = blk64 * 64u + lane * 2u;
            u32 base_el = tok * K + col_ev;
            u32 pk16 = 0u;
            if (col_ev + 1u < K && ((base_el & 1u) == 0u)) {
                pk16 = x_in_u32[base_el >> 1u];
            } else {
                u32 h0 = (col_ev < K) ? ((x_in_u32[base_el >> 1u] >> ((base_el & 1u) * 16u)) & 0xFFFFu) : 0u;
                u32 h1 = (col_ev + 1u < K) ? ((x_in_u32[(base_el + 1u) >> 1u] >> (((base_el + 1u) & 1u) * 16u)) & 0xFFFFu) : 0u;
                pk16 = h0 | (h1 << 16u);
            }
            dst_tiles[rec_off + 48u + lane] = pk16;
            if (lane == 0u && dst_tiles[rec_off + LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] != 0u) {
                u32 tag_bit = (act_dtype == LSI4_GPU_DTYPE_BF16) ? (1u << 12u) : (1u << 13u);
                dst_tiles[rec_off + LSI4_RDNA4_ACT_FLAGS_WORD] |= tag_bit;
            }
        }
    }
}

// ============================================================================
// 5. Multi-Family / Rotated SwiGLU + Intermediate Rdna4ActTile Slicer
// ============================================================================

// SwiGLU + natural/rotated intermediate Rdna4ActTile slicer from StickySplitKPartI64/U128
// (used when gate/up span multiple subformat families, sub-64 companion scales, or rotated down_proj).
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_moe_swiglu_slice_from_sticky.
// Calls: finish_moe_gate_up_row_u128_f32_bits_compact, eval_swiglu_rounded_f32_bits_rdna4,
//   ieee_f32_mul_bits_int, wave32_transform_dyadic_pair_int, pack_moe_swiglu_inter_iu8_tile_rdna4.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_rdna4_moe_swiglu_slice_from_sticky(
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> __restrict__ d_worklist,
    CGPtr<u32> __restrict__ d_counters_u32,
    CGPtr<u32> __restrict__ d_sorted_routes_u32,
    GPtr<u32> __restrict__ d_gate_sticky_u32,
    CGPtr<u32> __restrict__ d_up_sticky_u32,
    CGPtr<u32> __restrict__ down_sign_mask_u32,
    u64 down_sign_seed_u64,
    GPtr<u32> __restrict__ d_inter_nat_tiles_u32,
    GPtr<u32> __restrict__ d_inter_h64_tiles_u32,
    f32 down_input_scale_inv,
    u32 inter_dim,
    u32 inter_dtype,
    u32 down_transform_kind,
    u32 flags
) {
    __lds i32 s_q24_all[4][68];

    u32 tile_z = __builtin_amdgcn_workgroup_id_z();
    u32 active_tiles = __builtin_amdgcn_readfirstlane(d_counters_u32[0]);
    if (tile_z >= active_tiles || inter_dim == 0u) {
        return;
    }

    CGPtr<u32> wl_u32 = ((CGPtr<u32>)d_worklist) + tile_z * 4u;
    u32 eid = __builtin_amdgcn_readfirstlane(wl_u32[0]);
    u32 route_start = __builtin_amdgcn_readfirstlane(wl_u32[1]);
    u32 route_count = __builtin_amdgcn_readfirstlane(wl_u32[2]);
    CGPtr<u32> exp_w = uniform_g_ptr_u32_rdna4(((CGPtr<u32>)expert_ptrs) + eid * LSI4_MOE_EXPERT_U32_WORDS);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = opaque_u32_v(tid & 31u);
    u32 blk64 = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x() * 4u + wave_id);
    u32 num_b64 = (inter_dim + 63u) >> 6u;
    if (blk64 >= num_b64) {
        return;
    }

    bool part_u128 = (flags & LSI4_MC_CALL_SPLITK_U128) != 0u;
    u32 s_idt = __builtin_amdgcn_readfirstlane(inter_dtype);
    u32 s_idt_raw = s_idt & 0xFFu;
    u32 scale_bits = f32_to_u32_bits(down_input_scale_inv);
    bool scale_is_unit = (scale_bits == 0x3F800000u);
    i32 base_qmin = scale_is_unit
        ? ((s_idt_raw == LSI4_GPU_DTYPE_BF16) ? -133 : ((s_idt_raw == LSI4_GPU_DTYPE_F16) ? -24 : -149))
        : -149;
    u32 tk = down_transform_kind & LSI4_GPU_TRANSFORM_KIND_MASK;
    bool is_rot = (tk != LSI4_GPU_TRANSFORM_NONE);
    u32 nat_tier = (s_idt_raw == LSI4_GPU_DTYPE_F32 || s_idt_raw == LSI4_GPU_DTYPE_F16 || (flags & 1u) != 0u)
        ? LSI4_GPU_PREC_BFP24_STICKY_I128
        : LSI4_GPU_PREC_BFP16_STICKY_I64;
    u32 h64_tier = (is_rot && !scale_is_unit) ? LSI4_GPU_PREC_BFP24_STICKY_I128 : nat_tier;
    i32 rot_qmin = base_qmin - ((tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4) ? 2 : 3);
    if (rot_qmin < -149) rot_qmin = -149;

    u32 row_off_g = __builtin_amdgcn_readfirstlane(exp_w[LSI4_MOE_PROJ_ROW_OFFSET]);
    u32 row_off_u = __builtin_amdgcn_readfirstlane(exp_w[LSI4_MOE_PROJ_U32_WORDS + LSI4_MOE_PROJ_ROW_OFFSET]);
    u32 k0 = blk64 * 64u + lane;
    u32 k1 = k0 + 32u;
    __attribute__((address_space(3))) i32* s_q24 = s_q24_all[wave_id];

    #pragma clang loop unroll(disable)
    for (u32 loc = 0u; loc < route_count; ++loc) {
        u32 r_pos = route_start + loc;
        u32 r_slot = d_sorted_routes_u32[r_pos * 2u + 1u];
        u32 b0_f32 = 0u, b1_f32 = 0u;

        #pragma clang loop unroll(disable)
        for (u32 h = 0u; h < 2u; ++h) {
            u32 kh = (h == 0u) ? k0 : k1;
            if (kh < inter_dim) {
                u32 p_idx = r_slot * inter_dim + kh;
                u32 gb = 0u, ub = 0u;
                #pragma clang loop unroll(disable)
                for (u32 pr = 0u; pr < 2u; ++pr) {
                    u32 s_pr = __builtin_amdgcn_readfirstlane(pr);
                    CGPtr<u32> src_st = (s_pr == 0u) ? (CGPtr<u32>)d_gate_sticky_u32 : d_up_sticky_u32;
                    u32 roff_p = (s_pr == 0u) ? row_off_g : row_off_u;
                    StickySuperAccI128 vp;
                    if (part_u128) {
                        StickySplitKPartU128 p = ((CGPtr<StickySplitKPartU128>)src_st)[p_idx];
                        vp = StickySuperAccI128{p.sign & 1u, 0u, p.hi, p.lo, p.exp2};
                    } else {
                        StickySplitKPartI64 p = ((CGPtr<StickySplitKPartI64>)src_st)[p_idx];
                        vp = sticky_superacc_i128_from_i64(p.acc, p.exp2);
                    }
                    u32 pb = finish_moe_gate_up_row_u128_f32_bits_compact(vp, exp_w, s_pr, roff_p + kh, kh);
                    if (s_pr == 0u) gb = pb; else ub = pb;
                }
                u32 sb = eval_swiglu_rounded_f32_bits_rdna4(gb, ub, s_idt);
                if ((flags & LSI4_MOE_SWIGLU_SAVE_INTER_F32) != 0u) {
                    d_gate_sticky_u32[p_idx * (part_u128 ? 8u : 4u)] =
                        scale_is_unit ? sb : ieee_f32_mul_bits_int(sb, scale_bits);
                }
                if (h == 0u) b0_f32 = sb; else b1_f32 = sb;
            }
        }

        u32 rec_off = (r_pos * num_b64 + blk64) * ACT_TILE_U32_STRIDE;
        if (d_inter_nat_tiles_u32 != nullptr) {
            pack_moe_swiglu_inter_iu8_tile_rdna4(d_inter_nat_tiles_u32 + rec_off, b0_f32, b1_f32, lane, nat_tier, base_qmin, scale_bits, s_q24);
            _wave32_lds_fence();
        }
        if (d_inter_h64_tiles_u32 != nullptr && is_rot) {
            ActDyadicElem r0 = act_dyadic_zero(), r1 = act_dyadic_zero();
            #pragma unroll
            for (u32 h = 0u; h < 2u; ++h) {
                u32 bh = (h == 0u) ? b0_f32 : b1_f32;
                u32 kh = (h == 0u) ? k0 : k1;
                ActDyadicElem rh = scale_act_dyadic_elem_int(unpack_f32_bits_to_dyadic_int(bh), scale_bits);
                if (kh < inter_dim && rh.sig24 != 0u && sign_flip_bit_g_rdna4(down_sign_mask_u32, down_sign_seed_u64, kh) != 0u) {
                    rh.sign ^= 1u;
                }
                if (h == 0u) r0 = rh; else r1 = rh;
            }
            StickyAccI64 sa0, sa1;
            u32 nf0 = 0u, nf1 = 0u;
            wave32_transform_dyadic_pair_int(r0, r1, lane, tk, false, sa0, sa1, nf0, nf1);
            u32 h0_b = (nf0 != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa0);
            u32 h1_b = (nf1 != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa1);
            pack_moe_swiglu_inter_iu8_tile_rdna4(d_inter_h64_tiles_u32 + rec_off, h0_b, h1_b, lane, h64_tier, rot_qmin, 0x3F800000u, s_q24);
            _wave32_lds_fence();
        }
    }
}
