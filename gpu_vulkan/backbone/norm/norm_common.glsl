// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_VK_NORM_COMMON_GLSL
#define BITLOCK_VK_NORM_COMMON_GLSL

// gpu_vulkan/backbone/norm/norm_common.glsl — Shared Exact StickyAccI64 & Fast BF16
// Normalization Helpers for RMSNorm, Add2+RMSNorm, and LayerNorm Shaders
// (Core Rules 2, 4, 14 & 16; 0 u128, 0 StickyAccI32 includes, 0 double-rounding).
//
// Used by:
//   - gpu_vulkan/backbone/norm/backbone_rmsnorm_bf16.comp
//   - gpu_vulkan/backbone/norm/backbone_add2_rmsnorm_bf16.comp
//   - gpu_vulkan/backbone/norm/backbone_rmsnorm.comp
//   - gpu_vulkan/backbone/norm/backbone_layernorm.comp
//   - gpu_vulkan/backbone/norm_ops.comp
//
// Calls:
//   - gpu_vulkan/common/{storage_accessors, subgroup_ops}.glsl
//   - gpu_vulkan/include/splitk_epilogue_common.glsl
//   - gpu_vulkan/backbone/bf16_rne_common.glsl

#include "storage_accessors.glsl"
#include "subgroup_ops.glsl"
#include "splitk_epilogue_common.glsl"
#include "../bf16_rne_common.glsl"

shared uvec4 s_sg_sticky[BITLOCK_VK_SPEC_SG_RED_SLOTS];
#if BITLOCK_VK_USE_INT64 == 1 && !defined(BITLOCK_VK_NORM_NO_H_PAIRS)
// SpecConstantOp-sized LDS (`Core Rule 16`):
//   - WG >= 512: 4 register-cached pairs/thread covers D <= 4096 (dim_pairs <= 2048 <= 4*WG) -> 4 B dummy LDS!
//   - WG == SG:  q_norm/k_norm (D <= 256, dim_pairs <= 128) -> 512 B LDS.
//   - SG < WG < 512: constrained-WG GPUs (e.g. WG=256, D <= 4096) -> 8,192 B LDS (<= 16 KiB total).
const uint BITLOCK_VK_NORM_H_PAIRS_LEN =
    (BITLOCK_VK_SPEC_LOCAL_SIZE_X >= 512u) ? 1u
    : ((BITLOCK_VK_SPEC_LOCAL_SIZE_X > BITLOCK_VK_SPEC_SUBGROUP_SIZE) ? 2048u : 128u);
const uint BITLOCK_VK_NORM_MAX_FAST_D =
    (BITLOCK_VK_SPEC_LOCAL_SIZE_X >= 512u) ? (BITLOCK_VK_SPEC_LOCAL_SIZE_X << 3u)
    : (BITLOCK_VK_NORM_H_PAIRS_LEN << 1u);
shared uint s_h_pairs[BITLOCK_VK_NORM_H_PAIRS_LEN];
#endif

void backbone_norm_merge_sticky_state(
    inout StickyAccI64 a,
    inout uint nf_a,
    inout uint zneg_a,
    StickyAccI64 b,
    uint nf_b,
    uint zneg_b
) {
    if (nf_a != 0u || nf_b != 0u) {
        uint lhs = (nf_a != 0u)
            ? nf_a
            : (bitlock_i64_is_zero(a.acc)
                ? (zneg_a << 31u)
                : (bitlock_i64_is_neg(a.acc) ? 0xBF800000u : 0x3F800000u));
        uint rhs = (nf_b != 0u)
            ? nf_b
            : (bitlock_i64_is_zero(b.acc)
                ? (zneg_b << 31u)
                : (bitlock_i64_is_neg(b.acc) ? 0xBF800000u : 0x3F800000u));
        nf_a = ieee_nonfin_add_bits_int(lhs, rhs);
        return;
    }
    bool a_z = bitlock_i64_is_zero(a.acc);
    bool b_z = bitlock_i64_is_zero(b.acc);
    if (b_z) {
        if (a_z) {
            zneg_a &= zneg_b;
        }
        return;
    }
    if (a_z) {
        a = b;
        zneg_a = 0u;
        return;
    }
    a = sticky_acc_i64_merge(a, b);
    if (bitlock_i64_is_zero(a.acc)) {
        zneg_a = 0u;
    }
}

uvec4 backbone_norm_pack_sticky_uvec4(StickyAccI64 acc, uint nf, uint zero_neg) {
    uvec2 u = bitlock_i64_to_uvec2(acc.acc);
    return uvec4(u.x, u.y, uint(acc.exp2), (nf != 0u) ? nf : (zero_neg & 1u));
}

void backbone_norm_unpack_sticky_uvec4(uvec4 w, out StickyAccI64 acc, out uint nf, out uint zero_neg) {
    acc = StickyAccI64(bitlock_i64_from_uvec2(w.xy), int(w.z));
    nf = (w.w > 1u) ? w.w : 0u;
    zero_neg = (w.w <= 1u) ? (w.w & 1u) : 0u;
}

// Subgroup-size-agnostic (8/16/32/64/128) exact StickyAccI64 workgroup sum (0 FP32 tree drift).
// Uses one unified 2-pass loop so sticky_acc_i64_merge is instantiated at a single call site.
void backbone_wg_sum_sticky_i64(
    inout StickyAccI64 acc,
    inout uint nf,
    inout uint zneg,
    uint lid
) {
    uint sg_sz = gl_SubgroupSize;
    uint sg_id = gl_SubgroupID;
    uint sg_cnt = gl_NumSubgroups;
    [[dont_unroll]]
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint step_v = (pass == 0u) ? 1u : 0u;
        uint limit = (pass == 0u) ? sg_sz : sg_cnt;
        if (pass == 1u) {
            if (subgroupElect()) {
                s_sg_sticky[sg_id] = backbone_norm_pack_sticky_uvec4(acc, nf, zneg);
            }
            barrier();
            if (lid == 0u) {
                acc = sticky_acc_i64_zero();
                nf = 0u;
                zneg = 1u;
            }
        }
        [[dont_unroll]]
        while (step_v < limit && (pass == 0u || lid == 0u)) {
            uvec4 par_w;
            if (pass == 0u) {
                uvec4 cur_w = backbone_norm_pack_sticky_uvec4(acc, nf, zneg);
                par_w = uvec4(
                    subgroupShuffleXor(cur_w.x, step_v),
                    subgroupShuffleXor(cur_w.y, step_v),
                    subgroupShuffleXor(cur_w.z, step_v),
                    subgroupShuffleXor(cur_w.w, step_v)
                );
                step_v <<= 1u;
            } else {
                par_w = s_sg_sticky[step_v];
                step_v += 1u;
            }
            StickyAccI64 pacc;
            uint pnf, pzn;
            backbone_norm_unpack_sticky_uvec4(par_w, pacc, pnf, pzn);
            backbone_norm_merge_sticky_state(acc, nf, zneg, pacc, pnf, pzn);
        }
    }
    if (lid == 0u) {
        s_sg_sticky[0] = backbone_norm_pack_sticky_uvec4(acc, nf, zneg);
    }
    barrier();
    backbone_norm_unpack_sticky_uvec4(s_sg_sticky[0], acc, nf, zneg);
}

// Exact 48-bit IEEE-754 product `a * b` as a standalone StickyAccI64 (0 sticky_acc_i64_merge).
void backbone_norm_mul_f32_bits_to_sticky(
    uint ab,
    uint bb,
    out StickyAccI64 acc,
    out uint nf,
    out uint zero_neg
) {
    uint sig_a, fl_a, nf_a, sig_b, fl_b, nf_b;
    int exp_a, exp_b;
    decompose_f32_bits_to_post_scale_int(ab, sig_a, exp_a, fl_a, nf_a);
    decompose_f32_bits_to_post_scale_int(bb, sig_b, exp_b, fl_b, nf_b);
    if (nf_a != 0u || nf_b != 0u) {
        acc = sticky_acc_i64_zero();
        nf = ieee_nonfin_mul_bits_int(ab, bb);
        zero_neg = 0u;
        return;
    }
    bool neg = (((fl_a ^ fl_b) & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u);
    if (sig_a == 0u || sig_b == 0u) {
        acc = sticky_acc_i64_zero();
        nf = 0u;
        zero_neg = neg ? 1u : 0u;
        return;
    }
    uint hi, lo;
    umulExtended(sig_a, sig_b, hi, lo);
    BitLockU64 mag48 = bitlock_u64_from_uvec2(uvec2(lo, hi));
    acc = StickyAccI64(bitlock_i64_from_sign_mag(neg, mag48), (exp_a + exp_b) - 48);
    nf = 0u;
    zero_neg = 0u;
}

void backbone_norm_accum_f32_prod_bits(
    uint ab,
    uint bb,
    inout StickyAccI64 acc,
    inout uint nf,
    inout uint zero_neg
) {
    StickyAccI64 term;
    uint t_nf, t_zn;
    backbone_norm_mul_f32_bits_to_sticky(ab, bb, term, t_nf, t_zn);
    backbone_norm_merge_sticky_state(acc, nf, zero_neg, term, t_nf, t_zn);
}

// Exact BF16 square `val_bf16 * val_bf16` merged into StickyAccI64 (0 umulExtended, 0 decompose_f32).
void backbone_norm_accum_bf16_sq_exact(
    uint val_bf16,
    inout StickyAccI64 acc,
    inout uint nf,
    inout uint zero_neg
) {
    uint abs_bits = val_bf16 & 0x7FFFu;
    if (abs_bits >= 0x7F80u) {
        uint val_f32 = bf16_to_f32_bits_int(val_bf16);
        uint sq_nf = ieee_nonfin_mul_bits_int(val_f32, val_f32);
        uint lhs = (nf != 0u)
            ? nf
            : (bitlock_i64_is_zero(acc.acc)
                ? (zero_neg << 31u)
                : (bitlock_i64_is_neg(acc.acc) ? 0xBF800000u : 0x3F800000u));
        nf = ieee_nonfin_add_bits_int(lhs, sq_nf);
        return;
    }
    if (abs_bits == 0u) {
        if (nf == 0u && bitlock_i64_is_zero(acc.acc)) {
            zero_neg = 0u;
        }
        return;
    }
    if (nf != 0u) {
        return;
    }
    uint exp_raw = abs_bits >> 7u;
    int eff_exp = (exp_raw == 0u) ? 1 : int(exp_raw);
    uint mant8 = (exp_raw == 0u) ? (abs_bits & 0x7Fu) : (0x80u | (abs_bits & 0x7Fu));
    BitLockU64 sq_mag = bitlock_u64_from_uvec2(uvec2(mant8 * mant8, 0u));
    StickyAccI64 term = StickyAccI64(bitlock_i64_from_sign_mag(false, sq_mag), (eff_exp << 1) - 268);
    acc = bitlock_i64_is_zero(acc.acc) ? term : sticky_acc_i64_merge(acc, term);
    zero_neg = 0u;
}

void backbone_norm_scale_sticky_i64(
    inout StickyAccI64 acc,
    inout uint nf,
    inout uint zero_neg,
    uint scale_bits
) {
    uint s_sig, s_fl, s_nf;
    int s_exp;
    decompose_f32_bits_to_post_scale_int(scale_bits, s_sig, s_exp, s_fl, s_nf);
    if (nf != 0u || s_nf != 0u) {
        uint lhs = (nf != 0u)
            ? nf
            : (bitlock_i64_is_zero(acc.acc)
                ? (zero_neg << 31u)
                : (bitlock_i64_is_neg(acc.acc) ? 0xBF800000u : 0x3F800000u));
        nf = ieee_nonfin_mul_bits_int(lhs, scale_bits);
        acc = sticky_acc_i64_zero();
        return;
    }
    if (s_sig == 0u || bitlock_i64_is_zero(acc.acc)) {
        uint acc_neg = bitlock_i64_is_zero(acc.acc) ? zero_neg : (bitlock_i64_is_neg(acc.acc) ? 1u : 0u);
        uint s_neg = ((s_fl & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
        acc = sticky_acc_i64_zero();
        zero_neg = acc_neg ^ s_neg;
        return;
    }
    acc = apply_int_post_scale_sticky_i64(acc, s_sig, s_exp, s_fl);
    if (bitlock_i64_is_zero(acc.acc)) {
        zero_neg = 0u;
    }
}

uint backbone_norm_encode_sticky_i64(StickyAccI64 acc, uint nf, uint zero_neg, uint out_dt) {
    return (nf == 0u && bitlock_i64_is_zero(acc.acc))
        ? ((zero_neg != 0u) ? ((out_dt == BITLOCK_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
        : encode_sticky_i64_or_nonfin_to_dtype_int(acc, nf, out_dt);
}

float backbone_compute_inv_rms_from_sq(StickyAccI64 sq_acc, uint sq_nf, uint sq_zn, uint dim_len, float eps) {
    bool pow2_d = ((dim_len & (dim_len - 1u)) == 0u);
    if (pow2_d && sq_nf == 0u && !bitlock_i64_is_zero(sq_acc.acc)) {
        sq_acc.exp2 -= int(findLSB(dim_len));
    }
    float mean_sq = uintBitsToFloat(backbone_norm_encode_sticky_i64(sq_acc, sq_nf, sq_zn, BITLOCK_GPU_DTYPE_F32));
    if (!pow2_d) {
        precise float dv = mean_sq / float(dim_len);
        mean_sq = dv;
    }
    precise float vpe = mean_sq + eps;
    return 1.0 / sqrt(vpe);
}

uint backbone_rmsnorm_apply_elem(
    uint xb,
    uint wb,
    uint inv_rms_bits,
    bool add_one,
    bool cast_mid,
    uint out_dt
) {
    if (add_one) {
        precise float w1 = uintBitsToFloat(wb) + 1.0;
        wb = floatBitsToUint(w1);
    }
    bool do_two_step = cast_mid && (out_dt != BITLOCK_GPU_DTYPE_F32);
    uint cur_a = xb;
    uint enc = 0u;
    uint n_steps = do_two_step ? 2u : 1u;
    [[dont_unroll]]
    for (uint s = 0u; s < n_steps; ++s) {
        uint cur_b = (s == 0u) ? inv_rms_bits : wb;
        StickyAccI64 acc;
        uint nf, zn;
        backbone_norm_mul_f32_bits_to_sticky(cur_a, cur_b, acc, nf, zn);
        if (!do_two_step) {
            backbone_norm_scale_sticky_i64(acc, nf, zn, wb);
        }
        enc = backbone_norm_encode_sticky_i64(acc, nf, zn, out_dt);
        if (s == 0u && do_two_step) {
            cur_a = (out_dt == BITLOCK_GPU_DTYPE_F16)
                ? f16_to_f32_bits_int(enc)
                : bf16_to_f32_bits_int(enc);
        }
    }
    return enc;
}

#if BITLOCK_VK_USE_INT64 == 1 && !defined(BITLOCK_VK_NORM_NO_H_PAIRS)
// Subgroup-first 1-barrier exact BF16 sum-of-squares reduction (`wave112_backbone_bf16_add2_and_sg_sq_realign_exact`).
bool backbone_bf16_reduce_sq_fast(
    uint dim_pairs,
    uint local_thread_idx,
    uint row_max_exp,
    uint row_any_nonfin,
    uint packed_pair0,
    uint packed_pair1,
    uint packed_pair2,
    uint packed_pair3,
    bool register_cached,
    out StickyAccI64 out_sq_acc
) {
    out_sq_acc = sticky_acc_i64_zero();
    uint subgroup_idx = gl_SubgroupID;
    uint subgroup_count = gl_NumSubgroups;
    uint subgroup_lane = gl_SubgroupInvocationID;
    uint subgroup_size = gl_SubgroupSize;

    uint subgroup_max_exp = subgroupMax(row_max_exp);
    uint subgroup_nonfin = subgroupOr(row_any_nonfin);

    int64_t subgroup_sum_hi = int64_t(0);
    int64_t subgroup_sum_lo = int64_t(0);
    uint subgroup_slow = 0u;
    if (subgroup_nonfin == 0u && subgroup_max_exp > 0u) {
        int max_square_exp = int(subgroup_max_exp) << 1;
        int64_t lane_sum_hi = int64_t(0);
        int64_t lane_sum_lo = int64_t(0);
        uint lane_any_slow = 0u;
        uint pair_iter = 0u;
        [[dont_unroll]]
        for (uint pair_idx = local_thread_idx; pair_idx < dim_pairs; pair_idx += BITLOCK_VK_SPEC_LOCAL_SIZE_X) {
            uint packed_pair = (BITLOCK_VK_NORM_H_PAIRS_LEN == 1u || register_cached)
                ? ((pair_iter == 0u) ? packed_pair0
                    : ((pair_iter == 1u) ? packed_pair1
                        : ((pair_iter == 2u) ? packed_pair2 : packed_pair3)))
                : s_h_pairs[pair_idx];
            pair_iter += 1u;
            uint elem0_abs_bits = packed_pair & 0x7FFFu;
            if (elem0_abs_bits != 0u) {
                uint elem_exp_raw = elem0_abs_bits >> 7u;
                int elem_eff_exp = (elem_exp_raw == 0u) ? 1 : int(elem_exp_raw);
                uint elem_mantissa8 = (elem_exp_raw == 0u) ? (elem0_abs_bits & 0x7Fu) : (0x80u | (elem0_abs_bits & 0x7Fu));
                uint elem_square16 = elem_mantissa8 * elem_mantissa8;
                int exp_shift = max_square_exp - (elem_eff_exp << 1);
                if (exp_shift <= 32) lane_sum_hi += int64_t(elem_square16) << uint(32 - exp_shift);
                else if (exp_shift <= 64) lane_sum_lo += int64_t(elem_square16) << uint(64 - exp_shift);
                else lane_any_slow = 1u;
            }
            uint elem1_abs_bits = (packed_pair >> 16u) & 0x7FFFu;
            if (elem1_abs_bits != 0u) {
                uint elem_exp_raw = elem1_abs_bits >> 7u;
                int elem_eff_exp = (elem_exp_raw == 0u) ? 1 : int(elem_exp_raw);
                uint elem_mantissa8 = (elem_exp_raw == 0u) ? (elem1_abs_bits & 0x7Fu) : (0x80u | (elem1_abs_bits & 0x7Fu));
                uint elem_square16 = elem_mantissa8 * elem_mantissa8;
                int exp_shift = max_square_exp - (elem_eff_exp << 1);
                if (exp_shift <= 32) lane_sum_hi += int64_t(elem_square16) << uint(32 - exp_shift);
                else if (exp_shift <= 64) lane_sum_lo += int64_t(elem_square16) << uint(64 - exp_shift);
                else lane_any_slow = 1u;
            }
        }
        subgroup_sum_hi = subgroupAdd(lane_sum_hi);
        subgroup_sum_lo = (subgroupOr(uint(lane_sum_lo != int64_t(0))) != 0u) ? subgroupAdd(lane_sum_lo) : int64_t(0);
        subgroup_slow = subgroupOr(lane_any_slow);
    }

    uint workgroup_max_exp = subgroup_max_exp;
    uint workgroup_nonfin = subgroup_nonfin;
    uint workgroup_slow = subgroup_slow;
    int64_t workgroup_sum_hi = subgroup_sum_hi;
    int64_t workgroup_sum_lo = subgroup_sum_lo;

    if (BITLOCK_VK_SPEC_LOCAL_SIZE_X > BITLOCK_VK_SPEC_SUBGROUP_SIZE) {
        if (subgroupElect()) {
            uvec2 sum_hi_words = bitlock_i64_to_uvec2(subgroup_sum_hi);
            uvec2 sum_lo_words = bitlock_i64_to_uvec2(subgroup_sum_lo);
            s_sg_sticky[subgroup_idx] = uvec4(sum_hi_words.x, sum_hi_words.y, sum_lo_words.x, sum_lo_words.y);
            s_sg_red_u32[subgroup_idx] = (subgroup_nonfin << 17u) | (subgroup_slow << 16u) | subgroup_max_exp;
        }
        barrier();
        uint local_max_exp = 0u;
        uint local_abort = 0u;
        uint cached_meta0 = 0u;
        [[dont_unroll]]
        for (uint slot_idx = subgroup_lane; slot_idx < subgroup_count; slot_idx += subgroup_size) {
            uint packed_meta = s_sg_red_u32[slot_idx];
            if (slot_idx == subgroup_lane) {
                cached_meta0 = packed_meta;
            }
            local_max_exp = max(local_max_exp, packed_meta & 0xFFFFu);
            local_abort |= (packed_meta >> 16u);
        }
        workgroup_max_exp = subgroupMax(local_max_exp);
        if (subgroupOr(local_abort) != 0u) {
            return false;
        }
        int64_t aligned_sum_hi = int64_t(0);
        int64_t aligned_sum_lo = int64_t(0);
        uint drop_slow_flag = 0u;
        if (workgroup_max_exp > 0u) {
            [[dont_unroll]]
            for (uint slot_idx = subgroup_lane; slot_idx < subgroup_count; slot_idx += subgroup_size) {
                uint entry_max_exp = ((slot_idx == subgroup_lane) ? cached_meta0 : s_sg_red_u32[slot_idx]) & 0xFFFFu;
                if (entry_max_exp == 0u) continue;
                uvec4 packed_limbs = s_sg_sticky[slot_idx];
                int64_t subgroup_hi_val = bitlock_i64_from_uvec2(packed_limbs.xy);
                int64_t subgroup_lo_val = bitlock_i64_from_uvec2(packed_limbs.zw);
                uint delta_shift = (workgroup_max_exp - entry_max_exp) << 1u;
                if (delta_shift == 0u) {
                    aligned_sum_hi += subgroup_hi_val;
                    aligned_sum_lo += subgroup_lo_val;
                } else if (delta_shift <= 32u) {
                    int64_t shift_mask = (int64_t(1) << delta_shift) - int64_t(1);
                    if ((subgroup_lo_val & shift_mask) != int64_t(0)) {
                        drop_slow_flag = 1u;
                    } else {
                        aligned_sum_hi += subgroup_hi_val >> delta_shift;
                        aligned_sum_lo += (subgroup_lo_val >> delta_shift) + ((subgroup_hi_val & shift_mask) << (32u - delta_shift));
                    }
                } else if (delta_shift <= 64u) {
                    uint tail_shift = delta_shift - 32u;
                    int64_t shift_mask = (int64_t(1) << tail_shift) - int64_t(1);
                    if (subgroup_lo_val != int64_t(0) || (subgroup_hi_val & shift_mask) != int64_t(0)) {
                        drop_slow_flag = 1u;
                    } else {
                        aligned_sum_lo += subgroup_hi_val >> tail_shift;
                    }
                } else {
                    if (subgroup_hi_val != int64_t(0) || subgroup_lo_val != int64_t(0)) drop_slow_flag = 1u;
                }
            }
            workgroup_slow = subgroupOr(drop_slow_flag);
            if (workgroup_slow != 0u) {
                return false;
            }
            workgroup_sum_hi = subgroupAdd(aligned_sum_hi);
            workgroup_sum_lo = (subgroupOr(uint(aligned_sum_lo != int64_t(0))) != 0u) ? subgroupAdd(aligned_sum_lo) : int64_t(0);
        } else {
            workgroup_sum_hi = int64_t(0);
            workgroup_sum_lo = int64_t(0);
        }
    } else if (workgroup_nonfin != 0u || workgroup_slow != 0u) {
        return false;
    }

    if (subgroup_lane == 0u && workgroup_max_exp > 0u) {
        int max_square_exp = int(workgroup_max_exp) << 1;
        [[dont_unroll]]
        for (uint limb_idx = 0u; limb_idx < 2u; ++limb_idx) {
            int64_t limb_val = (limb_idx == 0u) ? workgroup_sum_hi : workgroup_sum_lo;
            int limb_exp = (limb_idx == 0u) ? (max_square_exp - 300) : (max_square_exp - 332);
            if (limb_val != int64_t(0)) {
                StickyAccI64 limb_acc = sticky_acc_i64_from_i64(limb_val, limb_exp);
                out_sq_acc = bitlock_i64_is_zero(out_sq_acc.acc) ? limb_acc : sticky_acc_i64_merge(out_sq_acc, limb_acc);
            }
        }
    }
    return true;
}

// Fast hoisted BF16 RMSNorm element scaling for normal positive `inv_rms_bits` (0 inner loops!).
// Bit-for-bit identical to `backbone_bf16_apply_rmsnorm_elem_exact` whenever `inv_exp_raw in [1..254]`
// and `(inv_rms_bits >> 31) == 0`.
uint backbone_bf16_scale_elem_hoisted(
    uint val_bf16,
    uint weight_bf16,
    uint inv_rms_mantissa24,
    int inv_exp2
) {
    uint val_abs_bits = val_bf16 & 0x7FFFu;
    uint weight_abs_bits = weight_bf16 & 0x7FFFu;
    uint val_sign_bit = val_bf16 & 0x8000u;
    uint weight_sign_bit = weight_bf16 & 0x8000u;
    if (weight_abs_bits >= 0x7F80u || val_abs_bits >= 0x7F80u) {
        if (val_abs_bits > 0x7F80u || weight_abs_bits > 0x7F80u) return 0x7FC0u;
        if (weight_abs_bits == 0x7F80u) return (val_abs_bits == 0u) ? 0x7FC0u : ((val_sign_bit ^ weight_sign_bit) | 0x7F80u);
        return (weight_abs_bits == 0u) ? 0x7FC0u : ((val_sign_bit ^ weight_sign_bit) | 0x7F80u);
    }
    uint out_sign_bit = val_sign_bit ^ weight_sign_bit;
    if (val_abs_bits == 0u || weight_abs_bits == 0u) {
        return out_sign_bit;
    }
    uint val_exp_raw = val_abs_bits >> 7u;
    uint val_mantissa8 = (val_exp_raw == 0u) ? (val_abs_bits & 0x7Fu) : (0x80u | (val_abs_bits & 0x7Fu));
    int val_eff_exp = (val_exp_raw == 0u) ? 1 : int(val_exp_raw);
    uint norm_bf16 = backbone_rne_u32_exp2_to_bf16(val_sign_bit, val_mantissa8 * inv_rms_mantissa24, (val_eff_exp - 134) + inv_exp2);
    uint norm_abs_bits = norm_bf16 & 0x7FFFu;
    if (norm_abs_bits >= 0x7F80u) {
        return out_sign_bit | 0x7F80u;
    }
    if (norm_abs_bits == 0u) {
        return out_sign_bit;
    }
    uint norm_exp_raw = norm_abs_bits >> 7u;
    uint weight_exp_raw = weight_abs_bits >> 7u;
    uint norm_mantissa8 = (norm_exp_raw == 0u) ? (norm_abs_bits & 0x7Fu) : (0x80u | (norm_abs_bits & 0x7Fu));
    uint weight_mantissa8 = (weight_exp_raw == 0u) ? (weight_abs_bits & 0x7Fu) : (0x80u | (weight_abs_bits & 0x7Fu));
    int norm_eff_exp = (norm_exp_raw == 0u) ? 1 : int(norm_exp_raw);
    int weight_eff_exp = (weight_exp_raw == 0u) ? 1 : int(weight_exp_raw);
    return backbone_rne_u32_exp2_to_bf16(
        out_sign_bit,
        norm_mantissa8 * weight_mantissa8,
        (norm_eff_exp - 134) + (weight_eff_exp - 134)
    );
}
#endif

#endif // BITLOCK_VK_NORM_COMMON_GLSL
