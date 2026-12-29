// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Shared Pure-Integer FP16 Backbone Helpers (`gpu_vulkan/backbone/fp16_backbone_common.glsl`).
//
// What this header computes:
//   1. `backbone_fp16_add_exact`: Exact pure-integer FP16 `add2` (`a + b`) and `add3` (`a + b + c`)
//      with single-step IEEE-754 RNE (`0` hardware float ops, `0` double-rounding). On desktop
//      (`BITLOCK_VK_USE_INT64 == 1`), every finite FP16 is exact as `signed_sig11 << (e_eff - 1)`
//      at `exp2 = -24` (`|sum| <= 3 * 2047 * 2^29 < 2^42 << 2^62`), giving an exact `int64_t` sum.
//   2. `backbone_fp16_apply_layernorm_elem_exact` (enabled when `norm_common.glsl` is included):
//      Exact StickyAccI64 LayerNorm scaling `((x - mean) * inv_std) * weight + bias -> FP16 RNE`.
//
// Used by:
//   - `gpu_vulkan/backbone/elem_residual_add_fp16.comp`
//   - `gpu_vulkan/backbone/norm/backbone_layernorm_fp16.comp`
//   - `gpu_vulkan/backbone/norm/backbone_add3_layernorm_fp16.comp`
// Calls:
//   - `gpu_vulkan/include/splitk_epilogue_common.glsl` (provided by caller)
//   - `gpu_vulkan/backbone/norm/norm_common.glsl` (optional, only when already included by caller)
#ifndef BITLOCK_VK_BACKBONE_FP16_COMMON_GLSL
#define BITLOCK_VK_BACKBONE_FP16_COMMON_GLSL

uint backbone_fp16_add_exact(uint first_f16, uint second_f16, uint third_f16, bool is_add3) {
    uint first_mag = first_f16 & 0x7FFFu;
    uint second_mag = second_f16 & 0x7FFFu;
    uint third_mag = is_add3 ? (third_f16 & 0x7FFFu) : 0u;
    if (first_mag >= 0x7C00u || second_mag >= 0x7C00u || third_mag >= 0x7C00u) {
        uint nonfin_bits = ieee_nonfin_add_bits_int(
            f16_to_f32_bits_int(first_f16),
            f16_to_f32_bits_int(second_f16)
        );
        if (is_add3) {
            nonfin_bits = ieee_nonfin_add_bits_int(nonfin_bits, f16_to_f32_bits_int(third_f16));
        }
        return f32_bits_to_f16_rne_int(nonfin_bits);
    }
    if (first_mag == 0u && second_mag == 0u && third_mag == 0u) {
        uint neg_sign = (first_f16 & second_f16) & 0x8000u;
        if (is_add3) {
            neg_sign &= (third_f16 & 0x8000u);
        }
        return neg_sign;
    }
#if BITLOCK_VK_USE_INT64 == 1
    int64_t exact_sum_i64 = int64_t(0);
    uint term_count = is_add3 ? 3u : 2u;
    [[dont_unroll]]
    for (uint term_idx = 0u; term_idx < term_count; ++term_idx) {
        uint elem_f16 = (term_idx == 0u) ? first_f16 : ((term_idx == 1u) ? second_f16 : third_f16);
        uint elem_mag = elem_f16 & 0x7FFFu;
        if (elem_mag != 0u) {
            uint exp_raw = elem_mag >> 10u;
            uint exp_eff = (exp_raw == 0u) ? 1u : exp_raw;
            uint sig11 = (exp_raw == 0u) ? (elem_mag & 0x3FFu) : (0x400u | (elem_mag & 0x3FFu));
            int signed_sig = ((elem_f16 & 0x8000u) != 0u) ? -int(sig11) : int(sig11);
            exact_sum_i64 += int64_t(signed_sig) << (exp_eff - 1u);
        }
    }
    if (exact_sum_i64 == int64_t(0)) {
        return 0u;
    }
    bool exact_neg = (exact_sum_i64 < int64_t(0));
    uint64_t exact_mag = exact_neg ? uint64_t(-exact_sum_i64) : uint64_t(exact_sum_i64);
    return rne_u64_exp2_to_ieee_bits(
        exact_neg ? 0x8000u : 0u,
        exact_mag,
        -24,
        5u,
        10u,
        15,
        30
    );
#else
    StickyAccI64 exact_acc = sticky_acc_i64_zero();
    uint nonfin_bits = 0u;
    uint zero_neg_flag = 1u;
    uint term_count = is_add3 ? 3u : 2u;
    [[dont_unroll]]
    for (uint term_idx = 0u; term_idx < term_count; ++term_idx) {
        uint elem_f16 = (term_idx == 0u) ? first_f16 : ((term_idx == 1u) ? second_f16 : third_f16);
        merge_f32_bits_addend_into_sticky_i64(
            f16_to_f32_bits_int(elem_f16),
            exact_acc,
            nonfin_bits,
            zero_neg_flag
        );
    }
    if (nonfin_bits == 0u && bitlock_i64_is_zero(exact_acc.acc)) {
        return (zero_neg_flag != 0u) ? 0x8000u : 0u;
    }
    return encode_sticky_i64_or_nonfin_to_dtype_int(exact_acc, nonfin_bits, BITLOCK_GPU_DTYPE_F16);
#endif
}

#ifdef BITLOCK_VK_NORM_COMMON_GLSL
#if BITLOCK_VK_USE_INT64 == 1
shared uvec4 s_sg_var[BITLOCK_VK_SPEC_SG_RED_SLOTS];

// Subgroup-first 1-barrier exact 2-limb + rare StickyAccI64 tail variance reduction (`D <= 4096`).
// Backed by `layernorm_fp32_diff_sq_hi24_lo24_emax_u64_exact` (`exp_shift <= 24`) and
// `sticky_i64_dtype_matched_rne_exact` (`exp_shift > 24` tail & subgroup merge).
// Uses `s_sg_var` (disjoint from Pass 0's `s_sg_sticky`) so the entire LayerNorm needs only 2 barriers.
bool backbone_fp16_layernorm_fast_var_cached(
    uint dim_pairs,
    uint local_idx,
    uint dim_len,
    bool is_pow2_dim,
    int log2_dim,
    uint fp16_pair0,
    uint fp16_pair1,
    uint fp16_pair2,
    uint fp16_pair3,
    float mean_f32,
    out bool diff_cached,
    out uint diff_bits0,
    out uint diff_bits1,
    out uint diff_bits2,
    out uint diff_bits3,
    out float var_f32
) {
    diff_cached = (dim_pairs <= (BITLOCK_VK_SPEC_LOCAL_SIZE_X << 1u));
    diff_bits0 = 0u;
    diff_bits1 = 0u;
    diff_bits2 = 0u;
    diff_bits3 = 0u;
    var_f32 = 0.0;

    uint var_max_exp = 0u;
    uint var_any_nonfin = 0u;
    uint iter_idx = 0u;
    [[dont_unroll]]
    for (uint pair_idx = local_idx; pair_idx < dim_pairs; pair_idx += BITLOCK_VK_SPEC_LOCAL_SIZE_X) {
        uint packed_x = (iter_idx == 0u) ? fp16_pair0
            : ((iter_idx == 1u) ? fp16_pair1 : ((iter_idx == 2u) ? fp16_pair2 : fp16_pair3));
        [[dont_unroll]]
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint x_f32_bits = f16_to_f32_bits_int((half_idx == 0u) ? (packed_x & 0xFFFFu) : (packed_x >> 16u));
            precise float diff_f32 = uintBitsToFloat(x_f32_bits) - mean_f32;
            uint diff_bits = floatBitsToUint(diff_f32);
            if (diff_cached) {
                uint slot_idx = (iter_idx << 1u) | half_idx;
                if (slot_idx == 0u) diff_bits0 = diff_bits;
                else if (slot_idx == 1u) diff_bits1 = diff_bits;
                else if (slot_idx == 2u) diff_bits2 = diff_bits;
                else diff_bits3 = diff_bits;
            }
            uint diff_mag = diff_bits & 0x7FFFFFFFu;
            if (diff_mag >= 0x7F800000u) {
                var_any_nonfin = 1u;
            } else if (diff_mag != 0u) {
                var_max_exp = max(var_max_exp, max(diff_mag >> 23u, 1u));
            }
        }
        iter_idx += 1u;
    }

    uint sg_var_max_exp = subgroupMax(var_max_exp);
    uint sg_var_nonfin = subgroupOr(var_any_nonfin);
    StickyAccI64 sg_acc = sticky_acc_i64_zero();

    if (sg_var_nonfin == 0u && sg_var_max_exp > 0u) {
        int max_exp_sq = int(sg_var_max_exp) << 1;
        uint64_t sum_hi_u64 = uint64_t(0);
        uint64_t sum_lo_u64 = uint64_t(0);
        StickyAccI64 tail_acc = sticky_acc_i64_zero();
        uint iter_idx2 = 0u;
        [[dont_unroll]]
        for (uint pair_idx = local_idx; pair_idx < dim_pairs; pair_idx += BITLOCK_VK_SPEC_LOCAL_SIZE_X) {
            uint packed_x = (iter_idx2 == 0u) ? fp16_pair0
                : ((iter_idx2 == 1u) ? fp16_pair1 : ((iter_idx2 == 2u) ? fp16_pair2 : fp16_pair3));
            [[dont_unroll]]
            for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                uint diff_bits;
                if (diff_cached) {
                    uint slot_idx = (iter_idx2 << 1u) | half_idx;
                    diff_bits = (slot_idx == 0u) ? diff_bits0
                        : ((slot_idx == 1u) ? diff_bits1 : ((slot_idx == 2u) ? diff_bits2 : diff_bits3));
                } else {
                    uint x_f32_bits = f16_to_f32_bits_int((half_idx == 0u) ? (packed_x & 0xFFFFu) : (packed_x >> 16u));
                    precise float diff_f32 = uintBitsToFloat(x_f32_bits) - mean_f32;
                    diff_bits = floatBitsToUint(diff_f32);
                }
                uint diff_mag = diff_bits & 0x7FFFFFFFu;
                if (diff_mag != 0u) {
                    uint exp_raw = diff_mag >> 23u;
                    int exp_eff = int((exp_raw == 0u) ? 1u : exp_raw);
                    uint mant24 = (exp_raw == 0u) ? (diff_mag & 0x7FFFFFu) : (0x800000u | (diff_mag & 0x7FFFFFu));
                    uint64_t prod48 = uint64_t(mant24) * uint64_t(mant24);
                    int exp_shift = max_exp_sq - (exp_eff << 1);
                    if (exp_shift <= 24) {
                        uint left_shift = uint(24 - exp_shift);
                        sum_hi_u64 += (prod48 >> 24u) << left_shift;
                        sum_lo_u64 += (prod48 & uint64_t(0xFFFFFFu)) << left_shift;
                    } else {
                        StickyAccI64 term = StickyAccI64(int64_t(prod48), (exp_eff << 1) - 300);
                        tail_acc = (tail_acc.acc == int64_t(0)) ? term : sticky_acc_i64_merge(tail_acc, term);
                    }
                }
            }
            iter_idx2 += 1u;
        }
        int64_t sg_hi_i64 = subgroupAdd(int64_t(sum_hi_u64));
        int64_t sg_lo_i64 = subgroupAdd(int64_t(sum_lo_u64));
        if (subgroupOr(uint(tail_acc.acc != int64_t(0))) != 0u) {
            [[dont_unroll]]
            for (uint s = 1u; s < gl_SubgroupSize; s <<= 1u) {
                uvec2 cur_u = bitlock_i64_to_uvec2(tail_acc.acc);
                uvec2 par_u = uvec2(subgroupShuffleXor(cur_u.x, s), subgroupShuffleXor(cur_u.y, s));
                int par_e = subgroupShuffleXor(tail_acc.exp2, s);
                int64_t par_acc = bitlock_i64_from_uvec2(par_u);
                if (par_acc != int64_t(0)) {
                    StickyAccI64 par = StickyAccI64(par_acc, par_e);
                    tail_acc = (tail_acc.acc == int64_t(0)) ? par : sticky_acc_i64_merge(tail_acc, par);
                }
            }
        }
        if (subgroupElect()) {
            sg_acc = (sg_hi_i64 != int64_t(0))
                ? StickyAccI64(sg_hi_i64, max_exp_sq - 300)
                : sticky_acc_i64_zero();
            [[dont_unroll]]
            for (uint limb = 0u; limb < 2u; ++limb) {
                StickyAccI64 part = (limb == 0u)
                    ? ((sg_lo_i64 != int64_t(0)) ? StickyAccI64(sg_lo_i64, max_exp_sq - 324) : sticky_acc_i64_zero())
                    : tail_acc;
                if (part.acc != int64_t(0)) {
                    sg_acc = (sg_acc.acc == int64_t(0)) ? part : sticky_acc_i64_merge(sg_acc, part);
                }
            }
        }
    }

    if (gl_NumSubgroups > 1u) {
        if (subgroupElect()) {
            uvec2 sg_words = bitlock_i64_to_uvec2(sg_acc.acc);
            s_sg_var[gl_SubgroupID] = uvec4(sg_words.x, sg_words.y, uint(sg_acc.exp2), sg_var_nonfin);
        }
        barrier();
    }

    uint var_bits = 0u;
    uint wg_nonfin = sg_var_nonfin;
    if (subgroupElect()) {
        StickyAccI64 wg_acc = sg_acc;
        if (gl_NumSubgroups > 1u) {
            wg_acc = sticky_acc_i64_zero();
            wg_nonfin = 0u;
            [[dont_unroll]]
            for (uint sg_idx = 0u; sg_idx < gl_NumSubgroups; ++sg_idx) {
                uvec4 entry = s_sg_var[sg_idx];
                wg_nonfin |= entry.w;
                int64_t part_i64 = bitlock_i64_from_uvec2(entry.xy);
                if (part_i64 != int64_t(0)) {
                    StickyAccI64 part_acc = StickyAccI64(part_i64, int(entry.z));
                    wg_acc = (wg_acc.acc == int64_t(0)) ? part_acc : sticky_acc_i64_merge(wg_acc, part_acc);
                }
            }
        }
        if (wg_nonfin == 0u) {
            if (is_pow2_dim && wg_acc.acc != int64_t(0)) {
                wg_acc.exp2 -= log2_dim;
            }
            float var_val = uintBitsToFloat(rne_sticky_i64_to_f32_bits(wg_acc));
            if (!is_pow2_dim) {
                precise float div_val = var_val / float(dim_len);
                var_val = div_val;
            }
            var_bits = floatBitsToUint(var_val);
        }
    }
    if (subgroupBroadcastFirst(wg_nonfin) != 0u) {
        return false;
    }
    var_f32 = uintBitsToFloat(subgroupBroadcastFirst(var_bits));
    return true;
}
#endif

struct BackboneFp16InvStdState {
    uint raw_bits;
    uint sig24;
    int exp_eff;
    uint sign16;
    uint nonfin;
};

BackboneFp16InvStdState backbone_fp16_decompose_inv_std(uint inv_std_f32_bits) {
    uint inv_mag = inv_std_f32_bits & 0x7FFFFFFFu;
    uint inv_sign16 = (inv_std_f32_bits >> 16u) & 0x8000u;
    if (inv_mag >= 0x7F800000u) {
        return BackboneFp16InvStdState(inv_std_f32_bits, 0u, 0, inv_sign16, 1u);
    }
    if (inv_mag == 0u) {
        return BackboneFp16InvStdState(inv_std_f32_bits, 0u, 0, inv_sign16, 0u);
    }
    uint exp_raw = inv_mag >> 23u;
    int exp_eff = int((exp_raw == 0u) ? 1u : exp_raw);
    uint sig24 = (exp_raw == 0u) ? (inv_mag & 0x7FFFFFu) : (0x800000u | (inv_mag & 0x7FFFFFu));
    return BackboneFp16InvStdState(inv_std_f32_bits, sig24, exp_eff, inv_sign16, 0u);
}

#if BITLOCK_VK_USE_INT64 == 1
uint backbone_fp16_apply_layernorm_elem_hoisted(
    uint diff_f32_bits,
    BackboneFp16InvStdState inv_state,
    uint weight_f16,
    bool has_bias,
    uint bias_f16
) {
    uint diff_mag = diff_f32_bits & 0x7FFFFFFFu;
    uint weight_mag = weight_f16 & 0x7FFFu;
    uint bias_mag = has_bias ? (bias_f16 & 0x7FFFu) : 0u;
    if (inv_state.nonfin != 0u || diff_mag >= 0x7F800000u || weight_mag >= 0x7C00u || bias_mag >= 0x7C00u) {
        uint lhs_bits = (diff_mag >= 0x7F800000u || inv_state.nonfin != 0u)
            ? ieee_nonfin_mul_bits_int(diff_f32_bits, inv_state.raw_bits)
            : ((diff_mag == 0u || inv_state.sig24 == 0u)
                ? ((diff_f32_bits ^ inv_state.raw_bits) & 0x80000000u)
                : (((diff_f32_bits ^ inv_state.raw_bits) & 0x80000000u) | 0x3F800000u));
        uint res_bits = ((lhs_bits & 0x7FFFFFFFu) >= 0x7F800000u || weight_mag >= 0x7C00u)
            ? ieee_nonfin_mul_bits_int(lhs_bits, f16_to_f32_bits_int(weight_f16))
            : ((weight_mag == 0u || (lhs_bits & 0x7FFFFFFFu) == 0u)
                ? ((lhs_bits ^ (weight_f16 << 16u)) & 0x80000000u)
                : (((lhs_bits ^ (weight_f16 << 16u)) & 0x80000000u) | 0x3F800000u));
        if (has_bias) {
            res_bits = ieee_nonfin_add_bits_int(res_bits, f16_to_f32_bits_int(bias_f16));
        }
        return f32_bits_to_f16_rne_int(res_bits);
    }

    uint prod_sign16 = (((diff_f32_bits >> 16u) ^ inv_state.sign16 ^ weight_f16) & 0x8000u);
    if (diff_mag == 0u || inv_state.sig24 == 0u || weight_mag == 0u) {
        if (!has_bias) {
            return prod_sign16;
        }
        if (bias_mag == 0u) {
            return prod_sign16 & (bias_f16 & 0x8000u);
        }
        return bias_f16;
    }

    uint diff_exp_raw = diff_mag >> 23u;
    int diff_exp_eff = int((diff_exp_raw == 0u) ? 1u : diff_exp_raw);
    uint diff_sig24 = (diff_exp_raw == 0u) ? (diff_mag & 0x7FFFFFu) : (0x800000u | (diff_mag & 0x7FFFFFu));
    uint weight_exp_raw = weight_mag >> 10u;
    int weight_exp_eff = int((weight_exp_raw == 0u) ? 1u : weight_exp_raw);
    uint weight_sig11 = (weight_exp_raw == 0u) ? (weight_mag & 0x3FFu) : (0x400u | (weight_mag & 0x3FFu));

    // Exact 59-bit product: diff_sig24 (<2^24) * inv_sig24 (<2^24) * weight_sig11 (<2^11) < 2^59 < 2^62.
    uint64_t prod59 = (uint64_t(diff_sig24) * uint64_t(inv_state.sig24)) * uint64_t(weight_sig11);
    int prod_exp2 = (diff_exp_eff + inv_state.exp_eff + weight_exp_eff) - 325;

    uint out_sign16 = prod_sign16;
    uint64_t out_mag = prod59;
    int out_exp2 = prod_exp2;
    if (has_bias && bias_mag != 0u) {
        uint bias_exp_raw = bias_mag >> 10u;
        int bias_exp_eff = int((bias_exp_raw == 0u) ? 1u : bias_exp_raw);
        uint bias_sig11 = (bias_exp_raw == 0u) ? (bias_mag & 0x3FFu) : (0x400u | (bias_mag & 0x3FFu));
        int64_t signed_prod = (prod_sign16 != 0u) ? -int64_t(prod59) : int64_t(prod59);
        int64_t signed_bias = ((bias_f16 & 0x8000u) != 0u) ? -int64_t(bias_sig11) : int64_t(bias_sig11);
        StickyAccI64 sum_acc = sticky_acc_i64_merge(
            StickyAccI64(signed_prod, prod_exp2),
            StickyAccI64(signed_bias, bias_exp_eff - 25)
        );
        if (sum_acc.acc == int64_t(0)) {
            return 0u;
        }
        bool sum_neg = (sum_acc.acc < int64_t(0));
        out_sign16 = sum_neg ? 0x8000u : 0u;
        out_mag = sum_neg ? uint64_t(-sum_acc.acc) : uint64_t(sum_acc.acc);
        out_exp2 = sum_acc.exp2;
    }
    return rne_u64_exp2_to_ieee_bits(out_sign16, out_mag, out_exp2, 5u, 10u, 15, 30);
}
#else
uint backbone_fp16_apply_layernorm_elem_hoisted(
    uint diff_f32_bits,
    BackboneFp16InvStdState inv_state,
    uint weight_f16,
    bool has_bias,
    uint bias_f16
) {
    uint weight_f32_bits = f16_to_f32_bits_int(weight_f16);
    StickyAccI64 norm_acc;
    uint nonfin_bits;
    uint zero_neg_flag;
    backbone_norm_mul_f32_bits_to_sticky(diff_f32_bits, inv_state.raw_bits, norm_acc, nonfin_bits, zero_neg_flag);
    backbone_norm_scale_sticky_i64(norm_acc, nonfin_bits, zero_neg_flag, weight_f32_bits);
    if (has_bias) {
        merge_f32_bits_addend_into_sticky_i64(
            f16_to_f32_bits_int(bias_f16),
            norm_acc,
            nonfin_bits,
            zero_neg_flag
        );
    }
    return backbone_norm_encode_sticky_i64(norm_acc, nonfin_bits, zero_neg_flag, BITLOCK_GPU_DTYPE_F16);
}
#endif
#endif

#endif
