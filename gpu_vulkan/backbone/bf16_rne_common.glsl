// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Step Pure-Integer BF16 Round-to-Nearest-Even (RNE), Exact BF16 Add2,
// and Exact BF16 RMSNorm Element Scaling Helpers (`gpu_vulkan/backbone/bf16_rne_common.glsl`).
//
// What this header computes:
//   1. `backbone_rne_u32_exp2_to_bf16`: Encodes an exact unsigned 32-bit dyadic integer
//      `(-1)^(sign_bit_u16 >> 15) * magnitude_u32 * 2^exponent_base2` directly to IEEE-754 BF16
//      bits with single-step Round-to-Nearest-Even (`0` hardware float ops, `0` double-rounding).
//   2. `backbone_add2_bf16_exact_fast`: Exact 32-bit integer BF16 + BF16 -> BF16 RNE adder
//      (`wave112_backbone_bf16_add2_and_sg_sq_realign_exact`), bit-for-bit identical across all
//      2^32 BF16 pairs (`0` float ops, `0` Int64, `0` StickyAccI32 includes).
//   3. `backbone_bf16_apply_rmsnorm_elem_exact`: Exact two-step BF16 RMSNorm scaling
//      (`cast_mid=true`, `add_one=false`) for every 32-bit `inv_rms_bits` (normal, subnormal,
//      0, Inf, NaN) and every BF16 `(val_bf16, weight_bf16)` using a single RNE call site.
//
// Used by:
//   - `gpu_vulkan/backbone/norm/{norm_common.glsl, backbone_rmsnorm_bf16.comp, backbone_add2_rmsnorm_bf16.comp}`
//   - `gpu_vulkan/backbone/norm_ops.comp`
//   - `gpu_vulkan/backbone/rope/{rope_split_qkv_cache.comp, rope_split_qkv_qknorm_bf16.comp}`
// Calls: Pure 32-bit GLSL integer intrinsics only (`findMSB`).
#ifndef BITLOCK_VK_BACKBONE_BF16_RNE_COMMON_GLSL
#define BITLOCK_VK_BACKBONE_BF16_RNE_COMMON_GLSL

uint backbone_rne_u32_exp2_to_bf16(uint sign_bit_u16, uint magnitude_u32, int exponent_base2) {
    uint magnitude_nonzero = (magnitude_u32 != 0u) ? magnitude_u32 : 1u;
    uint highest_bit_pos = uint(findMSB(magnitude_nonzero));
    int biased_exponent = exponent_base2 + int(highest_bit_pos) + 127;
    int right_shift = (biased_exponent >= 1) ? (int(highest_bit_pos) - 7) : ((1 - 127 - 7) - exponent_base2);
    uint left_shift = (right_shift < 0 && right_shift > -32) ? uint(-right_shift) : 0u;
    uint clamped_shift = (right_shift >= 1 && right_shift <= 31) ? uint(right_shift) : 1u;
    uint quotient_u32 = magnitude_nonzero >> clamped_shift;
    uint remainder_u32 = magnitude_nonzero & ((1u << clamped_shift) - 1u);
    uint half_ulp_u32 = 1u << (clamped_shift - 1u);
    uint rounded_shifted = quotient_u32
        + ((remainder_u32 > half_ulp_u32 || (remainder_u32 == half_ulp_u32 && ((quotient_u32 & 1u) != 0u))) ? 1u : 0u);
    uint rounded_shift32 = (magnitude_nonzero > 0x80000000u) ? 1u : 0u;
    uint rounded_mantissa = (right_shift <= 0)
        ? ((right_shift <= -32) ? 0u : (magnitude_nonzero << left_shift))
        : ((right_shift >= 33) ? 0u : ((right_shift == 32) ? rounded_shift32 : rounded_shifted));
    uint base_exponent_bits = (biased_exponent >= 1 && biased_exponent <= 254) ? (uint(biased_exponent - 1) << 7u) : 0u;
    uint combined_bf16 = (biased_exponent > 254) ? 0x7F80u : (base_exponent_bits + rounded_mantissa);
    uint clamped_bf16 = (combined_bf16 >= 0x7F80u) ? 0x7F80u : combined_bf16;
    return (magnitude_u32 == 0u) ? sign_bit_u16 : (sign_bit_u16 | clamped_bf16);
}

// Exact 32-bit integer BF16 + BF16 -> BF16 RNE adder (`wave112_backbone_bf16_add2_and_sg_sq_realign_exact`).
// Bit-for-bit identical to IEEE-754 RNE BF16 addition across all 2^32 BF16 pairs (0 float ops).
uint backbone_add2_bf16_exact_fast(uint left_bf16, uint right_bf16) {
    uint left_abs_bits = left_bf16 & 0x7FFFu;
    uint right_abs_bits = right_bf16 & 0x7FFFu;
    if (left_abs_bits >= 0x7F80u || right_abs_bits >= 0x7F80u) {
        if (left_abs_bits > 0x7F80u) return left_bf16 | 0x7FC0u;
        if (right_abs_bits > 0x7F80u) return right_bf16 | 0x7FC0u;
        if (left_abs_bits == 0x7F80u && right_abs_bits == 0x7F80u && ((left_bf16 ^ right_bf16) & 0x8000u) != 0u) return 0x7FC0u;
        return (left_abs_bits == 0x7F80u) ? left_bf16 : right_bf16;
    }
    if (left_abs_bits == 0u && right_abs_bits == 0u) return (left_bf16 & right_bf16) & 0x8000u;
    if (left_abs_bits == 0u) return right_bf16;
    if (right_abs_bits == 0u) return left_bf16;
    uint larger_bf16 = (right_abs_bits > left_abs_bits) ? right_bf16 : left_bf16;
    uint smaller_bf16 = (right_abs_bits > left_abs_bits) ? left_bf16 : right_bf16;
    uint larger_abs_bits = larger_bf16 & 0x7FFFu;
    uint smaller_abs_bits = smaller_bf16 & 0x7FFFu;
    uint result_sign_bit = larger_bf16 & 0x8000u;
    bool same_sign = ((left_bf16 ^ right_bf16) & 0x8000u) == 0u;
    uint larger_exp_raw = larger_abs_bits >> 7u;
    uint smaller_exp_raw = smaller_abs_bits >> 7u;
    uint larger_mantissa8 = (larger_exp_raw == 0u) ? (larger_abs_bits & 0x7Fu) : (0x80u | (larger_abs_bits & 0x7Fu));
    uint smaller_mantissa8 = (smaller_exp_raw == 0u) ? (smaller_abs_bits & 0x7Fu) : (0x80u | (smaller_abs_bits & 0x7Fu));
    uint larger_eff_exp = max(larger_exp_raw, 1u);
    uint smaller_eff_exp = max(smaller_exp_raw, 1u);
    uint exp_diff = larger_eff_exp - smaller_eff_exp;
    uint aligned_larger = larger_mantissa8 << 10u;
    uint aligned_smaller = (exp_diff <= 10u) ? (smaller_mantissa8 << (10u - exp_diff)) : 1u;
    uint combined_mantissa = same_sign ? (aligned_larger + aligned_smaller) : (aligned_larger - aligned_smaller);
    if (combined_mantissa == 0u) return 0u;
    return backbone_rne_u32_exp2_to_bf16(result_sign_bit, combined_mantissa, int(larger_eff_exp) - 144);
}

// Exact two-step BF16 RMSNorm element scaling (`cast_mid=true`, `add_one=false`) for EVERY 32-bit
// `inv_rms_bits` (normal, subnormal, +0.0, +Inf, NaN) using ONE `backbone_rne_u32_exp2_to_bf16` call site.
uint backbone_bf16_apply_rmsnorm_elem_exact(
    uint val_bf16,
    uint weight_bf16,
    uint inv_rms_bits
) {
    uint val_abs = val_bf16 & 0x7FFFu;
    uint weight_abs = weight_bf16 & 0x7FFFu;
    uint val_sign = val_bf16 & 0x8000u;
    uint weight_sign = weight_bf16 & 0x8000u;
    uint inv_exp_raw = (inv_rms_bits >> 23u) & 0xFFu;
    uint inv_mag = inv_rms_bits & 0x7FFFFFFFu;
    uint inv_sign = (inv_rms_bits >> 16u) & 0x8000u;
    if (val_abs > 0x7F80u || weight_abs > 0x7F80u || (inv_exp_raw == 0xFFu && (inv_rms_bits & 0x7FFFFFu) != 0u)) {
        return 0x7FC0u;
    }
    uint cur_bf16 = val_bf16;
    if (inv_exp_raw == 0xFFu) {
        cur_bf16 = (val_abs == 0u) ? 0x7FC0u : ((val_sign ^ inv_sign) | 0x7F80u);
    } else if (inv_mag == 0u) {
        cur_bf16 = (val_abs == 0x7F80u) ? 0x7FC0u : (val_sign ^ inv_sign);
    }
    bool skip_step0 = (inv_exp_raw == 0xFFu || inv_mag == 0u);
    uint inv_mant24 = (inv_exp_raw == 0u) ? (inv_rms_bits & 0x7FFFFFu) : (0x800000u | (inv_rms_bits & 0x7FFFFFu));
    int inv_exp2 = ((inv_exp_raw == 0u) ? 1 : int(inv_exp_raw)) - 150;

    [[dont_unroll]]
    for (uint step_idx = skip_step0 ? 1u : 0u; step_idx < 2u; ++step_idx) {
        uint cur_abs = cur_bf16 & 0x7FFFu;
        uint cur_sign = cur_bf16 & 0x8000u;
        uint factor_sign = (step_idx == 0u) ? inv_sign : weight_sign;
        if (cur_abs > 0x7F80u) {
            return 0x7FC0u;
        }
        if (step_idx == 1u && weight_abs == 0x7F80u) {
            return (cur_abs == 0u) ? 0x7FC0u : ((cur_sign ^ weight_sign) | 0x7F80u);
        }
        if (cur_abs == 0x7F80u) {
            cur_bf16 = (step_idx == 1u && weight_abs == 0u) ? 0x7FC0u : ((cur_sign ^ factor_sign) | 0x7F80u);
        } else if (cur_abs == 0u || (step_idx == 1u && weight_abs == 0u)) {
            cur_bf16 = cur_sign ^ factor_sign;
        } else {
            uint cur_exp_raw = cur_abs >> 7u;
            uint cur_mant8 = (cur_exp_raw == 0u) ? (cur_abs & 0x7Fu) : (0x80u | (cur_abs & 0x7Fu));
            int cur_eff_exp = (cur_exp_raw == 0u) ? 1 : int(cur_exp_raw);
            uint factor_mant = inv_mant24;
            int factor_exp = inv_exp2;
            if (step_idx == 1u) {
                uint weight_exp_raw = weight_abs >> 7u;
                factor_mant = (weight_exp_raw == 0u) ? (weight_abs & 0x7Fu) : (0x80u | (weight_abs & 0x7Fu));
                factor_exp = ((weight_exp_raw == 0u) ? 1 : int(weight_exp_raw)) - 134;
            }
            cur_bf16 = backbone_rne_u32_exp2_to_bf16(
                cur_sign ^ factor_sign,
                cur_mant8 * factor_mant,
                (cur_eff_exp - 134) + factor_exp
            );
        }
    }
    return cur_bf16;
}

#endif
