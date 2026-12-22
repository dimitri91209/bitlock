// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Step Pure-Integer BF16 Round-to-Nearest-Even (RNE) Encoder
// (`gpu_vulkan/backbone/bf16_rne_common.glsl`).
//
// What this header computes:
//   Encodes an exact unsigned 32-bit dyadic integer `(-1)^(sign_bit_u16 >> 15) * magnitude_u32 * 2^exponent_base2`
//   directly to IEEE-754 BF16 bits with single-step Round-to-Nearest-Even (`0` hardware float ops,
//   `0` double-rounding, `0` cross-width accumulator includes).
//
// Used by: `gpu_vulkan/backbone/norm_ops.comp`, `gpu_vulkan/backbone/rope_and_kv_cache.comp`.
// Calls: Pure 32-bit GLSL integer intrinsics only (`findMSB`).
#ifndef LSI4_VK_BACKBONE_BF16_RNE_COMMON_GLSL
#define LSI4_VK_BACKBONE_BF16_RNE_COMMON_GLSL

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

#endif
