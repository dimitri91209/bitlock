// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_SPLITK_EPILOGUE_COMMON_GLSL
#define LSI4_GPU_VULKAN_SPLITK_EPILOGUE_COMMON_GLSL

// gpu_vulkan/include/splitk_epilogue_common.glsl — Shared Pure-Integer Sticky Split-K Reduction,
// (sig24_u32, exp2_i16) Post-Scale Decomposition, Non-Finite Arithmetic & Single-Step IEEE-754
// Round-to-Nearest-Even Output Encoding (0 Float Ops, 0 u128 Dependency).
//
// What this module computes:
//   Exact vendor-neutral GLSL mirror of gpu_amd/include/splitk_epilogue_common.hpp:
//     1. decompose_f32_bits_to_post_scale_int: exact IEEE-754 FP32 -> (sig24, exp2, flags, nonfin).
//     2. ieee_nonfin_add_bits_int & ieee_nonfin_mul_bits_int: exact NaN/Inf/-0.0 semantics.
//     3. encode_sticky_i64_or_nonfin_to_dtype_int: single-step pure-integer RNE output cast
//        to BF16, FP16, or FP32 (zero double-rounding).
//     4. finalize_sticky_i64_epilogue_step_int: merges bias and optional accumulate-mode prior
//        value into a post-scaled StickyAccI64 before the single final RNE cast.
//
// Used by:
//   - gpu_vulkan/epilogue/splitk_integer_epilogue.comp
//   - gpu_vulkan/common/{ieee754_chunk_epilogue, fp32_u128_epilogue}.glsl
//
// Calls:
//   - Primitives in gpu_vulkan/include/{common_types, sticky_int64_accumulator,
//     integer_float_bijections}.glsl (strictly zero u128 includes).

#include "common_types.glsl"
#include "sticky_int64_accumulator.glsl"
#include "integer_float_bijections.glsl"

void decompose_f32_bits_to_post_scale_int(
    uint bits,
    out uint sig24_out,
    out int exp2_out,
    out uint flags_out,
    out uint is_nonfin_out
) {
    uint mag = bits & 0x7FFFFFFFu;
    uint neg = (((bits >> 31u) & 1u) != 0u) ? LSI4_POST_SCALE_FLAG_NEGATIVE : 0u;
    is_nonfin_out = (mag >= 0x7F800000u) ? 1u : 0u;
    if (mag == 0u || is_nonfin_out != 0u) {
        sig24_out = 0u;
        exp2_out = 0;
        flags_out = LSI4_POST_SCALE_FLAG_ZERO | neg;
        return;
    }
    uint eraw = mag >> 23u;
    uint frac = mag & 0x007FFFFFu;
    if (eraw == 0u) {
        uint lz = clz32_u32(frac) - 8u;
        sig24_out = frac << lz;
        exp2_out = (-126 - int(lz)) + 1;
    } else {
        sig24_out = 0x00800000u | frac;
        exp2_out = (int(eraw) - 127) + 1;
    }
    flags_out = neg;
}

uint encode_sticky_i64_or_nonfin_to_dtype_int(
    StickyAccI64 acc,
    uint nonfin_f32_bits,
    uint out_dtype
) {
    if (nonfin_f32_bits != 0u) {
        if (out_dtype == LSI4_GPU_DTYPE_F32) {
            return nonfin_f32_bits;
        }
        bool is_nan = (nonfin_f32_bits & 0x7FFFFFFFu) > 0x7F800000u;
        if (out_dtype == LSI4_GPU_DTYPE_F16) {
            return ((nonfin_f32_bits >> 16u) & 0x8000u) | (is_nan ? 0x7E00u : 0x7C00u);
        }
        return ((nonfin_f32_bits >> 16u) & 0xFFFFu) | (is_nan ? 0x0040u : 0u);
    }
    if (lsi4_i64_is_zero(acc.acc)) {
        return 0u;
    }
    bool is_f32 = (out_dtype == LSI4_GPU_DTYPE_F32);
    bool is_f16 = (out_dtype == LSI4_GPU_DTYPE_F16);
    uint e_bits = is_f16 ? 5u : 8u;
    uint p_bits = is_f32 ? 23u : (is_f16 ? 10u : 7u);
    int bias = is_f16 ? 15 : 127;
    int max_ne = is_f16 ? 30 : 254;
    uint sbit = lsi4_i64_is_neg(acc.acc) ? (is_f32 ? 0x80000000u : 0x8000u) : 0u;
    return rne_u64_exp2_to_ieee_bits(sbit, lsi4_u64_abs_i64(acc.acc), acc.exp2, e_bits, p_bits, bias, max_ne);
}

uint ieee_nonfin_add_bits_int(uint a_bits, uint b_bits) {
    uint ma = a_bits & 0x7FFFFFFFu;
    uint mb = b_bits & 0x7FFFFFFFu;
    if (ma > 0x7F800000u) return a_bits | 0x00400000u;
    if (mb > 0x7F800000u) return b_bits | 0x00400000u;
    if (ma == 0x7F800000u && mb == 0x7F800000u && ((a_bits ^ b_bits) >> 31u) != 0u) {
        return 0x7FC00000u;
    }
    return (ma == 0x7F800000u) ? a_bits : b_bits;
}

uint ieee_nonfin_mul_bits_int(uint a_bits, uint b_bits) {
    uint sign = (a_bits ^ b_bits) & 0x80000000u;
    uint ma = a_bits & 0x7FFFFFFFu;
    uint mb = b_bits & 0x7FFFFFFFu;
    if (ma > 0x7F800000u) return a_bits | 0x00400000u;
    if (mb > 0x7F800000u) return b_bits | 0x00400000u;
    return (ma == 0u || mb == 0u) ? 0x7FC00000u : (sign | 0x7F800000u);
}

void merge_f32_bits_addend_into_sticky_i64(
    uint ab,
    inout StickyAccI64 scaled_sum,
    inout uint nonfin_bits,
    inout uint zero_neg
) {
    uint a_mag = ab & 0x7FFFFFFFu;
    if (nonfin_bits != 0u || a_mag >= 0x7F800000u) {
        uint lhs = (nonfin_bits != 0u)
            ? nonfin_bits
            : (lsi4_i64_is_zero(scaled_sum.acc)
                ? (zero_neg << 31u)
                : (lsi4_i64_is_neg(scaled_sum.acc) ? 0xBF800000u : 0x3F800000u));
        nonfin_bits = ieee_nonfin_add_bits_int(lhs, ab);
    } else if (a_mag == 0u) {
        if (lsi4_i64_is_zero(scaled_sum.acc)) {
            zero_neg = zero_neg & (ab >> 31u);
        }
    } else {
        scaled_sum = sticky_acc_i64_merge(scaled_sum, unpack_ieee_f32_bits_to_sticky_i64(ab));
        if (lsi4_i64_is_zero(scaled_sum.acc)) {
            zero_neg = 0u;
        }
    }
}

uint finalize_sticky_i64_with_optional_addends_int(
    StickyAccI64 scaled_sum,
    uint sum_was_zero,
    uint sum_neg_sign,
    uint sum_nonfin_bits,
    uint neg_scale,
    uint is_zero_scale,
    uint nonfin_scale_bits,
    bool has_bias,
    uint bias_f32_bits,
    bool has_acc_prev,
    uint acc_prev_f32_bits,
    uint out_dtype
) {
    uint nonfin_bits = 0u;
    uint zero_neg = 0u;
    if (sum_nonfin_bits != 0u || nonfin_scale_bits != 0u) {
        uint lhs = (sum_nonfin_bits != 0u)
            ? sum_nonfin_bits
            : ((sum_was_zero != 0u) ? (sum_neg_sign << 31u) : ((sum_neg_sign << 31u) | 0x3F800000u));
        uint rhs = (nonfin_scale_bits != 0u)
            ? nonfin_scale_bits
            : ((is_zero_scale != 0u) ? ((neg_scale & 1u) << 31u) : (((neg_scale & 1u) << 31u) | 0x3F800000u));
        nonfin_bits = ieee_nonfin_mul_bits_int(lhs, rhs);
        scaled_sum = sticky_acc_i64_zero();
    } else if (sum_was_zero != 0u || is_zero_scale != 0u) {
        scaled_sum = sticky_acc_i64_zero();
        zero_neg = (sum_neg_sign ^ neg_scale) & 1u;
    }

    uint add_mask = (has_bias ? 1u : 0u) | (has_acc_prev ? 2u : 0u);
    while (add_mask != 0u) {
        uint bit = add_mask & (~add_mask + 1u);
        add_mask ^= bit;
        uint ab = (bit == 1u) ? bias_f32_bits : acc_prev_f32_bits;
        merge_f32_bits_addend_into_sticky_i64(ab, scaled_sum, nonfin_bits, zero_neg);
    }

    if (nonfin_bits == 0u && lsi4_i64_is_zero(scaled_sum.acc)) {
        return (zero_neg != 0u)
            ? ((out_dtype == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u)
            : 0u;
    }
    return encode_sticky_i64_or_nonfin_to_dtype_int(scaled_sum, nonfin_bits, out_dtype);
}

#endif // LSI4_GPU_VULKAN_SPLITK_EPILOGUE_COMMON_GLSL
