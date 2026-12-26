// SPDX-License-Identifier: Apache-2.0
// Shared Pure-Integer Verbatim Signed INT8 Passthrough Helpers (`int8_passthrough_common.glsl`)
//   Used by: gpu_vulkan/next_gen/int8/gemv/gemv_int8_passthrough.comp,
//            gpu_vulkan/next_gen/int8/gemm/gemm_int8_passthrough_coop.comp,
//            gpu_vulkan/next_gen/int8/moe/moe_gemm_3d_int8_passthrough.comp
//   Calls:   sticky_i64_uvec2.glsl (0 u128, 0 Int64, 0 OpTypeFloat)
//   Core Rules 2, 4, 14: Single canonical definition shared across INT8 passthrough shaders.
#ifndef NEXTGEN_INT8_PASSTHROUGH_COMMON_GLSL
#define NEXTGEN_INT8_PASSTHROUGH_COMMON_GLSL

#include "sticky_i64_uvec2.glsl"

// Merge one exact signed INT8 weight (-128..127) times one raw BF16 activation into a 62-bit
// StickyAccI64 accumulator with full IEEE-754 non-finite handling (0 * Inf -> NaN, +Inf + -Inf -> NaN).
// Max finite product magnitude: 128 * 255 = 32,640 << 2^31 (always exact in signed 32-bit int).
void merge_exact_i8_bf16_sticky_i64(inout StickyAccI64 acc, int w_s8, uint bf16_u16) {
    uint exp_b  = (bf16_u16 >> 7u) & 0xFFu;
    uint mant_b = bf16_u16 & 0x7Fu;
    uint sign_b = (bf16_u16 >> 15u) & 1u;
    if (exp_b == 0xFFu) {
        if (mant_b != 0u || w_s8 == 0) {
            acc.flags |= STICKY64_FLAG_NAN;
        } else {
            uint prod_sign = sign_b ^ uint(w_s8 < 0);
            uint inf_flag  = (prod_sign != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
            uint opp_flag  = (prod_sign != 0u) ? STICKY64_FLAG_POS_INF : STICKY64_FLAG_NEG_INF;
            if ((acc.flags & opp_flag) != 0u) acc.flags |= STICKY64_FLAG_NAN;
            else acc.flags |= inf_flag;
        }
        return;
    }
    if (w_s8 == 0 || (exp_b | mant_b) == 0u) return;
    int  x_exp = (exp_b == 0u) ? -133 : (int(exp_b) - 134);
    uint x_sig = (exp_b == 0u) ? mant_b : (0x80u | mant_b);
    int  prod  = w_s8 * int(x_sig);
    if (sign_b != 0u) prod = -prod;
    acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(prod), x_exp));
}

#endif // NEXTGEN_INT8_PASSTHROUGH_COMMON_GLSL
