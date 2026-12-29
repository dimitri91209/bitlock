// SPDX-License-Identifier: Apache-2.0
// Canonical Pure-Integer FP16 Fixed128 + Optional FP32 Bias Single-Step RNE Finalizer
//   - Used by: gemm_fp16_passthrough_coop.comp, gemv_fp16_passthrough_core13.comp,
//              epilogue_fp16_fixed128_splitk_rne_core13.comp,
//              moe_fp16_gemm_3d_passthrough_core13.comp
//   - Calls:   fp16_fixed128.glsl, sticky_i64_uvec2.glsl
//   - Exactness: `bias_sig` is a signed 24-bit integer (`|bias_sig| < 2^24`), so adding
//     `bias_sig * 2^bias_exp2` into the signed 128-bit Fixed128 accumulator (base `2^-48`,
//     127 value bits `0..126`) is overflow-free iff `bias_exp2 + 48 + 24 <= 125` (`bias_exp2 <= 53`).
//     Biases below `2^-48` fold via exact sticky sign/nonzero flags; biases with `bias_exp2 > 53`
//     (`|bias| >= 2^77`) merge into `StickyAccI64` before the single final IEEE-754 RNE cast.
#ifndef NEXTGEN_FP16_FIXED128_F32_BIAS_GLSL
#define NEXTGEN_FP16_FIXED128_F32_BIAS_GLSL

const int FP16_FIXED128_MAX_DIRECT_F32_BIAS_EXP2 = 53;

uint fp16_fixed128_finalize_with_fp32_bias(
    uvec4 accumulator,
    uint nonfinite_flags,
    uint bias_fp32_bits
) {
    uint bias_sign     = bias_fp32_bits >> 31u;
    uint bias_exp_raw  = (bias_fp32_bits >> 23u) & 0xFFu;
    uint bias_mantissa = bias_fp32_bits & 0x7FFFFFu;
    uint extra_sticky_sign    = 0u;
    uint extra_sticky_nonzero = 0u;

    if (bias_exp_raw == 0xFFu) {
        nonfinite_flags |= (bias_mantissa != 0u)
            ? FP16_F128_NF_NAN
            : ((bias_sign != 0u) ? FP16_F128_NF_NINF : FP16_F128_NF_PINF);
    } else if (bias_exp_raw != 0u || bias_mantissa != 0u) {
        int bias_exp2 = (bias_exp_raw == 0u) ? -149 : (int(bias_exp_raw) - 150);
        int bias_sig  = int((bias_exp_raw == 0u) ? bias_mantissa : (0x800000u | bias_mantissa));
        if (bias_sign != 0u) {
            bias_sig = -bias_sig;
        }
        if (bias_exp2 >= FP16_F128_BASE_EXP2 && bias_exp2 <= FP16_FIXED128_MAX_DIRECT_F32_BIAS_EXP2) {
            fp16_f128_add_i32_exp(accumulator, bias_sig, bias_exp2);
        } else if (bias_exp2 < FP16_F128_BASE_EXP2) {
            if (nonfinite_flags == 0u && (accumulator.x | accumulator.y | accumulator.z | accumulator.w) == 0u) {
                return bias_fp32_bits;
            }
            extra_sticky_sign    = bias_sign;
            extra_sticky_nonzero = 1u;
        } else {
            uint sum_is_neg = accumulator.w >> 31u;
            uvec4 magnitude = (sum_is_neg != 0u) ? fp16_f128_neg(accumulator) : accumulator;
            StickyAccI64 sum_sticky = sticky_i64_zero();
            if (nonfinite_flags != 0u) {
                sum_sticky.flags = ((nonfinite_flags & FP16_F128_NF_NAN) != 0u || ((nonfinite_flags & 3u) == 3u))
                    ? STICKY64_FLAG_NAN
                    : (((nonfinite_flags & FP16_F128_NF_PINF) != 0u) ? STICKY64_FLAG_POS_INF : STICKY64_FLAG_NEG_INF);
            } else if ((magnitude.x | magnitude.y | magnitude.z | magnitude.w) != 0u) {
                StickyAccI64 high_sticky = sticky_i64_zero();
                if ((magnitude.z | magnitude.w) != 0u) {
                    uint high_shift = (magnitude.w >= 0x40000000u) ? 2u : 0u;
                    high_sticky.mag   = u64_shr_sticky(uvec2(magnitude.z, magnitude.w), high_shift);
                    high_sticky.exp2  = FP16_F128_BASE_EXP2 + 64 + int(high_shift);
                    high_sticky.flags = STICKY64_FLAG_NONZERO;
                }
                StickyAccI64 low_sticky = sticky_i64_zero();
                if ((magnitude.x | magnitude.y) != 0u) {
                    uint low_shift = (magnitude.y >= 0x40000000u) ? 2u : 0u;
                    low_sticky.mag   = u64_shr_sticky(uvec2(magnitude.x, magnitude.y), low_shift);
                    low_sticky.exp2  = FP16_F128_BASE_EXP2 + int(low_shift);
                    low_sticky.flags = STICKY64_FLAG_NONZERO;
                }
                sum_sticky = sticky_merge_i64(high_sticky, low_sticky);
                if (sum_is_neg != 0u) {
                    sum_sticky.flags ^= STICKY64_FLAG_SIGN;
                }
            }
            return sticky_i64_to_fp32_rne(sticky_merge_i64(sum_sticky, sticky_i64_from_fp32_bits(bias_fp32_bits)));
        }
    }
    return fp16_f128_to_rne(accumulator, nonfinite_flags, true, extra_sticky_sign, extra_sticky_nonzero);
}

#endif // NEXTGEN_FP16_FIXED128_F32_BIAS_GLSL
