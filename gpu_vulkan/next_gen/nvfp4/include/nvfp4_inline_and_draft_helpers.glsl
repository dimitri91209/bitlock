// SPDX-License-Identifier: Apache-2.0
// Pure-integer inline BF16 slicing and Draft BFP30->BF16 helpers for
// FormatId::Nvfp4E2M1Delta4Scales (9) (`0 OpTypeFloat`, `0 Int64`, `0 u128`, `0 Div/Mod`).
//
// Used by: gpu_vulkan/next_gen/nvfp4/gemv/gemv_nvfp4_draft_e2m1_delta4_sdot.comp,
//          gpu_vulkan/next_gen/nvfp4/moe/moe_gemv_3d_nvfp4_exact_n1.comp,
//          gpu_vulkan/next_gen/nvfp4/moe/moe_gemv_3d_nvfp4_draft_n1.comp
// Calls:   (self-contained pure integer bit ops)
// Proofs:  proofs/BitLock/NextGenNvfp4E2M1Delta4ScalesSpec.lean
#ifndef NEXTGEN_NVFP4_INLINE_AND_DRAFT_HELPERS_GLSL
#define NEXTGEN_NVFP4_INLINE_AND_DRAFT_HELPERS_GLSL

const int NVFP4_NEG_INF_EXP = -1000000;

// Round-to-nearest-even conversion of a pure 32-bit `draft_bfp30` accumulator
// `(mantissa, exp2_val)` multiplied by an IEEE-754 FP32 global scale scalar into BF16 (u16).
uint nvfp4_draft_bfp30_scaled_to_bf16(int mantissa, int exp2_val, uint scale_f32_bits) {
    if (mantissa == 0) return 0u;
    uint neg = uint(mantissa < 0);
    uint mag = uint(abs(mantissa));

    if (scale_f32_bits != 0x3F800000u) {
        uint scale_sign = scale_f32_bits >> 31u;
        uint scale_exp  = (scale_f32_bits >> 23u) & 0xFFu;
        uint scale_mant = scale_f32_bits & 0x007FFFFFu;
        if (scale_exp == 0xFFu) {
            return (scale_mant != 0u) ? 0x7FC0u : (((neg ^ scale_sign) << 15u) | 0x7F80u);
        }
        if (scale_exp == 0u && scale_mant == 0u) return 0u;
        uint scale_sig24 = (scale_exp == 0u) ? scale_mant : (0x00800000u | scale_mant);
        int  scale_e2    = (scale_exp == 0u) ? -149 : (int(scale_exp) - 150);
        uint prod_hi, prod_lo;
        umulExtended(mag, scale_sig24, prod_hi, prod_lo);
        neg ^= scale_sign;
        if (prod_hi != 0u) {
            int  msb_hi = findMSB(prod_hi);
            uint shift  = uint(msb_hi + 2);
            mag         = (prod_lo >> shift) | (prod_hi << (32u - shift));
            exp2_val   += scale_e2 + int(shift);
        } else {
            mag       = prod_lo;
            exp2_val += scale_e2;
        }
    }
    if (mag == 0u) return 0u;
    int msb        = findMSB(mag);
    int biased_exp = exp2_val + msb + 127;
    if (biased_exp >= 255) return (neg << 15u) | 0x7F80u;
    if (biased_exp <= 0) return neg << 15u;

    uint sig8;
    if (msb > 7) {
        uint sh       = uint(msb - 7);
        uint trunc    = mag >> sh;
        uint rem      = mag & ((1u << sh) - 1u);
        uint half_bit = 1u << (sh - 1u);
        uint inc      = uint((rem > half_bit) || (rem == half_bit && ((trunc & 1u) != 0u)));
        sig8          = trunc + inc;
        if (sig8 >= 256u) {
            sig8 >>= 1u;
            biased_exp += 1;
            if (biased_exp >= 255) return (neg << 15u) | 0x7F80u;
        }
    } else {
        sig8 = mag << uint(7 - msb);
    }
    return (neg << 15u) | (uint(biased_exp) << 7u) | (sig8 & 0x7Fu);
}

// Compute the signed exponent contribution for a finite normal BF16 element, bumping by +1
// when positive `mant7 == 0x7F` so `(mag + 128) >> 8` never overflows signed `int8` (+127).
int nvfp4_bf16_slice_exp(uint raw16) {
    uint exp_field = (raw16 >> 7u) & 0xFFu;
    if (exp_field == 0u || exp_field == 0xFFu) return NVFP4_NEG_INF_EXP;
    int bump = ((((raw16 >> 15u) == 0u) && ((raw16 & 0x7Fu) == 0x7Fu)) ? 1 : 0);
    return int(exp_field) + bump;
}

// Slice one raw BF16 value into a single signed `B0_hi` byte relative to `block_max_exp` (Draft).
int nvfp4_slice_bf16_to_b0_hi_byte(uint raw16, int block_max_exp) {
    uint exp_field = (raw16 >> 7u) & 0xFFu;
    if (exp_field == 0u || exp_field == 0xFFu) return 0;
    int exp_delta = block_max_exp - int(exp_field);
    if (exp_delta < 0 || exp_delta > 7) return 0;
    uint mant = 0x80u | (raw16 & 0x7Fu);
    int  mag  = int(mant << uint(7 - exp_delta));
    int  sm   = -int((raw16 >> 15u) & 1u);
    int  sv   = (mag ^ sm) - sm;
    return (sv + 128) >> 8;
}

// Exact inline BF16 slicing into `(B0_hi, B0_lo, B1_hi, B1_lo, is_b1, is_cold)`.
// Matches `act_preslice_bf16.comp` bit-for-bit across finite normals, subnormals, and Inf/NaN.
void nvfp4_slice_bf16_b0_b1(
    uint raw16, int block_max_exp,
    out uint b0_hi, out uint b0_lo, out uint b1_hi, out uint b1_lo,
    out bool is_b1, out bool is_cold
) {
    b0_hi = 0u; b0_lo = 0u; b1_hi = 0u; b1_lo = 0u; is_b1 = false; is_cold = false;
    uint exp_field = (raw16 >> 7u) & 0xFFu;
    uint mant7     = raw16 & 0x7Fu;
    if (exp_field == 0xFFu) { is_cold = true; return; }
    if (exp_field == 0u) {
        if (mant7 != 0u) is_cold = true;
        return;
    }
    uint sign      = (raw16 >> 15u) & 1u;
    int  exp_delta = block_max_exp - int(exp_field);
    if (exp_delta >= 16 || (exp_delta == 8 && sign == 0u && mant7 == 0x7Fu)) {
        is_cold = true;
        return;
    }
    uint mant8 = 0x80u | mant7;
    int  sm    = -int(sign);
    if (exp_delta < 8) {
        int mag = int(mant8 << uint(7 - exp_delta));
        int sv  = (mag ^ sm) - sm;
        int bh  = (sv + 128) >> 8;
        int bl  = sv - (bh << 8);
        b0_hi = uint(bh) & 0xFFu;
        b0_lo = uint(bl) & 0xFFu;
    } else {
        is_b1 = true;
        int mag = int(mant8 << uint(15 - exp_delta));
        int sv  = (mag ^ sm) - sm;
        int bh  = (sv + 128) >> 8;
        int bl  = sv - (bh << 8);
        b1_hi = uint(bh) & 0xFFu;
        b1_lo = uint(bl) & 0xFFu;
    }
}

#endif // NEXTGEN_NVFP4_INLINE_AND_DRAFT_HELPERS_GLSL
