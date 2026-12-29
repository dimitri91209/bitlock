// SPDX-License-Identifier: Apache-2.0
// Pure-Integer 128-bit (4 x u32 = 16 B) Signed Two's-Complement Fixed-Point Accumulator for FP16 x FP16
//   - Base exponent = -48 (covers all finite FP16 x FP16 products [-48..+10] with 22-bit product
//     width -> bits [0..80), leaving 47 sign/carry headroom bits -> unconditionally exact for K <= 2^47).
//   - 0 OpTypeFloat, 0 shaderInt64, 0 cold failover pass needed for pure unscaled FP16 x FP16!
//   - Backed by proofs/BitLock/NextGenExactKulischFallback.lean::fp16_fixed128_unconditional_exact.
//
// Used by: gemm_fp16_passthrough_coop.comp
// Calls:   (standalone, zero cross-header includes)
#ifndef NEXTGEN_FP16_FIXED128_GLSL
#define NEXTGEN_FP16_FIXED128_GLSL

const int  FP16_F128_BASE_EXP2 = -48;
const uint FP16_F128_NF_PINF   = 1u;
const uint FP16_F128_NF_NINF   = 2u;
const uint FP16_F128_NF_NAN    = 4u;

uvec4 fp16_f128_add(uvec4 a, uvec4 b) {
    uint c0, c1, c2;
    uint x = uaddCarry(a.x, b.x, c0);
    uint y = uaddCarry(a.y, b.y, c1);
    uint y2 = uaddCarry(y, c0, c0);
    c1 += c0;
    uint z = uaddCarry(a.z, b.z, c2);
    uint z2 = uaddCarry(z, c1, c1);
    c2 += c1;
    uint w = a.w + b.w + c2;
    return uvec4(x, y2, z2, w);
}

uvec4 fp16_f128_neg(uvec4 a) {
    return fp16_f128_add(~a, uvec4(1u, 0u, 0u, 0u));
}

// Add signed 32-bit value * 2^exp2_val exactly into 128-bit accumulator at base exponent -48.
// Note: when exp2_val < -48 (e.g. lowest FP16 row/token anchor where bottom bits of r128 are 0),
// shifting right by (-48 - exp2_val) drops strictly zero bits for exact FP16 x FP16 Karatsuba tiles.
void fp16_f128_add_i32_exp(inout uvec4 acc, int signed_val, int exp2_val) {
    if (signed_val == 0) return;
    int rel = exp2_val - FP16_F128_BASE_EXP2;
    if (rel < 0) {
        int rsh = -rel;
        if (rsh >= 32) return;
        signed_val >>= uint(rsh);
        if (signed_val == 0) return;
        rel = 0;
    }
    if (rel >= 128) return;
    uint wi = uint(rel) >> 5u;
    uint bi = uint(rel) & 31u;
    uint u = uint(signed_val);
    uint sext = uint(signed_val >> 31);
    uint lo = u << bi;
    uint hi = (bi == 0u) ? sext : ((u >> (32u - bi)) | (sext << bi));
    uvec4 term;
    if (wi == 0u) {
        term = uvec4(lo, hi, sext, sext);
    } else if (wi == 1u) {
        term = uvec4(0u, lo, hi, sext);
    } else if (wi == 2u) {
        term = uvec4(0u, 0u, lo, hi);
    } else {
        term = uvec4(0u, 0u, 0u, lo);
    }
    acc = fp16_f128_add(acc, term);
}

// Add exact FP16 x FP16 product (handles normals, subnormals, +-0, +-Inf, NaN) into Fixed128.
void fp16_f128_add_fp16_prod(inout uvec4 acc, inout uint nf, uint w16, uint x16) {
    uint sw = (w16 >> 15u) & 1u;
    uint ew = (w16 >> 10u) & 0x1Fu;
    uint mw = w16 & 0x3FFu;
    uint sx = (x16 >> 15u) & 1u;
    uint ex = (x16 >> 10u) & 0x1Fu;
    uint mx = x16 & 0x3FFu;
    bool w_nan = (ew == 31u) && (mw != 0u);
    bool x_nan = (ex == 31u) && (mx != 0u);
    bool w_inf = (ew == 31u) && (mw == 0u);
    bool x_inf = (ex == 31u) && (mx == 0u);
    bool w_z   = (ew == 0u) && (mw == 0u);
    bool x_z   = (ex == 0u) && (mx == 0u);
    if (w_nan || x_nan || (w_inf && x_z) || (x_inf && w_z)) {
        nf |= FP16_F128_NF_NAN;
        return;
    }
    if (w_inf || x_inf) {
        nf |= ((sw ^ sx) != 0u) ? FP16_F128_NF_NINF : FP16_F128_NF_PINF;
        return;
    }
    if (w_z || x_z) return;
    int sig_w = int((ew == 0u) ? mw : (0x400u | mw));
    int sig_x = int((ex == 0u) ? mx : (0x400u | mx));
    int prod  = sig_w * sig_x; // <= 4,190,209 < 2^22
    if ((sw ^ sx) != 0u) prod = -prod;
    int exp_p = ((ew == 0u) ? -24 : (int(ew) - 25)) + ((ex == 0u) ? -24 : (int(ex) - 25));
    fp16_f128_add_i32_exp(acc, prod, exp_p);
}

// Add exact FP16 bias into Fixed128.
void fp16_f128_add_fp16_bias(inout uvec4 acc, inout uint nf, uint h16) {
    uint s = (h16 >> 15u) & 1u;
    uint e = (h16 >> 10u) & 0x1Fu;
    uint m = h16 & 0x3FFu;
    if (e == 31u) {
        nf |= (m != 0u) ? FP16_F128_NF_NAN : ((s != 0u) ? FP16_F128_NF_NINF : FP16_F128_NF_PINF);
        return;
    }
    if (e == 0u && m == 0u) return;
    int sig = int((e == 0u) ? m : (0x400u | m));
    if (s != 0u) sig = -sig;
    fp16_f128_add_i32_exp(acc, sig, (e == 0u) ? -24 : (int(e) - 25));
}

uint fp16_f128_word_at(uvec4 v, uint idx) {
    return (idx == 0u) ? v.x : ((idx == 1u) ? v.y : ((idx == 2u) ? v.z : v.w));
}

// Single final exact IEEE-754 RNE cast from 128-bit Fixed128 to FP16 or FP32 (0 FTZ).
// extra_sticky: non-zero iff an exact FP32 bias below 2^-48 shares the same sign/adds a sticky bit.
uint fp16_f128_to_rne(uvec4 acc, uint nf, bool is_fp32_out, uint extra_sticky_sgn, uint extra_sticky_nz) {
    if (nf != 0u) {
        bool has_nan  = (nf & FP16_F128_NF_NAN) != 0u;
        bool has_pinf = (nf & FP16_F128_NF_PINF) != 0u;
        bool has_ninf = (nf & FP16_F128_NF_NINF) != 0u;
        if (has_nan || (has_pinf && has_ninf)) {
            return is_fp32_out ? 0x7FC00000u : 0x7E00u;
        }
        uint inf_b = is_fp32_out ? 0x7F800000u : 0x7C00u;
        uint sgn_s = is_fp32_out ? 31u : 15u;
        return (has_pinf ? 0u : (1u << sgn_s)) | inf_b;
    }

    uint is_neg = acc.w >> 31u;
    uvec4 mag = (is_neg != 0u) ? fp16_f128_neg(acc) : acc;
    int msb = -1;
    if (mag.w != 0u)      msb = 96 + findMSB(mag.w);
    else if (mag.z != 0u) msb = 64 + findMSB(mag.z);
    else if (mag.y != 0u) msb = 32 + findMSB(mag.y);
    else if (mag.x != 0u) msb = findMSB(mag.x);
    if (msb < 0) return 0u;

    uint exp_bias = is_fp32_out ? 127u : 15u;
    uint exp_max  = is_fp32_out ? 255u : 31u;
    uint exp_sh   = is_fp32_out ? 23u  : 10u;
    uint mant_msk = (1u << exp_sh) - 1u;
    uint inf_bits = exp_max << exp_sh;
    uint sgn_bits = is_neg << (is_fp32_out ? 31u : 15u);

    int biased = msb + FP16_F128_BASE_EXP2 + int(exp_bias);
    if (biased >= int(exp_max)) return sgn_bits | inf_bits;

    int target_shift = msb - int(exp_sh);
    if (biased <= 0) {
        target_shift += (1 - biased);
        biased = 0;
    }

    uint sig = 0u;
    uint guard_bit = 0u;
    uint sticky_bit = 0u;
    if (target_shift > 0) {
        uint s = uint(target_shift);
        uint sw = s >> 5u;
        uint sb = s & 31u;
        if (sw < 4u) {
            uint w0 = fp16_f128_word_at(mag, sw);
            uint w1 = (sw + 1u < 4u) ? fp16_f128_word_at(mag, sw + 1u) : 0u;
            sig = (sb == 0u) ? w0 : ((w0 >> sb) | (w1 << (32u - sb)));
        }
        uint gi = s - 1u;
        uint gw = gi >> 5u;
        uint gb = gi & 31u;
        if (gw < 4u) {
            uint gword = fp16_f128_word_at(mag, gw);
            guard_bit = (gword >> gb) & 1u;
            uint low_nz = (gb == 0u) ? 0u : (gword << (32u - gb));
            if (gw > 0u) low_nz |= mag.x;
            if (gw > 1u) low_nz |= mag.y;
            if (gw > 2u) low_nz |= mag.z;
            sticky_bit = uint(low_nz != 0u);
        } else {
            sticky_bit = 1u;
        }
    } else {
        sig = mag.x << uint(-target_shift);
    }

    if (extra_sticky_nz != 0u) {
        if (extra_sticky_sgn == is_neg) {
            sticky_bit = 1u;
        } else if (target_shift > 0 && sticky_bit == 0u) {
            // Exact midpoint or exact integer minus tiny epsilon (1 ULP/2 - eps -> round down).
            if (guard_bit != 0u) {
                guard_bit = 0u;
                sticky_bit = 1u;
            } else if (sig > 0u) {
                sig -= 1u;
                guard_bit = 1u;
                sticky_bit = 1u;
            }
        }
    }

    uint round_up = guard_bit & (sticky_bit | (sig & 1u));
    sig += round_up;
    uint sub_ovf = mant_msk + 1u;
    if (biased == 0) {
        if (sig >= sub_ovf) {
            biased = 1;
            sig &= mant_msk;
        }
    } else {
        if (sig >= (sub_ovf << 1u)) {
            sig >>= 1u;
            biased += 1;
            if (biased >= int(exp_max)) return sgn_bits | inf_bits;
        }
        sig &= mant_msk;
    }
    return sgn_bits | (uint(biased) << exp_sh) | sig;
}

// Split-K 16 B uvec4 pack/merge using unreachable sentinel `0x7F000000u | nf` in `acc.w`
// (for K < 2^40, finite |sum| < 2^120 so top byte of acc.w is strictly 0x00 or 0xFF).
const uint FP16_F128_SPLITK_NF_TAG = 0x7F000000u;

uvec4 fp16_f128_pack_splitk(uvec4 acc, uint nf) {
    return (nf != 0u) ? uvec4(0u, 0u, 0u, FP16_F128_SPLITK_NF_TAG | (nf & 7u)) : acc;
}

void fp16_f128_merge_splitk(inout uvec4 acc, inout uint nf, uvec4 part) {
    if ((part.w & 0xFF000000u) == FP16_F128_SPLITK_NF_TAG) {
        nf |= (part.w & 7u);
    } else if ((part.x | part.y | part.z | part.w) != 0u) {
        acc = fp16_f128_add(acc, part);
    }
}

#endif // NEXTGEN_FP16_FIXED128_GLSL
