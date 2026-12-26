// SPDX-License-Identifier: Apache-2.0
// Pure-Integer Dual-BFP16 Exact FP16xFP16 Helpers (`fp16_dual_bfp16_exact.glsl`)
//   Used by: gemv_fp16_passthrough.comp, gemm_fp16_passthrough_coop.comp
//   Calls:   sticky_i64_uvec2.glsl, centered_radix128.glsl
//   - 0 OpTypeFloat, 0 OpUDiv, 0 Int64 (Core Rule 1, 2, 14)
//   - Signed-magnitude / centered radix-128 SINT8x4 slicing for 4-octave hot window (exp_delta in [0..3],
//     max mag = 2047 << 3 = 16,376 <= 16,383) + exact StickyAccI64 tail fallback
//   - Exact for ALL 65,536 x 65,536 FP16 pairs (normals, subnormals, +-0, +-Inf, NaN)
#ifndef NEXTGEN_FP16_DUAL_BFP16_EXACT_GLSL
#define NEXTGEN_FP16_DUAL_BFP16_EXACT_GLSL

#include "sticky_i64_uvec2.glsl"
#include "centered_radix128.glsl"

// Exact FP16 x FP16 -> StickyAccI64 product (handles normals, subnormals, +-0, +-Inf, NaN)
StickyAccI64 fp16_exact_prod_sticky64(uint w16, uint x16) {
    StickyAccI64 wa = sticky_i64_from_fp16_bits(w16);
    StickyAccI64 xa = sticky_i64_from_fp16_bits(x16);
    uint w_nf = wa.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF);
    uint x_nf = xa.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF);
    if ((w_nf | x_nf) != 0u) {
        StickyAccI64 r = sticky_i64_zero();
        if (((wa.flags | xa.flags) & STICKY64_FLAG_NAN) != 0u) {
            r.flags = STICKY64_FLAG_NAN;
            return r;
        }
        bool w_is_z = (w_nf == 0u) && ((wa.flags & STICKY64_FLAG_NONZERO) == 0u);
        bool x_is_z = (x_nf == 0u) && ((xa.flags & STICKY64_FLAG_NONZERO) == 0u);
        if (w_is_z || x_is_z) {
            r.flags = STICKY64_FLAG_NAN;
            return r;
        }
        uint s = ((w16 ^ x16) >> 15u) & 1u;
        r.flags = (s != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        return r;
    }
    if (((wa.flags & STICKY64_FLAG_NONZERO) == 0u) || ((xa.flags & STICKY64_FLAG_NONZERO) == 0u)) {
        return sticky_i64_zero();
    }
    StickyAccI64 pr;
    pr.mag   = uvec2(wa.mag.x * xa.mag.x, 0u); // <= 2047 * 2047 = 4,190,209 < 2^22
    pr.exp2  = wa.exp2 + xa.exp2;
    pr.flags = ((wa.flags ^ xa.flags) & STICKY64_FLAG_SIGN) | STICKY64_FLAG_NONZERO;
    return pr;
}

// Finite normal FP16 biased exponent in [1..30], or 0 for +-0 / subnormal / Inf / NaN
uint fp16_finite_normal_exp(uint h16) {
    uint e = (h16 >> 10u) & 0x1Fu;
    return (e != 0u && e != 31u) ? e : 0u;
}

uint fp16_pair_max_exp(uint packed2) {
    return max(fp16_finite_normal_exp(packed2 & 0xFFFFu), fp16_finite_normal_exp(packed2 >> 16u));
}

// Branchless fast signed-magnitude radix-128 slice for 4-octave FP16 window (exp_delta in [0..3],
// |hi|, |lo| <= 127, value = (128*hi + lo) * 2^(e_top - 28)).
void fp16_slice4_signed_mag_r128(
    uint p0,
    uint p1,
    uint e_top,
    out uint hi4,
    out uint lo4,
    out uint tail4
) {
    hi4   = 0u;
    lo4   = 0u;
    tail4 = 0u;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint h16    = (((j < 2u) ? p0 : p1) >> ((j & 1u) << 4u)) & 0xFFFFu;
        uint exp_f  = (h16 >> 10u) & 0x1Fu;
        uint mant_f = h16 & 0x3FFu;
        bool is_z   = (exp_f == 0u) && (mant_f == 0u);
        uint d_exp  = e_top - exp_f;
        bool is_t   = (!is_z) && (exp_f == 31u || exp_f == 0u || d_exp > 3u);
        bool is_ok  = (!is_z) && (!is_t);
        tail4      |= uint(is_t) << j;
        uint upsh   = is_ok ? (3u - d_exp) : 0u;
        uint mag    = is_ok ? ((0x400u | mant_f) << upsh) : 0u;
        int  sm     = -int((h16 >> 15u) & 1u);
        int  lh     = (int(mag >> 7u) ^ sm) - sm;
        int  ll     = (int(mag & 127u) ^ sm) - sm;
        uint sh     = j << 3u;
        hi4 |= (uint(lh) & 0xFFu) << sh;
        lo4 |= (uint(ll) & 0xFFu) << sh;
    }
}

uint fp16_mask_out_tail_bytes4(uint packed4, uint mask4) {
    if (mask4 == 0u) return packed4;
    uint keep4 = (~mask4) & 0xFu;
    uint s = ((keep4 * 0x00204081u) & 0x01010101u);
    return packed4 & ((s << 8u) - s);
}

// Exact merge of tail lanes in a 4-lane FP16 group where bit j of `m4` is 1
StickyAccI64 merge_fp16_tail4(StickyAccI64 acc, uint wp0, uint wp1, uint xp0, uint xp1, uint m4) {
    uint rem = m4;
    [[dont_unroll]] while (rem != 0u) {
        uint j = uint(findLSB(rem));
        rem &= rem - 1u;
        uint w16 = (((j < 2u) ? wp0 : wp1) >> ((j & 1u) << 4u)) & 0xFFFFu;
        uint x16 = (((j < 2u) ? xp0 : xp1) >> ((j & 1u) << 4u)) & 0xFFFFu;
        acc = sticky_merge_i64(acc, fp16_exact_prod_sticky64(w16, x16));
    }
    return acc;
}

#endif // NEXTGEN_FP16_DUAL_BFP16_EXACT_GLSL
