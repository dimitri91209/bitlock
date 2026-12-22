// SPDX-License-Identifier: Apache-2.0
// Pure-Integer Dual-BFP16 Exact BF16xBF16 Helpers (`bf16_dual_bfp16_exact.glsl`)
//   - 0 OpTypeFloat, 0 OpUDiv, 0 Int64 (Core Rule 1, 2, 14)
//   - Centered radix-128 SINT8x4 slicing for 6-octave hot window + exact StickyAccI64 tail fallback
//   - Certified exact for ALL 65,536 x 65,536 BF16 pairs (normals, subnormals, +-0, +-Inf, NaN)
#ifndef NEXTGEN_BF16_DUAL_BFP16_EXACT_GLSL
#define NEXTGEN_BF16_DUAL_BFP16_EXACT_GLSL

#include "sticky_i64_uvec2.glsl"
#include "centered_radix128.glsl"

// Exact BF16 x BF16 -> StickyAccI64 product (handles normals, subnormals, +-0, +-Inf, NaN)
StickyAccI64 bf16_exact_prod_sticky64(uint w16, uint x16) {
    StickyAccI64 wa = sticky_i64_from_bf16_bits(w16);
    StickyAccI64 xa = sticky_i64_from_bf16_bits(x16);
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
            // IEEE-754: 0 * Inf = NaN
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
    pr.mag   = uvec2(wa.mag.x * xa.mag.x, 0u);
    pr.exp2  = wa.exp2 + xa.exp2;
    pr.flags = ((wa.flags ^ xa.flags) & STICKY64_FLAG_SIGN) | STICKY64_FLAG_NONZERO;
    return pr;
}

// Finite normal BF16 biased exponent in [1..254], or 0 for +-0 / subnormal / Inf / NaN
uint bf16_finite_normal_exp(uint b16) {
    uint e = (b16 >> 7u) & 0xFFu;
    return (e != 0u && e != 0xFFu) ? e : 0u;
}

uint bf16_pair_max_exp(uint packed2) {
    return max(bf16_finite_normal_exp(packed2 & 0xFFFFu), bf16_finite_normal_exp(packed2 >> 16u));
}

// Slice 4 BF16 lanes (packed in p0, p1) relative to anchor `e_top` into centered radix-128 SINT8x4 (hi4, lo4)
// Sets bit j of `tail4` iff lane j is non-zero subnormal, Inf/NaN, or outside [e_top-5, e_top].
void bf16_slice4_centered_radix128(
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
        uint b16    = (((j < 2u) ? p0 : p1) >> ((j & 1u) << 4u)) & 0xFFFFu;
        uint exp_f  = (b16 >> 7u) & 0xFFu;
        uint mant_f = b16 & 0x7Fu;
        if (exp_f == 0u && mant_f == 0u) {
            continue;
        }
        if (exp_f == 0xFFu || exp_f == 0u || (e_top - exp_f) > 5u) {
            tail4 |= (1u << j);
            continue;
        }
        uint upsh = 5u - (e_top - exp_f);
        int  mag  = int((0x80u | mant_f) << upsh);
        int  sm   = -int((b16 >> 15u) & 1u);
        int  z    = (mag ^ sm) - sm;
        int  lh, ll, ls;
        centered_radix128_split(z, lh, ll, ls);
        uint sh = j << 3u;
        hi4 |= (uint(lh) & 0xFFu) << sh;
        lo4 |= (uint(ll) & 0xFFu) << sh;
    }
}

// Branchless fast signed-magnitude radix-128 slice for 4-pass OpSDot (0 branches, lh in [-63..63], ll in [-127..127])
void bf16_slice4_signed_mag_r128(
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
        uint b16    = (((j < 2u) ? p0 : p1) >> ((j & 1u) << 4u)) & 0xFFFFu;
        uint exp_f  = (b16 >> 7u) & 0xFFu;
        uint mant_f = b16 & 0x7Fu;
        bool is_z   = (exp_f == 0u) && (mant_f == 0u);
        uint d_exp  = e_top - exp_f;
        bool is_t   = (!is_z) && (exp_f == 0xFFu || exp_f == 0u || d_exp > 5u);
        bool is_ok  = (!is_z) && (!is_t);
        tail4      |= uint(is_t) << j;
        uint upsh   = is_ok ? (5u - d_exp) : 0u;
        uint mag    = is_ok ? ((0x80u | mant_f) << upsh) : 0u;
        int  sm     = -int((b16 >> 15u) & 1u);
        int  lh     = (int(mag >> 7u) ^ sm) - sm;
        int  ll     = (int(mag & 127u) ^ sm) - sm;
        uint sh     = j << 3u;
        hi4 |= (uint(lh) & 0xFFu) << sh;
        lo4 |= (uint(ll) & 0xFFu) << sh;
    }
}

// Zero out bytes whose bit is set in `mask4` (4-bit mask), returning masked 32-bit word
uint mask_out_tail_bytes4(uint packed4, uint mask4) {
    if (mask4 == 0u) return packed4;
    uint keep4 = (~mask4) & 0xFu;
    uint s = ((keep4 * 0x00204081u) & 0x01010101u);
    return packed4 & ((s << 8u) - s);
}

// Exact merge of tail lanes in a 4-lane BF16 group (w: wp0,wp1; x: xp0,xp1) where bit j of `m4` is 1
StickyAccI64 merge_bf16_tail4(StickyAccI64 acc, uint wp0, uint wp1, uint xp0, uint xp1, uint m4) {
    uint rem = m4;
    [[dont_unroll]] while (rem != 0u) {
        uint j = uint(findLSB(rem));
        rem &= rem - 1u;
        uint w16 = (((j < 2u) ? wp0 : wp1) >> ((j & 1u) << 4u)) & 0xFFFFu;
        uint x16 = (((j < 2u) ? xp0 : xp1) >> ((j & 1u) << 4u)) & 0xFFFFu;
        acc = sticky_merge_i64(acc, bf16_exact_prod_sticky64(w16, x16));
    }
    return acc;
}

#endif // NEXTGEN_BF16_DUAL_BFP16_EXACT_GLSL
