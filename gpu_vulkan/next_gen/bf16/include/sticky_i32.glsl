// SPDX-License-Identifier: Apache-2.0
// Standalone 32-bit Sticky Accumulator (`StickyAccI32`, |mag| < 2^29, Core Rule 2 & 14)
// Zero i64 / u128 dependencies. Used strictly within bounded-span cutoffs
// (ACCUMULATOR_WIDTH_REFERENCE.md §3.1: row_fits_sticky_i32 == 1, non-Split-K, OLMoE top_k <= 8).
#ifndef NEXTGEN_STICKY_I32_GLSL
#define NEXTGEN_STICKY_I32_GLSL

const uint STICKY32_FLAG_SIGN    = 1u;
const uint STICKY32_FLAG_NONZERO = 2u;
const uint STICKY32_FLAG_POS_INF = 4u;
const uint STICKY32_FLAG_NEG_INF = 8u;
const uint STICKY32_FLAG_NAN     = 16u;

struct StickyAccI32 {
    uint mag;   // < 2^29 unsigned magnitude, bit 0 = sticky LSB
    int  exp2;  // signed binary exponent
    uint flags; // sign | nonzero | pos_inf | neg_inf | nan
};

StickyAccI32 sticky_i32_zero() {
    StickyAccI32 r;
    r.mag = 0u;
    r.exp2 = 0;
    r.flags = 0u;
    return r;
}

uint u32_shr_sticky(uint v, uint sh) {
    if (sh == 0u) return v;
    if (sh >= 32u) return uint(v != 0u);
    uint dropped = v << (32u - sh);
    return (v >> sh) | uint(dropped != 0u);
}

StickyAccI32 sticky_merge_i32(StickyAccI32 a, StickyAccI32 b) {
    uint nonfin = (a.flags | b.flags) & (STICKY32_FLAG_NAN | STICKY32_FLAG_POS_INF | STICKY32_FLAG_NEG_INF);
    if (nonfin != 0u) {
        StickyAccI32 r;
        r.mag = 0u;
        r.exp2 = 0;
        uint has_nan  = (a.flags | b.flags) & STICKY32_FLAG_NAN;
        uint has_pinf = (a.flags | b.flags) & STICKY32_FLAG_POS_INF;
        uint has_ninf = (a.flags | b.flags) & STICKY32_FLAG_NEG_INF;
        if ((has_nan != 0u) || ((has_pinf != 0u) && (has_ninf != 0u))) {
            r.flags = STICKY32_FLAG_NAN;
        } else {
            r.flags = (has_pinf != 0u) ? STICKY32_FLAG_POS_INF : STICKY32_FLAG_NEG_INF;
        }
        return r;
    }
    if ((a.flags & STICKY32_FLAG_NONZERO) == 0u) return b;
    if ((b.flags & STICKY32_FLAG_NONZERO) == 0u) return a;

    StickyAccI32 hi = (a.exp2 >= b.exp2) ? a : b;
    StickyAccI32 lo = (a.exp2 >= b.exp2) ? b : a;

    int diff = hi.exp2 - lo.exp2;
    int hi_msb = findMSB(hi.mag);
    int headroom = max(0, 28 - hi_msb);
    uint lsh = uint(min(diff, headroom));
    uint rsh = uint(diff - int(lsh));

    uint hi_s = hi.mag << lsh;
    uint lo_s = u32_shr_sticky(lo.mag, rsh);
    int res_exp = hi.exp2 - int(lsh);

    StickyAccI32 res;
    if ((hi.flags & STICKY32_FLAG_SIGN) == (lo.flags & STICKY32_FLAG_SIGN)) {
        res.mag = hi_s + lo_s;
        res.flags = (hi.flags & STICKY32_FLAG_SIGN) | STICKY32_FLAG_NONZERO;
    } else {
        if (hi_s >= lo_s) {
            res.mag = hi_s - lo_s;
            res.flags = hi.flags & STICKY32_FLAG_SIGN;
        } else {
            res.mag = lo_s - hi_s;
            res.flags = lo.flags & STICKY32_FLAG_SIGN;
        }
        if (res.mag == 0u) {
            res.exp2 = 0;
            res.flags = 0u;
            return res;
        }
        res.flags |= STICKY32_FLAG_NONZERO;
    }

    int msb = findMSB(res.mag);
    if (msb >= 29) {
        uint ovf = uint(msb - 28);
        res.mag = u32_shr_sticky(res.mag, ovf);
        res_exp += int(ovf);
    }
    res.exp2 = res_exp;
    return res;
}

StickyAccI32 sticky_i32_from_bf16_bits(uint b16) {
    StickyAccI32 r;
    uint sign = (b16 >> 15u) & 1u;
    uint exp_f = (b16 >> 7u) & 0xFFu;
    uint man_f = b16 & 0x7Fu;
    if (exp_f == 0xFFu) {
        r.mag = 0u;
        r.exp2 = 0;
        r.flags = (man_f != 0u) ? STICKY32_FLAG_NAN
                : ((sign != 0u) ? STICKY32_FLAG_NEG_INF : STICKY32_FLAG_POS_INF);
        return r;
    }
    if (exp_f == 0u) {
        if (man_f == 0u) return sticky_i32_zero();
        r.mag = man_f;
        r.exp2 = -133;
        r.flags = sign | STICKY32_FLAG_NONZERO;
        return r;
    }
    r.mag = 0x80u | man_f;
    r.exp2 = int(exp_f) - 134;
    r.flags = sign | STICKY32_FLAG_NONZERO;
    return r;
}

StickyAccI32 sticky_i32_from_bf16_product(uint a16, uint b16) {
    uint sa = (a16 >> 15u) & 1u;
    uint ea = (a16 >> 7u) & 0xFFu;
    uint ma = a16 & 0x7Fu;
    uint sb = (b16 >> 15u) & 1u;
    uint eb = (b16 >> 7u) & 0xFFu;
    uint mb = b16 & 0x7Fu;
    uint ps = sa ^ sb;

    bool a_nan = (ea == 0xFFu && ma != 0u);
    bool b_nan = (eb == 0xFFu && mb != 0u);
    bool a_inf = (ea == 0xFFu && ma == 0u);
    bool b_inf = (eb == 0xFFu && mb == 0u);
    bool a_zero = (ea == 0u && ma == 0u);
    bool b_zero = (eb == 0u && mb == 0u);

    StickyAccI32 r;
    if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) {
        r.mag = 0u; r.exp2 = 0; r.flags = STICKY32_FLAG_NAN;
        return r;
    }
    if (a_inf || b_inf) {
        r.mag = 0u; r.exp2 = 0;
        r.flags = (ps != 0u) ? STICKY32_FLAG_NEG_INF : STICKY32_FLAG_POS_INF;
        return r;
    }
    if (a_zero || b_zero) return sticky_i32_zero();

    uint sig_a = (ea == 0u) ? ma : (0x80u | ma);
    int  exp_a = (ea == 0u) ? -133 : (int(ea) - 134);
    uint sig_b = (eb == 0u) ? mb : (0x80u | mb);
    int  exp_b = (eb == 0u) ? -133 : (int(eb) - 134);

    r.mag = sig_a * sig_b; // <= 255 * 255 = 65025 << 2^29
    r.exp2 = exp_a + exp_b;
    r.flags = ps | STICKY32_FLAG_NONZERO;
    return r;
}

// Single final IEEE-754 RNE cast from StickyAccI32 to BF16 (u16 in low 16 bits, 0 FTZ)
uint sticky_i32_to_bf16_rne(StickyAccI32 a) {
    if ((a.flags & STICKY32_FLAG_NAN) != 0u) return 0x7FC0u;
    if ((a.flags & STICKY32_FLAG_POS_INF) != 0u) return 0x7F80u;
    if ((a.flags & STICKY32_FLAG_NEG_INF) != 0u) return 0xFF80u;
    if ((a.flags & STICKY32_FLAG_NONZERO) == 0u) return 0u;

    uint sign = (a.flags & STICKY32_FLAG_SIGN) << 15u;
    int msb = findMSB(a.mag);
    int biased_exp = a.exp2 + msb + 127;
    if (biased_exp >= 255) return sign | 0x7F80u;

    int target_shift = msb - 7;
    if (biased_exp <= 0) {
        target_shift += (1 - biased_exp);
        biased_exp = 0;
    }

    uint sig;
    uint guard = 0u;
    uint sticky = 0u;
    if (target_shift > 0) {
        uint sh = uint(target_shift);
        if (sh >= 32u) {
            sig = 0u;
            guard = (sh == 32u) ? (a.mag >> 31u) : 0u;
            sticky = uint(a.mag != 0u);
        } else {
            sig = a.mag >> sh;
            uint g_bit = sh - 1u;
            guard = (a.mag >> g_bit) & 1u;
            sticky = (g_bit == 0u) ? 0u : uint((a.mag << (32u - g_bit)) != 0u);
        }
    } else {
        sig = a.mag << uint(-target_shift);
    }

    uint round_up = guard & (sticky | (sig & 1u));
    sig += round_up;
    if (biased_exp == 0) {
        if (sig >= 0x80u) {
            biased_exp = 1;
            sig &= 0x7Fu;
        }
    } else {
        if (sig >= 0x100u) {
            sig >>= 1u;
            biased_exp += 1;
            if (biased_exp >= 255) return sign | 0x7F80u;
        }
        sig &= 0x7Fu;
    }
    return sign | (uint(biased_exp) << 7u) | sig;
}

#endif // NEXTGEN_STICKY_I32_GLSL
