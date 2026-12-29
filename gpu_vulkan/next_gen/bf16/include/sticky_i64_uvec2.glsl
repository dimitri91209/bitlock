// SPDX-License-Identifier: Apache-2.0
// Standalone 64-bit Core Vulkan 1.3 (`uvec2`, 0 shaderInt64) Sticky Accumulator (`StickyAccI64`)
// Zero u128 / i32-header dependencies (Core Rule 2 & 14).
// Supports exact cross-tile K-merges, Split-K 16 B uvec4 partials, BF16 bias/CSR merges,
// and single final IEEE-754 RNE cast to BF16 or FP32 (0 flush-to-zero).
#ifndef NEXTGEN_STICKY_I64_UVEC2_GLSL
#define NEXTGEN_STICKY_I64_UVEC2_GLSL

const uint STICKY64_FLAG_SIGN         = 1u;
const uint STICKY64_FLAG_NONZERO      = 2u;
const uint STICKY64_FLAG_POS_INF      = 4u;
const uint STICKY64_FLAG_NEG_INF      = 8u;
const uint STICKY64_FLAG_NAN          = 16u;
const uint STICKY64_FLAG_SIGNED_EXACT = 32u;
const uint STICKY64_FLAG_DIRTY        = 64u;
const uint STICKY64_ERR_EXP_SHIFT     = 7u;
const uint STICKY64_EXP_MASK          = 0x3FFu;
const int  STICKY64_EXP_BIAS          = 512;
const uint STICKY64_FORCE_COLD_FLAGS  = STICKY64_FLAG_DIRTY | (1023u << STICKY64_ERR_EXP_SHIFT);

// Biased 10-bit exponent packing in [-511..+510] -> [1..1022]; 0 = empty, 1023 = force-cold sentinel.
// Backed by proofs/BitLock/NextGenExactKulischFallback.lean::encodeExp10_injective_on_model_range.
uint sticky64_encode_exp(int exp2_val) {
    return uint(clamp(exp2_val + STICKY64_EXP_BIAS, 0, 1023));
}

int sticky64_decode_exp(uint enc10) {
    return int(enc10) - STICKY64_EXP_BIAS;
}

uint sticky64_merge_meta(uint flags_a, uint flags_b) {
    return ((flags_a | flags_b) & STICKY64_FLAG_DIRTY)
         | max(flags_a & 0x0001FF80u, flags_b & 0x0001FF80u);
}

uvec2 u64_shr_sticky_track(uvec2 v, uint sh, out bool dropped_nz) {
    if (sh == 0u) {
        dropped_nz = false;
        return v;
    }
    if (sh >= 64u) {
        dropped_nz = ((v.x | v.y) != 0u);
        return uvec2(uint(dropped_nz), 0u);
    }
    uint lo, hi, dropped;
    if (sh >= 32u) {
        uint s = sh - 32u;
        lo = v.y >> s;
        hi = 0u;
        uint hi_dropped = (s == 0u) ? 0u : (v.y << (32u - s));
        dropped = v.x | hi_dropped;
    } else {
        lo = (v.x >> sh) | (v.y << (32u - sh));
        hi = v.y >> sh;
        dropped = v.x << (32u - sh);
    }
    dropped_nz = (dropped != 0u);
    lo |= uint(dropped_nz);
    return uvec2(lo, hi);
}

struct StickyAccI64 {
    uvec2 mag;   // 62-bit unsigned magnitude (< 2^62), bit 0 = sticky LSB
    int   exp2;  // signed binary exponent
    uint  flags; // sign | nonzero | pos_inf | neg_inf | nan
};

StickyAccI64 sticky_i64_zero() {
    StickyAccI64 r;
    r.mag = uvec2(0u, 0u);
    r.exp2 = 0;
    r.flags = 0u;
    return r;
}

uvec2 u64_add(uvec2 a, uvec2 b) {
    uint carry;
    uint lo = uaddCarry(a.x, b.x, carry);
    return uvec2(lo, a.y + b.y + carry);
}

uvec2 u64_sub(uvec2 a, uvec2 b) {
    uint borrow;
    uint lo = usubBorrow(a.x, b.x, borrow);
    return uvec2(lo, a.y - b.y - borrow);
}

bool u64_ge(uvec2 a, uvec2 b) {
    return (a.y > b.y) || ((a.y == b.y) && (a.x >= b.x));
}

uvec2 u64_shr_sticky(uvec2 v, uint sh) {
    if (sh == 0u) return v;
    if (sh >= 64u) return uvec2(uint((v.x | v.y) != 0u), 0u);
    uint lo, hi, dropped;
    if (sh >= 32u) {
        uint s = sh - 32u;
        lo = v.y >> s;
        hi = 0u;
        uint hi_dropped = (s == 0u) ? 0u : (v.y << (32u - s));
        dropped = v.x | hi_dropped;
    } else {
        lo = (v.x >> sh) | (v.y << (32u - sh));
        hi = v.y >> sh;
        dropped = v.x << (32u - sh);
    }
    lo |= uint(dropped != 0u);
    return uvec2(lo, hi);
}

uvec2 u64_shl(uvec2 v, uint sh) {
    if (sh == 0u) return v;
    if (sh >= 64u) return uvec2(0u, 0u);
    if (sh >= 32u) return uvec2(0u, v.x << (sh - 32u));
    return uvec2(v.x << sh, (v.y << sh) | (v.x >> (32u - sh)));
}

int u64_msb(uvec2 v) {
    if (v.y != 0u) return 32 + findMSB(v.y);
    return findMSB(v.x);
}

#ifndef NEXTGEN_S64_UVEC2_HELPERS_DEFINED
#define NEXTGEN_S64_UVEC2_HELPERS_DEFINED
// Convert signed 32-bit integer to two's-complement 64-bit uvec2 (lo, hi)
uvec2 s64_from_i32(int signed_val) {
    return uvec2(uint(signed_val), uint(signed_val >> 31));
}

uvec2 s64_add(uvec2 lhs, uvec2 rhs) {
    uint carry;
    uint low_word = uaddCarry(lhs.x, rhs.x, carry);
    return uvec2(low_word, lhs.y + rhs.y + carry);
}

// Left shift signed 64-bit uvec2 by small constant shift in [1..31]
uvec2 s64_shl_small(uvec2 value, uint shift_bits) {
    return uvec2(value.x << shift_bits, (value.y << shift_bits) | (value.x >> (32u - shift_bits)));
}
#endif // NEXTGEN_S64_UVEC2_HELPERS_DEFINED

// Convert signed two's-complement 64-bit integer (lo, hi) + exp2 into StickyAccI64
StickyAccI64 sticky_i64_from_s64(uvec2 s64, int exp2) {
    StickyAccI64 r;
    if ((s64.x | s64.y) == 0u) {
        return sticky_i64_zero();
    }
    uint neg = s64.y >> 31u;
    uvec2 m = s64;
    if (neg != 0u) {
        uvec2 inv = uvec2(~s64.x, ~s64.y);
        m = u64_add(inv, uvec2(1u, 0u));
    }
    int msb = u64_msb(m);
    uint meta = 0u;
    if (msb >= 62) {
        uint ovf = uint(msb - 61);
        bool drop_ovf = false;
        m = u64_shr_sticky_track(m, ovf, drop_ovf);
        exp2 += int(ovf);
        if (drop_ovf) {
            meta = STICKY64_FLAG_DIRTY
                 | (sticky64_encode_exp(exp2) << STICKY64_ERR_EXP_SHIFT);
        }
    }
    r.mag = m;
    r.exp2 = exp2;
    r.flags = neg | STICKY64_FLAG_NONZERO | meta;
    return r;
}

// Decode raw BF16 bits (low 16 bits of u32) into exact StickyAccI64
StickyAccI64 sticky_i64_from_bf16_bits(uint bf16_u16) {
    StickyAccI64 r;
    r.mag = uvec2(0u, 0u);
    r.exp2 = 0;
    uint sign = (bf16_u16 >> 15u) & 1u;
    uint exp_f = (bf16_u16 >> 7u) & 0xFFu;
    uint mant = bf16_u16 & 0x7Fu;
    if (exp_f == 0xFFu) {
        if (mant != 0u) {
            r.flags = STICKY64_FLAG_NAN;
        } else {
            r.flags = (sign != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        }
        return r;
    }
    if (exp_f == 0u) {
        if (mant == 0u) {
            r.flags = 0u;
            return r;
        }
        r.mag = uvec2(mant, 0u);
        r.exp2 = -133; // 1 - 127 - 7
        r.flags = sign | STICKY64_FLAG_NONZERO;
        return r;
    }
    r.mag = uvec2(0x80u | mant, 0u);
    r.exp2 = int(exp_f) - 134; // exp_f - 127 - 7
    r.flags = sign | STICKY64_FLAG_NONZERO;
    return r;
}

// Decode raw FP16 bits (low 16 bits of u32) into exact StickyAccI64
StickyAccI64 sticky_i64_from_fp16_bits(uint fp16_u16) {
    StickyAccI64 r;
    r.mag = uvec2(0u, 0u);
    r.exp2 = 0;
    uint sign = (fp16_u16 >> 15u) & 1u;
    uint exp_f = (fp16_u16 >> 10u) & 0x1Fu;
    uint mant = fp16_u16 & 0x3FFu;
    if (exp_f == 31u) {
        if (mant != 0u) {
            r.flags = STICKY64_FLAG_NAN;
        } else {
            r.flags = (sign != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        }
        return r;
    }
    if (exp_f == 0u) {
        if (mant == 0u) {
            r.flags = 0u;
            return r;
        }
        r.mag = uvec2(mant, 0u);
        r.exp2 = -24; // 1 - 15 - 10
        r.flags = sign | STICKY64_FLAG_NONZERO;
        return r;
    }
    r.mag = uvec2(0x400u | mant, 0u);
    r.exp2 = int(exp_f) - 25; // exp_f - 15 - 10
    r.flags = sign | STICKY64_FLAG_NONZERO;
    return r;
}

// Decode raw FP32 bits (u32) into exact StickyAccI64
StickyAccI64 sticky_i64_from_fp32_bits(uint fp32_u32) {
    StickyAccI64 r;
    r.mag = uvec2(0u, 0u);
    r.exp2 = 0;
    uint sign = fp32_u32 >> 31u;
    uint exp_f = (fp32_u32 >> 23u) & 0xFFu;
    uint mant = fp32_u32 & 0x7FFFFFu;
    if (exp_f == 0xFFu) {
        if (mant != 0u) {
            r.flags = STICKY64_FLAG_NAN;
        } else {
            r.flags = (sign != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        }
        return r;
    }
    if (exp_f == 0u) {
        if (mant == 0u) {
            r.flags = 0u;
            return r;
        }
        r.mag = uvec2(mant, 0u);
        r.exp2 = -149; // 1 - 127 - 23
        r.flags = sign | STICKY64_FLAG_NONZERO;
        return r;
    }
    r.mag = uvec2(0x800000u | mant, 0u);
    r.exp2 = int(exp_f) - 150; // exp_f - 127 - 23
    r.flags = sign | STICKY64_FLAG_NONZERO;
    return r;
}

// Exact product of two raw BF16 values (handles +/-0, subnormals, +/-Inf, NaN)
StickyAccI64 sticky_i64_from_bf16_product(uint w_u16, uint x_u16) {
    StickyAccI64 r;
    r.mag = uvec2(0u, 0u);
    r.exp2 = 0;
    uint sw = (w_u16 >> 15u) & 1u;
    uint ew = (w_u16 >> 7u) & 0xFFu;
    uint mw = w_u16 & 0x7Fu;
    uint sx = (x_u16 >> 15u) & 1u;
    uint ex = (x_u16 >> 7u) & 0xFFu;
    uint mx = x_u16 & 0x7Fu;
    uint prod_sign = sw ^ sx;

    bool w_nan = (ew == 0xFFu) && (mw != 0u);
    bool x_nan = (ex == 0xFFu) && (mx != 0u);
    bool w_inf = (ew == 0xFFu) && (mw == 0u);
    bool x_inf = (ex == 0xFFu) && (mx == 0u);
    bool w_zero = (ew == 0u) && (mw == 0u);
    bool x_zero = (ex == 0u) && (mx == 0u);

    if (w_nan || x_nan || (w_inf && x_zero) || (x_inf && w_zero)) {
        r.flags = STICKY64_FLAG_NAN;
        return r;
    }
    if (w_inf || x_inf) {
        r.flags = (prod_sign != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        return r;
    }
    if (w_zero || x_zero) {
        r.flags = 0u;
        return r;
    }

    uint sig_w = (ew == 0u) ? mw : (0x80u | mw);
    int  exp_w = (ew == 0u) ? -133 : (int(ew) - 134);
    uint sig_x = (ex == 0u) ? mx : (0x80u | mx);
    int  exp_x = (ex == 0u) ? -133 : (int(ex) - 134);

    r.mag = uvec2(sig_w * sig_x, 0u); // <= 255 * 255 = 65025
    r.exp2 = exp_w + exp_x;
    r.flags = prod_sign | STICKY64_FLAG_NONZERO;
    return r;
}

// Exact product of two raw FP16 values (handles +/-0, subnormals, +/-Inf, NaN).
// Maximum significand product is 2047 * 2047 = 4,190,209 (<< 2^32 and << 2^62).
StickyAccI64 sticky_i64_from_fp16_product(uint weight_u16, uint act_u16) {
    StickyAccI64 result;
    result.mag = uvec2(0u, 0u);
    result.exp2 = 0;
    uint sign_w = (weight_u16 >> 15u) & 1u;
    uint exp_w_field = (weight_u16 >> 10u) & 0x1Fu;
    uint mant_w = weight_u16 & 0x3FFu;
    uint sign_x = (act_u16 >> 15u) & 1u;
    uint exp_x_field = (act_u16 >> 10u) & 0x1Fu;
    uint mant_x = act_u16 & 0x3FFu;
    uint prod_sign = sign_w ^ sign_x;

    bool weight_nan  = (exp_w_field == 31u) && (mant_w != 0u);
    bool act_nan     = (exp_x_field == 31u) && (mant_x != 0u);
    bool weight_inf  = (exp_w_field == 31u) && (mant_w == 0u);
    bool act_inf     = (exp_x_field == 31u) && (mant_x == 0u);
    bool weight_zero = (exp_w_field == 0u)  && (mant_w == 0u);
    bool act_zero    = (exp_x_field == 0u)  && (mant_x == 0u);

    if (weight_nan || act_nan || (weight_inf && act_zero) || (act_inf && weight_zero)) {
        result.flags = STICKY64_FLAG_NAN;
        return result;
    }
    if (weight_inf || act_inf) {
        result.flags = (prod_sign != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        return result;
    }
    if (weight_zero || act_zero) {
        result.flags = 0u;
        return result;
    }

    uint sig_w = (exp_w_field == 0u) ? mant_w : (0x400u | mant_w);
    int  exp_w = (exp_w_field == 0u) ? -24 : (int(exp_w_field) - 25);
    uint sig_x = (exp_x_field == 0u) ? mant_x : (0x400u | mant_x);
    int  exp_x = (exp_x_field == 0u) ? -24 : (int(exp_x_field) - 25);

    result.mag = uvec2(sig_w * sig_x, 0u);
    result.exp2 = exp_w + exp_x;
    result.flags = prod_sign | STICKY64_FLAG_NONZERO;
    return result;
}

StickyAccI64 sticky_merge_i64(StickyAccI64 a, StickyAccI64 b) {
    uint nonfin = (a.flags | b.flags) & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF);
    if (nonfin != 0u) {
        StickyAccI64 r;
        r.mag = uvec2(0u, 0u);
        r.exp2 = 0;
        uint has_nan  = (a.flags | b.flags) & STICKY64_FLAG_NAN;
        uint has_pinf = (a.flags | b.flags) & STICKY64_FLAG_POS_INF;
        uint has_ninf = (a.flags | b.flags) & STICKY64_FLAG_NEG_INF;
        if ((has_nan != 0u) || ((has_pinf != 0u) && (has_ninf != 0u))) {
            r.flags = STICKY64_FLAG_NAN;
        } else {
            r.flags = (has_pinf != 0u) ? STICKY64_FLAG_POS_INF : STICKY64_FLAG_NEG_INF;
        }
        return r;
    }
    if ((a.flags & STICKY64_FLAG_NONZERO) == 0u) {
        b.flags = (b.flags & ~0x0001FFC0u) | sticky64_merge_meta(a.flags, b.flags);
        return b;
    }
    if ((b.flags & STICKY64_FLAG_NONZERO) == 0u) {
        a.flags = (a.flags & ~0x0001FFC0u) | sticky64_merge_meta(a.flags, b.flags);
        return a;
    }

    StickyAccI64 hi = (a.exp2 >= b.exp2) ? a : b;
    StickyAccI64 lo = (a.exp2 >= b.exp2) ? b : a;

    int diff = hi.exp2 - lo.exp2;
    int hi_msb = u64_msb(hi.mag);
    int headroom = max(0, 60 - hi_msb);
    uint lsh = uint(min(diff, headroom));
    uint rsh = uint(diff - int(lsh));

    uvec2 hi_s = u64_shl(hi.mag, lsh);
    bool drop_lo = false;
    uvec2 lo_s = u64_shr_sticky_track(lo.mag, rsh, drop_lo);
    uint meta = sticky64_merge_meta(hi.flags, lo.flags);
    int res_exp = hi.exp2 - int(lsh);

    StickyAccI64 res;
    bool is_zero_res = false;
    if ((hi.flags & STICKY64_FLAG_SIGN) == (lo.flags & STICKY64_FLAG_SIGN)) {
        res.mag = u64_add(hi_s, lo_s);
        res.flags = (hi.flags & STICKY64_FLAG_SIGN) | STICKY64_FLAG_NONZERO;
    } else {
        if (u64_ge(hi_s, lo_s)) {
            res.mag = u64_sub(hi_s, lo_s);
            res.flags = hi.flags & STICKY64_FLAG_SIGN;
        } else {
            res.mag = u64_sub(lo_s, hi_s);
            res.flags = lo.flags & STICKY64_FLAG_SIGN;
        }
        is_zero_res = ((res.mag.x | res.mag.y) == 0u);
        res.flags = is_zero_res ? 0u : (res.flags | STICKY64_FLAG_NONZERO);
    }

    bool drop_ovf = false;
    if (!is_zero_res) {
        int msb = u64_msb(res.mag);
        if (msb >= 62) {
            uint ovf = uint(msb - 61);
            res.mag = u64_shr_sticky_track(res.mag, ovf, drop_ovf);
            res_exp += int(ovf);
        }
    }
    if (drop_lo || drop_ovf) {
        uint err_exp_encoded = sticky64_encode_exp(res_exp) << STICKY64_ERR_EXP_SHIFT;
        res.flags |= STICKY64_FLAG_DIRTY | max(meta & 0x0001FF80u, err_exp_encoded);
    } else {
        res.flags |= meta;
    }
    res.exp2 = is_zero_res ? 0 : res_exp;
    return res;
}

uvec4 sticky_i64_pack_uvec4(StickyAccI64 a) {
    return uvec4(a.mag.x, a.mag.y, uint(a.exp2), a.flags);
}

StickyAccI64 sticky_i64_unpack_uvec4(uvec4 v) {
    StickyAccI64 r;
    r.mag = v.xy;
    r.exp2 = int(v.z);
    r.flags = v.w;
    return r;
}

// Single final IEEE-754 RNE cast from StickyAccI64 to BF16 (low 16 bits) or FP32 (32 bits), 0 FTZ.
uint sticky_i64_to_bf16_or_fp32_rne(StickyAccI64 accumulator, bool is_fp32_output) {
    uint exponent_shift = is_fp32_output ? 23u : 7u;
    uint mantissa_mask  = is_fp32_output ? 0x7FFFFFu : 0x7Fu;
    uint infinity_bits  = is_fp32_output ? 0x7F800000u : 0x7F80u;
    uint sign_shift     = is_fp32_output ? 31u : 15u;
    if ((accumulator.flags & STICKY64_FLAG_NAN) != 0u) return is_fp32_output ? 0x7FC00000u : 0x7FC0u;
    if ((accumulator.flags & STICKY64_FLAG_POS_INF) != 0u) return infinity_bits;
    if ((accumulator.flags & STICKY64_FLAG_NEG_INF) != 0u) return (1u << sign_shift) | infinity_bits;
    if ((accumulator.flags & STICKY64_FLAG_NONZERO) == 0u) return 0u;

    uint sign_bits  = (accumulator.flags & STICKY64_FLAG_SIGN) << sign_shift;
    int  top_bit    = u64_msb(accumulator.mag);
    int  biased_exp = accumulator.exp2 + top_bit + 127;
    if (biased_exp >= 255) return sign_bits | infinity_bits;

    int target_shift = top_bit - int(exponent_shift);
    if (biased_exp <= 0) {
        target_shift += (1 - biased_exp);
        biased_exp = 0;
    }

    uint significand;
    uint guard_bit  = 0u;
    uint sticky_bit = 0u;
    if (target_shift > 0) {
        uint shift_count = uint(target_shift);
        if (shift_count >= 64u) {
            significand = 0u;
            guard_bit   = (shift_count == 64u) ? (accumulator.mag.y >> 31u) : 0u;
            sticky_bit  = uint((accumulator.mag.x | accumulator.mag.y) != 0u);
        } else if (shift_count >= 32u) {
            uint high_shift = shift_count - 32u;
            significand     = accumulator.mag.y >> high_shift;
            uint guard_idx  = shift_count - 1u;
            guard_bit       = (guard_idx >= 32u)
                ? ((accumulator.mag.y >> (guard_idx - 32u)) & 1u)
                : ((accumulator.mag.x >> guard_idx) & 1u);
            if (guard_idx >= 32u) {
                uint rem_high_bits = guard_idx - 32u;
                sticky_bit = uint((accumulator.mag.x | ((rem_high_bits == 0u) ? 0u : (accumulator.mag.y << (32u - rem_high_bits)))) != 0u);
            } else {
                sticky_bit = uint(((guard_idx == 0u) ? 0u : (accumulator.mag.x << (32u - guard_idx))) != 0u);
            }
        } else {
            significand    = (accumulator.mag.x >> shift_count) | (accumulator.mag.y << (32u - shift_count));
            uint guard_idx = shift_count - 1u;
            guard_bit      = (accumulator.mag.x >> guard_idx) & 1u;
            sticky_bit     = (guard_idx == 0u) ? 0u : uint((accumulator.mag.x << (32u - guard_idx)) != 0u);
        }
    } else {
        significand = accumulator.mag.x << uint(-target_shift);
    }

    uint round_up = guard_bit & (sticky_bit | (significand & 1u));
    significand += round_up;
    uint subnormal_overflow = mantissa_mask + 1u;
    if (biased_exp == 0) {
        if (significand >= subnormal_overflow) {
            biased_exp = 1;
            significand &= mantissa_mask;
        }
    } else {
        if (significand >= (subnormal_overflow << 1u)) {
            significand >>= 1u;
            biased_exp += 1;
            if (biased_exp >= 255) return sign_bits | infinity_bits;
        }
        significand &= mantissa_mask;
    }
    return sign_bits | (uint(biased_exp) << exponent_shift) | significand;
}

// Single final IEEE-754 RNE cast from StickyAccI64 to BF16 (low 16 bits, 0 FTZ).
uint sticky_i64_to_bf16_rne(StickyAccI64 accumulator) {
    return sticky_i64_to_bf16_or_fp32_rne(accumulator, false);
}

// Single final IEEE-754 RNE cast from StickyAccI64 to FP32 (32 bits, 0 FTZ).
uint sticky_i64_to_fp32_rne(StickyAccI64 accumulator) {
    return sticky_i64_to_bf16_or_fp32_rne(accumulator, true);
}

// Single final IEEE-754 RNE cast from StickyAccI64 to FP16 (low 16 bits, 0 FTZ).
uint sticky_i64_to_fp16_rne(StickyAccI64 accumulator) {
    if ((accumulator.flags & STICKY64_FLAG_NAN) != 0u) return 0x7E00u;
    if ((accumulator.flags & STICKY64_FLAG_POS_INF) != 0u) return 0x7C00u;
    if ((accumulator.flags & STICKY64_FLAG_NEG_INF) != 0u) return 0xFC00u;
    if ((accumulator.flags & STICKY64_FLAG_NONZERO) == 0u) return 0u;

    uint sign_bits  = (accumulator.flags & STICKY64_FLAG_SIGN) << 15u;
    int  top_bit    = u64_msb(accumulator.mag);
    int  biased_exp = accumulator.exp2 + top_bit + 15;
    if (biased_exp >= 31) return sign_bits | 0x7C00u;

    int target_shift = top_bit - 10;
    if (biased_exp <= 0) {
        target_shift += (1 - biased_exp);
        biased_exp = 0;
    }

    uint significand;
    uint guard_bit  = 0u;
    uint sticky_bit = 0u;
    if (target_shift > 0) {
        uint shift_count = uint(target_shift);
        if (shift_count >= 64u) {
            significand = 0u;
            guard_bit   = (shift_count == 64u) ? (accumulator.mag.y >> 31u) : 0u;
            sticky_bit  = uint((accumulator.mag.x | accumulator.mag.y) != 0u);
        } else if (shift_count >= 32u) {
            uint high_shift = shift_count - 32u;
            significand     = accumulator.mag.y >> high_shift;
            uint guard_idx  = shift_count - 1u;
            guard_bit       = (guard_idx >= 32u)
                ? ((accumulator.mag.y >> (guard_idx - 32u)) & 1u)
                : ((accumulator.mag.x >> guard_idx) & 1u);
            if (guard_idx >= 32u) {
                uint rem_high_bits = guard_idx - 32u;
                sticky_bit = uint((accumulator.mag.x | ((rem_high_bits == 0u) ? 0u : (accumulator.mag.y << (32u - rem_high_bits)))) != 0u);
            } else {
                sticky_bit = uint(((guard_idx == 0u) ? 0u : (accumulator.mag.x << (32u - guard_idx))) != 0u);
            }
        } else {
            significand    = (accumulator.mag.x >> shift_count) | (accumulator.mag.y << (32u - shift_count));
            uint guard_idx = shift_count - 1u;
            guard_bit      = (accumulator.mag.x >> guard_idx) & 1u;
            sticky_bit     = (guard_idx == 0u) ? 0u : uint((accumulator.mag.x << (32u - guard_idx)) != 0u);
        }
    } else {
        significand = accumulator.mag.x << uint(-target_shift);
    }

    uint round_up = guard_bit & (sticky_bit | (significand & 1u));
    significand += round_up;
    if (biased_exp == 0) {
        if (significand >= 0x400u) {
            biased_exp = 1;
            significand &= 0x3FFu;
        }
    } else {
        if (significand >= 0x800u) {
            significand >>= 1u;
            biased_exp += 1;
            if (biased_exp >= 31) return sign_bits | 0x7C00u;
        }
        significand &= 0x3FFu;
    }
    return sign_bits | (uint(biased_exp) << 10u) | significand;
}

// =============================================================================
// Canonical Compact `15+17` Meta32, `uvec3` & `SignedExactI64` Fast-Merge Helpers (Core Rule 2)
//   Used by: gpu_vulkan/next_gen/{bf16,gptq_int4}/** (`uvec3` & GPTQ `acc_meta` packers)
//   Backed by: `uvec3_15_17_pack_roundtrip` and
//              `wave110_shifted_tail_fused_signed_exact_i64_and_staging_exact`
// =============================================================================

uint sticky_i64_pack_meta32(int exp2_val, uint flags_val) {
    return (uint(exp2_val) & 0x7FFFu) | (flags_val << 15u);
}

int sticky_i64_unpack_meta32_exp2(uint packed_meta) {
    return bitfieldExtract(int(packed_meta), 0, 15);
}

uint sticky_i64_unpack_meta32_flags(uint packed_meta) {
    return packed_meta >> 15u;
}

uvec3 sticky_i64_pack_raw_uvec3(uvec2 mag, int exp2_val, uint flags_val) {
    return uvec3(mag.x, mag.y, sticky_i64_pack_meta32(exp2_val, flags_val));
}

uvec3 sticky_i64_pack_uvec3(StickyAccI64 accumulator) {
    return sticky_i64_pack_raw_uvec3(accumulator.mag, accumulator.exp2, accumulator.flags);
}

StickyAccI64 sticky_i64_unpack_uvec3(uvec3 packed_accumulator) {
    return StickyAccI64(
        packed_accumulator.xy,
        sticky_i64_unpack_meta32_exp2(packed_accumulator.z),
        sticky_i64_unpack_meta32_flags(packed_accumulator.z)
    );
}

// Convert either canonical `StickyAccI64` or two's-complement `SignedExactI64` packed `uvec3`
// into a normalized `StickyAccI64`.
StickyAccI64 sticky_i64_unpack_any_uvec3(uvec3 packed_accumulator) {
    uint flags_bits   = sticky_i64_unpack_meta32_flags(packed_accumulator.z);
    int  exponent_val = sticky_i64_unpack_meta32_exp2(packed_accumulator.z);
    if (flags_bits == STICKY64_FLAG_SIGNED_EXACT) {
        if ((packed_accumulator.x | packed_accumulator.y) == 0u) {
            return sticky_i64_zero();
        }
        uint  is_negative = packed_accumulator.y >> 31u;
        uvec2 magnitude   = (is_negative != 0u)
            ? u64_add(uvec2(~packed_accumulator.x, ~packed_accumulator.y), uvec2(1u, 0u))
            : packed_accumulator.xy;
        return StickyAccI64(magnitude, exponent_val, is_negative | STICKY64_FLAG_NONZERO);
    }
    return StickyAccI64(packed_accumulator.xy, exponent_val, flags_bits);
}

// Convert a finite signed 64-bit two's-complement dot (`|signed_value| < 2^48`, zero-safe) into `StickyAccI64`.
StickyAccI64 sticky_i64_from_s64_lt48(uvec2 signed_value, int exponent_val) {
    if ((signed_value.x | signed_value.y) == 0u) {
        return sticky_i64_zero();
    }
    uint  is_negative = signed_value.y >> 31u;
    uvec2 magnitude   = (is_negative != 0u)
        ? u64_add(uvec2(~signed_value.x, ~signed_value.y), uvec2(1u, 0u))
        : signed_value;
    return StickyAccI64(magnitude, exponent_val, is_negative | STICKY64_FLAG_NONZERO);
}

// Branchless fast-path merge of a finite `|signed_value_i64| < 2^48` term into a compact `uvec3`
// `SignedExactI64` accumulator. Returns `true` iff the caller must fall back to full `sticky_merge_i64`.
bool sticky_i64_try_merge_signed_fast(
    uvec3 current_packed,
    uvec2 signed_value_i64,
    int   term_exp2,
    bool  term_active,
    out uvec3 next_packed
) {
    uint  current_flags  = sticky_i64_unpack_meta32_flags(current_packed.z);
    int   current_exp2   = sticky_i64_unpack_meta32_exp2(current_packed.z);
    int   exponent_diff  = current_exp2 - term_exp2;
    uint  abs_exp_diff   = uint(abs(exponent_diff));
    uint  abs_high_word  = current_packed.y ^ uint(int(current_packed.y) >> 31);
    bool  current_empty  = (current_flags == 0u);
    bool  fast_path_ok   = current_empty || ((current_flags == STICKY64_FLAG_SIGNED_EXACT)
                         && ((abs_high_word < 0x00010000u && abs_exp_diff <= 12u)
                          || (abs_high_word < 0x00200000u && abs_exp_diff <= 7u)));
    uint  shift_amount   = abs_exp_diff & 15u;
    bool  current_higher = (exponent_diff >= 0);
    uvec2 higher_value   = current_higher ? current_packed.xy : signed_value_i64;
    uvec2 lower_value    = current_higher ? signed_value_i64  : current_packed.xy;
    uvec2 higher_shifted = uvec2(
        higher_value.x << shift_amount,
        (shift_amount == 0u) ? higher_value.y
                             : ((higher_value.y << shift_amount) | (higher_value.x >> (32u - shift_amount)))
    );
    uvec2 summed_value   = u64_add(higher_shifted, lower_value);
    int   summed_exp2    = current_higher ? term_exp2 : current_exp2;
    uvec2 result_value   = current_empty ? signed_value_i64 : summed_value;
    int   result_exp2    = current_empty ? term_exp2        : summed_exp2;
    uint  result_flags   = ((result_value.x | result_value.y) != 0u) ? STICKY64_FLAG_SIGNED_EXACT : 0u;
    uvec3 merged_packed  = sticky_i64_pack_raw_uvec3(result_value, result_exp2, result_flags);
    next_packed = (term_active && fast_path_ok) ? merged_packed : current_packed;
    return term_active && (!fast_path_ok);
}

// Merge exact product of a decoded normal BF16 weight (`weight_sign`, `weight_exp2`, `weight_mantissa`)
// and raw `activation_bf16` activation (with optional integer `col_shift`) into `StickyAccI64`.
StickyAccI64 sticky_i64_merge_bf16_weight_product(
    StickyAccI64 accumulator,
    uint weight_sign,
    int  weight_exp2,
    uint weight_mantissa,
    uint activation_bf16,
    int  col_shift
) {
    uint activation_exp  = (activation_bf16 >> 7u) & 0xFFu;
    uint activation_mant = activation_bf16 & 0x7Fu;
    if (activation_exp == 0u && activation_mant == 0u) {
        return accumulator;
    }
    StickyAccI64 product_term;
    if (activation_exp == 0xFFu) {
        product_term = sticky_i64_from_bf16_bits(activation_bf16);
        if (weight_sign != 0u && ((product_term.flags & (STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u)) {
            product_term.flags ^= (STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF);
        }
    } else {
        uint activation_sign = (activation_bf16 >> 15u) & 1u;
        uint activation_sig  = (activation_exp == 0u) ? activation_mant : (0x80u | activation_mant);
        int  activation_exp2 = (activation_exp == 0u) ? -133 : (int(activation_exp) - 134);
        product_term.mag     = uvec2((0x80u | weight_mantissa) * activation_sig, 0u);
        product_term.exp2    = (weight_exp2 - 134) + activation_exp2 + col_shift;
        product_term.flags   = (weight_sign ^ activation_sign) | STICKY64_FLAG_NONZERO;
    }
    return sticky_merge_i64(accumulator, product_term);
}

// Compact zero-inline bit-window interval-rounding gate (backed by NextGenExactKulischFallback.lean::
// k_plus_one_double_drop_bound_exp_sound and bit_window_interval_rne_sound).
// Returns true iff a DIRTY row cannot be certified bit-identical to exact Kulisch from its ULP margin.
bool sticky64_interval_needs_cold(StickyAccI64 acc, uint k_log2_ceil, uint out_dtype) {
    if ((acc.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u) return false;
    if ((acc.flags & STICKY64_FLAG_DIRTY) == 0u) return false;
    if ((acc.flags & STICKY64_FLAG_NONZERO) == 0u) return true;

    uint err_exp_encoded = (acc.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
    if (err_exp_encoded == 0u || err_exp_encoded == 1023u) return true;

    int top_bit   = u64_msb(acc.mag);
    int top_exp   = acc.exp2 + top_bit;
    int mant_bits = (out_dtype == 2u) ? 24 : ((out_dtype == 1u) ? 11 : 8);
    int min_norm  = (out_dtype == 1u) ? -14 : -126;
    if (top_exp <= min_norm || top_exp >= ((out_dtype == 1u) ? 15 : 127)) return true;

    int bound_exp        = sticky64_decode_exp(err_exp_encoded) + int(k_log2_ceil) + 2;
    int half_ulp_bit_pos = top_bit - mant_bits;
    int relative_err_bit = bound_exp - acc.exp2;
    if (half_ulp_bit_pos < 3 || relative_err_bit > half_ulp_bit_pos - 3) return true;

    uint half_ulp_bit_pos_u = uint(half_ulp_bit_pos);
    uint window_low_bit     = uint(max(0, relative_err_bit + 1));
    if (window_low_bit >= half_ulp_bit_pos_u) return true;
    uint window_span = half_ulp_bit_pos_u - window_low_bit;
    uvec2 shifted_mag = (window_low_bit >= 32u)
        ? uvec2(acc.mag.y >> (window_low_bit - 32u), 0u)
        : uvec2(
            (acc.mag.x >> window_low_bit) | ((window_low_bit == 0u) ? 0u : (acc.mag.y << (32u - window_low_bit))),
            acc.mag.y >> window_low_bit
          );
    uvec2 window_mask = (window_span >= 32u)
        ? uvec2(0xFFFFFFFFu, (window_span >= 64u) ? 0xFFFFFFFFu : ((1u << (window_span - 32u)) - 1u))
        : uvec2((1u << window_span) - 1u, 0u);
    uvec2 window_bits = shifted_mag & window_mask;
    uint half_ulp_bit = (half_ulp_bit_pos_u >= 32u)
        ? ((acc.mag.y >> (half_ulp_bit_pos_u - 32u)) & 1u)
        : ((acc.mag.x >> half_ulp_bit_pos_u) & 1u);
    uvec2 midpoint_witness = (half_ulp_bit == 0u) ? (window_bits ^ window_mask) : window_bits;
    return (midpoint_witness.x | midpoint_witness.y) == 0u;
}

#endif // NEXTGEN_STICKY_I64_UVEC2_GLSL
