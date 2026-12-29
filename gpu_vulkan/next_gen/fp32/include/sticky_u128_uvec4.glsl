// SPDX-License-Identifier: Apache-2.0
// Standalone Isolated 128-Bit Core Vulkan 1.3 (`uvec4`, 0 shaderInt64, 0 OpTypeFloat)
// Sticky-LSB Superaccumulator (`StickySuperAccI128`) & Single-Step IEEE-754 FP32 RNE Cast.
//
// Strictly isolated to `gpu_vulkan/next_gen/fp32/` (`Core Rules 2 & 14`; zero cross-width includes,
// zero leaks into BF16/FP16/INT8/FP8/GPTQ/NVFP4 shaders).
// Backed formally by `DirectMatrixCoreAndSuperacc.lean::sticky_lsb_superacc_rne_exact` and
// `VulkanPortableRuntime.lean::vulkan_sticky_i64_and_u128_merge_no_overflow_exact`.
#ifndef NEXTGEN_FP32_STICKY_U128_UVEC4_GLSL
#define NEXTGEN_FP32_STICKY_U128_UVEC4_GLSL

const uint STICKY128_FLAG_SIGN    = 1u;
const uint STICKY128_FLAG_NONZERO = 2u;
const uint STICKY128_FLAG_POS_INF = 4u;
const uint STICKY128_FLAG_NEG_INF = 8u;
const uint STICKY128_FLAG_NAN     = 16u;
const uint STICKY128_FLAG_DIRTY   = 32u;

// 126-bit unsigned sign-magnitude accumulator (`mag < 2^126`, bit 0 = sticky LSB).
// Stored as 4 x u32 little-endian words: `mag.x` = bits [31:0], `mag.w` = bits [127:96].
struct StickySuperAccI128 {
    uvec4 mag;
    int   exp2;
    uint  flags;
};

StickySuperAccI128 sticky_u128_zero() {
    StickySuperAccI128 res;
    res.mag   = uvec4(0u);
    res.exp2  = 0;
    res.flags = 0u;
    return res;
}

bool u128_is_zero(uvec4 value) {
    return (value.x | value.y | value.z | value.w) == 0u;
}

uvec4 u128_add(uvec4 lhs, uvec4 rhs) {
    uint c0, c1, c2, c3, c4, c5;
    uint w0 = uaddCarry(lhs.x, rhs.x, c0);
    uint t1 = uaddCarry(lhs.y, rhs.y, c1);
    uint w1 = uaddCarry(t1, c0, c2);
    uint t2 = uaddCarry(lhs.z, rhs.z, c3);
    uint w2 = uaddCarry(t2, c1 + c2, c4);
    uint t3 = uaddCarry(lhs.w, rhs.w, c5);
    uint w3 = t3 + c3 + c4;
    return uvec4(w0, w1, w2, w3);
}

uvec4 u128_sub(uvec4 lhs, uvec4 rhs) {
    uint b0, b1, b2, b3, b4, b5;
    uint w0 = usubBorrow(lhs.x, rhs.x, b0);
    uint t1 = usubBorrow(lhs.y, rhs.y, b1);
    uint w1 = usubBorrow(t1, b0, b2);
    uint t2 = usubBorrow(lhs.z, rhs.z, b3);
    uint w2 = usubBorrow(t2, b1 + b2, b4);
    uint t3 = usubBorrow(lhs.w, rhs.w, b5);
    uint w3 = t3 - b3 - b4;
    return uvec4(w0, w1, w2, w3);
}

bool u128_ge(uvec4 lhs, uvec4 rhs) {
    if (lhs.w != rhs.w) return lhs.w > rhs.w;
    if (lhs.z != rhs.z) return lhs.z > rhs.z;
    if (lhs.y != rhs.y) return lhs.y > rhs.y;
    return lhs.x >= rhs.x;
}

int u128_msb(uvec4 value) {
    if (value.w != 0u) return 96 + findMSB(value.w);
    if (value.z != 0u) return 64 + findMSB(value.z);
    if (value.y != 0u) return 32 + findMSB(value.y);
    return findMSB(value.x);
}

uvec4 u128_shl(uvec4 value, uint shift_bits) {
    if (shift_bits == 0u) return value;
    if (shift_bits >= 128u) return uvec4(0u);
    uint word_shift = shift_bits >> 5u;
    uint bit_shift  = shift_bits & 31u;
    uvec4 w = value;
    if (word_shift == 1u) {
        w = uvec4(0u, value.x, value.y, value.z);
    } else if (word_shift == 2u) {
        w = uvec4(0u, 0u, value.x, value.y);
    } else if (word_shift == 3u) {
        w = uvec4(0u, 0u, 0u, value.x);
    }
    if (bit_shift == 0u) return w;
    uint inv = 32u - bit_shift;
    return uvec4(
        w.x << bit_shift,
        (w.y << bit_shift) | (w.x >> inv),
        (w.z << bit_shift) | (w.y >> inv),
        (w.w << bit_shift) | (w.z >> inv)
    );
}

uvec4 u128_shr_sticky_track(uvec4 value, uint shift_bits, out bool dropped_nz) {
    dropped_nz = false;
    if (shift_bits == 0u) return value;
    if (shift_bits >= 128u) {
        dropped_nz = !u128_is_zero(value);
        return uvec4(uint(dropped_nz), 0u, 0u, 0u);
    }
    uint word_shift = shift_bits >> 5u;
    uint bit_shift  = shift_bits & 31u;
    uint dropped = 0u;
    uvec4 w = value;
    if (word_shift == 1u) {
        dropped = value.x;
        w = uvec4(value.y, value.z, value.w, 0u);
    } else if (word_shift == 2u) {
        dropped = value.x | value.y;
        w = uvec4(value.z, value.w, 0u, 0u);
    } else if (word_shift == 3u) {
        dropped = value.x | value.y | value.z;
        w = uvec4(value.w, 0u, 0u, 0u);
    }
    if (bit_shift != 0u) {
        uint inv = 32u - bit_shift;
        dropped |= (w.x << inv);
        w = uvec4(
            (w.x >> bit_shift) | (w.y << inv),
            (w.y >> bit_shift) | (w.z << inv),
            (w.z >> bit_shift) | (w.w << inv),
            w.w >> bit_shift
        );
    }
    dropped_nz = (dropped != 0u);
    w.x |= uint(dropped_nz);
    return w;
}

uvec4 u128_shr_sticky(uvec4 value, uint shift_bits) {
    bool dummy;
    return u128_shr_sticky_track(value, shift_bits, dummy);
}

// Add a signed 32-bit value shifted left by `shift_bytes * 8` (shift_bytes in 0..6) into a
// signed two's-complement 128-bit accumulator (uvec4).
uvec4 s128_add_shifted_i32(uvec4 acc, int term_i32, uint shift_bytes) {
    uint shift_bits = shift_bytes << 3u;
    uint sign_ext   = uint(term_i32 >> 31);
    uvec4 term_128  = uvec4(uint(term_i32), sign_ext, sign_ext, sign_ext);
    return u128_add(acc, u128_shl(term_128, shift_bits));
}

// Convert signed two's-complement 128-bit integer (uvec4) + exp2 into StickySuperAccI128.
StickySuperAccI128 sticky_u128_from_s128(uvec4 s128, int exp2) {
    if (u128_is_zero(s128)) return sticky_u128_zero();
    uint is_neg = s128.w >> 31u;
    uvec4 mag = s128;
    if (is_neg != 0u) {
        mag = u128_add(uvec4(~s128.x, ~s128.y, ~s128.z, ~s128.w), uvec4(1u, 0u, 0u, 0u));
    }
    int msb = u128_msb(mag);
    uint dirty = 0u;
    if (msb >= 126) {
        uint ovf = uint(msb - 125);
        bool dropped_nz;
        mag = u128_shr_sticky_track(mag, ovf, dropped_nz);
        exp2 += int(ovf);
        if (dropped_nz) dirty = STICKY128_FLAG_DIRTY;
    }
    StickySuperAccI128 res;
    res.mag   = mag;
    res.exp2  = exp2;
    res.flags = is_neg | STICKY128_FLAG_NONZERO | dirty;
    return res;
}

// Decode raw FP32 bits into exact StickySuperAccI128.
StickySuperAccI128 sticky_u128_from_fp32_bits(uint fp32_bits) {
    StickySuperAccI128 res = sticky_u128_zero();
    uint sign_bit = (fp32_bits >> 31u) & 1u;
    uint raw_exp  = (fp32_bits >> 23u) & 0xFFu;
    uint raw_mant = fp32_bits & 0x7FFFFFu;
    if (raw_exp == 0xFFu) {
        if (raw_mant != 0u) {
            res.flags = STICKY128_FLAG_NAN;
        } else {
            res.flags = (sign_bit != 0u) ? STICKY128_FLAG_NEG_INF : STICKY128_FLAG_POS_INF;
        }
        return res;
    }
    if (raw_exp == 0u) {
        if (raw_mant == 0u) return res;
        res.mag   = uvec4(raw_mant, 0u, 0u, 0u);
        res.exp2  = -149;
        res.flags = sign_bit | STICKY128_FLAG_NONZERO;
        return res;
    }
    res.mag   = uvec4(0x00800000u | raw_mant, 0u, 0u, 0u);
    res.exp2  = int(raw_exp) - 150;
    res.flags = sign_bit | STICKY128_FLAG_NONZERO;
    return res;
}

// Exact associative 126-bit StickySuperAccI128 merge (`shr_ovf in {0, 1, 2}`).
StickySuperAccI128 sticky_u128_merge(StickySuperAccI128 a, StickySuperAccI128 b) {
    uint nf_a = a.flags & (STICKY128_FLAG_POS_INF | STICKY128_FLAG_NEG_INF | STICKY128_FLAG_NAN);
    uint nf_b = b.flags & (STICKY128_FLAG_POS_INF | STICKY128_FLAG_NEG_INF | STICKY128_FLAG_NAN);
    if ((nf_a | nf_b) != 0u) {
        StickySuperAccI128 res = sticky_u128_zero();
        uint comb = nf_a | nf_b;
        bool has_both_inf = ((comb & STICKY128_FLAG_POS_INF) != 0u) && ((comb & STICKY128_FLAG_NEG_INF) != 0u);
        if (((comb & STICKY128_FLAG_NAN) != 0u) || has_both_inf) {
            res.flags = STICKY128_FLAG_NAN;
        } else {
            res.flags = comb;
        }
        return res;
    }
    if ((a.flags & STICKY128_FLAG_NONZERO) == 0u) return b;
    if ((b.flags & STICKY128_FLAG_NONZERO) == 0u) return a;

    if (b.exp2 > a.exp2) {
        StickySuperAccI128 tmp = a;
        a = b;
        b = tmp;
    }

    int msb_a = u128_msb(a.mag);
    uint headroom = (msb_a < 124) ? uint(124 - msb_a) : 0u;
    uint diff = uint(a.exp2 - b.exp2);
    uint shift_left = (diff <= headroom) ? diff : (headroom + 1u);
    int out_exp = (diff <= headroom) ? b.exp2 : (a.exp2 - int(headroom) - 1);

    uvec4 mag_a = u128_shl(a.mag, shift_left);
    bool drop_b = false;
    uvec4 mag_b = (diff > headroom) ? u128_shr_sticky_track(b.mag, diff - headroom - 1u, drop_b) : b.mag;
    uint dirty = (a.flags | b.flags) & STICKY128_FLAG_DIRTY;
    if (drop_b) dirty = STICKY128_FLAG_DIRTY;

    uint sign_a = a.flags & STICKY128_FLAG_SIGN;
    uint sign_b = b.flags & STICKY128_FLAG_SIGN;
    uvec4 out_mag;
    uint out_sign;
    if (sign_a == sign_b) {
        out_mag  = u128_add(mag_a, mag_b);
        out_sign = sign_a;
    } else if (u128_ge(mag_a, mag_b)) {
        out_mag  = u128_sub(mag_a, mag_b);
        out_sign = sign_a;
    } else {
        out_mag  = u128_sub(mag_b, mag_a);
        out_sign = sign_b;
    }

    if (u128_is_zero(out_mag)) {
        StickySuperAccI128 z = sticky_u128_zero();
        z.flags = dirty;
        return z;
    }
    int out_msb = u128_msb(out_mag);
    if (out_msb >= 126) {
        uint ovf = uint(out_msb - 125);
        bool drop_ovf;
        out_mag = u128_shr_sticky_track(out_mag, ovf, drop_ovf);
        out_exp += int(ovf);
        if (drop_ovf) dirty = STICKY128_FLAG_DIRTY;
    }
    StickySuperAccI128 res;
    res.mag   = out_mag;
    res.exp2  = out_exp;
    res.flags = out_sign | STICKY128_FLAG_NONZERO | dirty;
    return res;
}

// Single-step exact IEEE-754 FP32 Round-to-Nearest-Even (RNE) cast from StickySuperAccI128.
// Zero intermediate float rounding, zero flush-to-zero, exact subnormal handling.
uint sticky_u128_to_fp32_rne(StickySuperAccI128 acc) {
    if ((acc.flags & STICKY128_FLAG_NAN) != 0u) return 0x7FC00000u;
    if ((acc.flags & STICKY128_FLAG_POS_INF) != 0u) return 0x7F800000u;
    if ((acc.flags & STICKY128_FLAG_NEG_INF) != 0u) return 0xFF800000u;
    if ((acc.flags & STICKY128_FLAG_NONZERO) == 0u || u128_is_zero(acc.mag)) return 0u;

    uint sign_bit = (acc.flags & STICKY128_FLAG_SIGN) << 31u;
    int msb = u128_msb(acc.mag);
    int true_exp = acc.exp2 + msb; // exact exponent of leading 1-bit (`1.xxx * 2^true_exp`)

    if (true_exp > 127) {
        return sign_bit | 0x7F800000u;
    }
    if (true_exp < -150) {
        return sign_bit;
    }

    // Target shift to align leading bit at bit 23 (normal) or bit (true_exp + 149) (subnormal).
    int target_lsb_exp = (true_exp >= -126) ? (true_exp - 23) : -149;
    int shift_right = target_lsb_exp - acc.exp2;

    uint sig24;
    bool round_up = false;
    if (shift_right <= 0) {
        uvec4 shifted = u128_shl(acc.mag, uint(-shift_right));
        sig24 = shifted.x;
    } else {
        uint sh = uint(shift_right);
        uint word_idx = (sh - 1u) >> 5u;
        uint bit_idx  = (sh - 1u) & 31u;
        uint w_val = (word_idx == 0u) ? acc.mag.x
                   : ((word_idx == 1u) ? acc.mag.y
                   : ((word_idx == 2u) ? acc.mag.z
                   : ((word_idx == 3u) ? acc.mag.w : 0u)));
        uint guard_bit = (sh <= 128u) ? ((w_val >> bit_idx) & 1u) : 0u;
        bool sticky_below = false;
        if (sh > 1u) {
            uvec4 below = u128_shl(acc.mag, (sh - 1u < 128u) ? (128u - (sh - 1u)) : 0u);
            sticky_below = (sh - 1u >= 128u) ? !u128_is_zero(acc.mag) : !u128_is_zero(below);
        }
        uint q_word = sh >> 5u;
        uint q_bit  = sh & 31u;
        uint q_lo = (q_word == 0u) ? acc.mag.x
                  : ((q_word == 1u) ? acc.mag.y
                  : ((q_word == 2u) ? acc.mag.z
                  : ((q_word == 3u) ? acc.mag.w : 0u)));
        uint q_hi = (q_word == 0u) ? acc.mag.y
                  : ((q_word == 1u) ? acc.mag.z
                  : ((q_word == 2u) ? acc.mag.w : 0u));
        sig24 = (sh >= 128u) ? 0u : ((q_bit == 0u) ? q_lo : ((q_lo >> q_bit) | (q_hi << (32u - q_bit))));
        round_up = (guard_bit != 0u) && (sticky_below || ((sig24 & 1u) != 0u));
    }

    if (round_up) {
        sig24 += 1u;
    }

    if (true_exp < -126) {
        if (sig24 >= 0x00800000u) {
            return sign_bit | 0x00800000u; // rounded up from largest subnormal to smallest normal
        }
        return sign_bit | sig24;
    }

    int biased_exp = true_exp + 127;
    if (sig24 >= 0x01000000u) {
        sig24 >>= 1u;
        biased_exp += 1;
        if (biased_exp >= 255) {
            return sign_bit | 0x7F800000u;
        }
    }
    return sign_bit | (uint(biased_exp) << 23u) | (sig24 & 0x007FFFFFu);
}

#endif // NEXTGEN_FP32_STICKY_U128_UVEC4_GLSL
