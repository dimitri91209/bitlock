// SPDX-License-Identifier: Apache-2.0
// Shared Pure-Integer Primitives for Format 7 (Int8Centered7BitSwarTile / Split-Draft INT8)
//   Used by: gpu_vulkan/next_gen/int8/{gemv,gemm,epilogue}/*.comp
//   Calls:   sticky_i64_uvec2.glsl (0 u128, 0 Int64, 0 OpTypeFloat)
//   Proofs:  proofs/BitLock/NextGenInt8SplitDraftSpec.lean
//   Core Rule 2: Define once, import everywhere (zero duplicated unpack or scale helpers).
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_COMMON_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_COMMON_GLSL

// Unpack 4 adjacent 4-bit Draft codes (packed in low 16 bits of `nibble_quad16`) into 4 packed
// signed int8 Draft weights (`w_draft in [-18, +18]`, representing `4 * w_draft`):
//   code4 == 0  -> -18 (mean of negative outliers w in [-128, -57] is -72 = 4 * -18)
//   code4 == 15 -> +18 (mean of positive outliers w in [+56, +127] is +70 ~ 4 * +18)
//   code4 in 1..14 -> 2 * code4 - 15 in {-13, -11, ..., +13} (midpoint of [8*(code4-8), 8*(code4-8)+7])
// 100% branchless, carry-free, borrow-free 4-lane SWAR (0 v_cndmask, 0 branches).
uint unpack_int8_draft_quad_swar(uint nibble_quad16) {
    uint spread_half = (nibble_quad16 & 0x00FFu) | ((nibble_quad16 & 0xFF00u) << 8u);
    uint n4          = (spread_half & 0x000F000Fu) | ((spread_half & 0x00F000F0u) << 4u);
    uint is_zero     = (((n4 | (n4 >> 1u) | (n4 >> 2u) | (n4 >> 3u)) & 0x01010101u) ^ 0x01010101u);
    uint is_fifteen  = (n4 & (n4 >> 1u) & (n4 >> 2u) & (n4 >> 3u)) & 0x01010101u;
    uint shifted     = (n4 << 1u) + 0x11111111u + (is_fifteen * 3u) - (is_zero * 3u);
    return ((shifted | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

// Compute 8-bit escape mask for 8 packed 4-bit codes in `nib_word`:
// bit `i` is 1 iff nibble `i` is `0` (negative escape) or `15` (positive escape).
uint int8_split_escape_mask8(uint nib_word) {
    uint all_ones  = nib_word & (nib_word >> 1u);
    all_ones       = all_ones & (all_ones >> 2u) & 0x11111111u;
    uint any_ones  = nib_word | (nib_word >> 1u);
    any_ones       = (any_ones | (any_ones >> 2u)) & 0x11111111u;
    uint all_zeros = any_ones ^ 0x11111111u;
    uint esc_raw   = all_ones | all_zeros;
    esc_raw        = (esc_raw | (esc_raw >> 3u)) & 0x03030303u;
    esc_raw        = (esc_raw | (esc_raw >> 6u)) & 0x000F000Fu;
    return (esc_raw | (esc_raw >> 12u)) & 0xFFu;
}

// Multiply an exact StickyAccI64 by a raw BF16 per-row weight_scale (`scale_bf16` in low 16 bits).
// Uses pure 32-bit `umulExtended` (`62b * 8b < 2^70`, shifted back to `< 2^62` with sticky LSB).
// Exact IEEE-754 non-finite and signed-zero handling; 0 OpTypeFloat, 0 Int64, 0 u128.
StickyAccI64 sticky_i64_mul_bf16_scale(StickyAccI64 acc, uint scale_bf16) {
    uint sc_sign = (scale_bf16 >> 15u) & 1u;
    uint sc_exp  = (scale_bf16 >> 7u) & 0xFFu;
    uint sc_mant = scale_bf16 & 0x7Fu;
    uint out_sign = (acc.flags & STICKY64_FLAG_SIGN) ^ sc_sign;

    if ((acc.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u
        || sc_exp == 0xFFu) {
        if ((acc.flags & STICKY64_FLAG_NAN) != 0u || (sc_exp == 0xFFu && sc_mant != 0u)) {
            StickyAccI64 r = sticky_i64_zero();
            r.flags = STICKY64_FLAG_NAN;
            return r;
        }
        bool acc_is_zero = ((acc.flags & STICKY64_FLAG_NONZERO) == 0u)
            && ((acc.flags & (STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) == 0u);
        bool sc_is_zero  = (sc_exp == 0u && sc_mant == 0u);
        if (acc_is_zero || sc_is_zero) {
            StickyAccI64 r = sticky_i64_zero();
            r.flags = STICKY64_FLAG_NAN;
            return r;
        }
        StickyAccI64 r = sticky_i64_zero();
        r.flags = (out_sign != 0u) ? (STICKY64_FLAG_NEG_INF | STICKY64_FLAG_SIGN) : STICKY64_FLAG_POS_INF;
        return r;
    }

    if ((acc.flags & STICKY64_FLAG_NONZERO) == 0u || (sc_exp | sc_mant) == 0u) {
        StickyAccI64 r = sticky_i64_zero();
        r.flags = out_sign;
        return r;
    }

    int  eff_exp;
    uint norm_mant;
    if (sc_exp == 0u) {
        int msb_bit = findMSB(sc_mant);
        eff_exp     = msb_bit - 6;
        norm_mant   = 0x80u | ((sc_mant << uint(7 - msb_bit)) & 0x7Fu);
    } else {
        eff_exp   = int(sc_exp);
        norm_mant = 0x80u | sc_mant;
    }

    // 62-bit acc.mag * 8-bit norm_mant -> <= 70-bit unsigned product (w2:w1:w0, w2 < 64)
    uint lo_hi, lo_lo;
    uint hi_hi, hi_lo;
    umulExtended(acc.mag.x, norm_mant, lo_hi, lo_lo);
    umulExtended(acc.mag.y, norm_mant, hi_hi, hi_lo);
    uint carry_mid;
    uint w1 = uaddCarry(hi_lo, lo_hi, carry_mid);
    uint w2 = hi_hi + carry_mid;

    int out_exp2 = acc.exp2 + eff_exp - 134;
    uvec2 out_mag;
    if (w2 != 0u) {
        uint sh = uint(findMSB(w2)) + 3u; // w2 in [1..63] -> sh in [3..8]
        uint rem_sh = 32u - sh;
        uint dropped = lo_lo << rem_sh;
        uint new_lo  = (lo_lo >> sh) | (w1 << rem_sh);
        uint new_hi  = (w1 >> sh) | (w2 << rem_sh);
        new_lo |= uint(dropped != 0u);
        out_mag = uvec2(new_lo, new_hi);
        out_exp2 += int(sh);
    } else {
        out_mag = uvec2(lo_lo, w1);
        int msb = u64_msb(out_mag);
        if (msb >= 62) {
            uint ovf = uint(msb - 61);
            out_mag = u64_shr_sticky(out_mag, ovf);
            out_exp2 += int(ovf);
        }
    }

    StickyAccI64 res;
    res.mag   = out_mag;
    res.exp2  = out_exp2;
    res.flags = out_sign | STICKY64_FLAG_NONZERO;
    return res;
}

#endif // NEXTGEN_INT8_SPLIT_DRAFT_COMMON_GLSL
