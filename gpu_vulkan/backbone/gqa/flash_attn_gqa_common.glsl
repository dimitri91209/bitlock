// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_VK_FLASH_ATTN_GQA_COMMON_GLSL
#define BITLOCK_VK_FLASH_ATTN_GQA_COMMON_GLSL

// gpu_vulkan/backbone/gqa/flash_attn_gqa_common.glsl — Canonical Shared Helpers for Universal
// Vulkan 1.3+ Pure-Integer Tiled FlashAttention-2 Causal GQA Prefill Shaders
// (`BF16`, `FP16`, `FP32` x `Tier A CoopMat`, `Tier B OpSDot`, `Tier C Core-1.3 u24 MAD`).
//
// What this header provides (`Core Rules 2, 4, 14 & 16`):
//   - Canonical 56-byte `FlashAttnPush` push-constant ABI (`Appendix B.5`, 0 `OpUDiv`).
//   - Mandatory GLSL `precise` (`OpNoContraction`) float wrappers for transcendental softmax
//     ops (`raw_dot * scale`, optional softcap, `m_old - m_new`, `score - m_new`,
//     `l_old * alpha + l_tile`, `1.0 / l_final`) so Gate #1 passes with 0 FMA contraction.
//   - Exact emulated `uvec2` `StickyAccI64` compact `uvec3` packing, `(c_top << 7) + c_ll`
//     64-bit recombination, exact `umulExtended` FP32 scaling (`1.0` fast-path), and exact
//     `P_int28` RNE quantization + Dual-Karatsuba balanced radix-128 limb splitting.
//   - Universal Tier B (`dotPacked4x8EXT`) / Tier C (`v_mad_u32_u24` Offset-Binary `sdot4`)
//     integer 4-lane dot product and carry-free 6-op `swar_add_s8x4`.
//   - Exact 4-octave 28-bit `FP32` balanced radix-128 slicing and `StickyAccI64` tail product.
//
// Used by:
//   - gpu_vulkan/backbone/gqa/attn_flash_gqa_{bf16,fp16,fp32}_coop.comp
//   - gpu_vulkan/backbone/gqa/flash_attn_gqa_{bf16,fp16,fp32}_tier_bc.glsl
//
// Calls:
//   - gpu_vulkan/next_gen/bf16/include/{sticky_i64_uvec2,centered_radix128}.glsl

#include "sticky_i64_uvec2.glsl"
#include "centered_radix128.glsl"

const float FLASH_ATTN_NEG_INF_F32 = -3.402823466e38;

// Canonical 56-byte FlashAttention-2 Push Constant ABI (`Appendix B.5` verbatim).
// Dispatched strictly when `is_causal && !kv_interleaved && !use_tree_mask && n_q >= 16 && head_dim in {64, 128}`.
layout(push_constant) uniform FlashAttnPush {
    uint n_q;             // 0..3:   chunk prompt tokens (>= 16)
    uint base_pos;        // 4..7:   pos_override when (flags & 4u) != 0u, else read seq_pos_buf.data[0]
    uint n_q_heads;       // 8..11:  total query heads
    uint n_kv_heads;      // 12..15: total KV heads
    uint head_dim;        // 16..19: 64 or 128
    uint kv_stride;       // 20..23: max_seq_len (StaticCache stride per KV head)
    uint g_pack_shift;    // 24..27: log2(min(n_q_heads / n_kv_heads, 8)) in {0..3}
    uint q_tiles_total;   // 28..31: ceil(n_q / (16 >> g_pack_shift)) = grid_x
    uint scale_bits;      // 32..35: IEEE-754 f32 bits of 1.0 / sqrt(head_dim)
    uint softcap_bits;    // 36..39: optional logit softcap f32 bits (0u = disabled)
    uint flags;           // 40..43: bit0 = is_causal(1), bit2 = use_pos_override
    uint kv_head_shift;   // 44..47: reserved[0] = log2(n_q_heads / n_kv_heads) - g_pack_shift
    uint reserved_1;      // 48..51: reserved[1]
    uint reserved_2;      // 52..55: reserved[2]
} push_cfg;

// Mandatory non-contracted IEEE-754 float wrappers (`OpDecorate ... NoContraction`, Gate #1).
float flash_attn_f32_mul_precise(float lhs_val, float rhs_val) {
    precise float prod_val = lhs_val * rhs_val;
    return prod_val;
}

float flash_attn_f32_sub_precise(float lhs_val, float rhs_val) {
    precise float diff_val = lhs_val - rhs_val;
    return diff_val;
}

float flash_attn_f32_add_precise(float lhs_val, float rhs_val) {
    precise float sum_val = lhs_val + rhs_val;
    return sum_val;
}

float flash_attn_apply_score_scale_and_softcap(float raw_dot) {
    float scaled = flash_attn_f32_mul_precise(raw_dot, uintBitsToFloat(push_cfg.scale_bits));
    if (push_cfg.softcap_bits != 0u) {
        float cap = uintBitsToFloat(push_cfg.softcap_bits);
        precise float ratio = scaled / cap;
        float squashed = tanh(ratio);
        scaled = flash_attn_f32_mul_precise(cap, squashed);
    }
    return scaled;
}

uvec3 flash_attn_pack_sticky_uvec3(StickyAccI64 acc) {
    uint exp_biased = uint(acc.exp2 + 32768) & 0xFFFFu;
    return uvec3(acc.mag.x, acc.mag.y, exp_biased | ((acc.flags & 0xFFFFu) << 16u));
}

StickyAccI64 flash_attn_unpack_sticky_uvec3(uvec3 packed) {
    StickyAccI64 acc;
    acc.mag = uvec2(packed.x, packed.y);
    acc.exp2 = int(packed.z & 0xFFFFu) - 32768;
    acc.flags = packed.z >> 16u;
    return acc;
}

// Exact emulated signed 64-bit `(c_top << 7) + c_ll` (0 shaderInt64, 0 i32 overflow).
uvec2 flash_attn_s64_combine_top7_ll(int c_top, int c_ll) {
    uint top_lo = uint(c_top) << 7u;
    uint top_hi = uint(c_top >> 25);
    uint low_lo = uint(c_ll);
    uint low_hi = uint(c_ll >> 31);
    uint carry;
    uint lo = uaddCarry(top_lo, low_lo, carry);
    uint hi = top_hi + low_hi + carry;
    return uvec2(lo, hi);
}

// Exact StickyAccI64 scaling by IEEE-754 f32 bit pattern (exact 1.0 fast-path + umulExtended).
StickyAccI64 flash_attn_scale_sticky_by_f32_bits(StickyAccI64 acc, uint f32_bits) {
    if (f32_bits == 0x3F800000u) {
        return acc;
    }
    if ((acc.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u) {
        return acc;
    }
    if ((acc.flags & STICKY64_FLAG_NONZERO) == 0u) {
        return acc;
    }
    uint f_mag = f32_bits & 0x7FFFFFFFu;
    if (f_mag == 0u) {
        return sticky_i64_zero();
    }
    if (f_mag >= 0x7F800000u) {
        StickyAccI64 nf = sticky_i64_zero();
        if (f_mag > 0x7F800000u) {
            nf.flags = STICKY64_FLAG_NAN;
        } else {
            uint sign_bit = ((acc.flags & 1u) ^ (f32_bits >> 31u)) & 1u;
            nf.flags = (sign_bit != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        }
        return nf;
    }
    uint f_exp_raw = f_mag >> 23u;
    uint f_sig24 = (f_exp_raw == 0u) ? (f_mag & 0x7FFFFFu) : (0x800000u | (f_mag & 0x7FFFFFu));
    int  f_exp2  = ((f_exp_raw == 0u) ? 1 : int(f_exp_raw)) - 150;
    uint lo_hi, lo_lo, hi_hi, hi_lo;
    umulExtended(acc.mag.x, f_sig24, lo_hi, lo_lo);
    umulExtended(acc.mag.y, f_sig24, hi_hi, hi_lo);
    uint carry0;
    uint mid_lo = uaddCarry(lo_hi, hi_lo, carry0);
    uint top_hi = hi_hi + carry0;
    uint sticky = ((lo_lo & 0xFFFFFFu) != 0u) ? 1u : 0u;
    uint res_lo = (lo_lo >> 24u) | (mid_lo << 8u) | sticky;
    uint res_hi = (mid_lo >> 24u) | (top_hi << 8u);
    int  res_exp = acc.exp2 + f_exp2 + 24;
    [[dont_unroll]] while (res_hi >= 0x40000000u) {
        uint st = res_lo & 1u;
        res_lo = (res_lo >> 1u) | (res_hi << 31u) | st;
        res_hi >>= 1u;
        res_exp += 1;
    }
    StickyAccI64 res;
    res.mag = uvec2(res_lo, res_hi);
    res.exp2 = res_exp;
    res.flags = (acc.flags & ~STICKY64_FLAG_SIGN)
        | (((acc.flags & 1u) ^ (f32_bits >> 31u)) & 1u)
        | STICKY64_FLAG_NONZERO;
    return res;
}

uvec3 flash_attn_read_o_reg(
    uint idx,
    uvec3 o0, uvec3 o1, uvec3 o2, uvec3 o3,
    uvec3 o4, uvec3 o5, uvec3 o6, uvec3 o7
) {
    uvec3 lo4 = (idx < 2u) ? ((idx == 0u) ? o0 : o1) : ((idx == 2u) ? o2 : o3);
    uvec3 hi4 = (idx < 6u) ? ((idx == 4u) ? o4 : o5) : ((idx == 6u) ? o6 : o7);
    return (idx < 4u) ? lo4 : hi4;
}

void flash_attn_write_o_reg(
    uint idx,
    uvec3 val,
    inout uvec3 o0, inout uvec3 o1, inout uvec3 o2, inout uvec3 o3,
    inout uvec3 o4, inout uvec3 o5, inout uvec3 o6, inout uvec3 o7
) {
    if (idx == 0u) o0 = val;
    else if (idx == 1u) o1 = val;
    else if (idx == 2u) o2 = val;
    else if (idx == 3u) o3 = val;
    else if (idx == 4u) o4 = val;
    else if (idx == 5u) o5 = val;
    else if (idx == 6u) o6 = val;
    else o7 = val;
}

// Quantize probability f32 bits to exact 28-bit integer P_int28 in [0..2^27] anchored at `ep`
// and split into 4 balanced radix-128 SINT8 limbs (lh0, ll0, lh1, ll1) for Dual-Karatsuba P@V.
uint flash_attn_quantize_p28_and_split(
    uint prob_bits,
    uint anchor_exp,
    out uint lh0_u8,
    out uint ll0_u8,
    out uint lh1_u8,
    out uint ll1_u8
) {
    uint pe = (prob_bits >> 23u) & 0xFFu;
    uint pm = prob_bits & 0x7FFFFFu;
    uint p28 = 0u;
    if (pe > 0u && pe < 255u && anchor_exp >= pe && (anchor_exp - pe) <= 27u) {
        uint delta = anchor_exp - pe;
        uint mant24 = 0x800000u | pm;
        if (delta <= 3u) {
            p28 = mant24 << (3u - delta);
        } else {
            uint sh = delta - 3u;
            uint quot = mant24 >> sh;
            uint rem = mant24 & ((1u << sh) - 1u);
            uint half_bit = 1u << (sh - 1u);
            if (rem > half_bit || (rem == half_bit && (quot & 1u) != 0u)) {
                quot += 1u;
            }
            p28 = quot;
        }
    }
    int top_part = int((p28 + 8192u) >> 14u);
    int bot_part = int(p28) - (top_part << 14);
    int lh0, ll0, ls0, lh1, ll1, ls1;
    centered_radix128_split(top_part, lh0, ll0, ls0);
    centered_radix128_split(bot_part, lh1, ll1, ls1);
    lh0_u8 = uint(lh0) & 0xFFu;
    ll0_u8 = uint(ll0) & 0xFFu;
    lh1_u8 = uint(lh1) & 0xFFu;
    ll1_u8 = uint(ll1) & 0xFFu;
    return p28;
}

// Exact P_int28 * V StickyAccI64 product for `v_tail` patching (normals, subnormals, +-0, +-Inf, NaN).
StickyAccI64 flash_attn_p28_times_sticky_val(int p28, uint ep_row, StickyAccI64 val_acc) {
    uint nf = val_acc.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF);
    if (nf != 0u) {
        StickyAccI64 r = sticky_i64_zero();
        if ((val_acc.flags & STICKY64_FLAG_NAN) != 0u || p28 == 0) {
            r.flags = STICKY64_FLAG_NAN;
        } else {
            uint neg_val = ((val_acc.flags & STICKY64_FLAG_NEG_INF) != 0u) ? 1u : 0u;
            uint neg_p = (p28 < 0) ? 1u : 0u;
            r.flags = ((neg_val ^ neg_p) != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        }
        return r;
    }
    if (p28 == 0 || (val_acc.flags & STICKY64_FLAG_NONZERO) == 0u) {
        return sticky_i64_zero();
    }
    uint prod_hi, prod_lo;
    umulExtended(uint(abs(p28)), val_acc.mag.x, prod_hi, prod_lo);
    StickyAccI64 term = sticky_i64_from_s64(uvec2(prod_lo, prod_hi), int(ep_row) - 153 + val_acc.exp2);
    if ((p28 < 0) != ((val_acc.flags & STICKY64_FLAG_SIGN) != 0u)) {
        term.flags |= STICKY64_FLAG_SIGN;
    }
    return term;
}

// 6-op carry-free bytewise signed SINT8x4 add (exact when every byte sum stays in [-128..127]).
uint flash_attn_swar_add_s8x4(uint a, uint b) {
    return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u);
}

#ifdef FLASH_ATTN_USE_SDOT
// Universal Tier B (`OpSDot`) / Tier C (`v_mad_u32_u24` Offset-Binary `sdot4`, 0 inner `m32`).
int flash_attn_sdot4_tier_bc(uint a, uint b) {
#if FLASH_ATTN_USE_SDOT == 1
    return dotPacked4x8EXT(int(a), int(b));
#else
    uint ua = a ^ 0x80808080u;
    uint ub = b ^ 0x80808080u;
    uint a0 = ua & 0xFFu;
    uint a1 = (ua >> 8u) & 0xFFu;
    uint a2 = (ua >> 16u) & 0xFFu;
    uint a3 = ua >> 24u;
    uint b0 = ub & 0xFFu;
    uint b1 = (ub >> 8u) & 0xFFu;
    uint b2 = (ub >> 16u) & 0xFFu;
    uint b3 = ub >> 24u;
    uint sum_uv = 65536u + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
    uint sum_ab = a0 + a1 + a2 + a3 + b0 + b1 + b2 + b3;
    return int(sum_uv) - int(sum_ab << 7u);
#endif
}
#endif

// FP32 finite normal biased exponent in [1..254], or 0 for +-0 / subnormal / Inf / NaN.
uint flash_attn_fp32_finite_normal_exp(uint bits) {
    uint exp_raw = (bits >> 23u) & 0xFFu;
    return (exp_raw != 0u && exp_raw != 255u) ? exp_raw : 0u;
}

// Slice 1 FP32 value relative to 4-octave anchor `e_top` into 4 balanced radix-128 SINT8 limbs.
void flash_attn_fp32_slice1_4oct_r128(
    uint bits,
    uint e_top,
    out uint l3,
    out uint l2,
    out uint l1,
    out uint l0,
    out uint is_tail
) {
    uint exp_f = (bits >> 23u) & 0xFFu;
    uint mant_f = bits & 0x7FFFFFu;
    bool is_zero = (exp_f == 0u) && (mant_f == 0u);
    uint delta_exp = e_top - exp_f;
    bool tail_flag = (!is_zero) && (exp_f == 0u || exp_f == 255u || delta_exp > 3u);
    is_tail = uint(tail_flag);
    if (is_zero || tail_flag) {
        l3 = 0u;
        l2 = 0u;
        l1 = 0u;
        l0 = 0u;
        return;
    }
    int mag = int((0x800000u | mant_f) << (3u - delta_exp));
    int val = ((bits & 0x80000000u) != 0u) ? -mag : mag;
    int top_part = (val + 8192) >> 14;
    int bot_part = val - (top_part << 14);
    int h0, lo0, s0, h1, lo1, s1;
    centered_radix128_split(top_part, h0, lo0, s0);
    centered_radix128_split(bot_part, h1, lo1, s1);
    l3 = uint(h0) & 0xFFu;
    l2 = uint(lo0) & 0xFFu;
    l1 = uint(h1) & 0xFFu;
    l0 = uint(lo1) & 0xFFu;
}

// Exact FP32 x FP32 -> StickyAccI64 product (handles normals, subnormals, +-0, +-Inf, NaN).
StickyAccI64 flash_attn_fp32_exact_prod_sticky64(uint a_bits, uint b_bits) {
    StickyAccI64 a = sticky_i64_from_fp32_bits(a_bits);
    StickyAccI64 b = sticky_i64_from_fp32_bits(b_bits);
    uint a_nf = a.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF);
    uint b_nf = b.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF);
    if ((a_nf | b_nf) != 0u) {
        StickyAccI64 r = sticky_i64_zero();
        if (((a.flags | b.flags) & STICKY64_FLAG_NAN) != 0u) {
            r.flags = STICKY64_FLAG_NAN;
            return r;
        }
        bool a_is_z = (a_nf == 0u) && ((a.flags & STICKY64_FLAG_NONZERO) == 0u);
        bool b_is_z = (b_nf == 0u) && ((b.flags & STICKY64_FLAG_NONZERO) == 0u);
        if (a_is_z || b_is_z) {
            r.flags = STICKY64_FLAG_NAN;
            return r;
        }
        uint sign_bit = ((a_bits ^ b_bits) >> 31u) & 1u;
        r.flags = (sign_bit != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
        return r;
    }
    if (((a.flags & STICKY64_FLAG_NONZERO) == 0u) || ((b.flags & STICKY64_FLAG_NONZERO) == 0u)) {
        return sticky_i64_zero();
    }
    uint prod_hi, prod_lo;
    umulExtended(a.mag.x, b.mag.x, prod_hi, prod_lo);
    StickyAccI64 res = sticky_i64_from_s64(uvec2(prod_lo, prod_hi), a.exp2 + b.exp2);
    if (((a.flags ^ b.flags) & STICKY64_FLAG_SIGN) != 0u) {
        res.flags |= STICKY64_FLAG_SIGN;
    }
    return res;
}

#endif // BITLOCK_VK_FLASH_ATTN_GQA_COMMON_GLSL
