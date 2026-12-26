// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_VK_ROPE_COMMON_GLSL
#define BITLOCK_VK_ROPE_COMMON_GLSL

// gpu_vulkan/backbone/rope/rope_common.glsl — Shared Exact StickyAccI64 Rotary Position
// Embedding (RoPE) Product & Pair-Encode Helpers (0 u128, 0 double-rounding, Core Rules 2 & 14).
//
// Used by:
//   - gpu_vulkan/backbone/rope/rope_split_qkv_qknorm_bf16.comp
//   - gpu_vulkan/backbone/rope/rope_split_qkv_bf16.comp
//   - gpu_vulkan/backbone/rope/rope_split_qkv_cache.comp
//   - gpu_vulkan/backbone/rope/rope_gptneox_interleaved_qkv_cache.comp
//
// Calls:
//   - gpu_vulkan/common/storage_accessors.glsl
//   - gpu_vulkan/include/splitk_epilogue_common.glsl

#include "storage_accessors.glsl"
#include "splitk_epilogue_common.glsl"

// Exact 48-bit IEEE-754 product merged into StickyAccI64 without intermediate FP32 rounding (0 u128).
void backbone_rope_accum_f32_prod_bits(
    uint ab,
    uint bb,
    inout StickyAccI64 acc,
    inout uint nf,
    inout uint zero_neg
) {
    uint sig_a, fl_a, nf_a, sig_b, fl_b, nf_b;
    int exp_a, exp_b;
    decompose_f32_bits_to_post_scale_int(ab, sig_a, exp_a, fl_a, nf_a);
    decompose_f32_bits_to_post_scale_int(bb, sig_b, exp_b, fl_b, nf_b);
    if (nf_a != 0u || nf_b != 0u) {
        uint pnf = ieee_nonfin_mul_bits_int(ab, bb);
        uint lhs = (nf != 0u)
            ? nf
            : (bitlock_i64_is_zero(acc.acc)
                ? (zero_neg << 31u)
                : (bitlock_i64_is_neg(acc.acc) ? 0xBF800000u : 0x3F800000u));
        nf = ieee_nonfin_add_bits_int(lhs, pnf);
        return;
    }
    if (sig_a == 0u || sig_b == 0u) {
        if (nf == 0u && bitlock_i64_is_zero(acc.acc)) {
            uint pneg_bit = (((fl_a ^ fl_b) & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
            zero_neg &= pneg_bit;
        }
        return;
    }
    if (nf != 0u) {
        return;
    }
    uint hi, lo;
    umulExtended(sig_a, sig_b, hi, lo);
    BitLockU64 mag48 = bitlock_u64_from_uvec2(uvec2(lo, hi));
    bool neg = (((fl_a ^ fl_b) & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u);
    StickyAccI64 term = StickyAccI64(bitlock_i64_from_sign_mag(neg, mag48), (exp_a + exp_b) - 48);
    acc = sticky_acc_i64_merge(acc, term);
    if (bitlock_i64_is_zero(acc.acc)) {
        zero_neg = 0u;
    }
}

// Exact BF16 x BF16 product merged into StickyAccI64 (0 umulExtended, 0 decompose_f32).
void backbone_rope_accum_bf16_prod_exact(
    uint a16,
    uint b16,
    inout StickyAccI64 acc,
    inout uint nf,
    inout uint zero_neg
) {
    uint ma = a16 & 0x7FFFu;
    uint mb = b16 & 0x7FFFu;
    if (ma >= 0x7F80u || mb >= 0x7F80u) {
        uint pnf = ieee_nonfin_mul_bits_int(bf16_to_f32_bits_int(a16), bf16_to_f32_bits_int(b16));
        uint lhs = (nf != 0u)
            ? nf
            : (bitlock_i64_is_zero(acc.acc)
                ? (zero_neg << 31u)
                : (bitlock_i64_is_neg(acc.acc) ? 0xBF800000u : 0x3F800000u));
        nf = ieee_nonfin_add_bits_int(lhs, pnf);
        return;
    }
    bool is_neg = (((a16 ^ b16) & 0x8000u) != 0u);
    if (ma == 0u || mb == 0u) {
        if (nf == 0u && bitlock_i64_is_zero(acc.acc)) {
            zero_neg &= (is_neg ? 1u : 0u);
        }
        return;
    }
    if (nf != 0u) {
        return;
    }
    uint ea = ma >> 7u;
    uint eb = mb >> 7u;
    uint sa = (ea == 0u) ? (ma & 0x7Fu) : (0x80u | (ma & 0x7Fu));
    uint sb = (eb == 0u) ? (mb & 0x7Fu) : (0x80u | (mb & 0x7Fu));
    int exp2 = ((ea == 0u) ? 1 : int(ea)) + ((eb == 0u) ? 1 : int(eb)) - 268;
    BitLockU64 mag16 = bitlock_u64_from_uvec2(uvec2(sa * sb, 0u));
    StickyAccI64 term = StickyAccI64(bitlock_i64_from_sign_mag(is_neg, mag16), exp2);
    acc = bitlock_i64_is_zero(acc.acc) ? term : sticky_acc_i64_merge(acc, term);
    if (bitlock_i64_is_zero(acc.acc)) {
        zero_neg = 0u;
    }
}

uint backbone_rope_encode_sticky_i64(StickyAccI64 acc, uint nf, uint zero_neg, uint out_dt) {
    return (nf == 0u && bitlock_i64_is_zero(acc.acc))
        ? ((zero_neg != 0u) ? ((out_dt == BITLOCK_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
        : encode_sticky_i64_or_nonfin_to_dtype_int(acc, nf, out_dt);
}

void backbone_rope_pair_encode(
    uint x1_b,
    uint x2_b,
    uint c_b,
    uint s_b,
    uint out_dt,
    out uint enc0,
    out uint enc1
) {
    enc0 = 0u;
    enc1 = 0u;
    uint neg_s_b = s_b ^ 0x80000000u;
    [[dont_unroll]]
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        uint a_x = (half_i == 0u) ? x1_b : x2_b;
        uint b_x = (half_i == 0u) ? x2_b : x1_b;
        uint b_sc = (half_i == 0u) ? neg_s_b : s_b;
        StickyAccI64 acc = sticky_acc_i64_zero();
        uint nf = 0u;
        uint zneg = 1u;
        [[dont_unroll]]
        for (uint ti = 0u; ti < 2u; ++ti) {
            backbone_rope_accum_f32_prod_bits(
                (ti == 0u) ? a_x : b_x,
                (ti == 0u) ? c_b : b_sc,
                acc, nf, zneg);
        }
        uint enc = backbone_rope_encode_sticky_i64(acc, nf, zneg, out_dt);
        if (half_i == 0u) {
            enc0 = enc;
        } else {
            enc1 = enc;
        }
    }
}

void backbone_rope_pair_encode_bf16(
    uint x1_bf16,
    uint x2_bf16,
    uint cos_bf16,
    uint sin_bf16,
    out uint enc0,
    out uint enc1
) {
    enc0 = 0u;
    enc1 = 0u;
    uint neg_sin_bf16 = sin_bf16 ^ 0x8000u;
    [[dont_unroll]]
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        uint a_x = (half_i == 0u) ? x1_bf16 : x2_bf16;
        uint b_x = (half_i == 0u) ? x2_bf16 : x1_bf16;
        uint b_sc = (half_i == 0u) ? neg_sin_bf16 : sin_bf16;
        StickyAccI64 acc = sticky_acc_i64_zero();
        uint nf = 0u;
        uint zneg = 1u;
        [[dont_unroll]]
        for (uint ti = 0u; ti < 2u; ++ti) {
            backbone_rope_accum_bf16_prod_exact(
                (ti == 0u) ? a_x : b_x,
                (ti == 0u) ? cos_bf16 : b_sc,
                acc, nf, zneg);
        }
        uint enc = backbone_rope_encode_sticky_i64(acc, nf, zneg, BITLOCK_GPU_DTYPE_BF16);
        if (half_i == 0u) {
            enc0 = enc;
        } else {
            enc1 = enc;
        }
    }
}

#define BACKBONE_STORE_RAW_BITS(buf_arr, elem_idx, enc_bits, out_dt) \
    do { \
        if ((out_dt) == BITLOCK_GPU_DTYPE_F32) { \
            (buf_arr)[(elem_idx)] = (enc_bits); \
        } else { \
            BITLOCK_ATOMIC_STORE_U16_SLOT((buf_arr), (elem_idx), (enc_bits)); \
        } \
    } while (false)

#define BACKBONE_ROPE_PAIR_STORE(buf_arr, idx1, idx2, x1_b, x2_b, c_b, s_b, out_dt) \
    do { \
        uint _e0 = 0u; \
        uint _e1 = 0u; \
        backbone_rope_pair_encode((x1_b), (x2_b), (c_b), (s_b), (out_dt), _e0, _e1); \
        BACKBONE_STORE_RAW_BITS((buf_arr), (idx1), _e0, (out_dt)); \
        BACKBONE_STORE_RAW_BITS((buf_arr), (idx2), _e1, (out_dt)); \
    } while (false)

#define BACKBONE_STORE_TYPED(buf_arr, elem_idx, val, out_dt) \
    do { \
        uint _fb = floatBitsToUint((val)); \
        if ((out_dt) == BITLOCK_GPU_DTYPE_F32) { \
            (buf_arr)[(elem_idx)] = _fb; \
        } else if ((out_dt) == BITLOCK_GPU_DTYPE_F16) { \
            BITLOCK_ATOMIC_STORE_U16_SLOT((buf_arr), (elem_idx), f32_bits_to_f16_rne_int(_fb)); \
        } else { \
            BITLOCK_ATOMIC_STORE_U16_SLOT((buf_arr), (elem_idx), f32_bits_to_bf16_rne_int(_fb)); \
        } \
    } while (false)

#endif // BITLOCK_VK_ROPE_COMMON_GLSL
