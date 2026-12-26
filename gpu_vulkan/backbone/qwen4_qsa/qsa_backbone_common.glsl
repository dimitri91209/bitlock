// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_GPU_VULKAN_QSA_BACKBONE_COMMON_GLSL
#define BITLOCK_GPU_VULKAN_QSA_BACKBONE_COMMON_GLSL

// gpu_vulkan/backbone/qwen4_qsa/qsa_backbone_common.glsl — Shared Pure-Integer StickyAccI64
// Helpers for QSA / Lightning Indexer Backbone Shaders (Core Rule 2 & Core Rule 14).
//
// What this header provides:
//   1. Exact BF16 -> StickyAccI64 / signed-mantissa decode (0 floats, subnormal-exact).
//   2. Single-call-site subgroup-size-agnostic (SG in {8,16,32,64}) StickyAccI64 workgroup sum
//      matching `gpu_vulkan/backbone/norm_ops.comp:183-234`.
//   3. Exact 48-bit IEEE-754 product merge into StickyAccI64 (`umulExtended`, 0 u128,
//      0 double-rounding) matching `gpu_vulkan/backbone/rope_and_kv_cache.comp:115-155`.
//   4. Exact single-step RNE BF16 encoder from StickyAccI64 / FP32 bits.
//   5. Exact block-wise NVFP4 `E2M1_twice * UE4M3_mant * Q_mant` product helper (`|prod| <= 45,900`).
//
// Used by:
//   - `gpu_vulkan/backbone/qwen4_qsa/qsa_prep_and_kv_write_nvfp4.comp`
//   - `gpu_vulkan/backbone/qwen4_qsa/qsa_block_keys.comp`
//   - `gpu_vulkan/backbone/qwen4_qsa/qsa_attn_g12_nvfp4.comp`
//   - `gpu_vulkan/backbone/qwen4_qsa/qsa_swa_sink_decode_mtp.comp`
//
// Calls:
//   - `gpu_vulkan/include/{common_types,sticky_int64_accumulator,integer_float_bijections,splitk_epilogue_common,qsa_nvfp4_kv_common}.glsl`.

#include "common_types.glsl"
#include "sticky_int64_accumulator.glsl"
#include "integer_float_bijections.glsl"
#include "splitk_epilogue_common.glsl"
#include "qsa_nvfp4_kv_common.glsl"

const float QSA_LOG2E = 1.4426950408889634;

// Exact BF16 bit pattern -> signed significand & base-2 exponent (returns false for zero/non-finite).
bool qsa_decode_bf16_signed_mant(uint bf16_bits, out int signed_mant, out int exp2_out) {
    uint exp_raw  = (bf16_bits >> 7u) & 0xFFu;
    uint mant_raw = bf16_bits & 0x7Fu;
    if ((exp_raw == 0u && mant_raw == 0u) || exp_raw == 0xFFu) {
        signed_mant = 0;
        exp2_out    = 0;
        return false;
    }
    int mag  = int((exp_raw == 0u) ? mant_raw : (0x80u | mant_raw));
    exp2_out = (exp_raw == 0u) ? -133 : (int(exp_raw) - 134);
    signed_mant = ((bf16_bits & 0x8000u) != 0u) ? -mag : mag;
    return true;
}

// Exact BF16 bit pattern -> StickyAccI64 (handles +/-0, subnormals, normals; non-finite -> zero).
StickyAccI64 qsa_bf16_to_sticky64(uint bf16_bits) {
    int signed_mant;
    int exp2_val;
    if (!qsa_decode_bf16_signed_mant(bf16_bits, signed_mant, exp2_val)) {
        return sticky_acc_i64_zero();
    }
    return sticky_acc_i64_from_i32(signed_mant, exp2_val);
}

// Exact single-step RNE cast from StickyAccI64 to BF16 (low 16 bits, 0 FTZ, 0 double-rounding).
uint qsa_sticky64_to_bf16_u16(StickyAccI64 acc) {
    if (bitlock_i64_is_zero(acc.acc)) {
        return 0u;
    }
    uint sign16 = bitlock_i64_is_neg(acc.acc) ? 0x8000u : 0u;
    return rne_u64_exp2_to_ieee_bits(sign16, bitlock_u64_abs_i64(acc.acc), acc.exp2, 8u, 7u, 127, 254);
}

// Exact IEEE-754 RNE cast from FP32 bits to BF16 (low 16 bits, NaN-preserving).
uint qsa_f32_bits_to_bf16_u16_rne(uint f32_bits) {
    uint exp_raw = (f32_bits >> 23u) & 0xFFu;
    uint mant    = f32_bits & 0x7FFFFFu;
    if (exp_raw == 0xFFu) {
        return (mant != 0u) ? 0x7FC0u : ((f32_bits >> 16u) & 0xFFFFu);
    }
    uint round_bias = 0x7FFFu + ((f32_bits >> 16u) & 1u);
    return (f32_bits + round_bias) >> 16u;
}

// Pack/unpack StickyAccI64 across Core13 (uvec2) and Full (i64) via uvec3 for LDS/subgroup shuffles.
uvec3 qsa_pack_sticky_uvec3(StickyAccI64 acc) {
    uvec2 u = bitlock_i64_to_uvec2(acc.acc);
    return uvec3(u.x, u.y, uint(acc.exp2));
}

StickyAccI64 qsa_unpack_sticky_uvec3(uvec3 w) {
    return StickyAccI64(bitlock_i64_from_uvec2(w.xy), int(w.z));
}

// Exact 48-bit product of two IEEE-754 FP32 bit patterns merged into StickyAccI64 (0 u128).
void qsa_accum_f32_prod_sticky64(uint a_bits, uint b_bits, inout StickyAccI64 acc) {
    uint sig_a, fl_a, nf_a, sig_b, fl_b, nf_b;
    int exp_a, exp_b;
    decompose_f32_bits_to_post_scale_int(a_bits, sig_a, exp_a, fl_a, nf_a);
    decompose_f32_bits_to_post_scale_int(b_bits, sig_b, exp_b, fl_b, nf_b);
    if (sig_a == 0u || sig_b == 0u || nf_a != 0u || nf_b != 0u) {
        return;
    }
    uint hi, lo;
    umulExtended(sig_a, sig_b, hi, lo);
    bool neg = (((fl_a ^ fl_b) & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u);
    StickyAccI64 term = StickyAccI64(
        bitlock_i64_from_sign_mag(neg, bitlock_u64_from_uvec2(uvec2(lo, hi))),
        (exp_a + exp_b) - 48
    );
    acc = sticky_acc_i64_merge(acc, term);
}

// Exact single-call-site RoPE rotate-half encode: `x * cos -/+ partner * sin` in StickyAccI64 -> BF16.
uint qsa_rope_rotate_bf16(uint x_b16, uint partner_b16, uint cos_f32_bits, uint sin_f32_bits, bool negate_sin) {
    StickyAccI64 acc = sticky_acc_i64_zero();
    uint sin_signed = negate_sin ? (sin_f32_bits ^ 0x80000000u) : sin_f32_bits;
    [[dont_unroll]] for (uint term_idx = 0u; term_idx < 2u; ++term_idx) {
        uint lhs_bits = (term_idx == 0u) ? (x_b16 << 16u) : (partner_b16 << 16u);
        uint rhs_bits = (term_idx == 0u) ? cos_f32_bits   : sin_signed;
        qsa_accum_f32_prod_sticky64(lhs_bits, rhs_bits, acc);
    }
    return qsa_sticky64_to_bf16_u16(acc);
}

// Exact product of a quantized NVFP4 K element (`E2M1_twice * UE4M3_mant`) and a BF16 Q element
// (`|prod| <= 12 * 15 * 255 = 45,900 << 2^31`, exact i32) returned as StickyAccI64.
StickyAccI64 qsa_nvfp4_elem_dot_sticky64(uint nibble, uint sb_mant, int sb_exp2, uint q_b16) {
    int q_sig;
    int q_exp2;
    if (sb_mant == 0u || !qsa_decode_bf16_signed_mant(q_b16, q_sig, q_exp2)) {
        return sticky_acc_i64_zero();
    }
    int prod = kv_decode_e2m1_twice(nibble) * int(sb_mant) * q_sig;
    return sticky_acc_i64_from_i32(prod, q_exp2 + sb_exp2 - 1);
}

#endif // BITLOCK_GPU_VULKAN_QSA_BACKBONE_COMMON_GLSL
