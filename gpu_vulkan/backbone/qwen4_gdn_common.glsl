// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_VK_BACKBONE_QWEN4_GDN_COMMON_GLSL
#define BITLOCK_VK_BACKBONE_QWEN4_GDN_COMMON_GLSL

// gpu_vulkan/backbone/qwen4_gdn_common.glsl — Shared Pure-Integer StickyAccI64 &
// Isolated Transcendental Helpers for Qwen4-Exp Hyper-Connections, GDN, and PLE Shaders
// (Core Rule 2: single definition, zero helper duplication, SpecId 0..5, Core13 + Full).
//
// Used by:
//   - gpu_vulkan/backbone/qwen4_hc_premix.comp
//   - gpu_vulkan/backbone/qwen4_hc_mix.comp
//   - gpu_vulkan/backbone/qwen4_gdn_fused_decode.comp
//   - gpu_vulkan/backbone/qwen4_gdn_wy_prep.comp
//   - gpu_vulkan/backbone/qwen4_gdn_scan_chunk16.comp
//   - gpu_vulkan/backbone/qwen4_gdn_gated_rmsnorm.comp
//   - gpu_vulkan/backbone/qwen4_ple_gate_conv_add.comp
//
// Calls: `sticky_int64_accumulator.glsl`, `integer_float_bijections.glsl`.

#include "sticky_int64_accumulator.glsl"
#include "integer_float_bijections.glsl"

// Canonical Qwen4-Exp GDN & HC geometry constants (verified in L1/L2 Lean specs).
const uint QWEN4_GDN_KEY_HEADS       = 16u;
const uint QWEN4_GDN_VALUE_HEADS     = 48u;
const uint QWEN4_GDN_GQA_RATIO       = 3u;
const uint QWEN4_GDN_HEAD_DIM        = 128u;
const uint QWEN4_GDN_CONV_WIDTH      = 4u;
const uint QWEN4_GDN_CONV_HISTORY    = 3u;
const uint QWEN4_GDN_QKV_CHANNELS    = 10240u;
const uint QWEN4_GDN_Z_CHANNELS      = 6144u;
const uint QWEN4_GDN_Z_OFFSET        = 10240u;
const uint QWEN4_GDN_A_OFFSET        = 16384u;
const uint QWEN4_GDN_B_OFFSET        = 16432u;
const uint QWEN4_GDN_STRIDED_IN      = 16480u;
const uint QWEN4_GDN_CHUNK_TOKENS    = 16u;
const uint QWEN4_GDN_COLS_PER_WG     = 64u;
const uint QWEN4_HC_DEFAULT_COUNT    = 4u;

uvec2 qwen4_u64_mul_u32(uint lhs, uint rhs) {
    uint hi, lo;
    umulExtended(lhs, rhs, hi, lo);
    return uvec2(lo, hi);
}

uint qwen4_load_bf16_u16(uint packed_word, uint elem_parity) {
    return (elem_parity == 0u) ? (packed_word & 0xFFFFu) : (packed_word >> 16u);
}

float qwen4_bf16_to_f32_exact(uint bf16_bits) {
    return uintBitsToFloat((bf16_bits & 0xFFFFu) << 16u);
}

uvec4 qwen4_pack_sticky_i64(StickyAccI64 a) {
    uvec2 u = bitlock_i64_to_uvec2(a.acc);
    return uvec4(u.x, u.y, uint(a.exp2), 0u);
}

StickyAccI64 qwen4_unpack_sticky_i64(uvec4 v) {
    return StickyAccI64(bitlock_i64_from_uvec2(v.xy), int(v.z));
}

StickyAccI64 qwen4_sticky_from_bf16(uint bf16_bits) {
    uint sign = (bf16_bits >> 15u) & 1u;
    uint exp_f = (bf16_bits >> 7u) & 0xFFu;
    uint mant = bf16_bits & 0x7Fu;
    if ((exp_f | mant) == 0u) return sticky_acc_i64_zero();
    uint sig = (exp_f == 0u) ? mant : (0x80u | mant);
    int e2 = (exp_f == 0u) ? -133 : (int(exp_f) - 134);
    return StickyAccI64(bitlock_i64_from_sign_mag(sign != 0u, bitlock_u64_from_u32(sig)), e2);
}

StickyAccI64 qwen4_sticky_bf16_prod(uint a_bf16, uint b_bf16) {
    uint sa = (a_bf16 >> 15u) & 1u;
    uint ea = (a_bf16 >> 7u) & 0xFFu;
    uint ma = a_bf16 & 0x7Fu;
    uint sb = (b_bf16 >> 15u) & 1u;
    uint eb = (b_bf16 >> 7u) & 0xFFu;
    uint mb = b_bf16 & 0x7Fu;
    if (((ea | ma) == 0u) || ((eb | mb) == 0u)) return sticky_acc_i64_zero();
    uint siga = (ea == 0u) ? ma : (0x80u | ma);
    int e2a = (ea == 0u) ? -133 : (int(ea) - 134);
    uint sigb = (eb == 0u) ? mb : (0x80u | mb);
    int e2b = (eb == 0u) ? -133 : (int(eb) - 134);
    return StickyAccI64(bitlock_i64_from_sign_mag((sa ^ sb) != 0u, bitlock_u64_from_u32(siga * sigb)), e2a + e2b);
}

// Single-step exact IEEE-754 RNE cast from StickyAccI64 -> FP32 bits.
uint qwen4_sticky_to_f32_bits(StickyAccI64 a) {
    return rne_sticky_i64_to_f32_bits(a);
}

// Single-step exact IEEE-754 RNE cast from StickyAccI64 -> BF16 (low 16 bits, 0 double-rounding).
uint qwen4_sticky_to_bf16_bits(StickyAccI64 a) {
    if (bitlock_i64_is_zero(a.acc)) {
        return 0u;
    }
    uint sign16 = bitlock_i64_is_neg(a.acc) ? 0x8000u : 0u;
    return rne_u64_exp2_to_ieee_bits(sign16, bitlock_u64_abs_i64(a.acc), a.exp2, 8u, 7u, 127, 254) & 0xFFFFu;
}

// Isolated scalar transcendentals (permitted strictly in gpu_vulkan/backbone/).
float qwen4_sigmoid_f32(float x) {
    return 1.0 / (1.0 + exp(-x));
}

float qwen4_silu_f32(float x) {
    return x * qwen4_sigmoid_f32(x);
}

float qwen4_softplus_f32(float x) {
    // Numerically stable softplus without overflow above 20.0.
    return (x > 20.0) ? x : log(1.0 + exp(x));
}

// Signed 8-bit symmetric quantization helper for pure-integer GDN WY Gram dots
// (`gdn_wy_prep_sint8_k128_i32_exact`: |dot| <= 128 * 127 * 127 = 2,064,512 < 2^21).
int qwen4_quant_f32_to_s8_sym(float val, float inv_scale) {
    float scaled = clamp(val * inv_scale, -127.0, 127.0);
    return int(roundEven(scaled));
}

#endif // BITLOCK_VK_BACKBONE_QWEN4_GDN_COMMON_GLSL
