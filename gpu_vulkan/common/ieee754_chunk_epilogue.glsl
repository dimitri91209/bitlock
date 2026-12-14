// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_IEEE754_CHUNK_EPILOGUE_GLSL
#define LSI4_GPU_VULKAN_IEEE754_CHUNK_EPILOGUE_GLSL

// gpu_vulkan/common/ieee754_chunk_epilogue.glsl — Cross-Vendor Non-Contracted (OpNoContraction)
// IEEE-754 Chunk Reduction Trees (b64_seq4_alltree, b64_256_w8_tree) & Non-FP32 StickyAccI64
// Chunk Epilogue Helpers (100% u128-Free).
//
// What this module computes:
//   1. Explicit `precise` (`OpDecorate %id NoContraction`) IEEE-754 FP32 add/sub/mul primitives
//      preventing driver FMA contraction across NVIDIA, AMD, Intel, Mali, Adreno, and MoltenVK.
//   2. Deterministic pairwise tree reductions (`b64_256_w8_tree_quad_f32_bits`) matching
//      VulkanPortableRuntime.lean::vulkan_subgroup_reduce_agnostic_exact.
//   3. Exact 64-bit StickyAccI64 Horner/scale helpers (`horner_i64_rem8_to_sticky_vk`,
//      `scale_i64_by_u32_vk`, `scale_sticky_f32_bits_compact_vk`) with zero u128 includes.
//
// Used by:
//   - gpu_vulkan/{gemv,gemm,moe,funnel}/*.comp (non-u128 chunk/epilogue callers).
//
// Calls:
//   - Primitives in gpu_vulkan/include/{common_types, sticky_int64_accumulator,
//     integer_float_bijections, splitk_epilogue_common}.glsl (strictly zero u128 includes).

#include "common_types.glsl"
#include "sticky_int64_accumulator.glsl"
#include "integer_float_bijections.glsl"
#include "splitk_epilogue_common.glsl"

// ============================================================================
// 1. Explicit Non-Contracted IEEE-754 FP32 Primitives (SPIR-V OpNoContraction)
// ============================================================================

float vk_ieee_f32_add(float a, float b) {
    precise float r = a + b;
    return r;
}

float vk_ieee_f32_sub(float a, float b) {
    precise float r = a - b;
    return r;
}

float vk_ieee_f32_mul(float a, float b) {
    precise float r = a * b;
    return r;
}

uint vk_ieee_f32_add_bits(uint a_bits, uint b_bits) {
    precise float r = uintBitsToFloat(a_bits) + uintBitsToFloat(b_bits);
    return floatBitsToUint(r);
}

uint vk_ieee_f32_sub_bits(uint a_bits, uint b_bits) {
    precise float r = uintBitsToFloat(a_bits) - uintBitsToFloat(b_bits);
    return floatBitsToUint(r);
}

uint vk_ieee_f32_mul_bits(uint a_bits, uint b_bits) {
    precise float r = uintBitsToFloat(a_bits) * uintBitsToFloat(b_bits);
    return floatBitsToUint(r);
}

// Intra-256-col 4-block deterministic pairwise tree ((b0 + b1) + (b2 + b3)).
uint b64_256_w8_tree_quad_f32_bits(uint b0, uint b1, uint b2, uint b3) {
    precise float s01 = uintBitsToFloat(b0) + uintBitsToFloat(b1);
    precise float s23 = uintBitsToFloat(b2) + uintBitsToFloat(b3);
    precise float tot = s01 + s23;
    return floatBitsToUint(tot);
}

int ieee_pow2_bits_to_exp2_int(uint bits, out bool is_zero) {
    uint mag = bits & 0x7FFFFFFFu;
    is_zero = (mag == 0u);
    uint eraw = mag >> 23u;
    uint safe_m = (mag != 0u) ? mag : 1u;
    int sub_e = -118 - int(clz32_u32(safe_m));
    return (eraw != 0u) ? (int(eraw) - 127) : sub_e;
}

// ============================================================================
// 2. Non-FP32 StickyAccI64 Horner & Compact Scale Helpers (0 u128 Dependency)
// ============================================================================

StickyAccI64 horner_i64_rem8_to_sticky_vk(
    Lsi4I64 dot_a,
    uint rem8,
    bool b0_any,
    int sx16_exp,
    int base_shift
) {
    if (!b0_any) {
        return sticky_acc_i64_from_i64(dot_a, sx16_exp + base_shift);
    }
    Lsi4U64 lim53 = lsi4_u64_shl(lsi4_u64_one(), 53u);
    if (!lsi4_u64_ge(lsi4_u64_abs_i64(dot_a), lim53)) {
        Lsi4I64 comb = lsi4_i64_add(lsi4_i64_shl_safe(dot_a, 8u), lsi4_i64_from_i32(int(rem8)));
        return sticky_acc_i64_from_i64(comb, sx16_exp - 8 + base_shift);
    }
    Lsi4I64 with_st = (rem8 != 0u)
        ? lsi4_i64_from_uvec2(lsi4_i64_to_uvec2(dot_a) | uvec2(1u, 0u))
        : dot_a;
    return sticky_acc_i64_from_i64(with_st, sx16_exp + base_shift);
}

StickyAccI64 scale_i64_by_u32_vk(StickyAccI64 v, uint sig32_u, int exp_sc, uint neg_sc) {
    if (lsi4_i64_is_zero(v.acc) || sig32_u == 0u) {
        return sticky_acc_i64_zero();
    }
    uint tz = ctz32_u32(sig32_u);
    uint u = sig32_u >> tz;
    uint neg = (lsi4_i64_is_neg(v.acc) ? 1u : 0u) ^ (neg_sc & 1u);
    Lsi4U64 p_hi;
    Lsi4U64 p_lo;
    lsi4_mul_u64_u32_to_u128(lsi4_u64_abs_i64(v.acc), u, p_hi, p_lo);
    Lsi4U64 out_mag = p_lo;
    int out_exp = v.exp2 + exp_sc + int(tz);
    Lsi4U64 lim62 = lsi4_u64_shl(lsi4_u64_one(), 62u);
    if (!lsi4_u64_is_zero(p_hi) || lsi4_u64_ge(p_lo, lim62)) {
        Lsi4U64 lim63 = lsi4_u64_shl(lsi4_u64_one(), 63u);
        uint shr = !lsi4_u64_is_zero(p_hi)
            ? (34u - clz32_u32(lsi4_u64_lo32(p_hi) | 1u))
            : (lsi4_u64_ge(p_lo, lim63) ? 2u : 1u);
        bool dropped = (!lsi4_u64_is_zero(p_lo) && lsi4_ctz64(p_lo) < shr);
        out_mag = lsi4_u64_or(lsi4_u64_shr(p_lo, shr), lsi4_u64_shl(p_hi, 64u - shr));
        if (dropped) {
            out_mag = lsi4_u64_or(out_mag, lsi4_u64_one());
        }
        out_exp += int(shr);
    }
    return StickyAccI64(lsi4_i64_from_sign_mag(neg != 0u, out_mag), out_exp);
}

StickyAccI64 scale_sticky_f32_bits_compact_vk(StickyAccI64 v, uint sc_bits) {
    uint mag_sc = sc_bits & 0x7FFFFFFFu;
    if (lsi4_i64_is_zero(v.acc) || mag_sc == 0u || mag_sc >= 0x7F800000u) {
        return sticky_acc_i64_zero();
    }
    uint sgn_sc = sc_bits >> 31u;
    uint eraw = mag_sc >> 23u;
    uint frac = mag_sc & 0x007FFFFFu;
    uint lz = (eraw == 0u) ? (clz32_u32(frac) - 8u) : 0u;
    uint sig24 = (eraw == 0u) ? (frac << lz) : (0x00800000u | frac);
    int e_sc = (eraw == 0u) ? (-149 - int(lz)) : (int(eraw) - 150);
    uint tz = ctz32_u32(sig24);
    sig24 >>= tz;
    e_sc += int(tz);
    if (sig24 == 1u) {
        return StickyAccI64((sgn_sc != 0u) ? lsi4_i64_neg(v.acc) : v.acc, v.exp2 + e_sc);
    }
    return scale_i64_by_u32_vk(v, sig24, e_sc, sgn_sc);
}

// Non-contracted (OpNoContraction) IEEE-754 FP32 chunk epilogue matching RDNA 4's
// `gemv_prequant_vdot.hpp` `256`-col chunk epilogue (applies `tensor_scale_secondary` + `post_scale` +
// optional `bias` + optional `ACCUMULATE` prior value in `FP32`, followed by exact RNE output cast).
uint finalize_f32_chunk_epilogue_vk(
    uint acc_f32_bits,
    uint ps_sig32,
    uint ps_exp_flags,
    uint tensor_scale_secondary_bits,
    bool has_bias,
    uint bias_b,
    bool has_acc_prev,
    uint prev_b,
    uint out_dt
) {
    Lsi4U64 comb_sig56;
    int comb_exp;
    uint neg_sc, is_zero_sc, nonfin_sc;
    combine_post_sig32_and_row_sc_int(
        ps_sig32, ps_exp_flags, (tensor_scale_secondary_bits != 0x3F800000u), tensor_scale_secondary_bits,
        comb_sig56, comb_exp, neg_sc, is_zero_sc, nonfin_sc
    );
    uint out_f32 = acc_f32_bits;
    if (nonfin_sc != 0u) {
        out_f32 = ieee_nonfin_mul_bits_int(acc_f32_bits, nonfin_sc);
    } else if (is_zero_sc != 0u) {
        out_f32 = vk_ieee_f32_mul_bits(acc_f32_bits, neg_sc << 31u);
    } else {
        uint sc_f32 = rne_u64_exp2_to_ieee_bits(neg_sc << 31u, comb_sig56, comb_exp - 56, 8u, 23u, 127, 254);
        if (sc_f32 != 0x3F800000u) {
            out_f32 = vk_ieee_f32_mul_bits(out_f32, sc_f32);
        }
    }
    if (has_bias) {
        out_f32 = vk_ieee_f32_add_bits(out_f32, bias_b);
    }
    if (has_acc_prev) {
        out_f32 = vk_ieee_f32_add_bits(out_f32, prev_b);
    }
    if (out_dt == LSI4_GPU_DTYPE_F32) return out_f32;
    if (out_dt == LSI4_GPU_DTYPE_F16) return f32_bits_to_f16_rne_int(out_f32);
    return f32_bits_to_bf16_rne_int(out_f32);
}

#endif // LSI4_GPU_VULKAN_IEEE754_CHUNK_EPILOGUE_GLSL
