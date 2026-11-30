// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_FP32_U128_EPILOGUE_GLSL
#define LSI4_GPU_VULKAN_FP32_U128_EPILOGUE_GLSL

// gpu_vulkan/common/fp32_u128_epilogue.glsl — Strictly Isolated Pure-Integer 128-Bit (2 x Lsi4U64)
// StickySuperAccI128 Epilogue, Scaling, Sign/Exponent Packing & Single-Step RNE Helpers.
//
// What this module computes:
//   Isolates all Vulkan 128-bit StickySuperAccI128 / StickySplitKPartU128 epilogue helpers away
//   from fast BF16/FP16, pre-quantized decode, Pass-1/Pass-2, non-FP32 MoE, and Conv shaders,
//   while remaining 100% pure-integer (0 OpTypeFloat) so pure-integer Funnel Pass-3 FP32 and
//   Split-K U128 shaders emit zero floating-point instructions.
//
// Used by:
//   - Strictly u128-permitted shaders: splitk_integer_epilogue.comp (U128 mode),
//     gemv_float_strict_fallback.comp, gemm_direct_int_coop.comp, gemm_dyadic_strict_fallback.comp,
//     moe_dyadic_strict_fallback.comp, moe_fp32_dot.comp, funnel_pass3_exact.comp.
//
// Calls:
//   - Primitives in gpu_vulkan/include/{sticky_int128_accumulator, splitk_epilogue_common}.glsl.

#include "sticky_int128_accumulator.glsl"
#include "splitk_epilogue_common.glsl"

StickyAccI64 sticky_superacc_i128_to_sticky_i64(StickySuperAccI128 s) {
    Lsi4I64 acc;
    int exp2;
    sticky_superacc_i128_compact_to_i64_raw(s, acc, exp2);
    return StickyAccI64(acc, exp2);
}

StickyAccI64 apply_int_post_scale_sig56_u128_to_i64(
    StickySuperAccI128 s,
    Lsi4U64 comb_sig56,
    int comb_exp,
    uint neg_scale
) {
    return sticky_superacc_i128_to_sticky_i64(
        apply_int_post_scale_sig56_u128(s, comb_sig56, comb_exp, neg_scale)
    );
}

uint pack_u128_se(uint sign, int exp2) {
    return ((sign & 1u) << 31u) | (uint(exp2) & 0x7FFFFFFFu);
}

void unpack_u128_se(uint se, out uint sign_out, out int exp2_out) {
    sign_out = se >> 31u;
    uint raw31 = se & 0x7FFFFFFFu;
    exp2_out = int(raw31 ^ 0x40000000u) - 0x40000000;
}

void unpack_u128_se16_slot(uint pk, uint hi_slot, out uint sign_out, out int exp2_out) {
    uint raw16 = (pk >> (hi_slot * 16u)) & 0xFFFFu;
    sign_out = raw16 >> 15u;
    uint raw15 = raw16 & 0x7FFFu;
    exp2_out = int(raw15 ^ 0x4000u) - 0x4000;
}

uint write_u128_se16_slot(uint pk, uint hi_slot, uint sign, int exp2) {
    uint sh = hi_slot * 16u;
    int cl = min(max(exp2, -16384), 16383);
    uint slot16 = ((sign & 1u) << 15u) | (uint(cl) & 0x7FFFu);
    return (pk & ~(0xFFFFu << sh)) | (slot16 << sh);
}

StickySuperAccI128 horner_i64_rem8_to_u128_vk(
    Lsi4I64 dot_a,
    uint rem8,
    bool b0_any,
    int sx16_exp,
    int base_shift
) {
    if (!b0_any) {
        return sticky_superacc_i128_from_i64(dot_a, sx16_exp + base_shift);
    }
    if (lsi4_i64_is_zero(dot_a) && rem8 == 0u) {
        return sticky_superacc_i128_zero();
    }
    int e_out = sx16_exp - 8 + base_shift;
    if (!lsi4_i64_is_neg(dot_a)) {
        Lsi4U64 m = lsi4_u64_abs_i64(dot_a);
        return StickySuperAccI128(
            0u,
            0u,
            lsi4_u64_shr(m, 56u),
            lsi4_u64_or(lsi4_u64_shl(m, 8u), lsi4_u64_from_u32(rem8)),
            e_out
        );
    }
    Lsi4U64 m = lsi4_u64_abs_i64(dot_a);
    Lsi4U64 hi;
    Lsi4U64 lo;
    lsi4_sub_u128_pair(lsi4_u64_shr(m, 56u), lsi4_u64_shl(m, 8u), lsi4_u64_zero(), lsi4_u64_from_u32(rem8), hi, lo);
    return lsi4_u64_is_zero(lsi4_u64_or(hi, lo))
        ? sticky_superacc_i128_zero()
        : StickySuperAccI128(1u, 0u, hi, lo, e_out);
}

StickySuperAccI128 scale_u128_by_u32_vk(
    StickySuperAccI128 s,
    uint sig32_u,
    int exp_sc,
    uint neg_sc
) {
    if (lsi4_u64_is_zero(lsi4_u64_or(s.hi, s.lo)) || sig32_u == 0u) {
        return sticky_superacc_i128_zero();
    }
    uint tz = ctz32_u32(sig32_u);
    uint u = sig32_u >> tz;
    int e_eff = exp_sc + int(tz);
    if (u == 1u) {
        return StickySuperAccI128(s.sign ^ (neg_sc & 1u), 0u, s.hi, s.lo, s.exp2 + e_eff);
    }
    Lsi4U64 sh = s.hi;
    Lsi4U64 sl = s.lo;
    int se = s.exp2;
    Lsi4U64 lim30 = lsi4_u64_shl(lsi4_u64_one(), 30u);
    if (lsi4_u64_ge(sh, lim30)) {
        uint msb_h = 63u - lsi4_clz64(sh);
        uint shr = msb_h - 29u;
        u128_sticky_shr_pair(shr, sh, sl, sh, sl);
        se += int(shr);
    }
    Lsi4U64 p0_hi;
    Lsi4U64 out_lo;
    lsi4_mul_u64_u32_to_u128(sl, u, p0_hi, out_lo);
    Lsi4U64 out_hi = lsi4_u64_add(lsi4_u64_mul_lo(sh, lsi4_u64_from_u32(u)), p0_hi);
    return StickySuperAccI128(s.sign ^ (neg_sc & 1u), 0u, out_hi, out_lo, se + e_eff);
}

StickySuperAccI128 scale_u128_f32_bits_compact_vk(StickySuperAccI128 s, uint sc_bits) {
    uint mag_sc = sc_bits & 0x7FFFFFFFu;
    if (lsi4_u64_is_zero(lsi4_u64_or(s.hi, s.lo)) || mag_sc == 0u || mag_sc >= 0x7F800000u) {
        return sticky_superacc_i128_zero();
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
    return scale_u128_by_u32_vk(s, sig24, e_sc, sgn_sc);
}

uint encode_sticky_u128_or_nonfin_to_dtype_int(
    StickySuperAccI128 s128,
    uint sum_nonfin,
    uint zero_neg128,
    uint out_dtype
) {
    StickyAccI64 fin64 = sticky_superacc_i128_to_sticky_i64(s128);
    if (sum_nonfin == 0u && lsi4_i64_is_zero(fin64.acc)) {
        return (zero_neg128 != 0u)
            ? ((out_dtype == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u)
            : 0u;
    }
    return encode_sticky_i64_or_nonfin_to_dtype_int(fin64, sum_nonfin, out_dtype);
}

#endif // LSI4_GPU_VULKAN_FP32_U128_EPILOGUE_GLSL
