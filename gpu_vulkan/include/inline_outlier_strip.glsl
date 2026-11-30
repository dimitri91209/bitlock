// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_INLINE_OUTLIER_STRIP_GLSL
#define LSI4_GPU_VULKAN_INLINE_OUTLIER_STRIP_GLSL

// gpu_vulkan/include/inline_outlier_strip.glsl — Shared Pure-Integer 32-Lane Dyadic Outlier Strip
// & Compressed Sparse Row Outlier Accumulation Primitives.
//
// What this module computes:
//   1. Exact bitfield extraction and StickyAccI64 multiplication for 128-byte coalesced 32-lane
//      dyadic integer outlier strips (Lsi4DyadicOutlierStrip32: active bit 31, sign bit 30,
//      row_in_tile [29:26], col_in_tile [25:20], exp_biased_u8 [19:12], mant12 [11:0]).
//   2. Pure-integer Compressed Sparse Row outlier product/merge into StickyAccI64 (0 float ops).
//
// Why its math is exact:
//   12-bit integer mant12 * 24-bit integer activation sig24 yields an exact 36-bit product
//   (< 2^36 << 2^62), merged into StickyAccI64 without intermediate floating-point rounding.
//
// Used by:
//   - gpu_vulkan/epilogue/dequant_and_csr_patch.comp
//   - gpu_vulkan/{gemv,gemm,moe,funnel}/*.comp
//
// Calls:
//   - Primitives in gpu_vulkan/include/{common_types, sticky_int64_accumulator,
//     integer_float_bijections}.glsl.

#include "common_types.glsl"
#include "sticky_int64_accumulator.glsl"
#include "integer_float_bijections.glsl"

bool outlier_word_is_active(uint lane_word) {
    return (lane_word & LSI4_OUTLIER_WORD_ACTIVE_BIT) != 0u;
}

uint outlier_word_sign(uint lane_word) {
    return (lane_word >> LSI4_OUTLIER_WORD_SIGN_SHIFT) & 1u;
}

uint outlier_word_row(uint lane_word) {
    return (lane_word >> LSI4_OUTLIER_WORD_ROW_SHIFT) & LSI4_OUTLIER_WORD_ROW_MASK;
}

uint outlier_word_col(uint lane_word) {
    return (lane_word >> LSI4_OUTLIER_WORD_COL_SHIFT) & LSI4_OUTLIER_WORD_COL_MASK;
}

uint outlier_word_exp8(uint lane_word) {
    return (lane_word >> LSI4_OUTLIER_WORD_EXP8_SHIFT) & LSI4_OUTLIER_WORD_EXP8_MASK;
}

uint outlier_word_mant12(uint lane_word) {
    return lane_word & LSI4_OUTLIER_WORD_MANT12_MASK;
}

// Multiply an active dyadic outlier word against an already-unpacked ActDyadicElem in exact i64.
StickyAccI64 eval_dyadic_outlier_word_x_act_elem_i64(
    uint lane_word,
    ActDyadicElem x_el,
    inout uint any_nonfin
) {
    if (!outlier_word_is_active(lane_word)) {
        return sticky_acc_i64_zero();
    }
    uint mant12 = outlier_word_mant12(lane_word);
    if (mant12 == 0u) {
        return sticky_acc_i64_zero();
    }
    if (x_el.nonfin != 0u) {
        any_nonfin = 1u;
        return sticky_acc_i64_zero();
    }
    if (x_el.sig24 == 0u) {
        return sticky_acc_i64_zero();
    }
    uint eb = outlier_word_exp8(lane_word);
    uint p_sign = outlier_word_sign(lane_word) ^ x_el.sign;
    Lsi4U64 prod36 = lsi4_u64_mul_u32_u32(mant12, x_el.sig24);
    int exp2 = (int(eb) - 138) + (x_el.exp_top - 23);
    Lsi4I64 signed_prod = lsi4_i64_from_sign_mag(p_sign != 0u, prod36);
    return StickyAccI64(signed_prod, exp2);
}

// Merge one pure-integer CSR outlier term (wb_f32_bits * xb_f32_bits) into StickyAccI64 + nonfin.
void accum_csr_f32_bits_term_sticky_i64(
    uint wb_bits,
    uint xb_bits,
    inout StickyAccI64 acc,
    inout uint nonfin_bits
) {
    uint xmag = xb_bits & 0x7FFFFFFFu;
    uint wmag = wb_bits & 0x7FFFFFFFu;
    if (xmag >= 0x7F800000u || wmag >= 0x7F800000u) {
        uint tnf = (xmag == 0u || wmag == 0u || xmag > 0x7F800000u || wmag > 0x7F800000u)
            ? 0x7FC00000u
            : (0x7F800000u | ((xb_bits ^ wb_bits) & 0x80000000u));
        if (nonfin_bits == 0u) {
            nonfin_bits = tnf;
        } else {
            uint ma = nonfin_bits & 0x7FFFFFFFu;
            uint mb = tnf & 0x7FFFFFFFu;
            nonfin_bits = (ma > 0x7F800000u) ? (nonfin_bits | 0x00400000u)
                        : ((mb > 0x7F800000u) ? (tnf | 0x00400000u)
                        : ((ma == 0x7F800000u && mb == 0x7F800000u && ((nonfin_bits ^ tnf) >> 31u) != 0u)
                            ? 0x7FC00000u
                            : ((ma == 0x7F800000u) ? nonfin_bits : tnf)));
        }
        return;
    }
    if (xmag == 0u || wmag == 0u || nonfin_bits != 0u) {
        return;
    }
    uint fe = xmag >> 23u;
    uint we = wmag >> 23u;
    uint fs24 = (fe == 0u) ? (xmag & 0x007FFFFFu) : (0x00800000u | (xmag & 0x007FFFFFu));
    uint ws24 = (we == 0u) ? (wmag & 0x007FFFFFu) : (0x00800000u | (wmag & 0x007FFFFFu));
    int p_exp = ((fe == 0u) ? -149 : (int(fe) - 150)) + ((we == 0u) ? -149 : (int(we) - 150));
    Lsi4U64 prod48 = lsi4_u64_mul_u32_u32(ws24, fs24);
    Lsi4I64 signed_prod = lsi4_i64_from_sign_mag(((xb_bits ^ wb_bits) >> 31u) != 0u, prod48);
    acc = sticky_acc_i64_merge(acc, sticky_acc_i64_from_i64(signed_prod, p_exp));
}

#endif // LSI4_GPU_VULKAN_INLINE_OUTLIER_STRIP_GLSL
