// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_BF16_INT_PEEL_UNPACK_GLSL
#define LSI4_GPU_VULKAN_BF16_INT_PEEL_UNPACK_GLSL

// gpu_vulkan/common/bf16_int_peel_unpack.glsl — Shared Pure-Integer Two-Plane BF16 (Subformat 31,
// Phase V.68 Post-Lift INT8 Plane-A + CLZ Octave-Trimmed u16 Plane-B + Non-Duplicating 2-Slot
// Escape Pool) Unpackers, Runtime BFP24 Activation Limb Slicers, Horner Combiner, and StickyAccI64
// Helpers (0 OpTypeFloat, 0 u128, 0 i32 Cross-Width Includes, Universal Vulkan 1.3+).
//
// What this module computes and why the math is exact:
//   1. Canonical 52-word (208-byte) per-64-column runtime BFP24 activation slice record constants
//      (`LSI4_PEEL_ACT_WORDS_PER_BLK64`, `LSI4_PEEL_META_*`) and IEEE-754 non-finite metadata
//      packers/unpackers (`load_float_word_f32_bits_int`, `pack_exp_nf_meta`, `unpack_meta_exp`,
//      `unpack_meta_nf`, `merge_nf_bits`).
//   2. Branchless `clz`-guided octave-trimmed `Plane-B` bit-width helpers (`sub31_clz_octave_shift`,
//      `sub31_clz_octave_bw`, `sub31_qa_word4_bits`), exact two-plane in-window weight reconstructor
//      (`decode_sub31_in_window_z`, mapping `qA == 0` and high-escape sentinel `(|qA| == 127, u == 3)`
//      to `zDense = 0` and all other `(qA, u)` to `zDense = +-(((a << 8) - 128) + (u << sh))` in
//      `[-32640, +32640]`), exact BF16 halfword reconstructor (`decode_sub31_zdense_to_raw16`), and
//      two-limb unpack/extraction helpers (`sub31_extract_zdense_from_two_limb`,
//      `sub31_extract_zdense_from_centered_two_limb`, `center_u8x4_to_s8x4`).
//   3. Runtime activation limb slicer (`slice_bf16_bfp24`), 64-column 4-limb Horner combiner
//      (`combine_limbs_to_i64`), exact `< 2^61` fast block accumulator (`merge_exact_blk_into_sticky_i64`),
//      61-octave (`[-24, +36]`) small-product pre-accumulator (`merge_small_prod_into_sticky_i64`),
//      exact pure-integer BF16 / wide-span StickyAccI64 accumulators (`accum_bf16_pair_exact_i64`),
//      and single final pure-integer StickyAccI64 -> output RNE epilogue (`finalize_peel_sticky_i64_int`).
//
// Lean 4.35.0 Formal Certificates:
//   - proofs/LosslessSparseInt4/IntegerMantissaReductionAndZeroTies.lean::
//     bf16_post_lift_cascade_qa_and_clz_octave_trimmed_rb_exact (Primary Theorem 15),
//     sub31_lane_rb_halfword_prefix_partition_exact,
//     sub31_single_pass_fused_coopmat_verify_and_add2_rmsnorm_i32_exact,
//     bf16_sub31_sint8_coopmat_centered_limb_equivalence_exact (Primary Theorem 13),
//     centered_u8_xor80_sint8_coopmat_bias_hoist_exact,
//     bf16_sub31_act_tail_mask64_and_wide_exact_sticky_i64_exact (Primary Theorem 12),
//     small_prod_61octave_exact_preaccum_no_overflow,
//     two_limb_int8_uint8_dot_exact
//   - proofs/LosslessSparseInt4/DirectMatrixCoreAndSuperacc.lean::sticky_i64_dtype_matched_rne_exact
//   - proofs/LosslessSparseInt4/VulkanPortableRuntime.lean::vulkan_sticky_i64_and_u128_merge_no_overflow_exact.
//
// Used by:
//   - gpu_vulkan/epilogue/{dequant_and_csr_patch, bf16_int_peel_act_slice}.comp
//   - gpu_vulkan/gemv/gemv_bf16_int_peel_dense.comp
//   - gpu_vulkan/gemm/gemm_bf16_int_peel_dense_coop.comp
//
// Calls:
//   - gpu_vulkan/include/{common_types, integer_float_bijections, sticky_int64_accumulator,
//     splitk_epilogue_common}.glsl (strictly zero u128 or i32 cross-width includes).

#include "common_types.glsl"
#include "integer_float_bijections.glsl"
#include "sticky_int64_accumulator.glsl"
#include "splitk_epilogue_common.glsl"

// ============================================================================
// 1. Canonical Runtime BFP24 Activation Slice Record Constants (52 x u32 = 208 B)
//    Layout: [0..15]=b2[16], [16..31]=b1[16], [32..47]=b0[16], [48]=meta,
//            [49]=act_tail_mask_lo32 (half16=0 swizzled 32-col mask),
//            [50]=act_tail_mask_hi32 (half16=1 swizzled 32-col mask), [51]=0u
// ============================================================================

const uint LSI4_PEEL_ACT_WORDS_PER_BLK64 = 52u;
const uint LSI4_PEEL_META_EMAX_MASK      = 0xFFu;
const uint LSI4_PEEL_META_HB0            = 256u;
const uint LSI4_PEEL_META_INX            = 512u;
const uint LSI4_PEEL_META_ACT_TAIL       = 1024u;

// ============================================================================
// 2. Pure-Integer IEEE-754 Word Loader & Non-Finite Metadata Helpers
// ============================================================================

uint load_float_word_f32_bits_int(uint raw_word, uint elem_idx, uint dt) {
    if (dt == LSI4_GPU_DTYPE_F32) {
        return raw_word;
    }
    uint h16 = (raw_word >> ((elem_idx & 1u) << 4u)) & 0xFFFFu;
    return (dt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h16) : bf16_to_f32_bits_int(h16);
}

uint pack_exp_nf_meta(int exp2, uint nf_bits) {
    uint nf_code = 0u;
    if (nf_bits != 0u) {
        nf_code = (nf_bits == 0x7F800000u) ? 1u : ((nf_bits == 0xFF800000u) ? 2u : 3u);
    }
    return (uint(exp2) & 0xFFFFu) | (nf_code << 16u);
}

int unpack_meta_exp(uint meta) {
    return bitfieldExtract(int(meta), 0, 16);
}

uint unpack_meta_nf(uint meta) {
    uint c = meta >> 16u;
    if (c == 0u) return 0u;
    if (c == 1u) return 0x7F800000u;
    if (c == 2u) return 0xFF800000u;
    return 0x7FC00000u;
}

uint merge_nf_bits(uint a, uint b) {
    if (a == 0u) return b;
    if (b == 0u) return a;
    return ieee_nonfin_add_bits_int(a, b);
}

// Isomorphic 2-bit IEEE-754 non-finite sum lattice `{0: finite, 1: +Inf, 2: -Inf, 3: qNaN}`:
// bitwise OR (`code_a | code_b`) matches `ieee_nonfin_add_bits_int` across all 16 cases (`1 | 2 == 3`).
uint nf_bits_to_code2(uint nf_bits) {
    if (nf_bits == 0u) return 0u;
    if (nf_bits == 0x7F800000u) return 1u;
    if (nf_bits == 0xFF800000u) return 2u;
    return 3u;
}

uint nf_code2_to_bits(uint code2) {
    if (code2 == 0u) return 0u;
    if (code2 == 1u) return 0x7F800000u;
    if (code2 == 2u) return 0xFF800000u;
    return 0x7FC00000u;
}

StickyAccI64 merge_sticky_pair_or_zero(StickyAccI64 lhs, StickyAccI64 rhs) {
    if (lsi4_i64_is_zero(rhs.acc)) return lhs;
    if (lsi4_i64_is_zero(lhs.acc)) return rhs;
    return sticky_acc_i64_merge(lhs, rhs);
}

// ============================================================================
// 3. Subformat 31 (Phase V.68) CLZ Octave-Trimmed Plane-B & Two-Limb Helpers
//    Certified by Primary Theorem 15 (IntegerMantissaReductionAndZeroTies.lean)
// ============================================================================

// Branchless `clz32(|qA| - 1)` residual step shift `sh(|qA|) in [0..7]` for `1 <= a <= 127`.
uint sub31_clz_octave_shift(uint a) {
    return (a <= 1u) ? 0u : (uint(findMSB(a - 1u)) + 1u);
}

// Constructive `clz`-guided octave-trimmed `Plane-B` bit-width `bw(|qA|) in [0..8]` for `a in [0..127]`.
uint sub31_clz_octave_bw(uint a) {
    if (a == 0u) return 0u;
    if (a == 127u) return 2u;
    return 8u - sub31_clz_octave_shift(a);
}

// Sum `Plane-B` bit-widths across 4 packed signed INT8 `qA` bytes in `qa_w`.
uint sub31_qa_word4_bits(uint qa_w) {
    int q0 = bitfieldExtract(int(qa_w),  0, 8);
    int q1 = bitfieldExtract(int(qa_w),  8, 8);
    int q2 = bitfieldExtract(int(qa_w), 16, 8);
    int q3 = bitfieldExtract(int(qa_w), 24, 8);
    return sub31_clz_octave_bw(u32_abs_i32(q0))
         + sub31_clz_octave_bw(u32_abs_i32(q1))
         + sub31_clz_octave_bw(u32_abs_i32(q2))
         + sub31_clz_octave_bw(u32_abs_i32(q3));
}

// Sum `Plane-B` bit-widths across all 32 signed INT8 `qA` bytes (`p0..p3`) of one lane.
uint sub31_lane32_total_bits(uvec2 p0, uvec2 p1, uvec2 p2, uvec2 p3) {
    return sub31_qa_word4_bits(p0.x) + sub31_qa_word4_bits(p0.y)
         + sub31_qa_word4_bits(p1.x) + sub31_qa_word4_bits(p1.y)
         + sub31_qa_word4_bits(p2.x) + sub31_qa_word4_bits(p2.y)
         + sub31_qa_word4_bits(p3.x) + sub31_qa_word4_bits(p3.y);
}

// Recover exact in-window `zDense in [-32640, +32640]` from `(qA, a, sh, u)`, mapping `qA == 0`
// and high-escape sentinel `(a == 127 && u == 3)` to `0` (exact `raw16` resides in Section B4).
int decode_sub31_in_window_z(int qa, uint a, uint sh, uint u) {
    if (qa == 0 || (a == 127u && u == 3u)) {
        return 0;
    }
    uint mag = ((a << 8u) - 128u) + (u << sh);
    return (qa < 0) ? -int(mag) : int(mag);
}

// Reconstruct exact 16-bit IEEE-754 BF16 `raw16` from `(et, z_dense)` for in-window elements
// (`decodeSub31ClzOctaveExact`, Primary Theorem 15). Maps `et == 0` or `z_dense == 0` to `0x0000`.
uint decode_sub31_zdense_to_raw16(uint et, int z_dense) {
    if (et == 0u || z_dense == 0) {
        return 0u;
    }
    uint mag = u32_abs_i32(z_dense);
    uint msb = uint(findMSB(mag));
    uint de = 14u - msb;
    uint exp8 = (et - de) & 0xFFu;
    uint mant7 = (mag >> (msb - 7u)) & 0x7Fu;
    return ((z_dense < 0) ? 0x8000u : 0u) | (exp8 << 7u) | mant7;
}

// Center 4 packed unsigned UINT8 bytes (`u in [0..255]`) into 4 packed two's-complement SINT8
// bytes (`u - 128 in [-128..127]`) via bitwise `^ 0x80808080u` (0 cross-lane carry).
uint center_u8x4_to_s8x4(uint u_pk) {
    return u_pk ^ 0x80808080u;
}

// Recover exact `zDense in [-32640, +32640]` at `b5 in [0..31]` from 16 unpacked `(wh, wl)` scalar
// registers (`wl` unsigned UINT8) with zero array spills.
int sub31_extract_zdense_from_two_limb(
    uint b5,
    uint wh0l, uint wl0l, uint wh0h, uint wl0h,
    uint wh1l, uint wl1l, uint wh1h, uint wl1h,
    uint wh2l, uint wl2l, uint wh2h, uint wl2h,
    uint wh3l, uint wl3l, uint wh3h, uint wl3h
) {
    uint w_idx = b5 >> 2u;
    uint sh8 = (b5 & 3u) << 3u;
    uint wh_w = (w_idx < 4u)
        ? ((w_idx < 2u) ? ((w_idx == 0u) ? wh0l : wh0h) : ((w_idx == 2u) ? wh1l : wh1h))
        : ((w_idx < 6u) ? ((w_idx == 4u) ? wh2l : wh2h) : ((w_idx == 6u) ? wh3l : wh3h));
    uint wl_w = (w_idx < 4u)
        ? ((w_idx < 2u) ? ((w_idx == 0u) ? wl0l : wl0h) : ((w_idx == 2u) ? wl1l : wl1h))
        : ((w_idx < 6u) ? ((w_idx == 4u) ? wl2l : wl2h) : ((w_idx == 6u) ? wl3l : wl3h));
    int w_hi = bitfieldExtract(int(wh_w), int(sh8), 8);
    uint w_lo = (wl_w >> sh8) & 0xFFu;
    return shl_i32_safe(w_hi, 8u) + int(w_lo);
}

// ============================================================================
// 4. Runtime BFP24 Activation Limb Slicer, Horner Combiner & StickyAccI64 Helpers
// ============================================================================

// Slice a runtime BF16 halfword into an exact 24-bit BFP24 signed integer relative to `emax`,
// zeroing `> 15`-octave tail columns (`emax - e_eff > 15`) so dense dot evaluates `zDense * x_head`
// while inline tail mask adds exact tail products (`Primary Theorem 12` Lemma 1).
int slice_bf16_bfp24(uint x16, uint e_raw, uint e_eff, uint emax) {
    if (e_eff == 0u || (emax - e_eff) > 15u) return 0;
    uint s = (e_raw == 0u) ? (x16 & 0x7Fu) : (128u | (x16 & 0x7Fu));
    uint m = s << (15u - (emax - e_eff));
    return ((x16 & 0x8000u) != 0u) ? -int(m) : int(m);
}

// Combine 4 int32 limb partial sums (64-col exact integer tile dot) into Lsi4I64 via Horner shifts.
Lsi4I64 combine_limbs_to_i64(int d_h2, int d_h1_l2, int d_h0_l1, int d_l0, bool hb0) {
    Lsi4I64 s64 = lsi4_i64_from_i32(d_h2);
    s64 = horner_step_i64_shl(s64, 8u, lsi4_i64_from_i32(d_h1_l2));
    s64 = horner_step_i64_shl(s64, 8u, lsi4_i64_from_i32(d_h0_l1));
    if (hb0) {
        s64 = horner_step_i64_shl(s64, 8u, lsi4_i64_from_i32(d_l0));
    }
    return s64;
}

// Inline zero-`ctz64` fast check for block products `|blk_val| < 2^44` into `StickyAccI64`.
bool try_fast_blk_accum_i64(
    inout StickyAccI64 cur,
    inout uint sticky_dirty_mask,
    uint t_bit,
    Lsi4I64 blk_val,
    int blk_exp
) {
    if (lsi4_i64_is_zero(blk_val)) {
        return true;
    }
    if (lsi4_i64_is_zero(cur.acc)) {
        cur = StickyAccI64(blk_val, blk_exp);
        sticky_dirty_mask &= ~t_bit;
        return true;
    }
    if ((sticky_dirty_mask & t_bit) == 0u) {
        uint hi_abs = lsi4_u64_hi32(lsi4_u64_abs_i64(cur.acc));
        int diff = blk_exp - cur.exp2;
        if ((hi_abs >> 28u) == 0u && diff >= 0 && diff <= 16) {
            cur.acc = lsi4_i64_add(cur.acc, lsi4_i64_shl_safe(blk_val, uint(diff)));
            return true;
        }
        if (diff >= -28 && diff < 0 && (hi_abs >> (28u - uint(-diff))) == 0u) {
            cur.acc = lsi4_i64_add(lsi4_i64_shl_safe(cur.acc, uint(-diff)), blk_val);
            cur.exp2 = blk_exp;
            return true;
        }
    }
    return false;
}

// Fast bit-exact accumulator for block products `|blk_val| < 2^44` into `StickyAccI64`.
void merge_exact_blk_into_sticky_i64(
    inout StickyAccI64 cur,
    inout uint sticky_dirty_mask,
    uint t_bit,
    Lsi4I64 blk_val,
    int blk_exp
) {
    if ((sticky_dirty_mask & t_bit) == 0u && !lsi4_i64_is_zero(cur.acc)) {
        if ((lsi4_u64_hi32(lsi4_u64_abs_i64(cur.acc)) >> 24u) != 0u) {
            cur = sticky_acc_i64_canonicalize(cur);
        }
    }
    if (try_fast_blk_accum_i64(cur, sticky_dirty_mask, t_bit, blk_val, blk_exp)) {
        return;
    }
    sticky_dirty_mask |= t_bit;
    cur = sticky_acc_i64_merge(cur, StickyAccI64(blk_val, blk_exp));
}

// Inline zero-`ctz64` fast check for small products `|prod_i32| < 2^24` (`BF16 * BF16 <= 65,025`
// and `subfmt 31 z * BF16 <= 8,323,200`), certified by Lean Primary Theorem 12.
bool try_fast_small_prod_accum_i64(
    inout StickyAccI64 cur,
    inout uint sticky_dirty_mask,
    uint t_bit,
    int prod_i32,
    int prod_exp
) {
    if (prod_i32 == 0) {
        return true;
    }
    if (lsi4_i64_is_zero(cur.acc)) {
        cur = StickyAccI64(lsi4_i64_from_i32(prod_i32), prod_exp);
        sticky_dirty_mask &= ~t_bit;
        return true;
    }
    if ((sticky_dirty_mask & t_bit) == 0u) {
        uint hi_abs = lsi4_u64_hi32(lsi4_u64_abs_i64(cur.acc));
        int diff = prod_exp - cur.exp2;
        if ((hi_abs >> 28u) == 0u && diff >= 0 && diff <= 36) {
            cur.acc = lsi4_i64_add(cur.acc, lsi4_i64_shl_safe(lsi4_i64_from_i32(prod_i32), uint(diff)));
            return true;
        }
        if ((hi_abs >> 4u) == 0u && diff >= -24 && diff < 0) {
            cur.acc = lsi4_i64_add(lsi4_i64_shl_safe(cur.acc, uint(-diff)), lsi4_i64_from_i32(prod_i32));
            cur.exp2 = prod_exp;
            return true;
        }
    }
    return false;
}

// Fast 61-octave (`[-24, +36]`) exact unrounded `i64` pre-accumulator for small products `|prod_i32| < 2^24`.
void merge_small_prod_into_sticky_i64(
    inout StickyAccI64 cur,
    inout uint sticky_dirty_mask,
    uint t_bit,
    int prod_i32,
    int prod_exp
) {
    if ((sticky_dirty_mask & t_bit) == 0u && !lsi4_i64_is_zero(cur.acc)) {
        int pre_diff = prod_exp - cur.exp2;
        uint hi_abs = lsi4_u64_hi32(lsi4_u64_abs_i64(cur.acc));
        if (((pre_diff < 0) ? (hi_abs >> 4u) : (hi_abs >> 28u)) != 0u) {
            cur = sticky_acc_i64_canonicalize(cur);
        }
    }
    if (try_fast_small_prod_accum_i64(cur, sticky_dirty_mask, t_bit, prod_i32, prod_exp)) {
        return;
    }
    sticky_dirty_mask |= t_bit;
    cur = sticky_acc_i64_merge(cur, StickyAccI64(lsi4_i64_from_i32(prod_i32), prod_exp));
}

// Exact pure-integer BF16 * BF16 multiply-accumulate into StickyAccI64 (0 floats, 0 u128).
void accum_bf16_pair_exact_i64(
    uint w16,
    uint x16,
    inout StickyAccI64 acc,
    inout uint nonfin
) {
    uint w_exp = (w16 >> 7u) & 0xFFu;
    uint x_exp = (x16 >> 7u) & 0xFFu;
    if (w_exp == 255u || x_exp == 255u) {
        uint tnf = ieee_nonfin_mul_bits_int(w16 << 16u, x16 << 16u);
        nonfin = merge_nf_bits(nonfin, tnf);
        return;
    }
    if ((w16 & 0x7FFFu) == 0u || (x16 & 0x7FFFu) == 0u) {
        return;
    }
    uint w_m = w16 & 0x7Fu;
    uint x_m = x16 & 0x7Fu;
    uint w_sig = (w_exp == 0u) ? w_m : (128u | w_m);
    uint x_sig = (x_exp == 0u) ? x_m : (128u | x_m);
    int w_eff = (w_exp == 0u) ? 1 : int(w_exp);
    int x_eff = (x_exp == 0u) ? 1 : int(x_exp);
    int prod = int(w_sig * x_sig);
    if (((w16 ^ x16) & 0x8000u) != 0u) {
        prod = -prod;
    }
    acc = sticky_acc_i64_merge(acc, sticky_acc_i64_from_i32(prod, w_eff + x_eff - 268));
}

// Fast finite `BF16(w16) * BF16(x16)` accumulate (`|prod| <= 65,025 < 2^24`) via 61-octave pre-accumulator,
// handling rare `w_exp == 255` escape weights (`NaN`/`Inf` in Section B4) without branch divergence on finite blocks.
void accum_bf16_escape_finite_x_i64(
    uint w16,
    uint x16,
    inout StickyAccI64 cur,
    inout uint sticky_dirty_mask,
    uint t_bit,
    inout uint nonfin
) {
    uint w_exp = (w16 >> 7u) & 0xFFu;
    if (w_exp == 255u) {
        nonfin = merge_nf_bits(nonfin, ieee_nonfin_mul_bits_int(w16 << 16u, x16 << 16u));
        return;
    }
    if ((w16 & 0x7FFFu) == 0u || (x16 & 0x7FFFu) == 0u) {
        return;
    }
    uint x_exp = (x16 >> 7u) & 0xFFu;
    uint w_sig = (w_exp == 0u) ? (w16 & 0x7Fu) : (128u | (w16 & 0x7Fu));
    uint x_sig = (x_exp == 0u) ? (x16 & 0x7Fu) : (128u | (x16 & 0x7Fu));
    int w_eff = (w_exp == 0u) ? 1 : int(w_exp);
    int x_eff = (x_exp == 0u) ? 1 : int(x_exp);
    int prod = int(w_sig * x_sig);
    if (((w16 ^ x16) & 0x8000u) != 0u) {
        prod = -prod;
    }
    merge_small_prod_into_sticky_i64(cur, sticky_dirty_mask, t_bit, prod, w_eff + x_eff - 268);
}

// Fast finite `(z * 2^(et - 141)) * BF16(x16)` accumulate (`|prod| <= 8,323,200 < 2^24`) for `> 15`-octave
// activation tail columns (`LSI4_PEEL_META_ACT_TAIL`, `x_exp < 255`), certified by Primary Theorem 12.
void accum_zdense_act_tail_i64(
    int z,
    uint et,
    uint x16,
    inout StickyAccI64 cur,
    inout uint sticky_dirty_mask,
    uint t_bit
) {
    if (z == 0 || (x16 & 0x7FFFu) == 0u) {
        return;
    }
    uint x_exp = (x16 >> 7u) & 0xFFu;
    uint x_sig = (x_exp == 0u) ? (x16 & 0x7Fu) : (128u | (x16 & 0x7Fu));
    int x_eff = (x_exp == 0u) ? 1 : int(x_exp);
    int prod = z * int(x_sig);
    if ((x16 & 0x8000u) != 0u) {
        prod = -prod;
    }
    merge_small_prod_into_sticky_i64(cur, sticky_dirty_mask, t_bit, prod, int(et) + x_eff - 275);
}

// Single final pure-integer StickyAccI64 -> output RNE encoder (0 intermediate floats, 0 double-rounding).
uint finalize_peel_sticky_i64_int(
    StickyAccI64 total_acc,
    uint total_nf,
    uint ps_sig32,
    uint ps_exp_flags,
    uint out_dt,
    bool has_bias,
    uint bias_bits,
    bool accumulate,
    uint prev_bits
) {
    uint ps_flags = (ps_exp_flags >> 16u) & 0xFFFFu;
    int ps_exp2 = bitfieldExtract(int(ps_exp_flags), 0, 16);
    bool unit_ps = (ps_sig32 == 0x80000000u) && (ps_exp2 == 1) && ((ps_flags & ~LSI4_POST_SCALE_FLAG_POW2) == 0u);
    bool ps_is_zero = !unit_ps && ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u || ps_sig32 == 0u);
    uint ps_neg = (!unit_ps && (ps_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
    bool sum_zero = (total_nf == 0u) && lsi4_i64_is_zero(total_acc.acc);
    uint sum_neg = lsi4_i64_is_neg(total_acc.acc) ? 1u : 0u;
    StickyAccI64 scaled = unit_ps
        ? total_acc
        : apply_int_post_scale_sticky_i64(total_acc, ps_sig32 >> 8u, ps_exp2, ps_flags);
    return finalize_sticky_i64_with_optional_addends_int(
        scaled,
        sum_zero ? 1u : 0u,
        sum_neg,
        total_nf,
        ps_neg,
        ps_is_zero ? 1u : 0u,
        0u,
        has_bias,
        bias_bits,
        accumulate,
        prev_bits,
        out_dt
    );
}

#endif // LSI4_GPU_VULKAN_BF16_INT_PEEL_UNPACK_GLSL
