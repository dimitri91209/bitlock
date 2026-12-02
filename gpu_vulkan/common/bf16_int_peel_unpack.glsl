// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_BF16_INT_PEEL_UNPACK_GLSL
#define LSI4_GPU_VULKAN_BF16_INT_PEEL_UNPACK_GLSL

// gpu_vulkan/common/bf16_int_peel_unpack.glsl — Shared Pure-Integer Two-Plane BF16 (Subformat 31)
// Unpackers, Runtime BFP16/BFP24 Activation Limb Slicers, Horner Combiner, and StickyAccI64 Helpers
// (0 OpTypeFloat, 0 u128, 0 i32 Cross-Width Includes, Universal Vulkan 1.3+).
//
// What this module computes and why the math is exact:
//   1. Canonical 52-word (208-byte) per-64-column runtime BFP24 activation slice record constants
//      (`LSI4_PEEL_ACT_WORDS_PER_BLK64`, `LSI4_PEEL_META_*`) and IEEE-754 non-finite metadata
//      packers/unpackers (`load_float_word_f32_bits_int`, `pack_exp_nf_meta`, `unpack_meta_exp`,
//      `unpack_meta_nf`, `merge_nf_bits`).
//   2. Branchless SWAR nibble/shift bit-scatter helpers (`expand_nib4_to_bytes`),
//      exact base BF16 halfword reconstruction (`decode_sub31_base_raw16`), zero-multiply
//      Plane-A INT8 draft unpackers (`unpack_sub31_qa1_u8`, `unpack_sub31_qa4_u32`), and two-plane
//      in-window integer weight unpackers (`unpack_sub31_z1_i32`, `unpack_sub31_z4_two_limb`,
//      `unpack_sub31_tile_weights_32col`) splitting `z in [-32640, +32640]` losslessly into
//      `z = 256 * w_hi + w_lo` (`w_hi` INT8, `w_lo` UINT8) with collision-free sentinel `(0, 7) -> 0`.
//   3. Runtime activation limb slicers (`slice_bf16_bfp24`, `slice_bf16_bfp16`), 64-column 4-limb
//      Horner combiner (`combine_limbs_to_i64`), exact `< 2^61` fast block accumulator
//      (`merge_exact_blk_into_sticky_i64`), 61-octave (`[-24, +36]`) small-product pre-accumulator
//      (`merge_small_prod_into_sticky_i64`), and exact pure-integer BF16 / wide-span StickyAccI64
//      accumulators (`accum_bf16_pair_fast_i64`, `accum_z_bf16_fast_i64`, `accum_bf16_pair_exact_i64`,
//      `accum_z_bf16_exact_i64`) with zero intermediate floating-point rounding.
//
// Lean 4.35.0 Formal Certificates:
//   - proofs/LosslessSparseInt4/IntegerMantissaReductionAndZeroTies.lean::
//     bf16_sub31_sint8_coopmat_centered_limb_equivalence_exact (Primary Theorem 13),
//     centered_u8_xor80_sint8_coopmat_bias_hoist_exact,
//     bf16_sub31_act_tail_mask64_and_wide_exact_sticky_i64_exact (Primary Theorem 12),
//     bf16_sub31_three_way_act_tail_bilinear_split_exact,
//     small_prod_61octave_exact_preaccum_no_overflow,
//     bf16_pure_integer_full16_cascade_plane_ab_and_batched_verify_exact (Primary Theorem 10),
//     bf16_int_peel_roundtrip_and_qa_bounds, two_limb_int8_uint8_dot_exact,
//     bf16_int_peel_sub31_patch_word_bijection
//   - proofs/LosslessSparseInt4/DirectMatrixCoreAndSuperacc.lean::sticky_i64_dtype_matched_rne_exact
//   - proofs/LosslessSparseInt4/VulkanPortableRuntime.lean::vulkan_sticky_i64_and_u128_merge_no_overflow_exact.
//
// Used by:
//   - gpu_vulkan/epilogue/{dequant_and_csr_patch, bf16_int_peel_act_slice, bf16_int_peel_patch_epilogue}.comp
//   - gpu_vulkan/gemv/{gemv_bf16_int_peel_draft, gemv_bf16_int_peel_dense}.comp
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

// Compact pure-integer float-word loader for bias / accumulate epilogue (0 floats).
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

// ============================================================================
// 3. Subformat 31 SWAR Bit-Scatter, Base BF16 Decode, Plane-A qA & Two-Limb Unpack
// ============================================================================

// SWAR bit-scatter: expand 4 nibbles of u16 `n4` into 4 bytes [b0, b1, b2, b3] of u32 (0 carries).
uint expand_nib4_to_bytes(uint n4) {
    uint t = (n4 & 0x00FFu) | ((n4 & 0xFF00u) << 8u);
    return (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4u);
}

// Reconstruct the in-window IEEE-754 BF16 16-bit halfword from subformat 31 `(e_top_exp8, sm_hi4, m_lo4, de3)`,
// mapping zero-row (`e_top_exp8 == 0`) and collision-free sentinel `(sm_hi4 == 0, de3 == 7)` to `0x0000`.
// Certified by Lean Primary Theorem 10 (`bf16_int_peel_roundtrip_and_qa_bounds`).
uint decode_sub31_base_raw16(uint e_top_exp8, uint sm_hi4, uint m_lo4, uint de3) {
    return (e_top_exp8 == 0u || (sm_hi4 == 0u && de3 == 7u))
        ? 0u
        : (((sm_hi4 >> 3u) << 15u) | (((e_top_exp8 - de3) & 0xFFu) << 7u) | ((sm_hi4 & 7u) << 4u) | m_lo4);
}

// Branchless unpack of 1 signed INT8 qA value from Plane-A `(sm_hi4, de3)`.
uint unpack_sub31_qa1_u8(uint sm, uint de3) {
    uint mag = (((136u + ((sm & 7u) << 4u)) >> de3) + 1u) >> 1u;
    int q = ((sm & 8u) != 0u) ? -int(mag) : int(mag);
    return ((sm | (de3 ^ 7u)) == 0u) ? 0u : (uint(q) & 0xFFu);
}

// Zero-multiply branchless 4-byte SWAR unpack of 4 signed INT8 qA values from Plane-A
// `(sm_hi4, de_hi2, de_b0)`. Since `num_j in [136..248]`, `sh_j >> 1 == 0` iff `de_j == 7`, so
// `sm_j | (sh_j >> 1) in [0..127]` vanishes iff `(sm_j == 0, de_j == 7)` and yields `round_j = 0`
// (`(1 + 0) >> 1 = 0`) on the sentinel and `round_j = 1` on all 127 non-sentinel pairs (`0` carries).
uint unpack_sub31_qa4_u32(uint nibs4, uint hi2_4, uint b0_4) {
    uint sm_b = expand_nib4_to_bytes(nibs4);
    uint de0 = ((hi2_4 << 1u) & 6u) | (b0_4 & 1u);
    uint de1 = ((hi2_4 >> 1u) & 6u) | ((b0_4 >> 1u) & 1u);
    uint de2 = ((hi2_4 >> 3u) & 6u) | ((b0_4 >> 2u) & 1u);
    uint de3 = ((hi2_4 >> 5u) & 6u) | ((b0_4 >> 3u) & 1u);
    uint num_b = 0x88888888u | ((sm_b & 0x07070707u) << 4u);
    uint sh_b = ((num_b & 0xFFu) >> de0)
              | (((num_b & 0x0000FF00u) >> de1) & 0x0000FF00u)
              | (((num_b & 0x00FF0000u) >> de2) & 0x00FF0000u)
              | ((num_b >> de3) & 0xFF000000u);
    uint sh_half = (sh_b >> 1u) & 0x7F7F7F7Fu;
    uint round_b = (((sm_b | sh_half) + 0x7F7F7F7Fu) >> 7u) & 0x01010101u;
    uint mag_b = ((sh_b + round_b) >> 1u) & 0x7F7F7F7Fu;
    uint sbit = (sm_b >> 3u) & 0x01010101u;
    uint smask = (sbit << 8u) - sbit;
    return (mag_b ^ smask) + sbit;
}

// Branchless unpack of 1 exact in-window integer weight `z in [-32640, 32640]`.
int unpack_sub31_z1_i32(uint sm, uint ml, uint de3) {
    uint mant7 = ((sm & 7u) << 4u) | ml;
    int mag = int((128u + mant7) << (7u - de3));
    int z = ((sm & 8u) != 0u) ? -mag : mag;
    return ((sm | (de3 ^ 7u)) == 0u) ? 0 : z;
}

// Zero-multiply branchless 4-byte / dual-u16 SWAR unpack of 4 exact in-window integer weights
// `z in [-32640, 32640]` into `w_hi_pk` (4x INT8 `z >> 8`) and `w_lo_pk` (4x UINT8 `z & 0xFF`)
// with zero cross-lane carry. Certified by Lean Primary Theorem 10 (`two_limb_int8_uint8_dot_exact`).
void unpack_sub31_z4_two_limb(
    uint sm_nibs4,
    uint lo_nibs4,
    uint hi2_4,
    uint b0_4,
    out uint w_hi_pk,
    out uint w_lo_pk
) {
    uint sm_b = expand_nib4_to_bytes(sm_nibs4);
    uint ml_b = expand_nib4_to_bytes(lo_nibs4);
    uint hi2_inv = ~hi2_4;
    uint b0_inv = ~b0_4;
    uint sh0 = ((hi2_inv << 1u) & 6u) | (b0_inv & 1u);
    uint sh1 = ((hi2_inv >> 1u) & 6u) | ((b0_inv >> 1u) & 1u);
    uint sh2 = ((hi2_inv >> 3u) & 6u) | ((b0_inv >> 2u) & 1u);
    uint sh3 = ((hi2_inv >> 5u) & 6u) | ((b0_inv >> 3u) & 1u);
    uint sh_pack = sh0 | (sh1 << 8u) | (sh2 << 16u) | (sh3 << 24u);
    uint sent_not = ((sm_b | sh_pack) + 0x7F7F7F7Fu) & 0x80808080u;
    uint keep_mask = (sent_not << 1u) - (sent_not >> 7u);
    uint sig8_b = (0x80808080u | ((sm_b & 0x07070707u) << 4u) | ml_b) & keep_mask;
    uint sig8_hi = sig8_b >> 8u;
    uint mag_02 = ((sig8_b & 0xFFu) << sh0) | ((sig8_b & 0x00FF0000u) << sh2);
    uint mag_13 = ((sig8_hi & 0xFFu) << sh1) | ((sig8_hi & 0x00FF0000u) << sh3);
    uint sbit_02 = (sm_b >> 3u) & 0x00010001u;
    uint sbit_13 = (sm_b >> 11u) & 0x00010001u;
    uint z_02 = (mag_02 ^ ((sbit_02 << 16u) - sbit_02)) + sbit_02;
    uint z_13 = (mag_13 ^ ((sbit_13 << 16u) - sbit_13)) + sbit_13;
    w_lo_pk = (z_02 & 0x00FF00FFu) | ((z_13 & 0x00FF00FFu) << 8u);
    w_hi_pk = ((z_02 >> 8u) & 0x00FF00FFu) | (z_13 & 0xFF00FF00u);
}

// Unconditional single-pass unpack of all 32 in-window weights for one half16 into 16 scalar
// registers (`0` internal branch so Mesa `nir_opt_sink` never sinks Plane-A/B GDDR6 loads behind
// `scale_a` `s_wait_loadcnt 0x0`; callers gate accumulation on `valid_w`).
void unpack_sub31_tile_weights_32col(
    uvec2 v_sm01, uvec2 v_sm23, uvec2 v_ml01, uvec2 v_ml23, uvec2 v_dh, uint db0,
    out uint wh0l, out uint wl0l, out uint wh0h, out uint wl0h,
    out uint wh1l, out uint wl1l, out uint wh1h, out uint wl1h,
    out uint wh2l, out uint wl2l, out uint wh2h, out uint wl2h,
    out uint wh3l, out uint wl3l, out uint wh3h, out uint wl3h
) {
    unpack_sub31_z4_two_limb(v_sm01.x & 0xFFFFu, v_ml01.x & 0xFFFFu, v_dh.x & 0xFFu,          db0 & 0xFu,          wh0l, wl0l);
    unpack_sub31_z4_two_limb(v_sm01.x >> 16u,    v_ml01.x >> 16u,    (v_dh.x >> 8u) & 0xFFu,  (db0 >> 4u) & 0xFu,  wh0h, wl0h);
    unpack_sub31_z4_two_limb(v_sm01.y & 0xFFFFu, v_ml01.y & 0xFFFFu, (v_dh.x >> 16u) & 0xFFu, (db0 >> 8u) & 0xFu,  wh1l, wl1l);
    unpack_sub31_z4_two_limb(v_sm01.y >> 16u,    v_ml01.y >> 16u,    v_dh.x >> 24u,           (db0 >> 12u) & 0xFu, wh1h, wl1h);
    unpack_sub31_z4_two_limb(v_sm23.x & 0xFFFFu, v_ml23.x & 0xFFFFu, v_dh.y & 0xFFu,          (db0 >> 16u) & 0xFu, wh2l, wl2l);
    unpack_sub31_z4_two_limb(v_sm23.x >> 16u,    v_ml23.x >> 16u,    (v_dh.y >> 8u) & 0xFFu,  (db0 >> 20u) & 0xFu, wh2h, wl2h);
    unpack_sub31_z4_two_limb(v_sm23.y & 0xFFFFu, v_ml23.y & 0xFFFFu, v_dh.y >> 16u & 0xFFu,   (db0 >> 24u) & 0xFu, wh3l, wl3l);
    unpack_sub31_z4_two_limb(v_sm23.y >> 16u,    v_ml23.y >> 16u,    v_dh.y >> 24u,           db0 >> 28u,          wh3h, wl3h);
}

// Center 4 packed unsigned UINT8 bytes (`u in [0..255]`) into 4 packed two's-complement SINT8
// bytes (`u - 128 in [-128..127]`) via bitwise `^ 0x80808080u` (0 cross-lane carry).
// Certified by Lean Primary Theorem 13 (`centered_u8_xor80_sint8_coopmat_bias_hoist_exact`, Clause i).
uint center_u8x4_to_s8x4(uint u_pk) {
    return u_pk ^ 0x80808080u;
}

// ============================================================================
// 4. Runtime BFP24 / BFP16 Activation Limb Slicers, Horner Combiner & StickyAccI64 Helpers
// ============================================================================

// Slice a runtime BF16 halfword into an exact 24-bit BFP24 signed integer relative to `emax`,
// zeroing `> 15`-octave tail columns (`emax - e_eff > 15`) so Stage 2 evaluates `w_dense * x_head`
// while Stage 3 adds exact tail products via `act_tail_mask64` (Primary Theorem 12 Lemma 1).
int slice_bf16_bfp24(uint x16, uint e_raw, uint e_eff, uint emax) {
    if (e_eff == 0u || (emax - e_eff) > 15u) return 0;
    uint s = (e_raw == 0u) ? (x16 & 0x7Fu) : (128u | (x16 & 0x7Fu));
    uint m = s << (15u - (emax - e_eff));
    return ((x16 & 0x8000u) != 0u) ? -int(m) : int(m);
}

// Branchless runtime BF16 -> 16-bit BFP16 signed integer slicer relative to `emax` (Plane-A draft):
// `s in [0..255]`, so `(s << 7) in [0..32640] < 2^15`; shifting `(s << 7) >> min(d, 15)` unifies
// `d <= 7` (`<< (7 - d)`), `8 <= d <= 14` (`>> (d - 7)`), `d >= 15` (`0`), and `e_eff == 0` (`0`)
// with zero divergent branches.
int slice_bf16_bfp16(uint x16, uint e_eff, uint emax) {
    uint d = min(emax - e_eff, 15u);
    uint s = (e_eff == 0u) ? 0u : ((((x16 & 0x7F80u) == 0u) ? 0u : 128u) | (x16 & 0x7Fu));
    int m = int((s << 7u) >> d);
    return ((x16 & 0x8000u) != 0u) ? -m : m;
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

// Inline zero-`ctz64` fast check for block products `|blk_val| < 2^44` into `StickyAccI64`,
// certified by `VulkanPortableRuntime.lean::stickySignMagMergeCore_exact` (`W = 62`, `r.fits = true`,
// `r.shrOvf = 0`) and `two_limb_int8_uint8_dot_exact` (`64 * 32640 * (2^23 - 1) < 2^44`):
//   - If `0 <= diff <= 16` and `|cur.acc| < 2^60` (`(hi_abs >> 28) == 0`), `|cur + blk_val * 2^diff| < 2^61`;
//   - If `-28 <= diff < 0` and `|cur.acc| < 2^(60 - (-diff))` (`(hi_abs >> (28 - (-diff))) == 0`),
//     `|cur * 2^(-diff) + blk_val| < 2^60 + 2^44 < 2^61`.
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

// Fast bit-exact accumulator for block products `|blk_val| < 2^44` into `StickyAccI64`:
// Tries `try_fast_blk_accum_i64` first (`0` `ctz64`/`clz64`), opportunistically strips trailing zeros
// once if `(hi_abs >> 16) != 0`, and otherwise transitions seamlessly to `sticky_acc_i64_merge`.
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
// and `subfmt 31 z * BF16 <= 8,323,200`), certified by Lean Primary Theorem 12
// (`small_prod_61octave_exact_preaccum_no_overflow`, Clauses 2 & 3).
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

// Fast 61-octave (`[-24, +36]`) exact unrounded `i64` pre-accumulator for small products
// `|prod_i32| < 2^24`, certified by Lean Primary Theorem 12 (`small_prod_61octave_exact_preaccum_no_overflow`).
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

// Fast 61-octave pure-integer BF16 * BF16 multiply-accumulate into StickyAccI64 (0 floats, 0 u128).
void accum_bf16_pair_fast_i64(
    uint w16,
    uint x16,
    uint t_bit,
    inout uint sticky_dirty_mask,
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
    merge_small_prod_into_sticky_i64(acc, sticky_dirty_mask, t_bit, prod, w_eff + x_eff - 268);
}

// Fast 61-octave pure-integer `(z * 2^(et - 141)) * BF16(x16)` accumulate for `act_tail_mask64` & `inx` columns.
void accum_z_bf16_fast_i64(
    int z,
    uint et,
    uint x16,
    uint t_bit,
    inout uint sticky_dirty_mask,
    inout StickyAccI64 acc,
    inout uint nonfin
) {
    uint x_exp = (x16 >> 7u) & 0xFFu;
    if (x_exp == 255u) {
        uint w_bits = (z == 0) ? 0u : ((z < 0) ? 0xBF800000u : 0x3F800000u);
        uint tnf = ieee_nonfin_mul_bits_int(w_bits, x16 << 16u);
        nonfin = merge_nf_bits(nonfin, tnf);
        return;
    }
    if (z == 0 || (x16 & 0x7FFFu) == 0u) {
        return;
    }
    uint x_m = x16 & 0x7Fu;
    uint x_sig = (x_exp == 0u) ? x_m : (128u | x_m);
    int x_eff = (x_exp == 0u) ? 1 : int(x_exp);
    int prod = z * int(x_sig);
    if ((x16 & 0x8000u) != 0u) {
        prod = -prod;
    }
    merge_small_prod_into_sticky_i64(acc, sticky_dirty_mask, t_bit, prod, int(et) + x_eff - 275);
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

// Exact pure-integer `(z * 2^(et - 141)) * BF16(x16)` accumulate for rare wide-span (>15 oct) blocks.
void accum_z_bf16_exact_i64(
    int z,
    uint et,
    uint x16,
    inout StickyAccI64 acc,
    inout uint nonfin
) {
    uint x_exp = (x16 >> 7u) & 0xFFu;
    if (x_exp == 255u) {
        uint w_bits = (z == 0) ? 0u : ((z < 0) ? 0xBF800000u : 0x3F800000u);
        uint tnf = ieee_nonfin_mul_bits_int(w_bits, x16 << 16u);
        nonfin = merge_nf_bits(nonfin, tnf);
        return;
    }
    if (z == 0 || (x16 & 0x7FFFu) == 0u) {
        return;
    }
    uint x_m = x16 & 0x7Fu;
    uint x_sig = (x_exp == 0u) ? x_m : (128u | x_m);
    int x_eff = (x_exp == 0u) ? 1 : int(x_exp);
    int prod = z * int(x_sig);
    if ((x16 & 0x8000u) != 0u) {
        prod = -prod;
    }
    acc = sticky_acc_i64_merge(acc, sticky_acc_i64_from_i32(prod, int(et) + x_eff - 275));
}

#endif // LSI4_GPU_VULKAN_BF16_INT_PEEL_UNPACK_GLSL
