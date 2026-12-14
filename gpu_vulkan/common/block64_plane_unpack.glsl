// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_BLOCK64_PLANE_UNPACK_GLSL
#define LSI4_GPU_VULKAN_BLOCK64_PLANE_UNPACK_GLSL

// gpu_vulkan/common/block64_plane_unpack.glsl — Single Canonical Pure-Integer Version 0.3
// Block-64, Two-Plane ENC_SPLIT3_BF16, H_64 Sign-Flip / Rotated CSR, Companion Scale/Zero-Point,
// and Unified Swizzled+Block64 Element Unpacker Header (Core Rule 2, Core Rule 4 & Core Rule 14;
// 0 OpTypeFloat, 0 u128 Symbols, 0 Bulk D2H Re-Encode).
//
// What this module computes:
//   1. Bounds-safe word/halfword/byte/bitstream loaders parameterized by a generic `READ_U32`
//      accessor so SSBO shaders (`embed_gather.comp`, `gemv_float_strict_fallback.comp`,
//      `gemm_dyadic_strict_fallback.comp`) and BDA/Slab MoE shaders (`moe_dyadic_strict_fallback.comp`)
//      share one single implementation (`Core Rule 2`).
//   2. Pure-integer `StickyAccI64` element decoders for every `block_size == 64` encoding in
//      `cascade_selector.rs::decode_block64_values_with_native`:
//        - `ENC_ZERO_SENTINEL` (63), `ENC_PASSTHROUGH` (23), `ENC_{BF16,F16,F32}_CAST` (27..29),
//        - `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` (9) across `FP8 E4M3`/`FP8 E5M2`/`BF16`/`FP16`/`FP32`/`FP64`
//          (`DyadicOctaveBijection.lean`, `ZeroDivergenceExpDeltaAndFunnel.lean`),
//        - Single-plane midpoint & two-plane `ENC_SPLIT3_BF16` (18) across `BF16`/`FP16`/`FP32`/`FP64`
//          reading `Plane-B` from `READ_PLANE_B` when `PLANE_B_SPLIT` is set else `READ_PLANES`
//          (`ZeroDivergenceExpDeltaAndFunnel.lean:395, 586`),
//        - `ENC_SPARSE_2OF4` (10) (`INT4` & `NVFP4`, `Sparse2of4AndCoalescing.lean`),
//        - `ENC_H64_SLICE1_INT4` (24), `ENC_E2M1_PAIR_SPLIT` (5), `ENC_ASYM_AFFINE_INT4` (4),
//        - `ENC_FINE_SLICE_2OF4` (20) (`Hadamard64AndResidualPeeling.lean:901`),
//        - `ENC_MIXED_S4_U4` (1), `ENC_BALANCED_DUAL_S4` (2), `ENC_UNSIGNED_MID_RISER` (3)
//          (`Hadamard64AndResidualPeeling.lean:1024`),
//        - `ENC_NF4_LUT_Q16` (6), `ENC_FP8_POS_COMPACT_5B/6B` (7, 8) (`Hadamard64AndResidualPeeling.lean:928`),
//        - `ENC_COMPACT_DELTA_INT8` (19), `ENC_INT8_SCALED` (25), and `ENC_FP8_CAST` (26).
//   3. Unified `LSI4_DECODE_V3_ANY_ELEM_STICKY` dispatcher handling pure swizzled Wave32 tiles
//      (`subfmt 0..31`), pure `block64` planes, and mixed `swizzled + block64` (`0xFF` fallback)
//      in exact `StickyAccI64`, plus companion `(scale, qzero, g_idx)`, `sign_mask`/`sign_seed`,
//      `H_64` `CSR` (`uvec2` `f64` bits), and exact `StickyAccI64 * StickyAccI64` product helpers.
//
// Used by:
//   - gpu_vulkan/funnel/embed_gather.comp
//   - gpu_vulkan/gemv/gemv_float_strict_fallback.comp
//   - gpu_vulkan/gemm/gemm_dyadic_strict_fallback.comp
//   - gpu_vulkan/moe/moe_dyadic_strict_fallback.comp
//
// Calls:
//   - gpu_vulkan/include/{common_types, sticky_int64_accumulator, integer_float_bijections,
//     splitk_epilogue_common}.glsl
//   - gpu_vulkan/common/{storage_accessors, packed_float_unpack, swizzled_tile_unpack}.glsl.

#include "common_types.glsl"
#include "sticky_int64_accumulator.glsl"
#include "integer_float_bijections.glsl"
#include "splitk_epilogue_common.glsl"
#include "storage_accessors.glsl"
#ifndef LSI4_VK_ENABLE_SUB30_UNPACK
#define LSI4_VK_ENABLE_SUB30_UNPACK 1
#endif
#include "packed_float_unpack.glsl"
#include "swizzled_tile_unpack.glsl"

// ============================================================================
// 1. Generic `READ_U32`-Parameterized Bounds-Safe Byte / Halfword / Word / Bitstream Loaders
// ============================================================================

#define LSI4_BLK64_LOAD_BYTE_SAFE(READ_U32, byte_len, byte_off, out_b) \
    do { \
        uint _bo_b = (byte_off); \
        uint _bl_b = (byte_len); \
        uint _mw_b = (_bl_b + 3u) >> 2u; \
        uint _wi_b = _bo_b >> 2u; \
        uint _w_b = (_mw_b > 0u && _wi_b < _mw_b) ? READ_U32(_wi_b) : 0u; \
        (out_b) = (_bo_b < _bl_b) ? ((_w_b >> ((_bo_b & 3u) << 3u)) & 0xFFu) : 0u; \
    } while (false)

#define LSI4_BLK64_LOAD_U16_SAFE(READ_U32, byte_len, byte_off, out_u16) \
    do { \
        uint _lo_u16 = 0u; \
        uint _hi_u16 = 0u; \
        LSI4_BLK64_LOAD_BYTE_SAFE(READ_U32, (byte_len), (byte_off), _lo_u16); \
        LSI4_BLK64_LOAD_BYTE_SAFE(READ_U32, (byte_len), (byte_off) + 1u, _hi_u16); \
        (out_u16) = _lo_u16 | (_hi_u16 << 8u); \
    } while (false)

#define LSI4_BLK64_LOAD_U32_SAFE(READ_U32, byte_len, byte_off, out_u32) \
    do { \
        uint _bo_w = (byte_off); \
        uint _bl_w = (byte_len); \
        uint _mw_w = (_bl_w + 3u) >> 2u; \
        uint _w0_w = _bo_w >> 2u; \
        uint _lo_w = (_mw_w > 0u && _w0_w < _mw_w) ? READ_U32(_w0_w) : 0u; \
        uint _hi_w = (_w0_w + 1u < _mw_w) ? READ_U32(_w0_w + 1u) : 0u; \
        uint _rem_w = _bo_w & 3u; \
        uint _val_w = (_rem_w == 0u) ? _lo_w : ((_lo_w >> (_rem_w * 8u)) | (_hi_w << ((4u - _rem_w) * 8u))); \
        (out_u32) = (_bo_w < _bl_w) ? _val_w : 0u; \
    } while (false)

#define LSI4_BLK64_EXTRACT_BITS_SAFE(READ_U32, byte_len, base_byte_off, bit_pos, bw, out_bits) \
    do { \
        uint _bw_eb = (bw); \
        if (_bw_eb == 0u) { \
            (out_bits) = 0u; \
        } else { \
            uint _bp_eb = (base_byte_off) + ((bit_pos) >> 3u); \
            uint _bsh_eb = (bit_pos) & 7u; \
            uint _lo_eb = 0u; \
            LSI4_BLK64_LOAD_U32_SAFE(READ_U32, (byte_len), _bp_eb, _lo_eb); \
            uint _raw_eb = _lo_eb; \
            if (_bsh_eb != 0u) { \
                uint _hib_eb = 0u; \
                if (_bsh_eb + _bw_eb > 32u) { \
                    LSI4_BLK64_LOAD_BYTE_SAFE(READ_U32, (byte_len), _bp_eb + 4u, _hib_eb); \
                } \
                _raw_eb = (_lo_eb >> _bsh_eb) | (_hib_eb << (32u - _bsh_eb)); \
            } \
            uint _msk_eb = (_bw_eb >= 32u) ? 0xFFFFFFFFu : ((1u << _bw_eb) - 1u); \
            (out_bits) = _raw_eb & _msk_eb; \
        } \
    } while (false)

#define LSI4_BLK64_LOAD_TILE_SCALE_BITS(READ_U32, sc_base_word, scale_fmt, row16, slot, out_bits) \
    do { \
        uint _sf_ts = (scale_fmt); \
        uint _r_ts = (row16); \
        uint _sl_ts = (slot); \
        uint _bw_ts = (sc_base_word); \
        if (_sf_ts == LSI4_GPU_TILE_SCALE_BF16_16 || (_sf_ts == LSI4_GPU_TILE_SCALE_BF16_PAIR_16 && _sl_ts != 2u)) { \
            if (_sf_ts == LSI4_GPU_TILE_SCALE_BF16_16 && _sl_ts != 0u) { \
                (out_bits) = 0u; \
            } else { \
                uint _base_ts = (_sl_ts == 1u) ? 8u : 0u; \
                uint _w_ts = READ_U32(_bw_ts + _base_ts + (_r_ts >> 1u)); \
                uint _h_ts = (_w_ts >> ((_r_ts & 1u) << 4u)) & 0xFFFFu; \
                (out_bits) = bf16_to_f32_bits_int(_h_ts); \
            } \
        } else if (_sf_ts == LSI4_GPU_TILE_SCALE_F32_16 || (_sf_ts == LSI4_GPU_TILE_SCALE_F32_AFFINE_16 && _sl_ts != 1u)) { \
            if (_sf_ts == LSI4_GPU_TILE_SCALE_F32_16 && _sl_ts != 0u) { \
                (out_bits) = 0u; \
            } else { \
                uint _base_ts = (_sl_ts == 2u) ? 16u : 0u; \
                (out_bits) = READ_U32(_bw_ts + _base_ts + _r_ts); \
            } \
        } else { \
            (out_bits) = (_sf_ts == LSI4_GPU_TILE_SCALE_NONE && _sl_ts == 0u) ? 0x3F800000u : 0u; \
        } \
    } while (false)

// ============================================================================
// 2. Pure-Integer 64-Bit Bitmask & StickyAccI64 Unpack / Scale / Multiply Primitives
// ============================================================================

uint mask64_test_bit_u32_pair(uint lo, uint hi, uint bit_idx) {
    return (bit_idx < 32u) ? ((lo >> bit_idx) & 1u) : ((hi >> (bit_idx - 32u)) & 1u);
}

uint mask64_popcnt_below_u32_pair(uint lo, uint hi, uint bit_idx) {
    if (bit_idx == 0u) return 0u;
    if (bit_idx < 32u) {
        return uint(bitCount(lo & ((1u << bit_idx) - 1u)));
    }
    uint c_lo = uint(bitCount(lo));
    if (bit_idx == 32u) return c_lo;
    return c_lo + uint(bitCount(hi & ((1u << (bit_idx - 32u)) - 1u)));
}

void unpack_f32_bits_to_sticky_with_flags(
    uint fb,
    out StickyAccI64 acc_out,
    out uint nf_out,
    out uint neg_zero_out
) {
    uint mag = fb & 0x7FFFFFFFu;
    if (mag >= 0x7F800000u) {
        acc_out = sticky_acc_i64_zero();
        nf_out = fb;
        neg_zero_out = 0u;
    } else if (mag == 0u) {
        acc_out = sticky_acc_i64_zero();
        nf_out = 0u;
        neg_zero_out = fb >> 31u;
    } else {
        acc_out = unpack_ieee_f32_bits_to_sticky_i64(fb);
        nf_out = 0u;
        neg_zero_out = 0u;
    }
}

void unpack_f64_bits_to_sticky_with_flags(
    uvec2 raw64,
    out StickyAccI64 acc_out,
    out uint nf_out,
    out uint neg_zero_out
) {
    uint sgn;
    Lsi4U64 sig53;
    int exp2;
    unpack_ieee_f64_bits_to_dyadic53_int(raw64, sgn, sig53, exp2, nf_out);
    if (nf_out != 0u) {
        acc_out = sticky_acc_i64_zero();
        neg_zero_out = 0u;
    } else if (lsi4_u64_is_zero(sig53)) {
        acc_out = sticky_acc_i64_zero();
        neg_zero_out = sgn;
    } else {
        acc_out = sticky_acc_i64_from_i64(lsi4_i64_from_sign_mag(sgn != 0u, sig53), exp2);
        neg_zero_out = 0u;
    }
}

StickyAccI64 scale_sticky_i64_by_f32_bits_exact(
    StickyAccI64 v,
    uint sc_bits,
    inout uint nf_io,
    inout uint neg_zero_io
) {
    if (nf_io != 0u) return sticky_acc_i64_zero();
    uint sc_mag = sc_bits & 0x7FFFFFFFu;
    uint sc_sgn = sc_bits >> 31u;
    if (sc_mag >= 0x7F800000u) {
        uint lhs = lsi4_i64_is_zero(v.acc)
            ? (neg_zero_io << 31u)
            : (lsi4_i64_is_neg(v.acc) ? 0xBF800000u : 0x3F800000u);
        nf_io = ieee_nonfin_mul_bits_int(lhs, sc_bits);
        neg_zero_io = 0u;
        return sticky_acc_i64_zero();
    }
    if (sc_mag == 0u || lsi4_i64_is_zero(v.acc)) {
        uint v_sgn = lsi4_i64_is_zero(v.acc) ? neg_zero_io : (lsi4_i64_is_neg(v.acc) ? 1u : 0u);
        neg_zero_io = v_sgn ^ sc_sgn;
        return sticky_acc_i64_zero();
    }
    neg_zero_io = 0u;
    if (sc_bits == 0x3F800000u) return v;
    uint sig24, fl, nf_dummy;
    int e2;
    decompose_f32_bits_to_post_scale_int(sc_bits, sig24, e2, fl, nf_dummy);
    return apply_int_post_scale_sticky_i64(v, sig24, e2, fl);
}

void merge_f64_bits_addend_into_sticky_i64(
    uvec2 raw64,
    inout StickyAccI64 acc_io,
    inout uint nf_io,
    inout uint nz_io
) {
    StickyAccI64 add_acc;
    uint add_nf, add_nz;
    unpack_f64_bits_to_sticky_with_flags(raw64, add_acc, add_nf, add_nz);
    if (nf_io != 0u || add_nf != 0u) {
        uint lhs = (nf_io != 0u)
            ? nf_io
            : (lsi4_i64_is_zero(acc_io.acc)
                ? (nz_io << 31u)
                : (lsi4_i64_is_neg(acc_io.acc) ? 0xBF800000u : 0x3F800000u));
        uint rhs = (add_nf != 0u)
            ? add_nf
            : (lsi4_i64_is_zero(add_acc.acc)
                ? (add_nz << 31u)
                : (lsi4_i64_is_neg(add_acc.acc) ? 0xBF800000u : 0x3F800000u));
        nf_io = ieee_nonfin_add_bits_int(lhs, rhs);
        acc_io = sticky_acc_i64_zero();
        nz_io = 0u;
    } else if (lsi4_i64_is_zero(add_acc.acc)) {
        if (lsi4_i64_is_zero(acc_io.acc)) {
            nz_io = nz_io | add_nz;
        }
    } else {
        acc_io = sticky_acc_i64_merge(acc_io, add_acc);
        if (lsi4_i64_is_zero(acc_io.acc)) {
            nz_io = 0u;
        }
    }
}

void apply_comp_zp_and_scale_to_elem_sticky_i64(
    inout StickyAccI64 w_acc,
    inout uint w_nf,
    inout uint w_nz,
    bool apply_zp,
    int zp,
    bool apply_sc,
    uint sc_bits
) {
    if (apply_zp && zp != 0 && w_nf == 0u) {
        w_acc = sticky_acc_i64_merge(w_acc, sticky_acc_i64_from_i64(lsi4_i64_from_i32(-zp), 0));
        if (!lsi4_i64_is_zero(w_acc.acc)) {
            w_nz = 0u;
        }
    }
    if (apply_sc) {
        w_acc = scale_sticky_i64_by_f32_bits_exact(w_acc, sc_bits, w_nf, w_nz);
    }
}

// Multiply two exact StickyAccI64 operands into 124-bit unsigned `(prod_hi, prod_lo)` parts
// (`0` u128 header symbols; StickyAccI64 callers fold via `fold_prod128_to_sticky_i64`, while
// isolated FP32/MoE-F32 shaders pass `(prod_sgn, prod_hi, prod_lo, prod_exp)` to their superacc).
void mul_sticky_i64_pair_to_prod128(
    StickyAccI64 w_acc,
    uint w_nf,
    uint w_nz,
    StickyAccI64 x_acc,
    uint x_nf,
    uint x_nz,
    out uint prod_sgn,
    out Lsi4U64 prod_hi,
    out Lsi4U64 prod_lo,
    out int prod_exp,
    out bool prod_nonzero,
    out uint term_nf
) {
    prod_sgn = 0u;
    prod_hi = lsi4_u64_zero();
    prod_lo = lsi4_u64_zero();
    prod_exp = 0;
    prod_nonzero = false;
    term_nf = 0u;
    if (w_nf != 0u || x_nf != 0u) {
        uint wb = (w_nf != 0u)
            ? w_nf
            : (lsi4_i64_is_zero(w_acc.acc)
                ? (w_nz << 31u)
                : (lsi4_i64_is_neg(w_acc.acc) ? 0xBF800000u : 0x3F800000u));
        uint xb = (x_nf != 0u)
            ? x_nf
            : (lsi4_i64_is_zero(x_acc.acc)
                ? (x_nz << 31u)
                : (lsi4_i64_is_neg(x_acc.acc) ? 0xBF800000u : 0x3F800000u));
        term_nf = ieee_nonfin_mul_bits_int(wb, xb);
        return;
    }
    if (lsi4_i64_is_zero(w_acc.acc) || lsi4_i64_is_zero(x_acc.acc)) {
        uint ws = lsi4_i64_is_zero(w_acc.acc) ? w_nz : (lsi4_i64_is_neg(w_acc.acc) ? 1u : 0u);
        uint xs = lsi4_i64_is_zero(x_acc.acc) ? x_nz : (lsi4_i64_is_neg(x_acc.acc) ? 1u : 0u);
        prod_sgn = ws ^ xs;
        return;
    }
    uint ws = lsi4_i64_is_neg(w_acc.acc) ? 1u : 0u;
    uint xs = lsi4_i64_is_neg(x_acc.acc) ? 1u : 0u;
    prod_sgn = ws ^ xs;
    lsi4_mul_u64_u64_to_u128(lsi4_u64_abs_i64(w_acc.acc), lsi4_u64_abs_i64(x_acc.acc), prod_hi, prod_lo);
    prod_exp = w_acc.exp2 + x_acc.exp2;
    prod_nonzero = true;
}

StickyAccI64 fold_prod128_to_sticky_i64(
    uint prod_sgn,
    Lsi4U64 prod_hi,
    Lsi4U64 prod_lo,
    int prod_exp
) {
    Lsi4U64 mag61 = prod_lo;
    int exp_out = prod_exp;
    if (!lsi4_u64_is_zero(prod_hi)) {
        uint msb_hi = 63u - lsi4_clz64(prod_hi);
        uint shr = msb_hi + 4u;
        if (shr < 64u) {
            bool dropped_lo = !lsi4_u64_is_zero(lsi4_u64_shl(prod_lo, 64u - shr));
            mag61 = lsi4_u64_or(lsi4_u64_shl(prod_hi, 64u - shr), lsi4_u64_shr(prod_lo, shr));
            if (dropped_lo) {
                mag61 = lsi4_u64_or(mag61, lsi4_u64_one());
            }
        } else {
            mag61 = sticky_shr_u64(prod_hi, shr - 64u);
            if (!lsi4_u64_is_zero(prod_lo)) {
                mag61 = lsi4_u64_or(mag61, lsi4_u64_one());
            }
        }
        exp_out += int(shr);
    } else {
        if (lsi4_u64_is_zero(prod_lo)) {
            return sticky_acc_i64_zero();
        }
        uint lz = lsi4_clz64(prod_lo);
        if (lz < 3u) {
            uint shr = 3u - lz;
            mag61 = sticky_shr_u64(prod_lo, shr);
            exp_out += int(shr);
        }
    }
    return sticky_acc_i64_canonicalize(
        StickyAccI64(lsi4_i64_from_sign_mag(prod_sgn != 0u, mag61), exp_out)
    );
}

// ============================================================================
// 3. Companion Scale / Zero-Point & `mc_plan` Rademacher Sign-Mask Helpers
// ============================================================================

#define LSI4_MC_PLAN_SIGN_FLIP_BIT(READ_MC, fallback_seed_u64, k_idx, out_bit) \
    do { \
        uint _sm_off = READ_MC(LSI4_VK_MC_WORD_SIGN_MASK_OFF); \
        uint _k_sf = (k_idx); \
        if (_sm_off != 0u) { \
            (out_bit) = (READ_MC(_sm_off + (_k_sf >> 5u)) >> (_k_sf & 31u)) & 1u; \
        } else { \
            uvec2 _sd = uvec2(READ_MC(LSI4_VK_MC_WORD_SIGN_SEED_LO), READ_MC(LSI4_VK_MC_WORD_SIGN_SEED_HI)); \
            if ((_sd.x | _sd.y) == 0u) { \
                _sd = (fallback_seed_u64); \
            } \
            (out_bit) = sign_flip_bit_from_seed(_sd, _k_sf); \
        } \
    } while (false)

#define LSI4_LOAD_COMP_SCALE_FROM_CFG( \
    READ_SC, READ_GI, has_sc, has_gi, gidx_g16, scale_cfg, group_size_pk, scale_cols, M_rows, K_cols, row, col, out_sc_bits \
) \
    do { \
        if (!(has_sc)) { \
            (out_sc_bits) = 0x3F800000u; \
        } else { \
            uint _s_dt = (scale_cfg) & 0xFFu; \
            uint _s_mode = ((scale_cfg) >> 16u) & 0xFFu; \
            if (_s_mode == LSI4_GPU_COMP_SCALE_NONE || _s_dt == 0u) { \
                (out_sc_bits) = 0x3F800000u; \
            } else { \
                uint _gs = (group_size_pk) & 0xFFFFu; \
                if (_gs == 0u) _gs = 16u; \
                uint _bn = (group_size_pk) >> 16u; \
                if (_bn == 0u) _bn = _gs; \
                uint _s_idx = 0u; \
                if (_s_mode == LSI4_GPU_COMP_SCALE_PER_ROW) { \
                    _s_idx = (row); \
                } else if (_s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16 \
                           || _s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4 \
                           || _s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) { \
                    _s_idx = (row) * (((K_cols) + 15u) >> 4u) + ((col) >> 4u); \
                } else if (_s_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) { \
                    _s_idx = div_u32_pure_int((row), _bn) * (scale_cols) + div_u32_pure_int((col), _gs); \
                } else { \
                    uint _g_col = (has_gi) \
                        ? READ_GI((gidx_g16) ? ((col) >> 4u) : (col)) \
                        : div_u32_pure_int((col), _gs); \
                    _s_idx = (_s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) \
                        ? (_g_col * (M_rows) + (row)) \
                        : ((row) * (scale_cols) + _g_col); \
                } \
                uint _rw_sc = READ_SC(lsi4_elem_word_idx(_s_idx, _s_dt)); \
                (out_sc_bits) = lsi4_decode_scale_word_f32_bits(_rw_sc, _s_idx, _s_dt); \
            } \
        } \
    } while (false)

#define LSI4_LOAD_COMP_QZERO_FROM_CFG( \
    READ_ZP, READ_GI, has_zp, has_gi, gidx_g16, scale_cfg, group_size_pk, scale_cols, M_rows, row, col, out_zp_i32 \
) \
    do { \
        uint _z_dt = ((scale_cfg) >> 8u) & 0xFFu; \
        if (!(has_zp) || _z_dt == 0u) { \
            (out_zp_i32) = 0; \
        } else { \
            uint _s_mode = ((scale_cfg) >> 16u) & 0xFFu; \
            bool _gptq_p1 = (((scale_cfg) >> 24u) & 1u) != 0u; \
            uint _gs = (group_size_pk) & 0xFFFFu; \
            if (_gs == 0u) _gs = 16u; \
            uint _g_col = (has_gi) \
                ? READ_GI((gidx_g16) ? ((col) >> 4u) : (col)) \
                : div_u32_pure_int((col), _gs); \
            uint _z_idx = (_s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) \
                ? (_g_col * (M_rows) + (row)) \
                : ((_s_mode == LSI4_GPU_COMP_SCALE_PER_ROW || (scale_cols) <= 1u) \
                    ? (row) \
                    : ((row) * (scale_cols) + _g_col)); \
            uint _rw_zp = READ_ZP(lsi4_elem_word_idx(_z_idx, _z_dt)); \
            int _zp_v = lsi4_decode_discrete_i8_word(_rw_zp, _z_idx, _z_dt); \
            (out_zp_i32) = _gptq_p1 ? (_zp_v + 1) : _zp_v; \
        } \
    } while (false)

// ============================================================================
// 4. Canonical Pure-Integer Block-64 & Two-Plane `ENC_SPLIT3_BF16` Decoders
// ============================================================================

#define LSI4_LOAD_RAW_BLOCK64_ELEM_STICKY(READ_SRC, src_len, raw_off, raw_idx, raw_dt, acc_out, nf_out, nz_out) \
    do { \
        uint _rdt = (raw_dt); \
        uint _roff = (raw_off); \
        uint _ridx = (raw_idx); \
        uint _slen = (src_len); \
        if (_rdt == LSI4_GPU_DTYPE_F64) { \
            uint _w0_r = 0u, _w1_r = 0u; \
            LSI4_BLK64_LOAD_U32_SAFE(READ_SRC, _slen, _roff + _ridx * 8u + 0u, _w0_r); \
            LSI4_BLK64_LOAD_U32_SAFE(READ_SRC, _slen, _roff + _ridx * 8u + 4u, _w1_r); \
            unpack_f64_bits_to_sticky_with_flags(uvec2(_w0_r, _w1_r), (acc_out), (nf_out), (nz_out)); \
        } else { \
            uint _fb_r = 0u; \
            if (_rdt == LSI4_GPU_DTYPE_F32) { \
                LSI4_BLK64_LOAD_U32_SAFE(READ_SRC, _slen, _roff + _ridx * 4u, _fb_r); \
            } else if (_rdt == LSI4_GPU_DTYPE_BF16 || _rdt == LSI4_GPU_DTYPE_F16) { \
                uint _h_r = 0u; \
                LSI4_BLK64_LOAD_U16_SAFE(READ_SRC, _slen, _roff + _ridx * 2u, _h_r); \
                _fb_r = (_rdt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(_h_r) : bf16_to_f32_bits_int(_h_r); \
            } else if (_rdt == LSI4_GPU_DTYPE_F8_E4M3 || _rdt == LSI4_GPU_DTYPE_F8_E5M2 \
                       || _rdt == LSI4_GPU_DTYPE_I8 || _rdt == LSI4_GPU_DTYPE_U8) { \
                uint _b_r = 0u; \
                LSI4_BLK64_LOAD_BYTE_SAFE(READ_SRC, _slen, _roff + _ridx, _b_r); \
                if (_rdt == LSI4_GPU_DTYPE_F8_E4M3) _fb_r = decode_f8e4m3_to_f32_bits_int(_b_r); \
                else if (_rdt == LSI4_GPU_DTYPE_F8_E5M2) _fb_r = decode_f8e5m2_to_f32_bits_int(_b_r); \
                else { \
                    int _q_r = (_rdt == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(_b_r) : int(_b_r); \
                    _fb_r = rne_i32_exp2_to_f32_bits_int(_q_r, 0); \
                } \
            } else { \
                uint _b_r = 0u; \
                LSI4_BLK64_LOAD_BYTE_SAFE(READ_SRC, _slen, _roff + (_ridx >> 1u), _b_r); \
                uint _nib_r = ((_ridx & 1u) == 0u) ? (_b_r & 0xFu) : ((_b_r >> 4u) & 0xFu); \
                if (_rdt == LSI4_GPU_DTYPE_NVFP4) { \
                    _fb_r = small_i32_exp2_to_f32_bits_int(decode_e2m1_twice_i32(_nib_r), -1); \
                } else if (_rdt == LSI4_GPU_DTYPE_NF4) { \
                    _fb_r = decode_nf4_exact_to_f32_bits_int(_nib_r); \
                } else { \
                    int _qi_r = (_rdt == LSI4_GPU_DTYPE_I4_PACKED) ? sign_extend_i4(_nib_r) : int(_nib_r); \
                    _fb_r = rne_i32_exp2_to_f32_bits_int(_qi_r, 0); \
                } \
            } \
            unpack_f32_bits_to_sticky_with_flags(_fb_r, (acc_out), (nf_out), (nz_out)); \
        } \
    } while (false)

// Single canonical BIT_ALIGNED_OCTAVE_2OF4_CLZ (`enc_9`) lane decoder (`st_out`: 0 = zero, 1 = coded, 2 = raw escape).
#define LSI4_DECODE_OCTAVE_2OF4_CLZ_ELEM( \
    READ_PLANES, off_a, l64, planes_len, native_dt, st_out, raw32_out, raw64_out, esc_off_out, esc_idx_out \
) \
    do { \
        (raw32_out) = 0u; \
        (raw64_out) = uvec2(0u, 0u); \
        (esc_off_out) = 0u; \
        (esc_idx_out) = 0u; \
        uint _oa_k = (off_a); \
        uint _l64_k = (l64); \
        uint _plen_k = (planes_len); \
        uint _ndt_k = (native_dt); \
        bool _al_k = ((_oa_k & 3u) == 0u) && (_oa_k + 20u <= _plen_k); \
        uint _hdr_k = 0u; \
        if (_al_k) { \
            _hdr_k = READ_PLANES(_oa_k >> 2u); \
        } else { \
            LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_k, _oa_k, _hdr_k); \
        } \
        uint _emax_k = _hdr_k & 0xFFFFu; \
        uint _hfl_k = (_hdr_k >> 16u) & 0xFFu; \
        uint _ecnt_k = (_hdr_k >> 24u) & 0xFFu; \
        uint _deb_k = _hfl_k & 0x0Fu; \
        uint _pos_k = _oa_k + 4u; \
        uint _zlo_k = 0u, _zhi_k = 0u; \
        if ((_hfl_k & 0x80u) != 0u) { \
            if (_al_k) { \
                uint _zw_k = _pos_k >> 2u; \
                _zlo_k = READ_PLANES(_zw_k); \
                _zhi_k = READ_PLANES(_zw_k + 1u); \
            } else { \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_k, _pos_k, _zlo_k); \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_k, _pos_k + 4u, _zhi_k); \
            } \
            _pos_k += 8u; \
        } \
        uint _elo_k = 0u, _ehi_k = 0u; \
        if (_ecnt_k > 0u) { \
            if (_al_k) { \
                uint _ew_k = _pos_k >> 2u; \
                _elo_k = READ_PLANES(_ew_k); \
                _ehi_k = READ_PLANES(_ew_k + 1u); \
            } else { \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_k, _pos_k, _elo_k); \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_k, _pos_k + 4u, _ehi_k); \
            } \
            _pos_k += 8u; \
        } \
        if (mask64_test_bit_u32_pair(_zlo_k, _zhi_k, _l64_k) != 0u) { \
            (st_out) = 0u; \
        } else { \
            uint _eb_k, _pb_k, _wr_k, _blb_k; \
            int _be_k; \
            funnel_plane_b_format_params(_ndt_k, _eb_k, _pb_k, _be_k, _wr_k, _blb_k); \
            uint _slo_k = _zlo_k | _elo_k; \
            uint _shi_k = _zhi_k | _ehi_k; \
            uint _lbits_k = 1u + _deb_k + _pb_k; \
            if (mask64_test_bit_u32_pair(_elo_k, _ehi_k, _l64_k) != 0u) { \
                uint _ncod_k = 64u - (uint(bitCount(_slo_k)) + uint(bitCount(_shi_k))); \
                (esc_idx_out) = mask64_popcnt_below_u32_pair(_elo_k, _ehi_k, _l64_k); \
                (esc_off_out) = _pos_k + ((_ncod_k * _lbits_k + 7u) >> 3u); \
                (st_out) = 2u; \
            } else { \
                uint _cidx_k = _l64_k - mask64_popcnt_below_u32_pair(_slo_k, _shi_k, _l64_k); \
                uint _bpos_k = _cidx_k * _lbits_k; \
                uint _dmsk_k = (_deb_k >= 32u) ? 0xFFFFFFFFu : ((1u << _deb_k) - 1u); \
                if (_ndt_k == LSI4_GPU_DTYPE_F64) { \
                    uint _p0_k = 0u, _p1_k = 0u, _p2_k = 0u; \
                    LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_k, _pos_k, _bpos_k, 32u, _p0_k); \
                    LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_k, _pos_k, _bpos_k + 32u, 20u, _p1_k); \
                    LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_k, _pos_k, _bpos_k + 52u, 1u + _deb_k, _p2_k); \
                    uint _de_k = _p2_k & _dmsk_k; \
                    uint _sgn_k = (_p2_k >> _deb_k) & 1u; \
                    uint _rhi_k = (_sgn_k << 31u) | (((_emax_k - _de_k) & 0x7FFu) << 20u) | _p1_k; \
                    (raw64_out) = uvec2(_p0_k, _rhi_k); \
                    (st_out) = 1u; \
                } else { \
                    uint _bytep_k = _pos_k + (_bpos_k >> 3u); \
                    uint _wal_k = _bytep_k >> 2u; \
                    uint _tsh_k = ((_bytep_k & 3u) << 3u) + (_bpos_k & 7u); \
                    uint _pmsk_k = (_pb_k >= 32u) ? 0xFFFFFFFFu : ((1u << _pb_k) - 1u); \
                    uint _mant_k = 0u, _wt_k = 0u; \
                    if (_lbits_k <= 32u && (_wal_k + 2u) * 4u <= _plen_k) { \
                        uint _w0_k = READ_PLANES(_wal_k); \
                        uint _pk32_k = (_tsh_k == 0u) ? _w0_k : ((_w0_k >> _tsh_k) | (READ_PLANES(_wal_k + 1u) << (32u - _tsh_k))); \
                        _mant_k = _pk32_k & _pmsk_k; \
                        _wt_k = _pk32_k >> _pb_k; \
                    } else { \
                        LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_k, _pos_k, _bpos_k, _pb_k, _mant_k); \
                        LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_k, _pos_k, _bpos_k + _pb_k, 1u + _deb_k, _wt_k); \
                    } \
                    uint _de_k = _wt_k & _dmsk_k; \
                    uint _sgn_k = (_wt_k >> _deb_k) & 1u; \
                    (raw32_out) = (_sgn_k << (_eb_k + _pb_k)) | ((_emax_k - _de_k) << _pb_k) | _mant_k; \
                    (st_out) = 1u; \
                } \
            } \
        } \
    } while (false)

// Single canonical two-plane / single-plane `ENC_SPLIT3_BF16` (`enc_18`) block-64 lane decoder
// across `BF16`, `FP16`, `FP32`, and `FP64` (`ZeroDivergenceExpDeltaAndFunnel.lean:395, 586`).
#define LSI4_DECODE_SPLIT3_BLOCK64_ELEM( \
    READ_PLANES, planes_len, off_a, has_b, is_b_split, READ_B, b_len, off_b_rel, l64, s_dt, acc_out, nf_out, nz_out \
) \
    do { \
        uint _oa_s = (off_a); \
        uint _l64_s = (l64); \
        uint _plen_s = (planes_len); \
        uint _sdt_s = (s_dt); \
        uint _hdr_s = 0u; \
        LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_s, _oa_s, _hdr_s); \
        uint _emax_s = _hdr_s & 0xFFFFu; \
        uint _hfl_s = (_hdr_s >> 16u) & 0xFFu; \
        uint _ecnt_s = (_hdr_s >> 24u) & 0xFFu; \
        uint _deb_s = _hfl_s & 0x0Fu; \
        if ((_deb_s == 3u || _deb_s == 4u) && _emax_s != 0u) { \
            uint _posa_s = _oa_s + 4u; \
            uint _zlo_s = 0u, _zhi_s = 0u; \
            if ((_hfl_s & 0x80u) != 0u) { \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_s, _posa_s, _zlo_s); \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_s, _posa_s + 4u, _zhi_s); \
                _posa_s += 8u; \
            } \
            uint _elo_s = 0u, _ehi_s = 0u; \
            if (_ecnt_s > 0u) { \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_s, _posa_s, _elo_s); \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_s, _posa_s + 4u, _ehi_s); \
                _posa_s += 8u; \
            } \
            uint _eb_s, _pb_s, _wr_s, _blb_s; \
            int _be_s; \
            funnel_plane_b_format_params(_sdt_s, _eb_s, _pb_s, _be_s, _wr_s, _blb_s); \
            uint _him_s = 7u - _deb_s; \
            uint _lom_s = _pb_s - _him_s; \
            uint _slo_s = _zlo_s | _elo_s; \
            uint _shi_s = _zhi_s | _ehi_s; \
            uint _ncod_s = 64u - (uint(bitCount(_slo_s)) + uint(bitCount(_shi_s))); \
            if (mask64_test_bit_u32_pair(_zlo_s, _zhi_s, _l64_s) == 0u) { \
                if (mask64_test_bit_u32_pair(_elo_s, _ehi_s, _l64_s) != 0u) { \
                    if (has_b) { \
                        uint _lop_len = (_ncod_s * _lom_s + 7u) >> 3u; \
                        uint _eidx_s = mask64_popcnt_below_u32_pair(_elo_s, _ehi_s, _l64_s); \
                        uint _eraw_off = (off_b_rel) + _lop_len; \
                        if (is_b_split) { \
                            LSI4_LOAD_RAW_BLOCK64_ELEM_STICKY(READ_B, (b_len), _eraw_off, _eidx_s, _sdt_s, (acc_out), (nf_out), (nz_out)); \
                        } else { \
                            LSI4_LOAD_RAW_BLOCK64_ELEM_STICKY(READ_PLANES, _plen_s, _eraw_off, _eidx_s, _sdt_s, (acc_out), (nf_out), (nz_out)); \
                        } \
                    } \
                } else { \
                    uint _cidx_s = _l64_s - mask64_popcnt_below_u32_pair(_slo_s, _shi_s, _l64_s); \
                    uint _ba_s = 0u; \
                    LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_s, _posa_s + _cidx_s, _ba_s); \
                    uint _sgn_s = (_ba_s >> 7u) & 1u; \
                    uint _de_s = (_ba_s >> _him_s) & ((1u << _deb_s) - 1u); \
                    uint _mhi_s = _ba_s & ((1u << _him_s) - 1u); \
                    uint _exp_s = _emax_s - _de_s; \
                    uint _bpos_s = _cidx_s * _lom_s; \
                    if (_sdt_s == LSI4_GPU_DTYPE_F64) { \
                        uint _mlo_lo = 0u; \
                        uint _mlo_hi = 0u; \
                        uint _hi_rem = _lom_s - 32u; \
                        if (has_b) { \
                            if (is_b_split) { \
                                LSI4_BLK64_EXTRACT_BITS_SAFE(READ_B, (b_len), (off_b_rel), _bpos_s, 32u, _mlo_lo); \
                                LSI4_BLK64_EXTRACT_BITS_SAFE(READ_B, (b_len), (off_b_rel), _bpos_s + 32u, _hi_rem, _mlo_hi); \
                            } else { \
                                LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_s, (off_b_rel), _bpos_s, 32u, _mlo_lo); \
                                LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_s, (off_b_rel), _bpos_s + 32u, _hi_rem, _mlo_hi); \
                            } \
                        } else { \
                            _mlo_hi = 1u << (_hi_rem - 1u); \
                        } \
                        uint _r64_hi = (_sgn_s << 31u) | ((_exp_s & 0x7FFu) << 20u) | (_mhi_s << _hi_rem) | _mlo_hi; \
                        unpack_f64_bits_to_sticky_with_flags(uvec2(_mlo_lo, _r64_hi), (acc_out), (nf_out), (nz_out)); \
                    } else { \
                        uint _mlo_s = 0u; \
                        if (has_b) { \
                            if (is_b_split) { \
                                LSI4_BLK64_EXTRACT_BITS_SAFE(READ_B, (b_len), (off_b_rel), _bpos_s, _lom_s, _mlo_s); \
                            } else { \
                                LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_s, (off_b_rel), _bpos_s, _lom_s, _mlo_s); \
                            } \
                        } else if (_lom_s > 0u) { \
                            _mlo_s = 1u << (_lom_s - 1u); \
                        } \
                        uint _raw32_s = (_sgn_s << (_eb_s + _pb_s)) | (_exp_s << _pb_s) | (_mhi_s << _lom_s) | _mlo_s; \
                        unpack_f32_bits_to_sticky_with_flags( \
                            raw32_bits_to_f32_bits_by_dtype_int(_raw32_s, _sdt_s), (acc_out), (nf_out), (nz_out) \
                        ); \
                    } \
                } \
            } \
        } \
    } while (false)

// Full block-64 element decoder covering all natural, H_64, and two-plane encodings into StickyAccI64.
#define LSI4_DECODE_BLOCK64_ELEM_STICKY_AT( \
    READ_PLANES, READ_MC, READ_PLANE_B, planes_len, off_a, meta_a, blk64, l64, native_dt, acc_out, nf_out, nz_out, is_h64_out \
) \
    do { \
        (acc_out) = sticky_acc_i64_zero(); \
        (nf_out) = 0u; \
        (nz_out) = 0u; \
        uint _ma_b = (meta_a); \
        uint _enc_a = _ma_b & LSI4_GPU_BLK_META_ENC_MASK; \
        (is_h64_out) = ((_ma_b & LSI4_GPU_BLK_META_H64_BIT) != 0u); \
        if (_enc_a != LSI4_GPU_ENC_ZERO_SENTINEL) { \
            uint _oa_b = (off_a); \
            uint _l64_b = (l64); \
            uint _plen_b = (planes_len); \
            uint _ndt_b = (native_dt); \
            uint _sdt_b = (_ma_b >> LSI4_GPU_BLK_META_DTYPE_SHIFT) & LSI4_GPU_BLK_META_DTYPE_MASK; \
            if (_sdt_b == 0u) _sdt_b = _ndt_b; \
            bool _do_raw = false; \
            uint _raw_off = _oa_b; \
            uint _raw_idx = _l64_b; \
            uint _raw_dt = _ndt_b; \
            if (_enc_a == LSI4_GPU_ENC_PASSTHROUGH || _enc_a == LSI4_GPU_ENC_BF16_CAST \
                || _enc_a == LSI4_GPU_ENC_F16_CAST || _enc_a == LSI4_GPU_ENC_F32_CAST) { \
                _raw_dt = (_enc_a == LSI4_GPU_ENC_BF16_CAST) ? LSI4_GPU_DTYPE_BF16 \
                        : ((_enc_a == LSI4_GPU_ENC_F16_CAST) ? LSI4_GPU_DTYPE_F16 \
                        : ((_enc_a == LSI4_GPU_ENC_F32_CAST) ? LSI4_GPU_DTYPE_F32 : _ndt_b)); \
                _do_raw = true; \
            } else if (_enc_a == LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ) { \
                uint _st_o = 0u, _r32_o = 0u, _eoff_o = 0u, _eidx_o = 0u; \
                uvec2 _r64_o = uvec2(0u, 0u); \
                LSI4_DECODE_OCTAVE_2OF4_CLZ_ELEM( \
                    READ_PLANES, _oa_b, _l64_b, _plen_b, _sdt_b, _st_o, _r32_o, _r64_o, _eoff_o, _eidx_o \
                ); \
                if (_st_o == 2u) { \
                    _raw_off = _eoff_o; \
                    _raw_idx = _eidx_o; \
                    _raw_dt = _sdt_b; \
                    _do_raw = true; \
                } else if (_st_o == 1u) { \
                    if (_sdt_b == LSI4_GPU_DTYPE_F64) { \
                        unpack_f64_bits_to_sticky_with_flags(_r64_o, (acc_out), (nf_out), (nz_out)); \
                    } else { \
                        unpack_f32_bits_to_sticky_with_flags( \
                            raw32_bits_to_f32_bits_by_dtype_int(_r32_o, _sdt_b), (acc_out), (nf_out), (nz_out) \
                        ); \
                    } \
                } \
            } else if (_enc_a == LSI4_GPU_ENC_SPLIT3_BF16) { \
                uint _mfl_b = READ_MC(LSI4_MC_WORD_STATIC_FLAGS); \
                bool _has_pb = ((_mfl_b & LSI4_VK_MC_FLAG_HAS_PLANE_B) != 0u); \
                bool _pb_split = ((_mfl_b & LSI4_VK_MC_FLAG_PLANE_B_SPLIT) != 0u); \
                uint _off_b_rel = 0u; \
                uint _meta_b = LSI4_GPU_ENC_ZERO_SENTINEL; \
                uint _pb_len = _plen_b; \
                if (_has_pb) { \
                    uint _dir_b = READ_MC(LSI4_VK_MC_WORD_BLK_DIR_B_OFF); \
                    uint _b64_i = (blk64); \
                    uint _raw_ob = (_dir_b != 0u) \
                        ? READ_MC(_dir_b + _b64_i * 2u + 0u) \
                        : (READ_MC(LSI4_VK_MC_WORD_UNI_B_OFF) + _b64_i * READ_MC(LSI4_VK_MC_WORD_UNI_B_STRIDE)); \
                    _meta_b = (_dir_b != 0u) \
                        ? READ_MC(_dir_b + _b64_i * 2u + 1u) \
                        : READ_MC(LSI4_VK_MC_WORD_UNI_B_META); \
                    if ((_meta_b & LSI4_GPU_BLK_META_ENC_MASK) == LSI4_GPU_ENC_ZERO_SENTINEL) { \
                        _has_pb = false; \
                    } else if (_pb_split) { \
                        uint _pb_base = READ_MC(LSI4_VK_MC_WORD_PLANE_B_BASE); \
                        _pb_len = READ_MC(LSI4_VK_MC_WORD_PLANE_B_LEN); \
                        _off_b_rel = (_raw_ob >= _pb_base) ? (_raw_ob - _pb_base) : 0u; \
                    } else { \
                        _off_b_rel = _raw_ob; \
                    } \
                } \
                LSI4_DECODE_SPLIT3_BLOCK64_ELEM( \
                    READ_PLANES, _plen_b, _oa_b, _has_pb, _pb_split, READ_PLANE_B, _pb_len, _off_b_rel, \
                    _l64_b, _sdt_b, (acc_out), (nf_out), (nz_out) \
                ); \
            } else if (_enc_a == LSI4_GPU_ENC_SPARSE_2OF4) { \
                uint _sc_sp = 0u; \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_b, _oa_b, _sc_sp); \
                uint _q_idx = _l64_b >> 2u; \
                uint _qlane = _l64_b & 3u; \
                uint _sb_sp = 0u; \
                LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b + 4u + (_q_idx >> 1u), _sb_sp); \
                uint _sel_sp = (_sb_sp >> ((_q_idx & 1u) << 2u)) & 0xFu; \
                uint _l0_sp = _sel_sp & 3u; \
                uint _l1_sp = (_sel_sp >> 2u) & 3u; \
                StickyAccI64 _bacc_sp = sticky_acc_i64_zero(); \
                if (_l0_sp != _l1_sp && (_qlane == _l0_sp || _qlane == _l1_sp)) { \
                    uint _vb_sp = 0u; \
                    LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b + 12u + _q_idx, _vb_sp); \
                    uint _nib_sp = (_qlane == _l0_sp) ? (_vb_sp & 0xFu) : ((_vb_sp >> 4u) & 0xFu); \
                    int _qv_sp = (_sdt_b == LSI4_GPU_DTYPE_NVFP4) ? decode_e2m1_twice_i32(_nib_sp) : sign_extend_i4(_nib_sp); \
                    int _qe_sp = (_sdt_b == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0; \
                    _bacc_sp = sticky_acc_i64_from_i64(lsi4_i64_from_i32(_qv_sp), _qe_sp); \
                } \
                (acc_out) = scale_sticky_i64_by_f32_bits_exact(_bacc_sp, _sc_sp, (nf_out), (nz_out)); \
            } else if (_enc_a == LSI4_GPU_ENC_FINE_SLICE_2OF4) { \
                uint _hdr_fs = 0u; \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_b, _oa_b, _hdr_fs); \
                uint _shi_fs = (_hdr_fs & 0xFFFFu) << 16u; \
                uint _slo_fs = _hdr_fs & 0xFFFF0000u; \
                uint _bhi_fs = 0u; \
                LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b + 4u + (_l64_b >> 1u), _bhi_fs); \
                int _qhi_fs = sign_extend_i4((_bhi_fs >> ((_l64_b & 1u) << 2u)) & 0xFu); \
                uint _nf_hi = 0u, _nz_hi = 0u; \
                StickyAccI64 _ahi_fs = scale_sticky_i64_by_f32_bits_exact( \
                    sticky_acc_i64_from_i64(lsi4_i64_from_i32(_qhi_fs), 0), _shi_fs, _nf_hi, _nz_hi \
                ); \
                uint _q_fs = _l64_b >> 2u; \
                uint _ql_fs = _l64_b & 3u; \
                uint _sb_fs = 0u; \
                LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b + 36u + (_q_fs >> 1u), _sb_fs); \
                uint _sel_fs = (_sb_fs >> ((_q_fs & 1u) << 2u)) & 0xFu; \
                uint _l0_fs = _sel_fs & 3u; \
                uint _l1_fs = (_sel_fs >> 2u) & 3u; \
                int _qlo_fs = 0; \
                if (_l0_fs != _l1_fs && (_ql_fs == _l0_fs || _ql_fs == _l1_fs)) { \
                    uint _vb_fs = 0u; \
                    LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b + 44u + _q_fs, _vb_fs); \
                    uint _nlo_fs = (_ql_fs == _l0_fs) ? (_vb_fs & 0xFu) : ((_vb_fs >> 4u) & 0xFu); \
                    _qlo_fs = sign_extend_i4(_nlo_fs); \
                } \
                uint _nf_lo = 0u, _nz_lo = 0u; \
                StickyAccI64 _alo_fs = scale_sticky_i64_by_f32_bits_exact( \
                    sticky_acc_i64_from_i64(lsi4_i64_from_i32(_qlo_fs), 0), _slo_fs, _nf_lo, _nz_lo \
                ); \
                if (_nf_hi != 0u || _nf_lo != 0u) { \
                    uint _lhs_fs = (_nf_hi != 0u) ? _nf_hi : (lsi4_i64_is_zero(_ahi_fs.acc) ? (_nz_hi << 31u) : (lsi4_i64_is_neg(_ahi_fs.acc) ? 0xBF800000u : 0x3F800000u)); \
                    uint _rhs_fs = (_nf_lo != 0u) ? _nf_lo : (lsi4_i64_is_zero(_alo_fs.acc) ? (_nz_lo << 31u) : (lsi4_i64_is_neg(_alo_fs.acc) ? 0xBF800000u : 0x3F800000u)); \
                    (nf_out) = ieee_nonfin_add_bits_int(_lhs_fs, _rhs_fs); \
                } else { \
                    (acc_out) = sticky_acc_i64_merge(_ahi_fs, _alo_fs); \
                    if (lsi4_i64_is_zero((acc_out).acc)) { \
                        (nz_out) = _nz_hi & _nz_lo; \
                    } \
                } \
            } else if (_enc_a == LSI4_GPU_ENC_FP8_POS_COMPACT_5B || _enc_a == LSI4_GPU_ENC_FP8_POS_COMPACT_6B) { \
                uint _bits_fp = (_enc_a == LSI4_GPU_ENC_FP8_POS_COMPACT_5B) ? 5u : 6u; \
                uint _kcap_fp = (_enc_a == LSI4_GPU_ENC_FP8_POS_COMPACT_5B) ? 1u : 2u; \
                uint _emax_fp = 0u; \
                LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b, _emax_fp); \
                uint _q_fp = 0u; \
                LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_b, _oa_b + 1u, _l64_b * _bits_fp, _bits_fp, _q_fp); \
                if (_q_fp != 0u) { \
                    uint _pb_fp = (_ndt_b == LSI4_GPU_DTYPE_F8_E5M2) ? 2u : 3u; \
                    uint _msb_fp = 31u - clz32_u32(_q_fp); \
                    uint _k_fp = (_msb_fp >= _pb_fp) ? (_msb_fp - _pb_fp) : 0u; \
                    uint _del_fp = (_kcap_fp >= _k_fp) ? (_kcap_fp - _k_fp) : 0u; \
                    uint _e_fp = (_emax_fp > _del_fp) ? (_emax_fp - _del_fp) : 0u; \
                    uint _m_fp = (_q_fp >> _k_fp) - (1u << _pb_fp); \
                    uint _raw8 = (_e_fp << _pb_fp) | _m_fp; \
                    uint _fb_fp = (_ndt_b == LSI4_GPU_DTYPE_F8_E5M2) \
                        ? decode_f8e5m2_to_f32_bits_int(_raw8) \
                        : decode_f8e4m3_to_f32_bits_int(_raw8); \
                    unpack_f32_bits_to_sticky_with_flags(_fb_fp, (acc_out), (nf_out), (nz_out)); \
                } \
            } else { \
                uint _hdr_g = 0u; \
                LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_b, _oa_b, _hdr_g); \
                if (_enc_a == LSI4_GPU_ENC_COMPACT_DELTA_INT8) { \
                    uint _braw_d = _hdr_g & 0xFFu; \
                    uint _hsh_d = _braw_d >> 7u; \
                    uint _bits_d = _braw_d & 0x7Fu; \
                    uint _base_b = (_hdr_g >> 8u) & 0xFFu; \
                    bool _sgn_i8 = (_hsh_d != 0u) || (_ndt_b == LSI4_GPU_DTYPE_I8) || (_sdt_b == LSI4_GPU_DTYPE_I8); \
                    int _base_v = _sgn_i8 ? sign_extend_i8(_base_b) : int(_base_b); \
                    int _qv_exp = (_hsh_d != 0u) ? sign_extend_i8((_hdr_g >> 16u) & 0xFFu) : 0; \
                    uint _hlen_d = 2u + _hsh_d; \
                    uint _del_d = 0u; \
                    LSI4_BLK64_EXTRACT_BITS_SAFE(READ_PLANES, _plen_b, _oa_b + _hlen_d, _l64_b * _bits_d, _bits_d, _del_d); \
                    uint _ru8_d = (uint(_base_v) + _del_d) & 0xFFu; \
                    int _qv_d = _sgn_i8 ? sign_extend_i8(_ru8_d) : int(_ru8_d); \
                    (acc_out) = sticky_acc_i64_from_i64(lsi4_i64_from_i32(_qv_d), _qv_exp); \
                } else if (_enc_a == LSI4_GPU_ENC_MIXED_S4_U4 \
                           || _enc_a == LSI4_GPU_ENC_BALANCED_DUAL_S4 \
                           || _enc_a == LSI4_GPU_ENC_UNSIGNED_MID_RISER \
                           || _enc_a == LSI4_GPU_ENC_ASYM_AFFINE_INT4 \
                           || _enc_a == LSI4_GPU_ENC_H64_SLICE1_INT4 \
                           || _enc_a == LSI4_GPU_ENC_E2M1_PAIR_SPLIT \
                           || _enc_a == LSI4_GPU_ENC_NF4_LUT_Q16 \
                           || _enc_a == LSI4_GPU_ENC_INT8_SCALED \
                           || _enc_a == LSI4_GPU_ENC_FP8_CAST) { \
                    bool _is_asym = (_enc_a == LSI4_GPU_ENC_ASYM_AFFINE_INT4); \
                    StickyAccI64 _bacc_g = sticky_acc_i64_zero(); \
                    if (_enc_a == LSI4_GPU_ENC_INT8_SCALED || _enc_a == LSI4_GPU_ENC_FP8_CAST) { \
                        uint _b_g = 0u; \
                        LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b + 4u + _l64_b, _b_g); \
                        if (_enc_a == LSI4_GPU_ENC_INT8_SCALED) { \
                            _bacc_g = sticky_acc_i64_from_i64(lsi4_i64_from_i32(sign_extend_i8(_b_g)), 0); \
                        } else { \
                            uint _f8_fb = (_sdt_b == LSI4_GPU_DTYPE_F8_E5M2) \
                                ? decode_f8e5m2_to_f32_bits_int(_b_g) \
                                : decode_f8e4m3_to_f32_bits_int(_b_g); \
                            unpack_f32_bits_to_sticky_with_flags(_f8_fb, _bacc_g, (nf_out), (nz_out)); \
                        } \
                    } else { \
                        uint _b0_g = 0u; \
                        LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b + (_is_asym ? 8u : 4u) + (_l64_b >> 1u), _b0_g); \
                        uint _nib0_g = (_b0_g >> ((_l64_b & 1u) << 2u)) & 0xFu; \
                        int _qv_g = 0; \
                        int _qe_g = 0; \
                        if (_is_asym) { \
                            _qv_g = int(_nib0_g); \
                        } else if (_enc_a == LSI4_GPU_ENC_MIXED_S4_U4 \
                                   || _enc_a == LSI4_GPU_ENC_BALANCED_DUAL_S4 \
                                   || _enc_a == LSI4_GPU_ENC_UNSIGNED_MID_RISER) { \
                            uint _blo_g = 0u; \
                            LSI4_BLK64_LOAD_BYTE_SAFE(READ_PLANES, _plen_b, _oa_b + 36u + (_l64_b >> 1u), _blo_g); \
                            uint _ln_g = (_blo_g >> ((_l64_b & 1u) << 2u)) & 0xFu; \
                            int _s4_hi = sign_extend_i4(_nib0_g); \
                            _qv_g = (_enc_a == LSI4_GPU_ENC_MIXED_S4_U4) \
                                ? combine_dual_s4_u4_mixed_i32(_s4_hi, _ln_g) \
                                : ((_enc_a == LSI4_GPU_ENC_BALANCED_DUAL_S4) \
                                    ? combine_dual_s4_s4_balanced_i32(_s4_hi, sign_extend_i4(_ln_g)) \
                                    : combine_dual_u4_mid_riser_i32(_s4_hi, sign_extend_i4(_ln_g))); \
                        } else if (_enc_a == LSI4_GPU_ENC_NF4_LUT_Q16) { \
                            _qv_g = decode_nf4_q16_level_i32(_nib0_g); \
                        } else if (_sdt_b == LSI4_GPU_DTYPE_NVFP4) { \
                            _qv_g = decode_e2m1_twice_i32(_nib0_g); \
                            _qe_g = -1; \
                        } else { \
                            _qv_g = sign_extend_i4(_nib0_g); \
                        } \
                        _bacc_g = sticky_acc_i64_from_i64(lsi4_i64_from_i32(_qv_g), _qe_g); \
                    } \
                    (acc_out) = scale_sticky_i64_by_f32_bits_exact(_bacc_g, _hdr_g, (nf_out), (nz_out)); \
                    if (_is_asym) { \
                        uint _zpb_g = 0u; \
                        LSI4_BLK64_LOAD_U32_SAFE(READ_PLANES, _plen_b, _oa_b + 4u, _zpb_g); \
                        merge_f32_bits_addend_into_sticky_i64(_zpb_g, (acc_out), (nf_out), (nz_out)); \
                    } \
                } \
            } \
            if (_do_raw) { \
                LSI4_LOAD_RAW_BLOCK64_ELEM_STICKY(READ_PLANES, _plen_b, _raw_off, _raw_idx, _raw_dt, (acc_out), (nf_out), (nz_out)); \
            } \
        } \
    } while (false)

// Resolve `(off_a, meta_a)` for `blk64` from `mc_plan` (`BLK_DIR_A_OFF` or `UNI_A_*`), or fallback `READ_TILE_DIR` when legacy bit 31 is set.
#define LSI4_RESOLVE_BLOCK64_DIR_A_ENTRY(READ_MC, READ_TILE_DIR, blk64, off_a_out, meta_a_out) \
    do { \
        uint _b64_r = (blk64); \
        uint _mfl_r = READ_MC(LSI4_MC_WORD_STATIC_FLAGS); \
        if ((_mfl_r & LSI4_VK_MC_FLAG_HAS_BLK64_A) != 0u) { \
            uint _da_off = READ_MC(LSI4_VK_MC_WORD_BLK_DIR_A_OFF); \
            if (_da_off != 0u) { \
                (off_a_out) = READ_MC(_da_off + _b64_r * 2u + 0u); \
                (meta_a_out) = READ_MC(_da_off + _b64_r * 2u + 1u); \
            } else { \
                (off_a_out) = READ_MC(LSI4_VK_MC_WORD_UNI_A_OFF) + _b64_r * READ_MC(LSI4_VK_MC_WORD_UNI_A_STRIDE); \
                (meta_a_out) = READ_MC(LSI4_VK_MC_WORD_UNI_A_META); \
            } \
        } else if ((READ_MC(LSI4_MC_WORD_BUCKET_COUNT) & 0x80000000u) != 0u) { \
            (off_a_out) = READ_TILE_DIR(_b64_r * 2u + 0u); \
            (meta_a_out) = READ_TILE_DIR(_b64_r * 2u + 1u); \
        } else { \
            (off_a_out) = 0u; \
            (meta_a_out) = LSI4_GPU_ENC_ZERO_SENTINEL; \
        } \
    } while (false)

// ============================================================================
// 5. Canonical Swizzled-Tile Single-Element StickyAccI64 Unpacker & Unified V3 Dispatcher
// ============================================================================

#define LSI4_DECODE_SWIZZLED_ELEM_STICKY_CORE( \
    READ_PLANES, READ_MC, READ_TILE_DIR, has_tile_dir, allow_plane_b, \
    tile_m, id16, col_blk, j, num_b64, native_dt, \
    acc_out, nf_out, nz_out, qa_plane_b_out, etop_plane_b_out, is_plane_b_out, is_h64_out, fell_back_blk64_out \
) \
    do { \
        (acc_out) = sticky_acc_i64_zero(); \
        (nf_out) = 0u; \
        (nz_out) = 0u; \
        (qa_plane_b_out) = 0; \
        (etop_plane_b_out) = 0u; \
        (is_plane_b_out) = false; \
        (is_h64_out) = false; \
        (fell_back_blk64_out) = false; \
        uint _nbkt_sw = READ_MC(LSI4_MC_WORD_BUCKET_COUNT) & 0x7FFFFFFFu; \
        if (_nbkt_sw == 0u) { \
            (fell_back_blk64_out) = true; \
        } else { \
            uint _tid_sw = (tile_m) * (num_b64) + (col_blk); \
            uint _tidx_sw = _tid_sw; \
            uint _bkt_sw = 0u; \
            bool _skip_zero = false; \
            if (has_tile_dir) { \
                _tidx_sw = READ_TILE_DIR(_tid_sw * 2u + 0u); \
                uint _bm_sw = READ_TILE_DIR(_tid_sw * 2u + 1u); \
                uint _dsub_sw = (_bm_sw >> 8u) & 0xFFu; \
                if (_dsub_sw == LSI4_GPU_TILE_SUBFMT_ZERO) { \
                    _skip_zero = true; \
                } else if (_dsub_sw == LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64) { \
                    (fell_back_blk64_out) = true; \
                } else { \
                    _bkt_sw = _bm_sw & 0xFFu; \
                } \
            } \
            if (!_skip_zero && !(fell_back_blk64_out) && _bkt_sw < _nbkt_sw) { \
                uint _bbase_sw = LSI4_MC_HEADER_WORDS + _bkt_sw * LSI4_MC_BUCKET_WORDS; \
                uint _poff_sw = READ_MC(_bbase_sw + LSI4_MC_BUCKET_PLANE_OFF); \
                uint _cfg4_sw = READ_MC(_bbase_sw + LSI4_MC_BUCKET_TILE_FORMAT_CFG); \
                uint _cfg5_sw = READ_MC(_bbase_sw + LSI4_MC_BUCKET_ELEM_BASIS_CFG); \
                uint _sub_sw = _cfg4_sw & 0xFFu; \
                (is_h64_out) = (((_cfg5_sw >> 8u) & 1u) != 0u); \
                if (_sub_sw != LSI4_GPU_TILE_SUBFMT_ZERO) { \
                    uint _scf_sw = (_cfg4_sw >> 8u) & 0xFFu; \
                    uint _vas_sw = (_cfg4_sw >> 16u) & 0xFFu; \
                    uint _auxs_sw = ((_cfg4_sw >> 24u) & 0xFFu) * 64u; \
                    uint _edt_sw = _cfg5_sw & 0xFFu; \
                    uint _scs_sw = tile_scale_byte_stride(_scf_sw); \
                    uint _weight_slice_rel_sw = READ_MC(_bbase_sw + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF); \
                    uint _ax_rel_sw = READ_MC(_bbase_sw + LSI4_MC_BUCKET_AUX_REL_OFF); \
                    uint _weight_slice_sw = _poff_sw + _weight_slice_rel_sw + _tidx_sw * _vas_sw * 256u; \
                    uint _sc_sw = _poff_sw + READ_MC(_bbase_sw + LSI4_MC_BUCKET_SCALE_REL_OFF) + _tidx_sw * _scs_sw; \
                    uint _ax_sw = _poff_sw + _ax_rel_sw + _tidx_sw * _auxs_sw; \
                    uint _r16_sw = (id16); \
                    uint _j_sw = (j); \
                    uint _et_exp8 = (_scf_sw == 5u) \
                        ? ((READ_PLANES((_sc_sw + _r16_sw) >> 2u) >> (((_sc_sw + _r16_sw) & 3u) << 3u)) & 0xFFu) \
                        : 0u; \
                    uint _schi_sw = 0x3F800000u; \
                    if (_scf_sw != 5u && _scf_sw != 0u) { \
                        LSI4_BLK64_LOAD_TILE_SCALE_BITS(READ_PLANES, _sc_sw >> 2u, _scf_sw, _r16_sw, 0u, _schi_sw); \
                    } \
                    uint _g_sw = _j_sw >> 4u; \
                    uint _h_sw = (_j_sw >> 3u) & 1u; \
                    uint _jb_sw = _j_sw & 7u; \
                    uint _tl8_sw = (_h_sw << 4u) | _r16_sw; \
                    uint _bo_iu8 = _g_sw * 256u + _tl8_sw * 8u + _jb_sw; \
                    if ((allow_plane_b) \
                        && (_scf_sw == LSI4_GPU_TILE_SCALE_EXP8_16 \
                            || (_scf_sw == LSI4_GPU_TILE_SCALE_BF16_PAIR_16 && _sub_sw == LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4)) \
                        && _sub_sw >= 1u && _sub_sw <= 7u) { \
                        if (_sub_sw == LSI4_GPU_TILE_SUBFMT_DENSE_INT8 && _scf_sw == LSI4_GPU_TILE_SCALE_EXP8_16) { \
                            uint _bo_abs = _weight_slice_sw + _bo_iu8; \
                            (qa_plane_b_out) = sign_extend_i8((READ_PLANES(_bo_abs >> 2u) >> ((_bo_abs & 3u) << 3u)) & 0xFFu); \
                            (etop_plane_b_out) = _et_exp8; \
                        } else { \
                            int _qav_sw = 0; \
                            uint _etv_sw = 0u; \
                            LSI4_LOAD_FUNNEL_PLANE_A_ETOP(READ_PLANES, _scf_sw, _sub_sw, _sc_sw, _r16_sw, _etv_sw); \
                            LSI4_UNPACK_FUNNEL_PLANE_A_QA(READ_PLANES, _sub_sw, _edt_sw, _weight_slice_sw, _ax_sw, _r16_sw, _j_sw, _qav_sw); \
                            (qa_plane_b_out) = _qav_sw; \
                            (etop_plane_b_out) = _etv_sw; \
                        } \
                        (is_plane_b_out) = true; \
                    } else if (_sub_sw >= LSI4_GPU_TILE_SUBFMT_BF16_SPLIT15_6P6 \
                               && _sub_sw <= LSI4_GPU_TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT) { \
                        uint _raw16_26 = 0u; \
                        LSI4_DECODE_BF16_SUB26_TO_30_ELEM_RAW16( \
                            READ_PLANES, _sub_sw, (_poff_sw + _weight_slice_rel_sw) >> 2u, _weight_slice_sw >> 2u, \
                            (_poff_sw + _ax_rel_sw) >> 2u, _ax_sw >> 2u, \
                            _tidx_sw, _et_exp8, _r16_sw, _j_sw, _raw16_26 \
                        ); \
                        unpack_f32_bits_to_sticky_with_flags( \
                            bf16_to_f32_bits_int(_raw16_26), (acc_out), (nf_out), (nz_out) \
                        ); \
                    } else if (_sub_sw == 21u || (_sub_sw >= 22u && _sub_sw <= 25u)) { \
                        uint _rb_o8 = 0u, _nz_o8 = 0u; \
                        bool _iz_o8 = false; \
                        LSI4_UNPACK_OCTAVE8_SWIZ_RAW_BITS( \
                            READ_PLANES, _sub_sw, _weight_slice_sw, _ax_sw, _et_exp8, _r16_sw, _j_sw, _rb_o8, _iz_o8, _nz_o8 \
                        ); \
                        if (_iz_o8) { \
                            (nz_out) = _nz_o8; \
                        } else { \
                            uint _fb_o8 = (_sub_sw == 24u) ? _rb_o8 \
                                : ((_sub_sw == 23u) ? f16_to_f32_bits_int(_rb_o8) \
                                : ((_sub_sw == 25u) ? decode_f8e4m3_to_f32_bits_int(_rb_o8) : (_rb_o8 << 16u))); \
                            unpack_f32_bits_to_sticky_with_flags(_fb_o8, (acc_out), (nf_out), (nz_out)); \
                        } \
                    } else if (_sub_sw == 16u || _sub_sw == 18u || _sub_sw == 19u) { \
                        uint _fb_ed = 0u; \
                        bool _iz_ed = false; \
                        LSI4_UNPACK_EXPDELTA_SWIZ_F32_BITS( \
                            READ_PLANES, _sub_sw, _vas_sw, _scf_sw, _weight_slice_sw, _ax_sw, _et_exp8, _schi_sw, \
                            _r16_sw, _j_sw, _fb_ed, _iz_ed \
                        ); \
                        if (!_iz_ed) { \
                            unpack_f32_bits_to_sticky_with_flags(_fb_ed, (acc_out), (nf_out), (nz_out)); \
                        } \
                    } else { \
                        uvec2 _hi_w, _lo_w, _lo0_w, _lo00_w; \
                        LSI4_UNPACK_SWIZZLED_TILE_8COL( \
                            READ_PLANES, _sub_sw, _edt_sw, _weight_slice_sw, _ax_sw, \
                            _g_sw, _tl8_sw, _r16_sw, _h_sw, _hi_w, _lo_w, _lo0_w, _lo00_w \
                        ); \
                        uint _lfl_sw = swizzled_subfmt_limb_flags(_sub_sw, _scf_sw); \
                        int _expd_sw = swizzled_subfmt_exp_delta(_sub_sw, _edt_sw, _scf_sw); \
                        int _bhi_sw = extract_i8_from_uvec2(_hi_w, _jb_sw); \
                        if (swizzled_subfmt_needs_u4_shift8(_sub_sw, _scf_sw, (native_dt))) { \
                            _bhi_sw += 8; \
                        } \
                        if ((_lfl_sw & LSI4_W_LIMB_LO_PAIR_SC) != 0u) { \
                            uint _sclo_sw = 0u; \
                            LSI4_BLK64_LOAD_TILE_SCALE_BITS(READ_PLANES, _sc_sw >> 2u, _scf_sw, _r16_sw, 1u, _sclo_sw); \
                            int _blo_sw = extract_i8_from_uvec2(_lo_w, _jb_sw); \
                            uint _nf0 = 0u, _nz0 = 0u, _nf1 = 0u, _nz1 = 0u; \
                            StickyAccI64 _a0 = scale_sticky_i64_by_f32_bits_exact( \
                                sticky_acc_i64_from_i64(lsi4_i64_from_i32(_bhi_sw), 0), _schi_sw, _nf0, _nz0 \
                            ); \
                            StickyAccI64 _a1 = scale_sticky_i64_by_f32_bits_exact( \
                                sticky_acc_i64_from_i64(lsi4_i64_from_i32(_blo_sw), 0), _sclo_sw, _nf1, _nz1 \
                            ); \
                            if (_nf0 != 0u || _nf1 != 0u) { \
                                uint _lh = (_nf0 != 0u) ? _nf0 : (lsi4_i64_is_zero(_a0.acc) ? (_nz0 << 31u) : (lsi4_i64_is_neg(_a0.acc) ? 0xBF800000u : 0x3F800000u)); \
                                uint _rh = (_nf1 != 0u) ? _nf1 : (lsi4_i64_is_zero(_a1.acc) ? (_nz1 << 31u) : (lsi4_i64_is_neg(_a1.acc) ? 0xBF800000u : 0x3F800000u)); \
                                (nf_out) = ieee_nonfin_add_bits_int(_lh, _rh); \
                            } else { \
                                (acc_out) = sticky_acc_i64_merge(_a0, _a1); \
                                if (lsi4_i64_is_zero((acc_out).acc)) { \
                                    (nz_out) = _nz0 & _nz1; \
                                } \
                            } \
                        } else { \
                            int _qc_sw = _bhi_sw; \
                            int _qe_sw = _expd_sw; \
                            if ((_lfl_sw & LSI4_W_LIMB_LO_SIGNED) != 0u) { \
                                uint _sh_sw = uint(swizzled_lo_limb_exp_shift(_lfl_sw)); \
                                _qc_sw = shl_i32_safe(_bhi_sw, _sh_sw) + extract_i8_from_uvec2(_lo_w, _jb_sw); \
                                _qe_sw = _expd_sw - int(_sh_sw); \
                            } else if (_lfl_sw != 0u) { \
                                uint _ua_sw = uint(_bhi_sw); \
                                if ((_lfl_sw & LSI4_W_LIMB_HAS_LO) != 0u) { \
                                    _ua_sw = (_ua_sw << 8u) | extract_u8_from_uvec2(_lo_w, _jb_sw); \
                                    _qe_sw -= 8; \
                                } \
                                if ((_lfl_sw & LSI4_W_LIMB_HAS_LO0) != 0u) { \
                                    _ua_sw = (_ua_sw << 8u) | extract_u8_from_uvec2(_lo0_w, _jb_sw); \
                                    _qe_sw -= 8; \
                                } \
                                if ((_lfl_sw & LSI4_W_LIMB_HAS_LO00) != 0u) { \
                                    _ua_sw = (_ua_sw << 8u) | extract_u8_from_uvec2(_lo00_w, _jb_sw); \
                                    _qe_sw -= 8; \
                                } \
                                _qc_sw = int(_ua_sw); \
                            } \
                            if (_scf_sw == 5u) { \
                                if (_et_exp8 != 0u && _qc_sw != 0) { \
                                    (acc_out) = sticky_acc_i64_from_i64( \
                                        lsi4_i64_from_i32(_qc_sw), \
                                        _qe_sw + int(_et_exp8) - exp8_16_bias_for_subfmt(_sub_sw, (native_dt)) \
                                    ); \
                                } \
                            } else { \
                                StickyAccI64 _qacc_sw = sticky_acc_i64_from_i64(lsi4_i64_from_i32(_qc_sw), _qe_sw); \
                                if (_scf_sw == 0u) { \
                                    (acc_out) = _qacc_sw; \
                                } else { \
                                    (acc_out) = scale_sticky_i64_by_f32_bits_exact(_qacc_sw, _schi_sw, (nf_out), (nz_out)); \
                                    if (_scf_sw == LSI4_GPU_TILE_SCALE_F32_AFFINE_16 && swizzled_subfmt_has_f32_affine_zp(_sub_sw)) { \
                                        uint _zpb_sw = 0u; \
                                        LSI4_BLK64_LOAD_TILE_SCALE_BITS(READ_PLANES, _sc_sw >> 2u, _scf_sw, _r16_sw, 2u, _zpb_sw); \
                                        if ((_zpb_sw & 0x7FFFFFFFu) != 0u || lsi4_i64_is_zero((acc_out).acc)) { \
                                            merge_f32_bits_addend_into_sticky_i64(_zpb_sw, (acc_out), (nf_out), (nz_out)); \
                                        } \
                                    } \
                                } \
                            } \
                        } \
                    } \
                } \
            } \
        } \
    } while (false)

// Unified dispatcher over swizzled Wave32 tiles AND/OR block64 planes (including mixed `0xFF` fallback).
#define LSI4_DECODE_V3_ANY_ELEM_STICKY( \
    READ_PLANES, READ_MC, READ_TILE_DIR, READ_PLANE_B, \
    has_tile_dir, allow_plane_b, row, col, K_cols, native_dt, \
    acc_out, nf_out, nz_out, qa_plane_b_out, etop_plane_b_out, is_plane_b_out, is_h64_out \
) \
    do { \
        uint _r_v3 = (row); \
        uint _c_v3 = (col); \
        uint _K_v3 = (K_cols); \
        uint _nb64_v3 = (_K_v3 + 63u) >> 6u; \
        bool _fb_b64 = false; \
        LSI4_DECODE_SWIZZLED_ELEM_STICKY_CORE( \
            READ_PLANES, READ_MC, READ_TILE_DIR, (has_tile_dir), (allow_plane_b), \
            _r_v3 >> 4u, _r_v3 & 15u, _c_v3 >> 6u, _c_v3 & 63u, _nb64_v3, (native_dt), \
            (acc_out), (nf_out), (nz_out), (qa_plane_b_out), (etop_plane_b_out), (is_plane_b_out), (is_h64_out), _fb_b64 \
        ); \
        if (_fb_b64) { \
            uint _nbkt_v3 = READ_MC(LSI4_MC_WORD_BUCKET_COUNT) & 0x7FFFFFFFu; \
            uint _b64_v3; \
            uint _l64_v3; \
            if (_nbkt_v3 != 0u) { \
                _b64_v3 = _r_v3 * _nb64_v3 + (_c_v3 >> 6u); \
                _l64_v3 = _c_v3 & 63u; \
            } else { \
                uint _eidx_v3 = _r_v3 * _K_v3 + _c_v3; \
                _b64_v3 = _eidx_v3 >> 6u; \
                _l64_v3 = _eidx_v3 & 63u; \
            } \
            uint _oa_v3 = 0u, _ma_v3 = LSI4_GPU_ENC_ZERO_SENTINEL; \
            LSI4_RESOLVE_BLOCK64_DIR_A_ENTRY(READ_MC, READ_TILE_DIR, _b64_v3, _oa_v3, _ma_v3); \
            uint _plen_v3 = READ_MC(LSI4_MC_WORD_PLANES_BYTE_LEN); \
            LSI4_DECODE_BLOCK64_ELEM_STICKY_AT( \
                READ_PLANES, READ_MC, READ_PLANE_B, _plen_v3, _oa_v3, _ma_v3, _b64_v3, _l64_v3, \
                (native_dt), (acc_out), (nf_out), (nz_out), (is_h64_out) \
            ); \
        } \
    } while (false)

uint pack_strict_w_meta_u32(uint w_nf, uint w_nz, bool w_is_h64) {
    if (w_nf != 0u) return w_nf;
    return (w_is_h64 ? 2u : 0u) | (w_nz & 1u);
}

void unpack_strict_w_meta_u32(uint meta, out uint w_nf, out uint w_nz, out bool w_is_h64) {
    if ((meta & 0x7FFFFFFFu) >= 0x7F800000u) {
        w_nf = meta;
        w_nz = 0u;
        w_is_h64 = false;
    } else {
        w_nf = 0u;
        w_nz = meta & 1u;
        w_is_h64 = (meta & 2u) != 0u;
    }
}

// Canonical strict/fallback weight element decoder shared across `gemv_float_strict_fallback`,
// `gemm_dyadic_strict_fallback`, and `moe_dyadic_strict_fallback` (`Core Rule 2`).
#define LSI4_DECODE_STRICT_WEIGHT_STICKY( \
    READ_PLANES, READ_MC, READ_TILE_DIR, READ_PLANE_B, READ_SC, READ_ZP, READ_GI, \
    row, col, M_rows, K_cols, native_dt, is_raw, has_tdir, has_sc, has_zp, has_gi, gidx_g16, \
    scale_cfg, group_size_pk, scale_cols, raw_byte_len, w_acc_out, w_nf_out, w_nz_out, w_is_h64_out \
) \
    do { \
        (w_acc_out) = sticky_acc_i64_zero(); \
        (w_nf_out) = 0u; \
        (w_nz_out) = 0u; \
        (w_is_h64_out) = false; \
        uint _rm_sw = (row); \
        uint _cl_sw = (col); \
        uint _mr_sw = (M_rows); \
        uint _kc_sw = (K_cols); \
        uint _nd_sw = (native_dt); \
        if (is_raw) { \
            LSI4_LOAD_RAW_BLOCK64_ELEM_STICKY( \
                READ_PLANES, (raw_byte_len), 0u, _rm_sw * _kc_sw + _cl_sw, _nd_sw, \
                (w_acc_out), (w_nf_out), (w_nz_out) \
            ); \
        } else { \
            int _qa_un = 0; \
            uint _et_un = 0u; \
            bool _lp_un = false; \
            LSI4_DECODE_V3_ANY_ELEM_STICKY( \
                READ_PLANES, READ_MC, READ_TILE_DIR, READ_PLANE_B, \
                (has_tdir), false, _rm_sw, _cl_sw, _kc_sw, _nd_sw, \
                (w_acc_out), (w_nf_out), (w_nz_out), _qa_un, _et_un, _lp_un, (w_is_h64_out) \
            ); \
        } \
        bool _hz_sw = (has_zp) && !(w_is_h64_out); \
        bool _hs_sw = (has_sc); \
        if (_hz_sw || _hs_sw) { \
            int _zp_sw = 0; \
            if (_hz_sw) { \
                LSI4_LOAD_COMP_QZERO_FROM_CFG( \
                    READ_ZP, READ_GI, true, (has_gi), (gidx_g16), \
                    (scale_cfg), (group_size_pk), (scale_cols), _mr_sw, _rm_sw, _cl_sw, _zp_sw \
                ); \
            } \
            uint _scb_sw = 0x3F800000u; \
            if (_hs_sw) { \
                LSI4_LOAD_COMP_SCALE_FROM_CFG( \
                    READ_SC, READ_GI, true, (has_gi), (gidx_g16), \
                    (scale_cfg), (group_size_pk), (scale_cols), _mr_sw, _kc_sw, _rm_sw, _cl_sw, _scb_sw \
                ); \
            } \
            apply_comp_zp_and_scale_to_elem_sticky_i64( \
                (w_acc_out), (w_nf_out), (w_nz_out), _hz_sw, _zp_sw, _hs_sw, _scb_sw \
            ); \
        } \
    } while (false)

// Binary-search & merge all matching `H_64` `CSR` (`uvec2` `f64` bits in `mc_plan`) entries for `(row, col)`.
#define LSI4_MERGE_H64_CSR_ELEM_STICKY_I64(READ_MC, row, col, acc_io, nf_io, nz_io, any_hit_out) \
    do { \
        (any_hit_out) = false; \
        uint _hro_e = READ_MC(LSI4_VK_MC_WORD_H64_CSR_RO_OFF); \
        uint _hck_e = READ_MC(LSI4_VK_MC_WORD_H64_CSR_CK_OFF); \
        uint _hcv_e = READ_MC(LSI4_VK_MC_WORD_H64_CSR_CV_OFF); \
        if (_hro_e != 0u && _hck_e != 0u && _hcv_e != 0u) { \
            uint _lo_hc = READ_MC(_hro_e + (row)); \
            uint _end_hc = READ_MC(_hro_e + (row) + 1u); \
            uint _hi_hc = _end_hc; \
            while (_lo_hc < _hi_hc) { \
                uint _mid_hc = _lo_hc + ((_hi_hc - _lo_hc) >> 1u); \
                if (READ_MC(_hck_e + _mid_hc) < (col)) { \
                    _lo_hc = _mid_hc + 1u; \
                } else { \
                    _hi_hc = _mid_hc; \
                } \
            } \
            while (_lo_hc < _end_hc && READ_MC(_hck_e + _lo_hc) == (col)) { \
                uvec2 _r64_hc = uvec2( \
                    READ_MC(_hcv_e + _lo_hc * 2u + 0u), \
                    READ_MC(_hcv_e + _lo_hc * 2u + 1u) \
                ); \
                merge_f64_bits_addend_into_sticky_i64(_r64_hc, (acc_io), (nf_io), (nz_io)); \
                (any_hit_out) = true; \
                _lo_hc += 1u; \
            } \
        } \
    } while (false)

#endif // LSI4_GPU_VULKAN_BLOCK64_PLANE_UNPACK_GLSL
