// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/common/vop3p_float_unpack.hpp — Canonical Single-Definition Pure-Integer 32-Bit
// VGPR VOP3P 2x16-Bit Float Unpackers (Subformats 22, 21, 16 -> BF16 short8/short2; Subformats 23,
// 19, 20 -> FP16 half8/half2), Multi-Band Strict-Bitwise Octave Splitting, 0-ULP Subformat 19
// Scale Invariant Helpers, and Compact Swizzled Tile Element Decoding.
//
// What this module computes:
//   Reconstructs 100% bit-exact IEEE-754 BF16, FP16, FP8 (E4M3), and FP32 weight elements and
//   multi-limb integer slices in full 32-bit VGPRs using pure-integer byte permutations and
//   packed 2x16-bit bitfield arithmetic (zero LDS lookup tables on fast-inference paths, zero
//   True16 .l/.h sub-register instructions), parameterized on <bool UNROLL_K = true> and
//   split_part (0 for single-pass fast-inference; 1..3 for 3-band strict-bitwise octave splitting).
//
// Why its math is exact:
//   Every subformat unpacker restores the exact IEEE-754 sign, biased exponent, and significand
//   bits (including 2^8 BF16 and 2^10 FP16 subnormal pre-scaling so subnormal products never flush).
//   When eff_sub == 19u (FP16 7-slice dyadic) with s_scf == LSI4_GPU_TILE_SCALE_F32_16, sc_b encodes
//   2^(e_top - 36), so e_top is ((sc_b & 0x7FFFFFFFu) == 0u) ? 0u : ((sc_b >> 23u) - 91u) (matching
//   -10 exponent compensation on 1 <= e_top <= 12 subnormals), and (!sc_exp8 && s_scf != NONE)
//   post-scaling by ts_b * 2^21 is strictly guarded by eff_sub == 16u (BF16 only, never FP16 eff_sub == 19u).
//
// Used by:
//   - Included by gpu_amd/rdna4/common/raw_act_loaders.hpp and gpu_amd/rdna4/{gemv,gemm,moe,funnel}/*.hpp.
//
// Calls:
//   - Wrappers and pointer helpers in gpu_amd/rdna4/common/vdot_and_wmma_ops.hpp.

#include "vdot_and_wmma_ops.hpp"

// ============================================================================
// 1. Pure-Integer FP32 -> BF16 / FP16 u16 RNE Converters (0 True16 .l / .h)
// ============================================================================

static __attribute__((always_inline)) u32 f32_bits_to_bf16_u16_rdna4(u32 u) {
    return f32_bits_to_bf16_rne_int(u);
}

static __attribute__((always_inline)) u32 f32_bits_to_f16_u16_rdna4(u32 u) {
    return f32_bits_to_f16_rne_int(u);
}

// ============================================================================
// 2. Pure-Integer 32-Bit VGPR VOP3P 2x16-Bit Pair & 8-Elem Unpackers
//    Parameterized on <bool UNROLL_K = true> + split_part (0=fast-inference, 1..3=strict-bitwise)
// ============================================================================

static __attribute__((always_inline)) u32 unpack_bf16_subfmt22_pair_u32_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 cw16,
    u32 hi8,
    u32 k
) {
    u32 et2 = (e_top & 0xFFu) * 0x00010001u;
    u32 w_src = (k < 2u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
    u32 sm2 = __builtin_amdgcn_perm(0u, w_src, ((k & 1u) == 0u) ? 0x04010400u : 0x04030402u);
    u32 de_e = (((hi8 >> (2u * k)) & 1u) << 2u) | ((cw16 >> (4u * k)) & 3u);
    u32 de_o = (((hi8 >> (2u * k + 1u)) & 1u) << 2u) | ((cw16 >> (4u * k + 2u)) & 3u);
    u32 de2 = de_e | (de_o << 16u);
    u32 exp2 = ((et2 | 0x01000100u) - de2) & 0x00FF00FFu;
    u32 sgn2 = (sm2 & 0x00800080u) << 8u;
    u32 mant2 = sm2 & 0x007F007Fu;
    u32 raw2 = sgn2 | (exp2 << 7u) | mant2;
    u32 sm_e = sm2 & 0xFFu;
    u32 sm_o = sm2 >> 16u;
    u32 ze_nz = sm_e | (de_e ^ 7u);
    u32 zo_nz = sm_o | (de_o ^ 7u);
    u32 zmask = ((ze_nz == 0u) ? 0u : 0x0000FFFFu) | ((zo_nz == 0u) ? 0u : 0xFFFF0000u);
    return (raw2 & zmask) & ((e_top == 0u) ? 0u : 0xFFFFFFFFu);
}

static __attribute__((always_inline)) short2 unpack_bf16_subfmt22_short2_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 cw16,
    u32 hi8,
    u32 k
) {
    return pack_short2_from_u32_rdna4(unpack_bf16_subfmt22_pair_u32_rdna4(e_top, w0_pair, cw16, hi8, k));
}

// Pure 32-bit guard-bit SWAR unpack of subfmt 22 (PRELIM1_BF16_11B) -> IEEE-754 BF16 short8 (0 LUT, 0 .l/.h).
template <bool UNROLL_K = true>
static __attribute__((always_inline)) short8 unpack_bf16_subfmt22_short8_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 cw16,
    u32 hi8
) {
    u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    if constexpr (UNROLL_K) {
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 pk = unpack_bf16_subfmt22_pair_u32_rdna4(e_top, w0_pair, cw16, hi8, k);
            p0 = p1; p1 = p2; p2 = p3; p3 = pk;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (u32 k = 0u; k < 4u; ++k) {
            u32 pk = unpack_bf16_subfmt22_pair_u32_rdna4(e_top, w0_pair, cw16, hi8, k);
            p0 = p1; p1 = p2; p2 = p3; p3 = pk;
        }
    }
    return pack_u32x4_to_short8_rdna4(p0, p1, p2, p3);
}

static __attribute__((always_inline)) u32 unpack_bf16_subfmt21_swar_pair_u32_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 k
) {
    u32 w_src = (k < 2u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
    u32 sm2 = __builtin_amdgcn_perm(0u, w_src, ((k & 1u) == 0u) ? 0x04010400u : 0x04030402u);
    u32 nib_e = (nw >> (8u * k)) & 0xFu;
    u32 nib_o = (nw >> (8u * k + 4u)) & 0xFu;
    u32 etp1_2 = (((e_top + 1u) & 0xFFu) * 0x00010001u) | 0x01000100u;
    u32 exp2 = (etp1_2 - (nib_e | (nib_o << 16u))) & 0x00FF00FFu;
    u32 sgn2 = (sm2 & 0x00800080u) << 8u;
    u32 mant2 = sm2 & 0x007F007Fu;
    u32 et_nz = (e_top == 0u) ? 0u : 0x7FFF7FFFu;
    u32 nz2 = (((nib_e == 0u) ? 0u : 0x00007FFFu) | ((nib_o == 0u) ? 0u : 0x7FFF0000u)) & et_nz;
    return sgn2 | (((exp2 << 7u) | mant2) & nz2);
}

static __attribute__((always_inline)) u32 unpack_bf16_subfmt21_or_16_pair_u32_rdna4(
    u32 eff_sub,
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 k,
    u32 split_part = 0u
) {
    bool is21 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4);
    bool prescale21 = is21 && (e_top >= 1u && e_top <= 14u);
    u32 w_src = (k < 2u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
    u32 pair_u = 0u;
    #pragma unroll
    for (u32 hi = 0u; hi < 2u; ++hi) {
        u32 jb = 2u * k + hi;
        u32 b0v = (w_src >> (((jb & 3u) * 8u))) & 0xFFu;
        u32 nib = (nw >> (jb * 4u)) & 0xFu;
        u32 bf16 = 0u;
        if (is21) {
            u32 sgn15 = (b0v & 0x80u) << 8u;
            u32 mant7 = b0v & 0x7Fu;
            bool keep = (split_part == 0u)
                || ((split_part == 1u) ? (nib <= 5u) : ((split_part == 2u) ? (nib >= 6u && nib <= 10u) : (nib >= 11u)));
            if (e_top == 0u || nib == 0u || !keep) {
                bf16 = (split_part <= 1u) ? sgn15 : 0u;
            } else if (nib <= e_top) {
                u32 exp8 = (e_top + 1u - nib) + (prescale21 ? 8u : 0u);
                bf16 = sgn15 | ((exp8 & 0xFFu) << 7u) | mant7;
            } else {
                u32 lz = (u32)__builtin_clz(mant7 | 1u) - 24u;
                bf16 = (mant7 == 0u) ? sgn15 : (sgn15 | ((9u - lz) << 7u) | ((mant7 << lz) & 0x7Fu));
            }
        } else {
            u32 code12 = b0v | (nib << 8u);
            u32 edp1 = (code12 >> 7u) & 0xFu;
            u32 sgn15 = ((code12 >> 11u) & 1u) << 15u;
            u32 mant7 = code12 & 0x7Fu;
            bool keep = (split_part == 0u)
                || ((split_part == 1u) ? (edp1 <= 5u) : ((split_part == 2u) ? (edp1 >= 6u && edp1 <= 10u) : (edp1 >= 11u)));
            bf16 = ((e_top == 0u) | (edp1 == 0u) | (!keep)) ? 0u
                 : (sgn15 | (((e_top + 1u - edp1) & 0xFFu) << 7u) | mant7);
        }
        pair_u |= (bf16 << (hi * 16u));
    }
    return pair_u;
}

static __attribute__((always_inline)) short2 unpack_bf16_subfmt21_or_16_short2_rdna4(
    u32 eff_sub,
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 k,
    u32 split_part = 0u
) {
    return pack_short2_from_u32_rdna4(
        unpack_bf16_subfmt21_or_16_pair_u32_rdna4(eff_sub, e_top, w0_pair, nw, k, split_part));
}

// Pure 32-bit unpack of BF16 subfmt 21 (T5_MEMSAVER_SM8_SH4) & subfmt 16 (T5_DYADIC_EXPDELTA_IU8) -> BF16 short8.
// split_part: 0 = full fast-inference 1-WMMA fastpath; 1..3 = 3-band strict-bitwise StickyAccI64 octave split.
template <bool UNROLL_K = true>
static __attribute__((always_inline)) short8 unpack_bf16_subfmt21_or_16_short8_rdna4(
    u32 eff_sub,
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 split_part = 0u
) {
    u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    if constexpr (UNROLL_K) {
        bool is21 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4);
        bool slow21 = ((e_top >= 1u) & (e_top <= 14u)) | (e_top > 254u);
        if (is21 && split_part == 0u && __builtin_amdgcn_ballot_w32(slow21) == 0u) {
            p0 = unpack_bf16_subfmt21_swar_pair_u32_rdna4(e_top, w0_pair, nw, 0u);
            p1 = unpack_bf16_subfmt21_swar_pair_u32_rdna4(e_top, w0_pair, nw, 1u);
            p2 = unpack_bf16_subfmt21_swar_pair_u32_rdna4(e_top, w0_pair, nw, 2u);
            p3 = unpack_bf16_subfmt21_swar_pair_u32_rdna4(e_top, w0_pair, nw, 3u);
            return pack_u32x4_to_short8_rdna4(p0, p1, p2, p3);
        }
    }
    #pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 4u; ++k) {
        u32 pk = unpack_bf16_subfmt21_or_16_pair_u32_rdna4(eff_sub, e_top, w0_pair, nw, k, split_part);
        p0 = p1; p1 = p2; p2 = p3; p3 = pk;
    }
    return pack_u32x4_to_short8_rdna4(p0, p1, p2, p3);
}

static __attribute__((always_inline)) u32 unpack_fp16_subfmt23_pair_pre_u32_rdna4(
    u32 et_guard2,
    u32 et_nz_mask,
    i32x2 w0_pair,
    u32 nw,
    u32 cw16,
    u32 k
) {
    u32 w_src  = (k < 2u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
    u32 sm2    = __builtin_amdgcn_perm(0u, w_src, ((k & 1u) == 0u) ? 0x04010400u : 0x04030402u);
    u32 nw_k   = nw >> (8u * k);
    u32 nib2   = (nw_k & 0xFu) | ((nw_k & 0xF0u) << 12u);
    u32 cw_k   = cw16 >> (4u * k);
    u32 cr2    = (cw_k & 3u) | ((cw_k & 0xCu) << 14u);
    u32 de2    = (cr2 << 1u) | ((nib2 >> 3u) & 0x00010001u);
    u32 exp2   = (et_guard2 - de2) & 0x001F001Fu;
    u32 sgn2   = (sm2 & 0x00800080u) << 8u;
    u32 mlo2   = nib2 & 0x00070007u;
    u32 mant2  = ((sm2 & 0x007F007Fu) << 3u) | mlo2;
    u32 raw2   = sgn2 | (exp2 << 10u) | mant2;
    u32 z_swar = sm2 | mlo2 | (de2 ^ 0x00070007u);
    u32 zmask  = (((z_swar & 0xFFFFu) == 0u) ? 0u : 0x0000FFFFu)
               | (((z_swar >> 16u) == 0u) ? 0u : 0xFFFF0000u);
    return (raw2 & zmask) & et_nz_mask;
}

static __attribute__((always_inline)) u32 unpack_fp16_subfmt23_pair_u32_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 cw16,
    u32 k
) {
    u32 et_guard2  = ((e_top & 0x3Fu) * 0x00010001u) | 0x00400040u;
    u32 et_nz_mask = (e_top == 0u) ? 0u : 0xFFFFFFFFu;
    return unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_pair, nw, cw16, k);
}

static __attribute__((always_inline)) half2 unpack_fp16_subfmt23_half2_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 cw16,
    u32 k
) {
    return pack_half2_from_u32_rdna4(unpack_fp16_subfmt23_pair_u32_rdna4(e_top, w0_pair, nw, cw16, k));
}

// Pure 32-bit guard-bit SWAR unpack of subfmt 23 (PRELIM1_FP16_14B) -> IEEE-754 FP16 half8 (0 LUT, 0 .l/.h).
template <bool UNROLL_K = true>
static __attribute__((always_inline)) half8 unpack_fp16_subfmt23_half8_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 cw16
) {
    u32 et_guard2  = ((e_top & 0x3Fu) * 0x00010001u) | 0x00400040u;
    u32 et_nz_mask = (e_top == 0u) ? 0u : 0xFFFFFFFFu;
    u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    if constexpr (UNROLL_K) {
        p0 = unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_pair, nw, cw16, 0u);
        p1 = unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_pair, nw, cw16, 1u);
        p2 = unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_pair, nw, cw16, 2u);
        p3 = unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_pair, nw, cw16, 3u);
    } else {
        #pragma clang loop unroll(disable)
        for (u32 k = 0u; k < 4u; ++k) {
            u32 pk = unpack_fp16_subfmt23_pair_u32_rdna4(e_top, w0_pair, nw, cw16, k);
            p0 = p1; p1 = p2; p2 = p3; p3 = pk;
        }
    }
    return pack_u32x4_to_half8_rdna4(p0, p1, p2, p3);
}

static __attribute__((always_inline)) u32 unpack_fp16_subfmt19_pair_u32_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 cw16,
    u32 hi8,
    u32 k,
    u32 split_part = 0u
) {
    bool prescale19 = (e_top >= 1u && e_top <= 12u);
    u32 w_src = (k < 2u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
    u32 pair_u = 0u;
    #pragma unroll
    for (u32 hi = 0u; hi < 2u; ++hi) {
        u32 jb = 2u * k + hi;
        u32 b0v = (w_src >> ((jb & 3u) * 8u)) & 0xFFu;
        u32 nib4 = (nw >> (jb * 4u)) & 0xFu;
        u32 cr2 = (cw16 >> (jb * 2u)) & 3u;
        u32 sgn15 = ((hi8 >> jb) & 1u) << 15u;
        u32 code14 = b0v | (nib4 << 8u) | (cr2 << 12u);
        u32 edp1 = (code14 >> 10u) & 0xFu;
        u32 m10 = code14 & 0x3FFu;
        bool keep = (split_part == 0u)
            || ((split_part == 1u) ? (edp1 <= 4u) : ((split_part == 2u) ? (edp1 >= 5u && edp1 <= 8u) : (edp1 >= 9u)));
        u32 fp16 = 0u;
        if (e_top != 0u && edp1 != 0u && keep) {
            if (edp1 <= 12u) {
                u32 exp5 = (e_top + 1u - edp1) + (prescale19 ? 10u : 0u);
                fp16 = sgn15 | ((exp5 & 0x1Fu) << 10u) | m10;
            } else if (m10 != 0u) {
                u32 lz = (u32)__builtin_clz(m10 | 1u) - 21u;
                fp16 = sgn15 | ((11u - lz) << 10u) | ((m10 << lz) & 0x3FFu);
            }
        }
        pair_u |= (fp16 << (hi * 16u));
    }
    return pair_u;
}

static __attribute__((always_inline)) half2 unpack_fp16_subfmt19_half2_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 cw16,
    u32 hi8,
    u32 k,
    u32 split_part = 0u
) {
    return pack_half2_from_u32_rdna4(
        unpack_fp16_subfmt19_pair_u32_rdna4(e_top, w0_pair, nw, cw16, hi8, k, split_part));
}

// Pure 32-bit unpack of FP16 subfmt 19 (RUNTIME_DYADIC_F16_7, including 2^10 subnormal pre-scale when 1<=e_top<=12)
// -> IEEE-754 FP16 half8 (0 LUT, 0 .l/.h).
template <bool UNROLL_K = true>
static __attribute__((always_inline)) half8 unpack_fp16_subfmt19_half8_rdna4(
    u32 e_top,
    i32x2 w0_pair,
    u32 nw,
    u32 cw16,
    u32 hi8,
    u32 split_part = 0u
) {
    u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    if constexpr (UNROLL_K) {
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 pk = unpack_fp16_subfmt19_pair_u32_rdna4(e_top, w0_pair, nw, cw16, hi8, k, split_part);
            p0 = p1; p1 = p2; p2 = p3; p3 = pk;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (u32 k = 0u; k < 4u; ++k) {
            u32 pk = unpack_fp16_subfmt19_pair_u32_rdna4(e_top, w0_pair, nw, cw16, hi8, k, split_part);
            p0 = p1; p1 = p2; p2 = p3; p3 = pk;
        }
    }
    return pack_u32x4_to_half8_rdna4(p0, p1, p2, p3);
}

// ============================================================================
// 3. Canonical #1494 0-ULP Subfmt 19 Scale & e_top Invariant Helpers
// ============================================================================

// Canonical e_top resolver for BF16/FP16 1-WMMA & V_DOT2 dyadic tiles:
//   - EXP8_16: byte `id16` (minus 112 when !IS_BF16 && eff_sub == 19u && et_raw > 112u).
//   - !IS_BF16 && eff_sub == 19u && s_scf == F32_16: sc_b is 2^(e_top - 36), so e_top MUST be
//     ((sc_b & 0x7FFFFFFFu) == 0u) ? 0u : ((sc_b >> 23u) - 91u), matching ps_mask16 -10 on subnormals.
//   - Otherwise (!sc_exp8): 127u for BF16 (paired with ts_b * 2^21 when eff_sub == 16u), 15u for FP16.
template <bool IS_BF16, typename ScPtrT>
static __attribute__((always_inline)) u32 resolve_dyadic_1wmma_etop_rdna4(
    u32 eff_sub,
    u32 s_scf,
    ScPtrT sc_base_u32,
    u32 id16
) {
    if (s_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
        u32 et_raw = (sc_base_u32[id16 >> 2u] >> ((id16 & 3u) << 3u)) & 0xFFu;
        if constexpr (!IS_BF16) {
            return (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7 && et_raw > 112u)
                ? (et_raw - 112u) : et_raw;
        }
        return et_raw;
    }
    if constexpr (!IS_BF16) {
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
            && s_scf == LSI4_GPU_TILE_SCALE_F32_16) {
            u32 sc_b = sc_base_u32[id16];
            return ((sc_b & 0x7FFFFFFFu) == 0u) ? 0u : ((sc_b >> 23u) - 91u);
        }
        return 15u;
    } else {
        (void)eff_sub;
        return 127u;
    }
}

// Register-prefetched variant of resolve_dyadic_1wmma_etop_rdna4 (when sc_raw was prefetched from
// sc_ptr[(s_scf == 5u) ? (id16 >> 2u) : ((s_scf == 2u) ? id16 : (id16 >> 1u))]).
template <bool IS_BF16>
static __attribute__((always_inline)) u32 resolve_dyadic_1wmma_etop_from_raw_rdna4(
    u32 eff_sub,
    u32 s_scf,
    u32 sc_raw,
    u32 id16
) {
    if (s_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
        u32 et_raw = (sc_raw >> ((id16 & 3u) << 3u)) & 0xFFu;
        if constexpr (!IS_BF16) {
            return (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7 && et_raw > 112u)
                ? (et_raw - 112u) : et_raw;
        }
        return et_raw;
    }
    if constexpr (!IS_BF16) {
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
            && s_scf == LSI4_GPU_TILE_SCALE_F32_16) {
            return ((sc_raw & 0x7FFFFFFFu) == 0u) ? 0u : ((sc_raw >> 23u) - 91u);
        }
        return 15u;
    } else {
        (void)eff_sub;
        return 127u;
    }
}

template <bool IS_BF16>
static __attribute__((always_inline)) bool dyadic_1wmma_row_prescaled_rdna4(u32 eff_sub, u32 e_top) {
    if constexpr (IS_BF16) {
        return (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4) && (e_top >= 1u && e_top <= 14u);
    } else {
        return (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7) && (e_top >= 1u && e_top <= 12u);
    }
}

// CRITICAL #1494 0-ULP guard: (!sc_exp8 && s_scf != NONE) post-scaling by ts_b * 2^21 MUST be
// guarded by eff_sub == 16u (BF16 T5_DYADIC_EXPDELTA_IU8 only, NEVER FP16 eff_sub == 19u).
static __attribute__((always_inline)) bool dyadic_1wmma_needs_ts_postscale21_rdna4(u32 eff_sub, u32 s_scf) {
    return (eff_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8)
        && (s_scf != LSI4_GPU_TILE_SCALE_EXP8_16)
        && (s_scf != LSI4_GPU_TILE_SCALE_NONE);
}

// ============================================================================
// 3B. Scoped TORCH_STAGE_RNE Cyclic StaggerU & Pre-WMMA BF16 CSR Patch Helpers
// ============================================================================
// Backed by Lean 4 Primary Theorem 7 (rdna4_cyclic_staggeru_prewmma_csr_and_moe_fp32_combine_exact,
// proofs/LosslessSparseInt4/Rdna4VdotAndFloatTrees.lean:5836-7160, commit 8610ecf).

// Division-free cyclic blk64 wrap modulo num_b64 (0 hardware division or modulo ops).
static __attribute__((always_inline)) u32 wrap_blk64_rdna4(u32 blk_start, u32 step, u32 num_b64) {
    u32 s = blk_start + step;
    return (s >= num_b64) ? (s - num_b64) : s;
}

// Single-token (N == 1) hipBLASLt StaggerU blk64 start for BF16 linear projections.
static __attribute__((always_inline)) u32 stagger_blk_start_linear_n1_rdna4(
    u32 tile_m,
    u32 M,
    u32 K,
    u32 num_b64
) {
    u32 bs = 0u;
    if (K == 2048u) {
        bs = (M > 64u)
            ? (((tile_m >> 2u) & 15u) << 1u)
            : ((M > 32u) ? (((tile_m >> 1u) & 15u) << 1u) : 0u);
    }
    return (bs < num_b64) ? bs : 0u;
}

// Multi-token (N >= 2) hipBLASLt StaggerU blk64 start for BF16 linear and grouped MoE projections.
static __attribute__((always_inline)) u32 stagger_blk_start_n2_plus_rdna4(
    u32 tile_m,
    u32 M,
    u32 K,
    u32 num_b64
) {
    u32 bs = 0u;
    if (K == 2048u) {
        bs = (M > 32u) ? (((tile_m >> 1u) & 15u) << 1u) : 0u;
    } else if (K == 1024u) {
        bs = (M > 128u) ? (((tile_m >> 3u) & 7u) << 1u) : 0u;
    }
    return (bs < num_b64) ? bs : 0u;
}

// Single-token (N == 1) batched-GEMM (MT_M = 128) StaggerU blk64 start for BF16 MoE projections.
static __attribute__((always_inline)) u32 stagger_blk_start_moe_bmm_n1_rdna4(
    u32 tile_m,
    u32 M,
    u32 num_b64
) {
    u32 half_b64 = num_b64 >> 1u;
    if (M <= 128u || half_b64 == 0u) {
        return 0u;
    }
    u32 p2 = 1u << (31u - (u32)__builtin_clz(half_b64));
    u32 s16 = (p2 < 32u) ? p2 : 32u;
    u32 bs = ((tile_m >> 3u) & (s16 - 1u)) << 1u;
    return (bs < num_b64) ? bs : 0u;
}

// Per-wave hoisted Compressed Sparse Row state for pre-WMMA BF16 outlier restoration into wt_s8
// (0 CSR memory loads inside or after the blk64 loop on zero-outlier 16-row tiles).
struct Rdna4PreWmmaBf16CsrWave {
    CGPtr<u32> csr_ck;
    CGPtr<u32> csr_cv;
    u32 csr_beg;
    u32 csr_end;
    u32 csr_cur;
    bool wave_any_csr;
    bool csr_handled;
};

static __attribute__((always_inline)) Rdna4PreWmmaBf16CsrWave init_pre_wmma_bf16_csr_wave_rdna4(
    bool enable_pre_wmma_csr,
    CGPtr<u32> mc_plan_u32,
    u32 num_buckets,
    u32 rm,
    u32 M,
    u32 blk_start
) {
    Rdna4PreWmmaBf16CsrWave st = {nullptr, nullptr, 0u, 0u, 0u, false, false};
    if (!enable_pre_wmma_csr || mc_plan_u32 == nullptr) {
        return st;
    }
    u32 st_fl = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    if ((st_fl & LSI4_MC_STATIC_HAS_NAT_CSR) == 0u) {
        st.csr_handled = true;
        return st;
    }
    #pragma clang loop unroll(disable)
    for (u32 bi = 0u; bi < num_buckets; ++bi) {
        u32 c4 = __builtin_amdgcn_readfirstlane(
            mc_plan_u32[LSI4_MC_HEADER_WORDS + bi * LSI4_MC_BUCKET_WORDS + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
        if (dyadic_1wmma_needs_ts_postscale21_rdna4(c4 & 0xFFu, (c4 >> 8u) & 0xFFu)) {
            return st;
        }
    }
    CGPtr<u32> csr_ro = uniform_g_ptr_u32_rdna4(
        load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO));
    CGPtr<u32> csr_ck = (csr_ro != nullptr)
        ? uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO))
        : nullptr;
    CGPtr<u32> csr_cv = (csr_ck != nullptr)
        ? uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO))
        : nullptr;
    if (csr_cv == nullptr) {
        st.csr_handled = true;
        return st;
    }
    st.csr_ck = csr_ck;
    st.csr_cv = csr_cv;
    if (rm < M) {
        st.csr_beg = csr_ro[rm];
        st.csr_end = csr_ro[rm + 1u];
    }
    st.csr_cur = st.csr_beg;
    st.wave_any_csr = (__builtin_amdgcn_ballot_w32(st.csr_beg < st.csr_end) != 0u);
    if (st.wave_any_csr && blk_start > 0u) {
        u32 start_col = blk_start * 64u;
        u32 lo = st.csr_beg, hi = st.csr_end;
        #pragma clang loop unroll(disable)
        while (lo < hi) {
            u32 mid = (lo + hi) >> 1u;
            if (csr_ck[mid] < start_col) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        st.csr_cur = lo;
    }
    st.csr_handled = true;
    return st;
}

static __attribute__((always_inline)) u32 patch_wt_s8_u32_pair_rdna4(
    u32 pair_u32,
    u32 hi_half,
    u32 csr_cv_f32_bits
) {
    return (hi_half == 0u)
        ? ((pair_u32 & 0xFFFF0000u) | (csr_cv_f32_bits >> 16u))
        : ((pair_u32 & 0x0000FFFFu) | (csr_cv_f32_bits & 0xFFFF0000u));
}

static __attribute__((always_inline)) short8 patch_wt_s8_bf16_csr_rdna4(
    short8 wt_s8,
    Rdna4PreWmmaBf16CsrWave& csr_st,
    u32 blk64,
    u32 g,
    u32 half
) {
    if (!csr_st.wave_any_csr) {
        return wt_s8;
    }
    i32x4 wv4 = __builtin_bit_cast(i32x4, wt_s8);
    u32 w0 = (u32)wv4[0], w1 = (u32)wv4[1], w2 = (u32)wv4[2], w3 = (u32)wv4[3];
    u32 target_col8 = blk64 * 8u + g * 2u + half;
    u32 cur = csr_st.csr_cur;
    u32 end = csr_st.csr_end;
    #pragma clang loop unroll(disable)
    while (cur < end) {
        u32 col = csr_st.csr_ck[cur];
        u32 col8 = col >> 3u;
        if (col8 < target_col8) {
            ++cur;
            continue;
        }
        if (col8 > target_col8) {
            break;
        }
        u32 cv = csr_st.csr_cv[cur];
        u32 pair_idx = (col >> 1u) & 3u;
        u32 hi_half = col & 1u;
        if (pair_idx == 0u)      w0 = patch_wt_s8_u32_pair_rdna4(w0, hi_half, cv);
        else if (pair_idx == 1u) w1 = patch_wt_s8_u32_pair_rdna4(w1, hi_half, cv);
        else if (pair_idx == 2u) w2 = patch_wt_s8_u32_pair_rdna4(w2, hi_half, cv);
        else                     w3 = patch_wt_s8_u32_pair_rdna4(w3, hi_half, cv);
        ++cur;
    }
    csr_st.csr_cur = cur;
    return pack_u32x4_to_short8_rdna4(w0, w1, w2, w3);
}

// ============================================================================
// 4. Subformat 20 & Non-Dyadic 2-Octave Hi/Lo Float Unpackers + Scale Helpers
// ============================================================================

template <bool ALLOW_NVFP4, bool UNROLL_QS = false>
static __attribute__((always_inline)) void decode_fused_2of4_sparse_va_rdna4(
    u32 eff_sub,
    u32 s_edt,
    CGPtr<u32> va_base_u32,
    CGPtr<u32> aux_base_u32,
    bool nontemp,
    u32 g,
    u32 b_lo_base,
    u32 b_hi_base,
    i32x2& va_g
) {
    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    bool sp_i8 = (eff_sub == 5u);
    u32 sp_sl = (!ALLOW_NVFP4 && eff_sub == 20u) ? 6u : (sp_i8 ? (g >> 1u) : 0u);
    u32 sp_row_idx = ((g & 1u) << 4u) | id16;
    u32 peer = ((g >> 1u) << 4u) | id16;
    u32 raw_va = load_wt_u32_rdna4(va_base_u32, sp_sl * 64u + (sp_i8 ? (sp_row_idx * 2u + half) : (peer * 2u + (g & 1u))), nontemp);
    u32 raw_ax = load_wt_u32_rdna4(aux_base_u32, sp_i8 ? ((g >> 1u) * 16u + (sp_row_idx >> 1u)) : peer, nontemp);
    u32 pay32 = sp_i8 ? raw_va : ((half == 0u) ? (raw_va & 0xFFFFu) : (raw_va >> 16u));
    u32 sel16 = ((sp_i8 ? (id16 & 1u) : (g & 1u)) != 0u) ? (raw_ax >> 16u) : (raw_ax & 0xFFFFu);
    u32 sel8 = (half == 0u) ? (sel16 & 0xFFu) : (sel16 >> 8u);
    bool is_u4_lo = (!ALLOW_NVFP4) && (eff_sub == 20u);
    bool is_nvfp4_sp = (ALLOW_NVFP4 && eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4);
    auto step_qs = [&](u32 qs) __attribute__((always_inline)) -> u32 {
        u32 sl = opaque_u32_v((sel8 >> (qs * 4u)) & 0xFu);
        u32 l0 = sl & 3u, l1 = (sl >> 2u) & 3u;
        u32 pb16 = opaque_u32_v((pay32 >> (qs * (sp_i8 ? 16u : 8u))) & 0xFFFFu);
        u32 n_pair = (pb16 & 0xFu) | (((pb16 >> 4u) & 0xFu) << 8u);
        u32 dec_pair = sp_i8 ? pb16
            : (is_u4_lo ? n_pair
            : ((ALLOW_NVFP4 && is_nvfp4_sp)
                ? (u32)unpack_nvfp4_n4_to_2e2m1_i8x4(n_pair)
                : (n_pair | ((n_pair & 0x0808u) * 0x1Eu))));
        u32 v0b = dec_pair & 0xFFu, v1b = (dec_pair >> 8u) & 0xFFu;
        return (l0 != l1) ? ((v0b << (l0 * 8u)) | (v1b << (l1 * 8u))) : 0u;
    };
    u32 b_lo = b_lo_base, b_hi = b_hi_base;
    if constexpr (UNROLL_QS) {
        b_lo |= step_qs(0u);
        b_hi |= step_qs(1u);
    } else {
        #pragma unroll
        for (u32 s_qs = 0u; s_qs < 2u; ++s_qs) {
            u32 qs = __builtin_amdgcn_readfirstlane(s_qs);
            u32 qw = step_qs(qs);
            if (qs == 0u) b_lo |= qw; else b_hi |= qw;
        }
    }
    va_g = {(i32)b_lo, (i32)b_hi};
}

// Compact zero-LUT decoder for non-dyadic integer subformats (1, 2, 5, 7, 10, 12, 13, 20) in BF16/FP16 GEMV.
static __attribute__((always_inline)) void decode_fused_gemv_nondyadic_3limb_rdna4(
    u32 eff_sub,
    u32 s_edt,
    CGPtr<u32> va_base_u32,
    CGPtr<u32> aux_base_u32,
    u32 g,
    u32 lane,
    i32x2& va0,
    i32x2& va1,
    i32x2& va2
) {
    va0 = {0, 0}; va1 = {0, 0}; va2 = {0, 0};
    u32 id16 = lane & 15u, half = lane >> 4u;
    if (eff_sub >= 7u) {
        va0 = load_wt_i32x2_rdna4(va_base_u32, g * 64u + lane * 2u, false);
    }
    if (eff_sub == 12u || eff_sub == 13u) {
        va1 = load_wt_i32x2_rdna4(va_base_u32, (4u + g) * 64u + lane * 2u, false);
        if (eff_sub == 13u) {
            va2 = load_wt_i32x2_rdna4(va_base_u32, (8u + g) * 64u + lane * 2u, false);
        }
        return;
    }
    if (eff_sub == 7u) return;
    u32 sp_b_lo = 0u, sp_b_hi = 0u;
    bool is_nib_lo = (eff_sub == 10u || eff_sub == 20u);
    if (eff_sub == 2u || is_nib_lo) {
        u32 sl_base = is_nib_lo ? 4u : 0u;
        i32x2 va_src = load_wt_i32x2_rdna4(va_base_u32, (sl_base + (g >> 1u)) * 64u + (((g & 1u) << 4u) | id16) * 2u, false);
        u32 wn = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
        u32 ev4 = wn & 0x0F0F0F0Fu, od4 = (wn >> 4u) & 0x0F0F0F0Fu;
        u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
        u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
        if (!is_nib_lo) {
            va0 = {(i32)(u0 | ((u0 & 0x08080808u) * 0x1Eu)), (i32)(u1 | ((u1 & 0x08080808u) * 0x1Eu))};
        } else {
            sp_b_lo = u0 << 4u;
            sp_b_hi = u1 << 4u;
            if (eff_sub == 10u) va1 = {(i32)sp_b_lo, (i32)sp_b_hi};
        }
    }
    if (eff_sub == 1u || eff_sub == 5u || eff_sub == 20u) {
        i32x2 sp_va = {0, 0};
        decode_fused_2of4_sparse_va_rdna4<false>(eff_sub, s_edt, va_base_u32, aux_base_u32, false, g, sp_b_lo, sp_b_hi, sp_va);
        if (eff_sub == 20u) va1 = sp_va;
        else va0 = sp_va;
    }
}

template <bool IS_BF16, bool UNROLL_K = false>
static __attribute__((always_inline)) bool pack_3limb_to_1wmma_hi_lo_rdna4(
    i32x2 va0,
    i32x2 va1,
    i32x2 va2,
    bool has_l1,
    bool has_l2,
    i32 pre_exp,
    u32& hp0, u32& hp1, u32& hp2, u32& hp3,
    u32& lp0, u32& lp1, u32& lp2, u32& lp3
) {
    hp0 = 0u; hp1 = 0u; hp2 = 0u; hp3 = 0u;
    lp0 = 0u; lp1 = 0u; lp2 = 0u; lp3 = 0u;
    bool any_lo = false;
    auto step_k = [&](u32 k) __attribute__((always_inline)) {
        u32 w0s = (k < 2u) ? (u32)va0[0] : (u32)va0[1];
        u32 w1s = (k < 2u) ? (u32)va1[0] : (u32)va1[1];
        u32 w2s = (k < 2u) ? (u32)va2[0] : (u32)va2[1];
        u32 ph = 0u, pl = 0u;
        #pragma unroll
        for (u32 hi = 0u; hi < 2u; ++hi) {
            u32 sh8 = ((2u * k + hi) & 3u) * 8u;
            i32 q = sign_extend_i8((w0s >> sh8) & 0xFFu);
            if (has_l1) q = (q << 8) | (i32)((w1s >> sh8) & 0xFFu);
            if (has_l2) q = (q << 8) | (i32)((w2s >> sh8) & 0xFFu);
            f32 wf = __builtin_amdgcn_ldexpf((f32)q, pre_exp);
            u32 u_hi = IS_BF16 ? f32_bits_to_bf16_u16_rdna4(f32_to_u32_bits(wf))
                               : f32_bits_to_f16_u16_rdna4(f32_to_u32_bits(wf));
            f32 w_rec = u32_to_f32(IS_BF16 ? (u_hi << 16u) : f16_to_f32_bits_int(u_hi));
            f32 rem = wf - w_rec;
            u32 u_lo = 0u;
            if (rem != 0.0f) {
                any_lo = true;
                u_lo = IS_BF16 ? f32_bits_to_bf16_u16_rdna4(f32_to_u32_bits(rem))
                               : f32_bits_to_f16_u16_rdna4(f32_to_u32_bits(rem));
            }
            ph |= (u_hi << (hi * 16u));
            pl |= (u_lo << (hi * 16u));
        }
        hp0 = hp1; hp1 = hp2; hp2 = hp3; hp3 = ph;
        lp0 = lp1; lp1 = lp2; lp2 = lp3; lp3 = pl;
    };
    if constexpr (UNROLL_K) {
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) step_k(k);
    } else {
        #pragma clang loop unroll(disable)
        for (u32 k = 0u; k < 4u; ++k) step_k(k);
    }
    return any_lo;
}

template <u32 DTYPE_MODE>
static __attribute__((always_inline)) void preload_fused_gemv_blk64_meta_rdna4(
    u32 eff_sub,
    CGPtr<u32> va_base_u32,
    CGPtr<u32> aux_base_u32,
    bool nontemp,
    u32 lane,
    i32x2& cw_pair,
    u32& hi1w_meta
) {
    cw_pair = {0, 0};
    hi1w_meta = 0u;
    if constexpr (DTYPE_MODE == 0u) {
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT) {
            cw_pair = load_wt_i32x2_rdna4(va_base_u32, 256u + lane * 2u, nontemp);
            hi1w_meta = load_wt_u32_rdna4(aux_base_u32, lane, nontemp);
        }
    } else if constexpr (DTYPE_MODE == 1u) {
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_FP16_8OCT_14BIT || eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7) {
            cw_pair = load_wt_i32x2_rdna4(va_base_u32, 384u + lane * 2u, nontemp);
            if (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7) {
                hi1w_meta = load_wt_u32_rdna4(aux_base_u32, lane, nontemp);
            }
        }
    } else if constexpr (DTYPE_MODE == 2u) {
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT) {
            cw_pair = load_wt_i32x2_rdna4(va_base_u32, 768u + lane * 2u, nontemp);
            hi1w_meta = load_wt_u32_rdna4(aux_base_u32, lane, nontemp);
        }
    } else if constexpr (DTYPE_MODE == 4u) {
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) {
            cw_pair = load_wt_i32x2_rdna4(va_base_u32, 128u + lane * 2u, nontemp);
            hi1w_meta = load_wt_u32_rdna4(aux_base_u32, lane, nontemp);
        }
    } else {
        (void)eff_sub; (void)va_base_u32; (void)aux_base_u32; (void)nontemp; (void)lane;
    }
}

static __attribute__((always_inline)) i32 exp8_16_bias_for_subfmt_rdna4(u32 subfmt_id, u32 native_dtype) {
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4) return 148;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT) return 157;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_FP16_8OCT_14BIT) return 32;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) return 17;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
        && native_dtype == LSI4_GPU_DTYPE_F16) return 29;
    return 141;
}

static __attribute__((always_inline)) u32 load_tile_scale_bits_at_rdna4(
    const u32* sc_base_u32,
    u32 scale_fmt,
    u32 row16,
    u32 slot
) {
    return load_tile_scale_bits_at(sc_base_u32, scale_fmt, row16, slot);
}

static __attribute__((always_inline)) u32 load_tile_scale_bits_g_at_rdna4(
    CGPtr<u32> sc_base_u32,
    u32 scale_fmt,
    u32 row16,
    u32 slot
) {
    return load_tile_scale_bits_at(sc_base_u32, scale_fmt, row16, slot);
}

// ============================================================================
// 5. Shared Integer Multi-Limb Dyadic / Prelim1 Unpackers & Swizzled Decoder
// ============================================================================

static __attribute__((always_inline)) void unpack_dyadic_3limb_1x_rdna4(
    u32 eff_sub,
    u32 e_top_21,
    u32 e_top_f16,
    i32x2 w0_pair,
    u32 nw,
    u32 cw,
    u32 sgn_w,
    u32 g,
    i32x2& va0,
    i32x2& va1,
    i32x2& va2
) {
    u32 b2_lo = 0u, b2_hi = 0u;
    u32 b1_lo = 0u, b1_hi = 0u;
    u32 b0_lo = 0u, b0_hi = 0u;

    #pragma clang loop unroll(disable)
    for (u32 wi = 0u; wi < 2u; ++wi) {
        u32 w0 = (wi == 0u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
        u32 p2 = 0u, p1 = 0u, p0 = 0u;
        #pragma unroll
        for (u32 qb = 0u; qb < 4u; ++qb) {
            u32 jb = wi * 4u + qb;
            u32 b0v = (w0 >> (qb * 8u)) & 0xFFu;
            u32 nib = (nw >> (jb * 4u)) & 0xFu;
            u32 mag = 0u;
            u32 sgn = 0u;

            if (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4) {
                sgn = (b0v >> 7u) & 1u;
                u32 mant7 = b0v & 0x7Fu;
                bool active = (e_top_21 != 0u) && (nib != 0u);
                bool is_sub = (nib > e_top_21);
                u32 u_sig = is_sub ? mant7 : (128u | mant7);
                u32 sh = ((is_sub ? 16u : 15u) - nib) & 15u;
                mag = active ? (u_sig << sh) : 0u;
            } else if (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7) {
                u32 cr = (cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u;
                u32 code14 = b0v | (nib << 8u) | (cr << 12u);
                u32 edp1 = (code14 >> 10u) & 0xFu;
                u32 m10 = code14 & 0x3FFu;
                sgn = (sgn_w >> (g * 8u + jb)) & 1u;
                bool is_norm = (edp1 <= 12u);
                u32 u_sig = is_norm ? (1024u | m10) : m10;
                u32 sh = (is_norm ? (12u - edp1) : (12u - e_top_f16)) & 15u;
                mag = (edp1 != 0u) ? (u_sig << sh) : 0u;
            } else {
                u32 code12 = b0v | (nib << 8u);
                u32 edp1 = (code12 >> 7u) & 0xFu;
                sgn = (code12 >> 11u) & 1u;
                u32 u_sig = 128u | (code12 & 0x7Fu);
                u32 sh = (15u - edp1) & 15u;
                mag = (edp1 != 0u) ? (u_sig << sh) : 0u;
            }

            i32 z = (sgn != 0u) ? -(i32)mag : (i32)mag;
            u32 uz = (u32)z;
            u32 sh8 = qb * 8u;
            p2 |= (((uz >> 16u) & 0xFFu) << sh8);
            p1 |= (((uz >> 8u) & 0xFFu) << sh8);
            p0 |= ((uz & 0xFFu) << sh8);
        }
        if (wi == 0u) {
            b2_lo = p2; b1_lo = p1; b0_lo = p0;
        } else {
            b2_hi = p2; b1_hi = p1; b0_hi = p0;
        }
    }

    va0 = {(i32)b2_lo, (i32)b2_hi};
    va1 = {(i32)b1_lo, (i32)b1_hi};
    va2 = {(i32)b0_lo, (i32)b0_hi};
}

template <typename PtrT>
static __attribute__((always_inline)) i32x2 unpack_prelim1_fp8_1limb_rdna4(
    PtrT va_base_u32,
    PtrT aux_base_u32,
    u32 g,
    u32 lane,
    u32 limb
) {
    u32 nw = *ptr_add_t_u32_masked(va_base_u32, (g >> 1u) * 64u + lane * 2u + (g & 1u));
    u32 cw = *ptr_add_t_u32_masked(va_base_u32, 128u + lane * 2u + (g >> 1u));
    u32 hi1w = *ptr_add_t_u32_masked(aux_base_u32, lane);
    u32 b_lo = 0u, b_hi = 0u;
    u32 sh_byte = (limb == 0u) ? 8u : 0u;
    #pragma clang loop unroll(disable)
    for (u32 wi = 0u; wi < 2u; ++wi) {
        u32 pw = 0u;
        #pragma unroll
        for (u32 qb = 0u; qb < 4u; ++qb) {
            u32 jb = wi * 4u + qb;
            u32 sm4 = (nw >> (jb * 4u)) & 0xFu;
            u32 sgn = (sm4 >> 3u) & 1u;
            u32 mant3 = sm4 & 0x7u;
            u32 de_lo2 = (cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u;
            u32 de_hi1 = (hi1w >> (g * 8u + jb)) & 1u;
            u32 de3 = (de_hi1 << 2u) | de_lo2;
            u32 mag = (sm4 == 0u && de3 == 7u) ? 0u : ((8u | mant3) << (7u - de3));
            u32 uz = (u32)((sgn != 0u) ? -(i32)mag : (i32)mag);
            pw |= (((uz >> sh_byte) & 0xFFu) << (qb * 8u));
        }
        if (wi == 0u) b_lo = pw; else b_hi = pw;
    }
    return {(i32)b_lo, (i32)b_hi};
}

static __attribute__((always_inline)) i32x2 unpack_prelim1_fp8_1limb_g_rdna4(
    CGPtr<u32> va_base_u32,
    CGPtr<u32> aux_base_u32,
    u32 g,
    u32 lane,
    u32 limb
) {
    return unpack_prelim1_fp8_1limb_rdna4(va_base_u32, aux_base_u32, g, lane, limb);
}

static __attribute__((always_inline)) void unpack_prelim1_de3_nonfp32_rdna4(
    u32 eff_sub,
    const u32* va_base_u32,
    const u32* aux_base_u32,
    u32 g,
    u32 lane,
    i32x2& va0,
    i32x2& va1,
    i32x2& va2
) {
    bool is_bf16 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT);
    bool is_fp8  = (eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT);
    i32x2 w0_pair = is_fp8 ? (i32x2){0, 0} : *(const i32x2*)ptr_add_u32_masked(va_base_u32, g * 64u + lane * 2u);
    u32 nw = is_bf16 ? 0u : *ptr_add_u32_masked(va_base_u32, (is_fp8 ? 0u : 256u) + (g >> 1u) * 64u + lane * 2u + (g & 1u));
    u32 cw = *ptr_add_u32_masked(va_base_u32, (is_fp8 ? 128u : (is_bf16 ? 256u : 384u)) + lane * 2u + (g >> 1u));
    u32 hi1w = (is_bf16 || is_fp8) ? *ptr_add_u32_masked(aux_base_u32, lane) : 0u;
    u32 b2_lo = 0u, b2_hi = 0u, b1_lo = 0u, b1_hi = 0u, b0_lo = 0u, b0_hi = 0u;
    #pragma unroll
    for (u32 wi = 0u; wi < 2u; ++wi) {
        u32 w0 = (wi == 0u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
        u32 p2 = 0u, p1 = 0u, p0 = 0u;
        #pragma unroll
        for (u32 qb = 0u; qb < 4u; ++qb) {
            u32 jb = wi * 4u + qb;
            u32 sgn = 0u, de3 = 0u, mag = 0u;
            if (is_fp8) {
                u32 sm4 = (nw >> (jb * 4u)) & 0xFu;
                sgn = (sm4 >> 3u) & 1u;
                de3 = (((hi1w >> (g * 8u + jb)) & 1u) << 2u) | ((cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u);
                mag = (sm4 == 0u && de3 == 7u) ? 0u : ((8u | (sm4 & 0x7u)) << (7u - de3));
            } else if (is_bf16) {
                u32 sm_hi = (w0 >> (qb * 8u)) & 0xFFu;
                sgn = sm_hi >> 7u;
                de3 = (((hi1w >> (g * 8u + jb)) & 1u) << 2u) | ((cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u);
                mag = (sm_hi == 0u && de3 == 7u) ? 0u : ((128u | (sm_hi & 0x7Fu)) << (7u - de3));
            } else {
                u32 sm_hi = (w0 >> (qb * 8u)) & 0xFFu;
                u32 nib4 = (nw >> (jb * 4u)) & 0xFu;
                sgn = sm_hi >> 7u;
                u32 mant = ((sm_hi & 0x7Fu) << 3u) | (nib4 & 0x7u);
                de3 = (((cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u) << 1u) | ((nib4 >> 3u) & 1u);
                mag = (sgn == 0u && mant == 0u && de3 == 7u) ? 0u : ((1024u | mant) << (7u - de3));
            }
            u32 uz = (u32)((sgn != 0u) ? -(i32)mag : (i32)mag);
            u32 sh8 = qb * 8u;
            p2 |= (((uz >> 16u) & 0xFFu) << sh8);
            p1 |= (((uz >> 8u) & 0xFFu) << sh8);
            p0 |= ((uz & 0xFFu) << sh8);
        }
        if (wi == 0u) { b2_lo = p2; b1_lo = p1; b0_lo = p0; }
        else { b2_hi = p2; b1_hi = p1; b0_hi = p0; }
    }
    if (is_bf16 || is_fp8) {
        va0 = {(i32)b1_lo, (i32)b1_hi};
        va1 = {(i32)b0_lo, (i32)b0_hi};
        va2 = {0, 0};
    } else {
        va0 = {(i32)b2_lo, (i32)b2_hi};
        va1 = {(i32)b1_lo, (i32)b1_hi};
        va2 = {(i32)b0_lo, (i32)b0_hi};
    }
}

template <bool UNROLL_QB>
static __attribute__((always_inline)) i32x2 unpack_dyadic_or_prelim1_fp32_1limb_rdna4(
    u32 eff_sub,
    i32x2 w0_pair,
    i32x2 w1_pair,
    i32x2 w2_pair,
    u32 nw_or_cw,
    u32 hi1w,
    u32 g,
    u32 limb
) {
    u32 b_lo = 0u, b_hi = 0u;
    bool is_p24 = (eff_sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT);
    #pragma clang loop unroll(disable)
    for (u32 wi = 0u; wi < 2u; ++wi) {
        u32 w0 = (wi == 0u) ? (u32)w0_pair[0] : (u32)w0_pair[1];
        u32 w1 = (wi == 0u) ? (u32)w1_pair[0] : (u32)w1_pair[1];
        u32 w2 = (wi == 0u) ? (u32)w2_pair[0] : (u32)w2_pair[1];
        u32 p_limb = 0u;
        #pragma clang loop unroll_count(UNROLL_QB ? 4 : 1)
        for (u32 qb = 0u; qb < 4u; ++qb) {
            u32 jb = wi * 4u + qb;
            u32 sh8 = qb * 8u;
            u32 sm_hi = (w0 >> sh8) & 0xFFu;
            u32 mid = (w1 >> sh8) & 0xFFu;
            u32 lo = (w2 >> sh8) & 0xFFu;
            u32 bv = 0u;
            if (is_p24) {
                u32 sgn = sm_hi >> 7u;
                u32 mant23 = ((sm_hi & 0x7Fu) << 16u) | (mid << 8u) | lo;
                u32 de3 = (((hi1w >> (g * 8u + jb)) & 1u) << 2u)
                        | ((nw_or_cw >> ((g & 1u) * 16u + jb * 2u)) & 0x3u);
                u32 mag = (sgn == 0u && mant23 == 0u && de3 == 7u) ? 0u : ((0x00800000u | mant23) << (7u - de3));
                u32 uz = (u32)((sgn != 0u) ? -(i32)mag : (i32)mag);
                bv = (uz >> ((3u - limb) * 8u)) & 0xFFu;
            } else {
                u32 code28 = sm_hi | (mid << 8u) | (lo << 16u) | (((nw_or_cw >> (jb * 4u)) & 0xFu) << 24u);
                u32 edp1 = (code28 >> 23u) & 0xFu;
                u32 sgn = (code28 >> 27u) & 1u;
                u32 u_sig = 0x00800000u | (code28 & 0x007FFFFFu);
                u32 sh = (edp1 != 0u) ? ((15u - edp1) & 15u) : 0u;
                u32 mag_lo = (edp1 != 0u) ? (u_sig << sh) : 0u;
                u32 mag_hi = (edp1 != 0u && sh > 8u) ? (u_sig >> (32u - sh)) : 0u;
                u32 neg_lo = 0u - mag_lo;
                u32 neg_hi = ~mag_hi + ((neg_lo == 0u) ? 1u : 0u);
                u32 z_lo = (sgn != 0u) ? neg_lo : mag_lo;
                u32 z_hi = (sgn != 0u) ? neg_hi : mag_hi;
                bv = (limb == 0u) ? (z_hi & 0xFFu) : ((z_lo >> ((4u - limb) * 8u)) & 0xFFu);
            }
            p_limb |= (bv << sh8);
        }
        if (wi == 0u) b_lo = p_limb; else b_hi = p_limb;
    }
    return {(i32)b_lo, (i32)b_hi};
}

static __attribute__((always_inline)) u32 load_byte_unchecked_v3(const u32* p, u32 bo) {
    return (p[bo >> 2u] >> ((bo & 3u) << 3u)) & 0xFFu;
}

static __attribute__((always_inline)) u32 load_u16_aligned_v3(const u32* p, u32 bo) {
    return (p[bo >> 2u] >> ((bo & 2u) << 3u)) & 0xFFFFu;
}

// Compact exact single-element decoder over SwizzledTilePlaneHeader subformats 0..25 and scale_fmt 0..5.
static __attribute__((always_inline)) bool try_decode_mc_swizzled_elem_f32(
    const u32* planes_u32,
    u32 planes_len,
    const u32* mc_plan_u32,
    u32 row_m,
    u32 kg,
    u32 M,
    u32 K,
    u32 native_dtype,
    f32& out_val,
    u32& out_is_h64
) {
    if (mc_plan_u32 == nullptr || row_m >= M || kg >= K) return false;
    if ((mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS] & LSI4_MC_STATIC_RAW_MODE) != 0u) return false;

    u32 num_b64 = (K + 63u) >> 6u;
    u32 tile_m = __builtin_amdgcn_readfirstlane(row_m >> 4u);
    u32 r = __builtin_amdgcn_readfirstlane(row_m & 15u);
    u32 col_blk = __builtin_amdgcn_readfirstlane(kg >> 6u);
    u32 j = kg & 63u;
    u32 tile_id = tile_m * num_b64 + col_blk;

    const u32* tile_dir_u32 = load_desc_ptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    u32 t_idx = tile_id, bucket_idx = 0u;
    if (tile_dir_u32 != nullptr) {
        t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
        u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
        u32 dir_sub = (bmeta >> 8u) & 0xFFu;
        if (dir_sub == LSI4_GPU_TILE_SUBFMT_ZERO) {
            out_val = 0.0f; out_is_h64 = 0u; return true;
        }
        if (dir_sub == LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64) return false;
        bucket_idx = bmeta & 0xFFu;
    }
    if (bucket_idx >= (u32)__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])) return false;

    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
    u32 p_off   = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
    u32 va_rel  = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
    u32 sc_rel  = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF]);
    u32 aux_rel = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF]);
    u32 cfg4    = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
    u32 cfg5    = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);

    u32 subfmt     = cfg4 & 0xFFu;
    u32 scale_fmt  = (cfg4 >> 8u) & 0xFFu;
    u32 va_slices  = (cfg4 >> 16u) & 0xFFu;
    u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
    u32 elem_dtype = cfg5 & 0xFFu;
    out_is_h64     = (cfg5 >> 8u) & 1u;

    u32 sc_stride = tile_scale_byte_stride(scale_fmt);
    u32 va_off  = p_off + va_rel  + t_idx * va_slices * 256u;
    u32 sc_off  = p_off + sc_rel  + t_idx * sc_stride;
    u32 aux_off = p_off + aux_rel + t_idx * aux_stride;
    if (va_off + va_slices * 256u > planes_len || sc_off + sc_stride > planes_len || aux_off + aux_stride > planes_len) {
        return false;
    }

    u32 e_top_exp8 = (scale_fmt == 5u) ? load_byte_unchecked_v3(planes_u32, sc_off + r) : 0u;
    i32 exp8_bias = exp8_16_bias_for_subfmt_rdna4(subfmt, native_dtype);
    const u32* sc_ptr = planes_u32 + (sc_off >> 2u);
    f32 sc_hi = (scale_fmt == 5u) ? 1.0f : load_tile_scale_at(sc_ptr, scale_fmt, r, 0u);
    f32 sc_lo = (scale_fmt == 3u) ? load_tile_scale_at(sc_ptr, scale_fmt, r, 1u) : 0.0f;
    f32 zp    = (scale_fmt == 4u) ? load_tile_scale_at(sc_ptr, scale_fmt, r, 2u) : 0.0f;

    u32 bo_iu8 = (j >> 4u) * 256u + ((((j >> 3u) & 1u) << 4u) | r) * 8u + (j & 7u);
    if (subfmt == 21u || (subfmt >= 22u && subfmt <= 25u)) {
        u32 g = j >> 4u, g_pair = g >> 1u, sub = g & 1u, jb = j & 7u;
        u32 tlane8 = (((j >> 3u) & 1u) << 4u) | r;
        u32 p_bits = (subfmt == 24u) ? 23u : ((subfmt == 23u) ? 10u : ((subfmt == 25u) ? 3u : 7u));
        u32 e_bits = (subfmt == 23u) ? 5u : ((subfmt == 25u) ? 4u : 8u);
        u32 sign = 0u, mant = 0u, de_sub = 0u;
        bool is_zero = (e_top_exp8 == 0u);
        if (subfmt == 25u) {
            u32 nw = planes_u32[(va_off + g_pair * 256u + tlane8 * 8u + sub * 4u) >> 2u];
            u32 cw = planes_u32[(va_off + 512u + tlane8 * 8u + g_pair * 4u) >> 2u];
            u32 hi1w = planes_u32[(aux_off + tlane8 * 4u) >> 2u];
            u32 sm4 = (nw >> (jb * 4u)) & 0xFu;
            sign = (sm4 >> 3u) & 1u;
            mant = sm4 & 0x7u;
            de_sub = (((hi1w >> (g * 8u + jb)) & 1u) << 2u) | ((cw >> (sub * 16u + jb * 2u)) & 0x3u);
            is_zero = is_zero || (sign == 0u && mant == 0u && de_sub == 7u);
        } else {
            u32 sm_hi = load_byte_unchecked_v3(planes_u32, va_off + bo_iu8);
            sign = (sm_hi >> 7u) & 1u;
            if (subfmt == 21u) {
                u32 nw = planes_u32[(va_off + 1024u + g_pair * 256u + tlane8 * 8u + sub * 4u) >> 2u];
                u32 sh = (nw >> (jb * 4u)) & 0xFu;
                mant = sm_hi & 0x7Fu;
                de_sub = sh - 1u;
                is_zero = is_zero || (sh == 0u);
            } else if (subfmt == 23u) {
                u32 nw = planes_u32[(va_off + 1024u + g_pair * 256u + tlane8 * 8u + sub * 4u) >> 2u];
                u32 cw = planes_u32[(va_off + 1536u + tlane8 * 8u + g_pair * 4u) >> 2u];
                u32 nib4 = (nw >> (jb * 4u)) & 0xFu;
                mant = ((sm_hi & 0x7Fu) << 3u) | (nib4 & 0x7u);
                de_sub = (((cw >> (sub * 16u + jb * 2u)) & 0x3u) << 1u) | ((nib4 >> 3u) & 1u);
                is_zero = is_zero || (sign == 0u && mant == 0u && de_sub == 7u);
            } else {
                u32 cw = planes_u32[(va_off + ((subfmt == 24u) ? 3072u : 1024u) + tlane8 * 8u + g_pair * 4u) >> 2u];
                u32 hi1w = planes_u32[(aux_off + tlane8 * 4u) >> 2u];
                de_sub = (((hi1w >> (g * 8u + jb)) & 1u) << 2u) | ((cw >> (sub * 16u + jb * 2u)) & 0x3u);
                if (subfmt == 24u) {
                    u32 mid = load_byte_unchecked_v3(planes_u32, va_off + 1024u + bo_iu8);
                    u32 lo = load_byte_unchecked_v3(planes_u32, va_off + 2048u + bo_iu8);
                    mant = ((sm_hi & 0x7Fu) << 16u) | (mid << 8u) | lo;
                } else {
                    mant = sm_hi & 0x7Fu;
                }
                is_zero = is_zero || (sign == 0u && mant == 0u && de_sub == 7u);
            }
        }
        if (is_zero) {
            out_val = (subfmt == 21u) ? u32_to_f32(sign << 31u) : 0.0f;
            return true;
        }
        u32 raw_bits = (sign << (p_bits + e_bits)) | (((e_top_exp8 - de_sub) & ((1u << e_bits) - 1u)) << p_bits) | mant;
        u32 dec_b = (subfmt == 24u) ? raw_bits
                  : ((subfmt == 23u) ? f16_to_f32_bits_int(raw_bits)
                  : ((subfmt == 25u) ? decode_f8e4m3_to_f32_bits_int(raw_bits) : (raw_bits << 16u)));
        out_val = u32_to_f32(dec_b);
        return true;
    }

    f32 val = 0.0f;
    i32 q_common = 0;
    f32 sc_common = sc_hi, zp_common = 0.0f;
    bool use_q_common = false;

    u32 n_iu8 = (subfmt == 17u) ? 4u
              : ((subfmt == 13u || subfmt == 15u) ? 3u
              : ((subfmt == 12u) ? 2u
              : ((subfmt == 7u || subfmt == 9u || subfmt == 10u || subfmt == 11u || subfmt == 20u) ? 1u : 0u)));
    if (n_iu8 > 0u) {
        u32 acc_u = 0u;
        #pragma clang loop unroll(disable)
        for (u32 lb = 0u; lb < n_iu8; ++lb) {
            u32 b = load_byte_unchecked_v3(planes_u32, va_off + lb * 1024u + bo_iu8);
            acc_u = (lb == 0u) ? (u32)sign_extend_i8(b) : ((acc_u << 8u) | b);
        }
        q_common = (i32)acc_u;
        if (subfmt == 13u) zp_common = zp;
        use_q_common = true;
    }

    if (subfmt == 2u || subfmt == 14u || subfmt == 10u || subfmt == 15u || subfmt == 20u) {
        u32 d4_base = va_off + ((subfmt == 15u) ? 3072u : ((subfmt == 10u || subfmt == 20u) ? 1024u : 0u));
        u32 tlane4 = (((j >> 4u) & 1u) << 4u) | r;
        u32 rem16 = j & 15u;
        u32 vb = load_byte_unchecked_v3(planes_u32, d4_base + (j >> 5u) * 256u + tlane4 * 8u + (rem16 >> 1u));
        u32 nib = ((rem16 & 1u) == 0u) ? (vb & 0xFu) : ((vb >> 4u) & 0xFu);
        if (subfmt == 2u || subfmt == 14u) {
            q_common = sign_extend_i4(nib) + ((native_dtype == 11u && scale_fmt == 0u) ? 8 : 0);
            zp_common = zp;
            use_q_common = true;
        } else {
            q_common = (i32)(((u32)q_common << 4u) | nib);
        }
    } else if (subfmt == 3u || subfmt == 4u || subfmt == 6u) {
        u32 q = (j >> 2u) & 7u, l_in_q = j & 3u;
        u32 tlane = ((j >> 5u) << 4u) | r;
        u32 odd_off = (l_in_q >= 2u) ? 256u : 0u;
        u32 bh = load_byte_unchecked_v3(planes_u32, va_off + odd_off + tlane * 8u + q);
        q_common = sign_extend_i4(((l_in_q & 1u) == 0u) ? (bh & 0xFu) : ((bh >> 4u) & 0xFu));
        if (subfmt == 6u) {
            u32 bl = load_byte_unchecked_v3(planes_u32, va_off + 512u + odd_off + tlane * 8u + q);
            u32 nl = ((l_in_q & 1u) == 0u) ? (bl & 0xFu) : ((bl >> 4u) & 0xFu);
            q_common = (i32)(((u32)q_common << 4u) | nl);
        }
        use_q_common = true;
    } else if (subfmt == 8u) {
        u32 tlane = (((j >> 3u) & 1u) << 4u) | r;
        u32 b_in_8 = j & 7u;
        u32 pk = load_byte_unchecked_v3(planes_u32, va_off + (j >> 4u) * 128u + tlane * 4u + (b_in_8 & 3u));
        q_common = decode_e2m1_twice_i32((b_in_8 < 4u) ? (pk & 0xFu) : ((pk >> 4u) & 0xFu));
        sc_common = 0.5f;
        use_q_common = true;
    } else if (subfmt == 16u || subfmt == 18u || subfmt == 19u) {
        u32 sc_bits = (u32)f32_to_i32(sc_hi);
        u32 g = j >> 4u, g_pair = g >> 1u, sub = g & 1u, jb = j & 7u;
        u32 tlane8 = (((j >> 3u) & 1u) << 4u) | r;
        bool is14 = (subfmt == 18u || va_slices == 14u);
        bool is7  = (subfmt == 19u || va_slices == 7u);
        u32 nw = planes_u32[(va_off + (is14 ? 3072u : 1024u) + g_pair * 256u + tlane8 * 8u + sub * 4u) >> 2u];
        u32 b0v = load_byte_unchecked_v3(planes_u32, va_off + bo_iu8);
        u32 b1v = is14 ? load_byte_unchecked_v3(planes_u32, va_off + 1024u + bo_iu8) : 0u;
        u32 b2v = is14 ? load_byte_unchecked_v3(planes_u32, va_off + 2048u + bo_iu8) : 0u;
        u32 cw = is7 ? planes_u32[(va_off + 1536u + tlane8 * 8u + g_pair * 4u) >> 2u] : 0u;
        u32 sgn_w = is7 ? planes_u32[(aux_off + tlane8 * 4u) >> 2u] : 0u;
        u32 nib = (nw >> (jb * 4u)) & 0xFu;
        u32 code14 = b0v | (nib << 8u) | (((cw >> (sub * 16u + jb * 2u)) & 0x3u) << 12u);
        u32 code28 = b0v | (b1v << 8u) | (b2v << 16u) | (nib << 24u);
        u32 edp1 = is14 ? ((code28 >> 23u) & 0xFu) : (is7 ? ((code14 >> 10u) & 0xFu) : ((code14 >> 7u) & 0xFu));
        u32 e_top = is14 ? ((sc_bits >> 23u) + 37u) : (is7 ? ((sc_bits >> 23u) - 91u) : ((sc_bits >> 23u) + 21u));
        u32 exp = e_top + 1u - edp1;
        u32 sgn = is14 ? ((code28 >> 27u) & 1u) : (is7 ? ((sgn_w >> (g * 8u + jb)) & 1u) : ((code14 >> 11u) & 1u));
        u32 m10 = code14 & 0x3FFu;
        u32 dec_bits = is14
            ? ((sgn << 31u) | (exp << 23u) | (code28 & 0x7FFFFFu))
            : (is7 ? f16_to_f32_bits_int((sgn << 15u) | ((edp1 <= 12u) ? ((exp << 10u) | m10) : m10))
                   : (((sgn << 15u) | (exp << 7u) | (code14 & 0x7Fu)) << 16u));
        val = (edp1 != 0u) ? u32_to_f32(dec_bits) : 0.0f;
    }

    if (subfmt == 1u || subfmt == 4u || subfmt == 9u || subfmt == 20u) {
        if (subfmt == 9u || subfmt == 20u) q_common = shl_i32_safe(q_common, 4u);
        u32 q = (j >> 2u) & 7u, l_in_q = j & 3u;
        u32 tlane4 = ((j >> 5u) << 4u) | r;
        u32 vidx = planes_u32[(aux_off + tlane4 * 4u) >> 2u];
        u32 sel = (vidx >> (4u * q)) & 0xFu;
        u32 l0 = sel & 3u, l1 = (sel >> 2u) & 3u;
        if (l0 != l1 && (l_in_q == l0 || l_in_q == l1)) {
            u32 sp_base = va_off + ((subfmt == 20u) ? 1536u : ((subfmt == 9u) ? 1024u : ((subfmt == 4u) ? 512u : 0u)));
            u32 sb = load_byte_unchecked_v3(planes_u32, sp_base + tlane4 * 8u + q);
            u32 nib = (l_in_q == l0) ? (sb & 0xFu) : ((sb >> 4u) & 0xFu);
            if (subfmt == 1u) {
                q_common = (elem_dtype == 10u) ? decode_e2m1_twice_i32(nib) : sign_extend_i4(nib);
                if (elem_dtype == 10u) sc_common = 0.5f * sc_hi;
                use_q_common = true;
            } else if (subfmt == 4u) {
                zp_common = (f32)sign_extend_i4(nib) * sc_lo;
            } else if (subfmt == 20u) {
                q_common += (i32)nib;
            } else {
                q_common += sign_extend_i4(nib);
            }
        }
    } else if (subfmt == 5u || subfmt == 11u) {
        if (subfmt == 11u) q_common = shl_i32_safe(q_common, 8u);
        u32 s = j >> 5u;
        u32 tlane_sp = (((j >> 4u) & 1u) << 4u) | r;
        u32 q = (j >> 2u) & 3u, l_in_q = j & 3u;
        u32 vidx16 = load_u16_aligned_v3(planes_u32, aux_off + s * 64u + tlane_sp * 2u);
        u32 sel = (vidx16 >> (4u * q)) & 0xFu;
        u32 l0 = sel & 3u, l1 = (sel >> 2u) & 3u;
        if (l0 != l1 && (l_in_q == l0 || l_in_q == l1)) {
            u32 sp8_base = va_off + ((subfmt == 11u) ? 1024u : 0u);
            u32 b_off = sp8_base + s * 256u + tlane_sp * 8u + 2u * q + ((l_in_q == l0) ? 0u : 1u);
            i32 sv = sign_extend_i8(load_byte_unchecked_v3(planes_u32, b_off));
            q_common = (subfmt == 11u) ? (q_common + sv) : sv;
            use_q_common = true;
        }
    }

    if (use_q_common) {
        if (scale_fmt == 5u) {
            val = (e_top_exp8 == 0u || q_common == 0)
                ? 0.0f
                : u32_to_f32(rne_i32_exp2_to_f32_bits_int(q_common, (i32)e_top_exp8 - exp8_bias));
        } else {
            val = (f32)q_common * sc_common + zp_common;
        }
    }
    out_val = val;
    return true;
}
