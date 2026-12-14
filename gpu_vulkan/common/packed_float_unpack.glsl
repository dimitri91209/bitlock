// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_PACKED_FLOAT_UNPACK_GLSL
#define LSI4_GPU_VULKAN_PACKED_FLOAT_UNPACK_GLSL

// gpu_vulkan/common/packed_float_unpack.glsl — Pure-uint32 SWAR 2x16-Bit BF16 (Subformats 22,
// 21, 16) and FP16 (Subformats 23, 19, 20) Unpackers & 0-ULP Scale/e_top Resolvers.
//
// What this module computes:
//   Vendor-neutral pure-uint32 mirror of gpu_amd/rdna4/common/vop3p_float_unpack.hpp:
//     1. Guard-bit SWAR 2x16-bit bit-exact IEEE-754 unpackers for BF16 subformats 22/21/16
//        and FP16 subformats 23/19 (zero LDS LUT, zero cross-lane borrow bleed, exact 2^8 BF16
//        subnormal pre-scaling and un-prescaled native IEEE-754 FP16 subfmt 19 reconstruction).
//     2. Exact subformat 19 F32_16 -91 exponent-bias resolver and BF16-only (eff_sub == 16u)
//        ts_b * 2^21 post-scale guard.
//     3. Canonical EXP8_16 exponent bias lookup across all subformats (20..25).
//
// Used by:
//   - gpu_vulkan/common/{swizzled_tile_unpack, block64_plane_unpack}.glsl
//   - gpu_vulkan/{gemv,gemm,moe,epilogue}/*.comp
//
// Calls:
//   - Primitives in gpu_vulkan/include/{common_types, integer_float_bijections}.glsl.

#include "common_types.glsl"
#include "integer_float_bijections.glsl"

// Extract two consecutive bytes (2*k, 2*k+1) from uvec2 w0_pair into 16-bit SWAR slots [7:0], [23:16].
uint vk_unpack_byte_pair_swar(uvec2 w0_pair, uint k) {
    uint w_src = (k < 2u) ? w0_pair.x : w0_pair.y;
    uint half_w = ((k & 1u) == 0u) ? (w_src & 0xFFFFu) : (w_src >> 16u);
    return (half_w & 0xFFu) | ((half_w & 0xFF00u) << 8u);
}

// Pure-u32 guard-bit SWAR unpack of BF16 subfmt 22 (11 b/w, 8-octave) -> packed 2x BF16 bits.
uint unpack_bf16_8oct_11bit_pair_u32(uint e_top, uvec2 w0_pair, uint cw16, uint hi8, uint k) {
    uint et2 = (e_top & 0xFFu) * 0x00010001u;
    uint sm2 = vk_unpack_byte_pair_swar(w0_pair, k);
    uint de_e = (((hi8 >> (2u * k)) & 1u) << 2u) | ((cw16 >> (4u * k)) & 3u);
    uint de_o = (((hi8 >> (2u * k + 1u)) & 1u) << 2u) | ((cw16 >> (4u * k + 2u)) & 3u);
    uint de2 = de_e | (de_o << 16u);
    uint exp2 = ((et2 | 0x01000100u) - de2) & 0x00FF00FFu;
    uint sgn2 = (sm2 & 0x00800080u) << 8u;
    uint mant2 = sm2 & 0x007F007Fu;
    uint raw2 = sgn2 | (exp2 << 7u) | mant2;
    uint sm_e = sm2 & 0xFFu;
    uint sm_o = sm2 >> 16u;
    uint ze_nz = sm_e | (de_e ^ 7u);
    uint zo_nz = sm_o | (de_o ^ 7u);
    uint zmask = ((ze_nz == 0u) ? 0u : 0x0000FFFFu) | ((zo_nz == 0u) ? 0u : 0xFFFF0000u);
    return (raw2 & zmask) & ((e_top == 0u) ? 0u : 0xFFFFFFFFu);
}

// Constant-shift branchless 2-element (1-pair) SWAR unpack of BF16 subfmt 22 from pre-extracted
// 16-bit SWAR sign-mantissa pair `sm2`, 4-bit low exponent-delta pair `cw_nib`, and 2-bit high
// exponent-delta pair `hi2` (`0` dynamic shifts, `0` branches, `0` per-pair `et * 0x00010001u`).
uint unpack_bf16_8oct_11bit_pair_swar_u32(
    uint et_guard2,
    uint et_nz_mask,
    uint sm2,
    uint cw_nib,
    uint hi2
) {
    uint de2 = ((hi2 & 1u) << 2u) | (cw_nib & 3u) | ((hi2 & 2u) << 17u) | ((cw_nib & 0xCu) << 14u);
    uint exp2 = (et_guard2 - de2) & 0x00FF00FFu;
    uint raw2 = ((sm2 & 0x00800080u) << 8u) | (exp2 << 7u) | (sm2 & 0x007F007Fu);
    uint z = sm2 | (de2 ^ 0x00070007u);
    uint nz = (z + 0x00FF00FFu) & 0x01000100u;
    uint zm = (nz << 8u) - (nz >> 8u);
    return (raw2 & zm) & et_nz_mask;
}

// Constant-shift branchless 8-element (4-pair) SWAR unpack of BF16 subfmt 22 (`0` dynamic shifts,
// `0` branches; bit-identical to 4x `unpack_bf16_8oct_11bit_pair_u32` across all `2^32` bit patterns).
void unpack_bf16_8oct_11bit_quad_u32(
    uint et_guard2,
    uint et_nz_mask,
    uvec2 w0_pair,
    uint cw16,
    uint hi8,
    out uint p0,
    out uint p1,
    out uint p2,
    out uint p3
) {
    uint sm0 = (w0_pair.x & 0x000000FFu) | ((w0_pair.x & 0x0000FF00u) << 8u);
    p0 = unpack_bf16_8oct_11bit_pair_swar_u32(et_guard2, et_nz_mask, sm0, cw16, hi8);

    uint sm1 = ((w0_pair.x >> 16u) & 0x000000FFu) | ((w0_pair.x >> 8u) & 0x00FF0000u);
    p1 = unpack_bf16_8oct_11bit_pair_swar_u32(et_guard2, et_nz_mask, sm1, cw16 >> 4u, hi8 >> 2u);

    uint sm2 = (w0_pair.y & 0x000000FFu) | ((w0_pair.y & 0x0000FF00u) << 8u);
    p2 = unpack_bf16_8oct_11bit_pair_swar_u32(et_guard2, et_nz_mask, sm2, cw16 >> 8u, hi8 >> 4u);

    uint sm3 = ((w0_pair.y >> 16u) & 0x000000FFu) | ((w0_pair.y >> 8u) & 0x00FF0000u);
    p3 = unpack_bf16_8oct_11bit_pair_swar_u32(et_guard2, et_nz_mask, sm3, cw16 >> 12u, hi8 >> 6u);
}

// Constant-shift branchless 2-element (1-pair) SWAR unpack of BF16 subfmt 26 (`15`-octave
// `8+4` b/w separated-mantissa) `Plane-A` draft (`0` `aux_region` loads, `3` top mantissa bits +
// centered midpoint `0x08` -> `FP8 E4M3` precision) for normal exponent band `15 <= e_top <= 254`.
uint unpack_bf16_split15_draft_pair_swar_u32(
    uint etp1_guard2,
    uint et_nz7f,
    uint nw_sh_byte,
    uint nw_hi_byte
) {
    uint sh2 = (nw_sh_byte & 0xFu) | ((nw_sh_byte & 0xF0u) << 12u);
    uint hi2 = (nw_hi_byte & 0xFu) | ((nw_hi_byte & 0xF0u) << 12u);
    uint exp2 = (etp1_guard2 - sh2) & 0x00FF00FFu;
    uint sgn2 = (hi2 & 0x00080008u) << 12u;
    uint mant2 = ((hi2 & 0x00070007u) << 4u) | 0x00080008u;
    uint nz = (sh2 + 0x00FF00FFu) & 0x01000100u;
    uint zm = ((nz << 7u) - (nz >> 8u)) & et_nz7f;
    return sgn2 | (((exp2 << 7u) | mant2) & zm);
}

// Constant-shift branchless 8-element (4-pair) SWAR unpack of BF16 subfmt 26 `Plane-A` draft
// (`0` `aux_region` loads, `0` branches, `0` dynamic shifts).
void unpack_bf16_split15_draft_quad_u32(
    uint etp1_guard2,
    uint et_nz7f,
    uint nw_sh,
    uint nw_hi,
    out uint p0,
    out uint p1,
    out uint p2,
    out uint p3
) {
    p0 = unpack_bf16_split15_draft_pair_swar_u32(etp1_guard2, et_nz7f, nw_sh, nw_hi);
    p1 = unpack_bf16_split15_draft_pair_swar_u32(etp1_guard2, et_nz7f, nw_sh >> 8u, nw_hi >> 8u);
    p2 = unpack_bf16_split15_draft_pair_swar_u32(etp1_guard2, et_nz7f, nw_sh >> 16u, nw_hi >> 16u);
    p3 = unpack_bf16_split15_draft_pair_swar_u32(etp1_guard2, et_nz7f, nw_sh >> 24u, nw_hi >> 24u);
}

// Constant-shift branchless 2-element (1-pair) SWAR exact unpack of BF16 subfmt 26
// (`Plane-A | Plane-B` bitwise reconstruction -> 100% bit-exact BF16 for `15 <= e_top <= 254`).
uint unpack_bf16_split15_exact_pair_swar_u32(
    uint etp1_guard2,
    uint et_nz7f,
    uint nw_sh_byte,
    uint nw_hi_byte,
    uint nw_lo_byte
) {
    uint sh2 = (nw_sh_byte & 0xFu) | ((nw_sh_byte & 0xF0u) << 12u);
    uint hi2 = (nw_hi_byte & 0xFu) | ((nw_hi_byte & 0xF0u) << 12u);
    uint lo2 = (nw_lo_byte & 0xFu) | ((nw_lo_byte & 0xF0u) << 12u);
    uint exp2 = (etp1_guard2 - sh2) & 0x00FF00FFu;
    uint sgn2 = (hi2 & 0x00080008u) << 12u;
    uint mant2 = ((hi2 & 0x00070007u) << 4u) | lo2;
    uint nz = (sh2 + 0x00FF00FFu) & 0x01000100u;
    uint zm = ((nz << 7u) - (nz >> 8u)) & et_nz7f;
    return sgn2 | (((exp2 << 7u) | mant2) & zm);
}

// Constant-shift branchless 8-element (4-pair) SWAR exact unpack of BF16 subfmt 26 (`Plane-A | Plane-B`).
void unpack_bf16_split15_exact_quad_u32(
    uint etp1_guard2,
    uint et_nz7f,
    uint nw_sh,
    uint nw_hi,
    uint nw_lo,
    out uint p0,
    out uint p1,
    out uint p2,
    out uint p3
) {
    p0 = unpack_bf16_split15_exact_pair_swar_u32(etp1_guard2, et_nz7f, nw_sh, nw_hi, nw_lo);
    p1 = unpack_bf16_split15_exact_pair_swar_u32(etp1_guard2, et_nz7f, nw_sh >> 8u, nw_hi >> 8u, nw_lo >> 8u);
    p2 = unpack_bf16_split15_exact_pair_swar_u32(etp1_guard2, et_nz7f, nw_sh >> 16u, nw_hi >> 16u, nw_lo >> 16u);
    p3 = unpack_bf16_split15_exact_pair_swar_u32(etp1_guard2, et_nz7f, nw_sh >> 24u, nw_hi >> 24u, nw_lo >> 24u);
}

// General BF16 subfmt 26 pair unpacker handling `e_top == 0` and `1 <= e_top <= 14` subnormal `2^8` prescale
// for both `plane_a_draft` (`0` aux reads) and full exact `Plane-A | Plane-B` verification.
uint unpack_bf16_split15_general_pair_u32(
    uint e_top,
    uint nw_sh,
    uint nw_hi,
    uint nw_lo,
    uint k,
    bool plane_a_draft
) {
    bool prescale = (e_top >= 1u && e_top <= 14u);
    uint pair_u = 0u;
    for (uint hi = 0u; hi < 2u; ++hi) {
        uint jb = 2u * k + hi;
        uint nib = (nw_sh >> (jb * 4u)) & 0xFu;
        uint sm_hi4 = (nw_hi >> (jb * 4u)) & 0xFu;
        uint sgn15 = (sm_hi4 & 8u) << 12u;
        uint mant7 = plane_a_draft
            ? (((sm_hi4 & 7u) << 4u) | 0x08u)
            : (((sm_hi4 & 7u) << 4u) | ((nw_lo >> (jb * 4u)) & 0xFu));
        uint bf16 = 0u;
        if (e_top == 0u || nib == 0u) {
            bf16 = sgn15;
        } else if (nib <= e_top) {
            uint exp8 = (e_top + 1u - nib) + (prescale ? 8u : 0u);
            bf16 = sgn15 | ((exp8 & 0xFFu) << 7u) | mant7;
        } else {
            uint lz = clz32_u32(mant7 | 1u) - 24u;
            bf16 = (mant7 == 0u) ? sgn15 : (sgn15 | ((9u - lz) << 7u) | ((mant7 << lz) & 0x7Fu));
        }
        pair_u |= (bf16 << (hi * 16u));
    }
    return pair_u;
}

// Constant-shift branchless 2-element (1-pair) SWAR unpack of BF16 subfmt 27 (`8`-octave
// `6+5` b/w separated-mantissa) `Plane-A` draft (`0` `aux_region` loads, centered midpoint `0x10`).
uint unpack_bf16_split8_draft_pair_swar_u32(
    uint et_guard2,
    uint et_nz_mask,
    uint nw_sde_byte,
    uint cr_mh4
) {
    uint sde2 = (nw_sde_byte & 0xFu) | ((nw_sde_byte & 0xF0u) << 12u);
    uint de2 = sde2 & 0x00070007u;
    uint sgn_b8 = (sde2 & 0x00080008u) << 4u;
    uint exp2 = (et_guard2 - de2) & 0x00FF00FFu;
    uint mh2 = (cr_mh4 & 3u) | ((cr_mh4 & 0xCu) << 14u);
    uint m_mid2 = (mh2 << 5u) | 0x00100010u;
    uint raw2 = (sgn_b8 << 8u) | (exp2 << 7u) | m_mid2;
    uint z = sgn_b8 | mh2 | (de2 ^ 0x00070007u);
    uint nz = (z + 0x00FF00FFu) & 0x01000100u;
    uint zm = (nz << 8u) - (nz >> 8u);
    return (raw2 & zm) & et_nz_mask;
}

// Constant-shift branchless 8-element (4-pair) SWAR unpack of BF16 subfmt 27 `Plane-A` draft.
void unpack_bf16_split8_draft_quad_u32(
    uint et_guard2,
    uint et_nz_mask,
    uint nw_sde,
    uint cr16_mh,
    out uint p0,
    out uint p1,
    out uint p2,
    out uint p3
) {
    p0 = unpack_bf16_split8_draft_pair_swar_u32(et_guard2, et_nz_mask, nw_sde, cr16_mh);
    p1 = unpack_bf16_split8_draft_pair_swar_u32(et_guard2, et_nz_mask, nw_sde >> 8u, cr16_mh >> 4u);
    p2 = unpack_bf16_split8_draft_pair_swar_u32(et_guard2, et_nz_mask, nw_sde >> 16u, cr16_mh >> 8u);
    p3 = unpack_bf16_split8_draft_pair_swar_u32(et_guard2, et_nz_mask, nw_sde >> 24u, cr16_mh >> 12u);
}

// Constant-shift branchless 2-element (1-pair) SWAR exact unpack of BF16 subfmt 27 (`Plane-A | Plane-B`).
uint unpack_bf16_split8_exact_pair_swar_u32(
    uint et_guard2,
    uint et_nz_mask,
    uint nw_sde_byte,
    uint cr_mh4,
    uint nw_lo_byte,
    uint b4_2
) {
    uint sde2 = (nw_sde_byte & 0xFu) | ((nw_sde_byte & 0xF0u) << 12u);
    uint de2 = sde2 & 0x00070007u;
    uint sgn_b8 = (sde2 & 0x00080008u) << 4u;
    uint exp2 = (et_guard2 - de2) & 0x00FF00FFu;
    uint mant2 = ((cr_mh4 & 3u) << 5u) | ((cr_mh4 & 0xCu) << 19u)
        | ((b4_2 & 1u) << 4u) | ((b4_2 & 2u) << 19u)
        | (nw_lo_byte & 0xFu) | ((nw_lo_byte & 0xF0u) << 12u);
    uint sm2 = sgn_b8 | mant2;
    uint raw2 = (sgn_b8 << 8u) | (exp2 << 7u) | mant2;
    uint z = sm2 | (de2 ^ 0x00070007u);
    uint nz = (z + 0x00FF00FFu) & 0x01000100u;
    uint zm = (nz << 8u) - (nz >> 8u);
    return (raw2 & zm) & et_nz_mask;
}

// Constant-shift branchless 8-element (4-pair) SWAR exact unpack of BF16 subfmt 27 (`Plane-A | Plane-B`).
void unpack_bf16_split8_exact_quad_u32(
    uint et_guard2,
    uint et_nz_mask,
    uint nw_sde,
    uint cr16_mh,
    uint nw_lo,
    uint b4_8,
    out uint p0,
    out uint p1,
    out uint p2,
    out uint p3
) {
    p0 = unpack_bf16_split8_exact_pair_swar_u32(et_guard2, et_nz_mask, nw_sde, cr16_mh, nw_lo, b4_8);
    p1 = unpack_bf16_split8_exact_pair_swar_u32(et_guard2, et_nz_mask, nw_sde >> 8u, cr16_mh >> 4u, nw_lo >> 8u, b4_8 >> 2u);
    p2 = unpack_bf16_split8_exact_pair_swar_u32(et_guard2, et_nz_mask, nw_sde >> 16u, cr16_mh >> 8u, nw_lo >> 16u, b4_8 >> 4u);
    p3 = unpack_bf16_split8_exact_pair_swar_u32(et_guard2, et_nz_mask, nw_sde >> 24u, cr16_mh >> 12u, nw_lo >> 24u, b4_8 >> 6u);
}

// Branchless post-lift tapered 9-bit magnitude decoder (subfmt 29), matching Lean decodeTapered9Mag.
uint decode_tapered9_q_abs(uint c8) {
    uint c = c8 & 0xFFu;
    uint top2 = c >> 6u;
    uint sh = (top2 >= 2u) ? (top2 - 1u) : 0u;
    uint q = (c - (sh << 6u)) << sh;
    return (c == 1u) ? 512u : q;
}

// Branchless post-lift tapered 10-bit magnitude decoder (subfmt 28), matching Lean decodeTapered10Mag.
uint decode_tapered10_q_abs(uint c9) {
    uint c = c9 & 0x1FFu;
    uint top2 = c >> 7u;
    uint sh = (top2 >= 2u) ? (top2 - 1u) : 0u;
    return (c - (sh << 7u)) << sh;
}

// Pure-integer exact conversion from post-lift tapered magnitude q_abs (<= 1020), sign bit sgn,
// row exponent et, and exp_bias (135 for subfmt 29, 136 for subfmt 28) to IEEE-754 BF16 u16 bits
// (0 float ops, 0 FTZ risk on subnormals).
uint tapered_q_to_bf16_u16(uint q_abs, uint sgn, uint et, int exp_bias) {
    if (q_abs == 0u || et == 0u) {
        return 0u;
    }
    int msb = findMSB(q_abs);
    int e_bf = int(et) - (exp_bias - 127) + msb;
    uint sign_bit = (sgn & 1u) << 15u;
    if (e_bf >= 1) {
        uint mant7 = (msb >= 7)
            ? ((q_abs >> uint(msb - 7)) & 0x7Fu)
            : ((q_abs << uint(7 - msb)) & 0x7Fu);
        return sign_bit | ((uint(e_bf) & 0xFFu) << 7u) | mant7;
    }
    uint sh = uint(max(int(et) - (exp_bias - 133), 0));
    uint mant7 = (q_abs << sh) & 0x7Fu;
    return sign_bit | mant7;
}

// Pure-integer 2-element BF16 unpack of subfmt 29 (9-bit Tapered+Carry) -> packed 2x BF16 bits.
uint unpack_bf16_tapered9_pair_u32(uint et, uvec2 w0_pair, uint sw8, uint k) {
    uint w_src = (k < 2u) ? w0_pair.x : w0_pair.y;
    uint half_w = ((k & 1u) == 0u) ? (w_src & 0xFFFFu) : (w_src >> 16u);
    uint bit0 = 2u * k;
    uint b0 = tapered_q_to_bf16_u16(decode_tapered9_q_abs(half_w & 0xFFu), (sw8 >> bit0) & 1u, et, 135);
    uint b1 = tapered_q_to_bf16_u16(decode_tapered9_q_abs((half_w >> 8u) & 0xFFu), (sw8 >> (bit0 + 1u)) & 1u, et, 135);
    return b0 | (b1 << 16u);
}

// Pure-integer 2-element BF16 unpack of subfmt 28 (10-bit Tapered) -> packed 2x BF16 bits.
uint unpack_bf16_tapered10_pair_u32(uint et, uvec2 w0_pair, uint sw8, uint hw8, uint k) {
    uint w_src = (k < 2u) ? w0_pair.x : w0_pair.y;
    uint half_w = ((k & 1u) == 0u) ? (w_src & 0xFFFFu) : (w_src >> 16u);
    uint bit0 = 2u * k;
    uint bit1 = bit0 + 1u;
    uint c0 = (half_w & 0xFFu) | (((hw8 >> bit0) & 1u) << 8u);
    uint c1 = ((half_w >> 8u) & 0xFFu) | (((hw8 >> bit1) & 1u) << 8u);
    uint b0 = tapered_q_to_bf16_u16(decode_tapered10_q_abs(c0), (sw8 >> bit0) & 1u, et, 136);
    uint b1 = tapered_q_to_bf16_u16(decode_tapered10_q_abs(c1), (sw8 >> bit1) & 1u, et, 136);
    return b0 | (b1 << 16u);
}

// Fast SWAR unpack of BF16 subfmt 21 (normal exponent band e_top >= 15 && e_top <= 254).
uint unpack_bf16_sign_mant8_shift4_swar_pair_u32(uint e_top, uvec2 w0_pair, uint nw, uint k) {
    uint sm2 = vk_unpack_byte_pair_swar(w0_pair, k);
    uint nib_e = (nw >> (8u * k)) & 0xFu;
    uint nib_o = (nw >> (8u * k + 4u)) & 0xFu;
    uint etp1_2 = (((e_top + 1u) & 0xFFu) * 0x00010001u) | 0x01000100u;
    uint exp2 = (etp1_2 - (nib_e | (nib_o << 16u))) & 0x00FF00FFu;
    uint sgn2 = (sm2 & 0x00800080u) << 8u;
    uint mant2 = sm2 & 0x007F007Fu;
    uint et_nz = (e_top == 0u) ? 0u : 0x7FFF7FFFu;
    uint nz2 = (((nib_e == 0u) ? 0u : 0x00007FFFu) | ((nib_o == 0u) ? 0u : 0x7FFF0000u)) & et_nz;
    return sgn2 | (((exp2 << 7u) | mant2) & nz2);
}

// General BF16 subfmt 21/16 pair unpacker (supports 2^8 subnormal prescale & 3-band split_part).
uint unpack_bf16_sign_mant8_shift4_or_16_pair_u32(
    uint eff_sub,
    uint e_top,
    uvec2 w0_pair,
    uint nw,
    uint k,
    uint split_part
) {
    bool is21 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4);
    bool prescale21 = is21 && (e_top >= 1u && e_top <= 14u);
    uint w_src = (k < 2u) ? w0_pair.x : w0_pair.y;
    uint pair_u = 0u;
    for (uint hi = 0u; hi < 2u; ++hi) {
        uint jb = 2u * k + hi;
        uint b0v = (w_src >> ((jb & 3u) * 8u)) & 0xFFu;
        uint nib = (nw >> (jb * 4u)) & 0xFu;
        uint bf16 = 0u;
        if (is21) {
            uint sgn15 = (b0v & 0x80u) << 8u;
            uint mant7 = b0v & 0x7Fu;
            bool keep = (split_part == 0u)
                || ((split_part == 1u) ? (nib <= 5u) : ((split_part == 2u) ? (nib >= 6u && nib <= 10u) : (nib >= 11u)));
            if (e_top == 0u || nib == 0u || !keep) {
                bf16 = (split_part <= 1u) ? sgn15 : 0u;
            } else if (nib <= e_top) {
                uint exp8 = (e_top + 1u - nib) + (prescale21 ? 8u : 0u);
                bf16 = sgn15 | ((exp8 & 0xFFu) << 7u) | mant7;
            } else {
                uint lz = clz32_u32(mant7 | 1u) - 24u;
                bf16 = (mant7 == 0u) ? sgn15 : (sgn15 | ((9u - lz) << 7u) | ((mant7 << lz) & 0x7Fu));
            }
        } else {
            uint code12 = b0v | (nib << 8u);
            uint edp1 = (code12 >> 7u) & 0xFu;
            uint sgn15 = ((code12 >> 11u) & 1u) << 15u;
            uint mant7 = code12 & 0x7Fu;
            bool keep = (split_part == 0u)
                || ((split_part == 1u) ? (edp1 <= 5u) : ((split_part == 2u) ? (edp1 >= 6u && edp1 <= 10u) : (edp1 >= 11u)));
            bf16 = ((e_top == 0u) || (edp1 == 0u) || (!keep)) ? 0u
                 : (sgn15 | (((e_top + 1u - edp1) & 0xFFu) << 7u) | mant7);
        }
        pair_u |= (bf16 << (hi * 16u));
    }
    return pair_u;
}

// Pure-u32 branchless guard-bit SWAR unpack of FP16 subfmt 23 (14 b/w, 8-octave) with precomputed et_guard2/et_nz_mask.
uint unpack_fp16_octave8_14bit_pair_pre_u32(
    uint et_guard2,
    uint et_nz_mask,
    uvec2 w0_pair,
    uint nw,
    uint cw16,
    uint k
) {
    uint sm2 = vk_unpack_byte_pair_swar(w0_pair, k);
    uint nw_k = nw >> (8u * k);
    uint nib2 = (nw_k & 0xFu) | ((nw_k & 0xF0u) << 12u);
    uint cw_k = cw16 >> (4u * k);
    uint de2 = ((cw_k & 3u) << 1u) | ((cw_k & 0xCu) << 15u) | ((nib2 >> 3u) & 0x00010001u);
    uint exp2 = (et_guard2 - de2) & 0x001F001Fu;
    uint mlo2 = nib2 & 0x00070007u;
    uint raw2 = ((sm2 & 0x00800080u) << 8u) | (exp2 << 10u) | ((sm2 & 0x007F007Fu) << 3u) | mlo2;
    uint z_swar = sm2 | mlo2 | (de2 ^ 0x00070007u);
    uint nz = (z_swar + 0x00FF00FFu) & 0x01000100u;
    uint zm = (nz << 8u) - (nz >> 8u);
    return (raw2 & zm) & et_nz_mask;
}

// Constant-shift branchless 2-element (1-pair) SWAR unpack of FP16 subfmt 23 when caller already
// guarded `et == 0u` once per blk64 (omits `& et_nz_mask`; shift-subtract zero-mask avoids u32 mul).
uint unpack_fp16_octave8_14bit_pair_swar_nz_u32(
    uint et_guard2,
    uint sm2,
    uint nw_byte,
    uint cw_nib
) {
    uint nib2 = (nw_byte & 0xFu) | ((nw_byte & 0xF0u) << 12u);
    uint de2 = ((cw_nib & 3u) << 1u) | ((cw_nib & 0xCu) << 15u) | ((nib2 >> 3u) & 0x00010001u);
    uint exp2 = (et_guard2 - de2) & 0x001F001Fu;
    uint mlo2 = nib2 & 0x00070007u;
    uint raw2 = ((sm2 & 0x00800080u) << 8u) | (exp2 << 10u) | ((sm2 & 0x007F007Fu) << 3u) | mlo2;
    uint z = sm2 | mlo2 | (de2 ^ 0x00070007u);
    uint nz = (z + 0x00FF00FFu) & 0x01000100u;
    uint zm = (nz << 8u) - (nz >> 8u);
    return raw2 & zm;
}

// Constant-shift branchless 2-element (1-pair) SWAR unpack of FP16 subfmt 23 from pre-extracted
// 16-bit SWAR sign-mantissa pair `sm2`, 8-bit low-nibble pair `nw_byte`, and 4-bit carry pair `cw_nib`.
uint unpack_fp16_octave8_14bit_pair_swar_u32(
    uint et_guard2,
    uint et_nz_mask,
    uint sm2,
    uint nw_byte,
    uint cw_nib
) {
    return unpack_fp16_octave8_14bit_pair_swar_nz_u32(et_guard2, sm2, nw_byte, cw_nib) & et_nz_mask;
}

// Constant-shift branchless 8-element (4-pair) SWAR unpack of FP16 subfmt 23 when caller already
// guarded `et == 0u` once per blk64 (0 `& et_nz_mask` ops, 0 dynamic shifts, 0 branches).
void unpack_fp16_octave8_14bit_quad_nz_u32(
    uint et_guard2,
    uvec2 w0_pair,
    uint nw,
    uint cw16,
    out uint p0,
    out uint p1,
    out uint p2,
    out uint p3
) {
    uint sm0 = (w0_pair.x & 0x000000FFu) | ((w0_pair.x & 0x0000FF00u) << 8u);
    p0 = unpack_fp16_octave8_14bit_pair_swar_nz_u32(et_guard2, sm0, nw, cw16);

    uint sm1 = ((w0_pair.x >> 16u) & 0x000000FFu) | ((w0_pair.x >> 8u) & 0x00FF0000u);
    p1 = unpack_fp16_octave8_14bit_pair_swar_nz_u32(et_guard2, sm1, nw >> 8u, cw16 >> 4u);

    uint sm2 = (w0_pair.y & 0x000000FFu) | ((w0_pair.y & 0x0000FF00u) << 8u);
    p2 = unpack_fp16_octave8_14bit_pair_swar_nz_u32(et_guard2, sm2, nw >> 16u, cw16 >> 8u);

    uint sm3 = ((w0_pair.y >> 16u) & 0x000000FFu) | ((w0_pair.y >> 8u) & 0x00FF0000u);
    p3 = unpack_fp16_octave8_14bit_pair_swar_nz_u32(et_guard2, sm3, nw >> 24u, cw16 >> 12u);
}

// Constant-shift branchless 8-element (4-pair) SWAR unpack of FP16 subfmt 23 (0 dynamic shifts, 0 branches).
void unpack_fp16_octave8_14bit_quad_u32(
    uint et_guard2,
    uint et_nz_mask,
    uvec2 w0_pair,
    uint nw,
    uint cw16,
    out uint p0,
    out uint p1,
    out uint p2,
    out uint p3
) {
    uint sm0 = (w0_pair.x & 0x000000FFu) | ((w0_pair.x & 0x0000FF00u) << 8u);
    p0 = unpack_fp16_octave8_14bit_pair_swar_u32(et_guard2, et_nz_mask, sm0, nw, cw16);

    uint sm1 = ((w0_pair.x >> 16u) & 0x000000FFu) | ((w0_pair.x >> 8u) & 0x00FF0000u);
    p1 = unpack_fp16_octave8_14bit_pair_swar_u32(et_guard2, et_nz_mask, sm1, nw >> 8u, cw16 >> 4u);

    uint sm2 = (w0_pair.y & 0x000000FFu) | ((w0_pair.y & 0x0000FF00u) << 8u);
    p2 = unpack_fp16_octave8_14bit_pair_swar_u32(et_guard2, et_nz_mask, sm2, nw >> 16u, cw16 >> 8u);

    uint sm3 = ((w0_pair.y >> 16u) & 0x000000FFu) | ((w0_pair.y >> 8u) & 0x00FF0000u);
    p3 = unpack_fp16_octave8_14bit_pair_swar_u32(et_guard2, et_nz_mask, sm3, nw >> 24u, cw16 >> 12u);
}

// Pure-u32 guard-bit SWAR unpack of FP16 subfmt 23 (14 b/w, 8-octave) -> packed 2x FP16 bits.
uint unpack_fp16_octave8_14bit_pair_u32(uint e_top, uvec2 w0_pair, uint nw, uint cw16, uint k) {
    uint et_guard2 = ((e_top & 0x3Fu) * 0x00010001u) | 0x00400040u;
    uint et_nz_mask = (0u - uint(e_top != 0u));
    return unpack_fp16_octave8_14bit_pair_pre_u32(et_guard2, et_nz_mask, w0_pair, nw, cw16, k);
}

// Constant-shift branchless 2-element (1-pair) SWAR unpack of FP16 subfmt 19 (et <= 30, cr2 != 3)
// from pre-extracted 16-bit SWAR byte pair `b0_2`, `nw_byte`, `cw_nib`, and 2-bit sign pair `hi2`.
uint unpack_fp16_runtime_dyadic_pair_swar_u32(
    uint etp1_2,
    uint et_nz_mask,
    uint b0_2,
    uint nw_byte,
    uint cw_nib,
    uint hi2
) {
    uint nib2 = (nw_byte & 0xFu) | ((nw_byte & 0xF0u) << 12u);
    uint cr2 = (cw_nib & 3u) | ((cw_nib & 0xCu) << 14u);
    uint sgn_e = (hi2 & 1u) << 15u;
    uint sgn_o = (hi2 & 2u) << 30u;
    uint code2 = b0_2 | (nib2 << 8u) | (cr2 << 12u);
    uint edp1_2 = (code2 >> 10u) & 0x000F000Fu;
    uint m10_2 = code2 & 0x03FF03FFu;
    uint exp2 = (etp1_2 - edp1_2) & 0x001F001Fu;
    uint raw2 = sgn_e | sgn_o | (exp2 << 10u) | m10_2;
    uint nz8 = (edp1_2 + 0x000F000Fu) & 0x00100010u;
    uint zm = (nz8 << 12u) - (nz8 >> 4u);
    return (raw2 & zm) & et_nz_mask;
}

// Constant-shift branchless 8-element (4-pair) SWAR unpack of FP16 subfmt 19 (1 <= et <= 30,
// cr2 != 3 so edp1 <= 11; 0 dynamic shifts, 0 branches, un-prescaled IEEE-754 FP16 output).
void unpack_fp16_runtime_dyadic_quad_swar_u32(
    uint etp1_2,
    uint et_nz_mask,
    uvec2 w0_pair,
    uint nw,
    uint cw16,
    uint hi8,
    out uint p0,
    out uint p1,
    out uint p2,
    out uint p3
) {
    uint b0 = (w0_pair.x & 0x000000FFu) | ((w0_pair.x & 0x0000FF00u) << 8u);
    p0 = unpack_fp16_runtime_dyadic_pair_swar_u32(etp1_2, et_nz_mask, b0, nw, cw16, hi8);

    uint b1 = ((w0_pair.x >> 16u) & 0x000000FFu) | ((w0_pair.x >> 8u) & 0x00FF0000u);
    p1 = unpack_fp16_runtime_dyadic_pair_swar_u32(etp1_2, et_nz_mask, b1, nw >> 8u, cw16 >> 4u, hi8 >> 2u);

    uint b2 = (w0_pair.y & 0x000000FFu) | ((w0_pair.y & 0x0000FF00u) << 8u);
    p2 = unpack_fp16_runtime_dyadic_pair_swar_u32(etp1_2, et_nz_mask, b2, nw >> 16u, cw16 >> 8u, hi8 >> 4u);

    uint b3 = ((w0_pair.y >> 16u) & 0x000000FFu) | ((w0_pair.y >> 8u) & 0x00FF0000u);
    p3 = unpack_fp16_runtime_dyadic_pair_swar_u32(etp1_2, et_nz_mask, b3, nw >> 24u, cw16 >> 12u, hi8 >> 6u);
}

// Straight-line pure-u32 guard-bit SWAR unpack of FP16 subfmt 19 (normal band 13 <= e_top <= 30)
// with precomputed etp1_2 = (((e_top + 1u) & 0x3Fu) * 0x00010001u) | 0x00400040u.
uint unpack_fp16_runtime_dyadic_swar_pair_pre_u32(
    uint etp1_2,
    uvec2 w0_pair,
    uint nw,
    uint cw16,
    uint hi8,
    uint k
) {
    uint b0_2 = vk_unpack_byte_pair_swar(w0_pair, k);
    uint nw_k = nw >> (8u * k);
    uint nib2 = (nw_k & 0xFu) | ((nw_k & 0xF0u) << 12u);
    uint cw_k = cw16 >> (4u * k);
    uint cr2 = (cw_k & 3u) | ((cw_k & 0xCu) << 14u);
    uint sgn_e = ((hi8 >> (2u * k)) & 1u) << 15u;
    uint sgn_o = ((hi8 >> (2u * k + 1u)) & 1u) << 31u;
    uint code2 = b0_2 | (nib2 << 8u) | (cr2 << 12u);
    uint edp1_2 = (code2 >> 10u) & 0x000F000Fu;
    uint m10_2 = code2 & 0x03FF03FFu;
    uint exp2 = (etp1_2 - edp1_2) & 0x001F001Fu;
    uint raw2 = sgn_e | sgn_o | (exp2 << 10u) | m10_2;
    uint nz8 = (edp1_2 + 0x000F000Fu) & 0x00100010u;
    uint zm = (nz8 << 12u) - (nz8 >> 4u);
    return raw2 & zm;
}

// Straight-line pure-u32 guard-bit SWAR unpack of FP16 subfmt 19 (normal band 13 <= e_top <= 30).
uint unpack_fp16_runtime_dyadic_swar_pair_u32(uint e_top, uvec2 w0_pair, uint nw, uint cw16, uint hi8, uint k) {
    uint etp1_2 = (((e_top + 1u) & 0x3Fu) * 0x00010001u) | 0x00400040u;
    return unpack_fp16_runtime_dyadic_swar_pair_pre_u32(etp1_2, w0_pair, nw, cw16, hi8, k);
}

// General FP16 subfmt 19 (12-octave + native IEEE-754 FP16 subnormals) pair unpacker -> packed 2x FP16 bits.
// When split_part == 0u, reconstructs un-prescaled raw IEEE-754 FP16 bits directly per
// Rdna4SubformatsAndFunnel.lean::fp16_twelve_octave_code14_bijection_exact (runtimeDyadicF16RecoverRaw16:
// edp1 <= 12 -> sgn15 | ((e_top + 1 - edp1) << 10) | m10; edp1 == 13 -> sgn15 | m10).
// Preserves 2^10 prescaling when split_part != 0u (3-band strict-fallback callers).
uint unpack_fp16_runtime_dyadic_pair_u32(
    uint e_top,
    uvec2 w0_pair,
    uint nw,
    uint cw16,
    uint hi8,
    uint k,
    uint split_part
) {
    bool prescale19 = (split_part != 0u) && (e_top >= 1u && e_top <= 12u);
    uint w_src = (k < 2u) ? w0_pair.x : w0_pair.y;
    uint pair_u = 0u;
    for (uint hi = 0u; hi < 2u; ++hi) {
        uint jb = 2u * k + hi;
        uint b0v = (w_src >> ((jb & 3u) * 8u)) & 0xFFu;
        uint nib4 = (nw >> (jb * 4u)) & 0xFu;
        uint cr2 = (cw16 >> (jb * 2u)) & 3u;
        uint sgn15 = ((hi8 >> jb) & 1u) << 15u;
        uint code14 = b0v | (nib4 << 8u) | (cr2 << 12u);
        uint edp1 = (code14 >> 10u) & 0xFu;
        uint m10 = code14 & 0x3FFu;
        bool keep = (split_part == 0u)
            || ((split_part == 1u) ? (edp1 <= 4u) : ((split_part == 2u) ? (edp1 >= 5u && edp1 <= 8u) : (edp1 >= 9u)));
        uint fp16 = 0u;
        if (e_top != 0u && edp1 != 0u && keep) {
            if (edp1 <= 12u) {
                uint exp5 = (e_top + 1u - edp1) + (prescale19 ? 10u : 0u);
                fp16 = sgn15 | ((exp5 & 0x1Fu) << 10u) | m10;
            } else if (m10 != 0u) {
                if (split_part == 0u) {
                    fp16 = sgn15 | m10;
                } else {
                    uint lz = clz32_u32(m10 | 1u) - 21u;
                    fp16 = sgn15 | ((11u - lz) << 10u) | ((m10 << lz) & 0x3FFu);
                }
            }
        }
        pair_u |= (fp16 << (hi * 16u));
    }
    return pair_u;
}

// Canonical 0-ULP e_top resolver for BF16/FP16 dyadic tiles (including subfmt 19 F32_16 -91 bias).
uint resolve_dyadic_etop_from_raw(bool is_bf16, uint eff_sub, uint s_scf, uint sc_raw, uint id16) {
    if (s_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
        uint et_raw = (sc_raw >> ((id16 & 3u) << 3u)) & 0xFFu;
        if (!is_bf16) {
            return (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7 && et_raw > 112u)
                ? (et_raw - 112u) : et_raw;
        }
        return et_raw;
    }
    if (!is_bf16) {
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
            && s_scf == LSI4_GPU_TILE_SCALE_F32_16) {
            return ((sc_raw & 0x7FFFFFFFu) == 0u) ? 0u : ((sc_raw >> 23u) - 91u);
        }
        return 15u;
    }
    return 127u;
}

bool dyadic_row_prescaled(bool is_bf16, uint eff_sub, uint e_top) {
    if (is_bf16) {
        return (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
            || eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SPLIT15_6P6)
            && (e_top >= 1u && e_top <= 14u);
    }
    return false;
}

// Patch a 16-bit halfword `h16` into either the low (hi_half == 0) or high (hi_half == 1) slot of `pair_u`.
void patch_packed_u16_lane(inout uint pair_u, uint hi_half, uint h16) {
    pair_u = (hi_half == 0u)
        ? ((pair_u & 0xFFFF0000u) | (h16 & 0xFFFFu))
        : ((pair_u & 0x0000FFFFu) | ((h16 & 0xFFFFu) << 16u));
}

// Guard ts_b * 2^21 post-scaling strictly to BF16 subfmt 16 (never FP16 subfmt 19).
bool dyadic_needs_ts_postscale21(uint eff_sub, uint s_scf) {
    return (eff_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8)
        && (s_scf != LSI4_GPU_TILE_SCALE_EXP8_16)
        && (s_scf != LSI4_GPU_TILE_SCALE_NONE);
}

int exp8_16_bias_for_subfmt(uint subfmt_id, uint native_dtype) {
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
        || subfmt_id == LSI4_GPU_TILE_SUBFMT_BF16_SPLIT15_6P6) return 148;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_BF16_TAPERED10) return 136;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_BF16_TAPERED9) return 135;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT) return 141;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_OCTAVE8_FP32_27B) return 157;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_OCTAVE8_FP16_14B) return 32;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_OCTAVE8_FP8_7B) return 17;
    if (subfmt_id == LSI4_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
        && native_dtype == LSI4_GPU_DTYPE_F16) return 29;
    return 141;
}

#ifdef LSI4_GPU_VULKAN_SPLITK_EPILOGUE_COMMON_GLSL
// Canonical single-step StickyAccI64 MoE projection epilogue (`Core Rule 2` & `Core Rule 14`,
// `0` float ops, `0` u128, `0` intermediate FP32 double-rounding; certified by
// DirectMatrixCoreAndSuperacc.lean::sticky_i64_dtype_matched_rne_exact):
//   Merges `dot_f32_bits` + optional un-skipped `(csr_acc, csr_nonfin_bits, csr_all_neg_zero)`,
//   scales by exact `(ps_sig32, ps_exp_flags) * row_sc_bits` via `combine_post_sig32_and_row_sc_int`
//   + `apply_int_post_scale_sig56_sticky_i64`, and merges optional `bias_bits` in 62-bit
//   `StickyAccI64` without intra-step float rounding.
void eval_fast_moe_sticky_i64_epilogue_state_int(
    uint dot_f32_bits,
    bool row_has_csr,
    StickyAccI64 csr_acc,
    uint csr_nonfin_bits,
    uint csr_all_neg_zero,
    bool has_row_sc,
    uint row_sc_bits,
    uint ps_sig32,
    uint ps_exp_flags,
    bool has_bias,
    uint bias_bits,
    out StickyAccI64 out_acc,
    out uint out_nonfin_bits,
    out uint out_zero_neg
) {
    uint val_mag = dot_f32_bits & 0x7FFFFFFFu;
    uint sum_nonfin = (val_mag >= 0x7F800000u) ? dot_f32_bits : 0u;
    uint sum_neg_sign = dot_f32_bits >> 31u;
    StickyAccI64 acc = (sum_nonfin == 0u && val_mag != 0u)
        ? unpack_ieee_f32_bits_to_sticky_i64(dot_f32_bits)
        : sticky_acc_i64_zero();

    if (row_has_csr) {
        if (csr_nonfin_bits != 0u) {
            sum_nonfin = (sum_nonfin != 0u)
                ? ieee_nonfin_add_bits_int(sum_nonfin, csr_nonfin_bits)
                : csr_nonfin_bits;
            acc = sticky_acc_i64_zero();
        } else if (sum_nonfin == 0u) {
            if (!lsi4_i64_is_zero(csr_acc.acc)) {
                acc = sticky_acc_i64_merge(acc, csr_acc);
                if (lsi4_i64_is_zero(acc.acc)) {
                    sum_neg_sign = 0u;
                }
            } else if (lsi4_i64_is_zero(acc.acc)) {
                sum_neg_sign &= csr_all_neg_zero;
            }
        }
    }

    uint sum_was_zero = (sum_nonfin == 0u && lsi4_i64_is_zero(acc.acc)) ? 1u : 0u;
    if (sum_nonfin == 0u && sum_was_zero == 0u) {
        sum_neg_sign = lsi4_i64_is_neg(acc.acc) ? 1u : 0u;
    }

    bool unit_ps = (ps_sig32 == 0x80000000u)
        && (unpack_i16_from_lo16(ps_exp_flags) == 1)
        && (((ps_exp_flags >> 16u) & ~LSI4_POST_SCALE_FLAG_POW2) == 0u);

    uint neg_scale = 0u;
    uint is_zero_scale = 0u;
    uint nonfin_scale = 0u;
    StickyAccI64 scaled_sum = sticky_acc_i64_zero();
    if (unit_ps && !has_row_sc) {
        if (sum_nonfin == 0u && sum_was_zero == 0u) {
            scaled_sum = acc;
        }
    } else {
        Lsi4U64 comb_sig56;
        int comb_exp;
        combine_post_sig32_and_row_sc_int(
            ps_sig32, ps_exp_flags, has_row_sc, row_sc_bits,
            comb_sig56, comb_exp, neg_scale, is_zero_scale, nonfin_scale
        );
        if (sum_nonfin == 0u && sum_was_zero == 0u && nonfin_scale == 0u && is_zero_scale == 0u) {
            scaled_sum = apply_int_post_scale_sig56_sticky_i64(acc, comb_sig56, comb_exp, neg_scale);
        }
    }

    out_nonfin_bits = 0u;
    out_zero_neg = 0u;
    if (sum_nonfin != 0u || nonfin_scale != 0u) {
        uint lhs = (sum_nonfin != 0u)
            ? sum_nonfin
            : ((sum_was_zero != 0u) ? (sum_neg_sign << 31u) : ((sum_neg_sign << 31u) | 0x3F800000u));
        uint rhs = (nonfin_scale != 0u)
            ? nonfin_scale
            : ((is_zero_scale != 0u) ? ((neg_scale & 1u) << 31u) : (((neg_scale & 1u) << 31u) | 0x3F800000u));
        out_nonfin_bits = ieee_nonfin_mul_bits_int(lhs, rhs);
        scaled_sum = sticky_acc_i64_zero();
    } else if (sum_was_zero != 0u || is_zero_scale != 0u) {
        scaled_sum = sticky_acc_i64_zero();
        out_zero_neg = (sum_neg_sign ^ neg_scale) & 1u;
    }

    if (has_bias) {
        merge_f32_bits_addend_into_sticky_i64(bias_bits, scaled_sum, out_nonfin_bits, out_zero_neg);
    }
    out_acc = scaled_sum;
}

uint encode_moe_sticky_i64_state_to_dtype_int(
    StickyAccI64 acc,
    uint nonfin_bits,
    uint zero_neg,
    uint out_dt
) {
    if (nonfin_bits == 0u && lsi4_i64_is_zero(acc.acc)) {
        return (zero_neg != 0u)
            ? ((out_dt == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u)
            : 0u;
    }
    return encode_sticky_i64_or_nonfin_to_dtype_int(acc, nonfin_bits, out_dt);
}
#endif // LSI4_GPU_VULKAN_SPLITK_EPILOGUE_COMMON_GLSL

#if defined(LSI4_GPU_VULKAN_MOE_COMMON_GLSL) \
    && defined(LSI4_GPU_VULKAN_SPLITK_EPILOGUE_COMMON_GLSL) \
    && defined(LSI4_GPU_VULKAN_INLINE_OUTLIER_STRIP_GLSL)
// Shared descriptor-reading wrapper for `moe_bf16_fast_coop.comp` and `moe_fp16_fast_coop.comp`
// (`Core Rule 2`: single definition, `0` copy-paste duplication across `.comp` shaders).
#define LSI4_DEFINE_FAST_MOE_STICKY_EPILOGUE_FNS() \
void load_moe_fast_epilogue_aux_int( \
    uint pbase, \
    uint rm_local, \
    uint row_global, \
    uint act_row, \
    uint K, \
    uint act_dt, \
    bool skip_csr, \
    out bool row_has_csr, \
    out StickyAccI64 csr_acc, \
    out uint csr_nf, \
    out uint csr_all_neg_zero, \
    out bool has_row_sc, \
    out uint row_sc_bits, \
    out uint ps_sig32, \
    out uint ps_ef, \
    out bool unit_ps, \
    out bool has_bias, \
    out uint bias_bits \
) { \
    uint dtypes_pk = exp_table_buf.data[pbase + LSI4_VK_MOE_W_DTYPES_PK]; \
    uint aux_flags = (dtypes_pk >> 24u) & 0xFFu; \
    uint bias_dt = (dtypes_pk >> 8u) & 0xFFu; \
    row_has_csr = false; \
    csr_acc = sticky_acc_i64_zero(); \
    csr_nf = 0u; \
    csr_all_neg_zero = 1u; \
    if (!skip_csr && (aux_flags & LSI4_VK_MOE_AUX_CSR) != 0u) { \
        uint ro_lo = exp_table_buf.data[pbase + LSI4_VK_MOE_W_CSR_RO_LO]; \
        uint ro_hi = exp_table_buf.data[pbase + LSI4_VK_MOE_W_CSR_RO_LO + 1u]; \
        if (LSI4_MOE_REF_VALID(ro_lo, ro_hi)) { \
            LSI4_MOE_REF_T ro_ref = LSI4_MOE_MAKE_REF(ro_lo, ro_hi); \
            uint beg = LSI4_MOE_READ(ro_ref, row_global); \
            uint end = LSI4_MOE_READ(ro_ref, row_global + 1u); \
            if (beg < end) { \
                row_has_csr = true; \
                LSI4_MOE_REF_T ck_ref = LSI4_MOE_MAKE_REF( \
                    exp_table_buf.data[pbase + LSI4_VK_MOE_W_CSR_CK_LO], \
                    exp_table_buf.data[pbase + LSI4_VK_MOE_W_CSR_CK_LO + 1u] \
                ); \
                LSI4_MOE_REF_T cv_ref = LSI4_MOE_MAKE_REF( \
                    exp_table_buf.data[pbase + LSI4_VK_MOE_W_CSR_CV_LO], \
                    exp_table_buf.data[pbase + LSI4_VK_MOE_W_CSR_CV_LO + 1u] \
                ); \
                uint tok_base = act_row * K; \
                for (uint it = beg; it < end; ++it) { \
                    uint col = LSI4_MOE_READ(ck_ref, it); \
                    if (col < K) { \
                        uint wb = LSI4_MOE_READ(cv_ref, it); \
                        uint xb = LSI4_LOAD_ACT_F32_BITS(act_buf.data, tok_base + col, act_dt); \
                        csr_all_neg_zero &= ((wb ^ xb) >> 31u); \
                        accum_csr_f32_bits_term_sticky_i64(wb, xb, csr_acc, csr_nf); \
                    } \
                } \
            } \
        } \
    } \
    has_row_sc = false; \
    row_sc_bits = 0x3F800000u; \
    if ((aux_flags & LSI4_VK_MOE_AUX_SCALE) != 0u) { \
        uint sc_cfg = exp_table_buf.data[pbase + LSI4_VK_MOE_W_SCALE_CFG]; \
        uint sc_mode = (sc_cfg >> 16u) & 0xFFu; \
        uint sc_dt = sc_cfg & 0xFFu; \
        if (sc_mode == LSI4_GPU_COMP_SCALE_PER_ROW) { \
            uint sc_lo = exp_table_buf.data[pbase + LSI4_VK_MOE_W_SCALE_LO]; \
            uint sc_hi = exp_table_buf.data[pbase + LSI4_VK_MOE_W_SCALE_LO + 1u]; \
            if (LSI4_MOE_REF_VALID(sc_lo, sc_hi)) { \
                LSI4_MOE_REF_T sc_ref = LSI4_MOE_MAKE_REF(sc_lo, sc_hi); \
                row_sc_bits = LSI4_MOE_LOAD_AUX_F32_BITS(sc_ref, row_global, sc_dt); \
                has_row_sc = (row_sc_bits != 0x3F800000u); \
            } \
        } \
    } \
    ps_sig32 = exp_table_buf.data[pbase + LSI4_VK_MOE_W_PS_SIG32]; \
    ps_ef = exp_table_buf.data[pbase + LSI4_VK_MOE_W_PS_EXP_FLAGS]; \
    unit_ps = (ps_sig32 == 0x80000000u) \
        && (unpack_i16_from_lo16(ps_ef) == 1) \
        && (((ps_ef >> 16u) & ~LSI4_POST_SCALE_FLAG_POW2) == 0u); \
    has_bias = false; \
    bias_bits = 0u; \
    if ((aux_flags & LSI4_VK_MOE_AUX_BIAS) != 0u && bias_dt != 0u) { \
        uint b_lo = exp_table_buf.data[pbase + LSI4_VK_MOE_W_BIAS_LO]; \
        uint b_hi = exp_table_buf.data[pbase + LSI4_VK_MOE_W_BIAS_LO + 1u]; \
        if (LSI4_MOE_REF_VALID(b_lo, b_hi)) { \
            LSI4_MOE_REF_T b_ref = LSI4_MOE_MAKE_REF(b_lo, b_hi); \
            bias_bits = LSI4_MOE_LOAD_AUX_F32_BITS(b_ref, rm_local, bias_dt); \
            has_bias = true; \
        } \
    } \
} \
uint eval_moe_gate_up_sticky_epilogue_f32_bits( \
    uint pbase, \
    uint rm_local, \
    uint row_global, \
    uint act_row, \
    uint K, \
    uint act_dt, \
    uint dot_bits, \
    bool skip_csr, \
    uint out_dtype_flags \
) { \
    bool row_has_csr, has_row_sc, unit_ps, has_bias; \
    StickyAccI64 csr_acc; \
    uint csr_nf, csr_all_neg_zero, row_sc_bits, ps_sig32, ps_ef, bias_bits; \
    load_moe_fast_epilogue_aux_int( \
        pbase, rm_local, row_global, act_row, K, act_dt, skip_csr, \
        row_has_csr, csr_acc, csr_nf, csr_all_neg_zero, \
        has_row_sc, row_sc_bits, ps_sig32, ps_ef, unit_ps, has_bias, bias_bits \
    ); \
    bool stage_rne = (out_dtype_flags & LSI4_VK_MOE_DTYPE_TORCH_STAGE_RNE) != 0u; \
    uint stage_dt = stage_rne ? (out_dtype_flags & 0xFFu) : LSI4_GPU_DTYPE_F32; \
    if (!row_has_csr && !has_row_sc && unit_ps && !has_bias) { \
        return (stage_dt == LSI4_GPU_DTYPE_F32) \
            ? dot_bits \
            : round_f32_bits_to_dtype_f32_bits_int(dot_bits, stage_dt); \
    } \
    StickyAccI64 ep_acc; \
    uint ep_nf, ep_zneg; \
    eval_fast_moe_sticky_i64_epilogue_state_int( \
        dot_bits, row_has_csr, csr_acc, csr_nf, csr_all_neg_zero, \
        has_row_sc, row_sc_bits, ps_sig32, ps_ef, has_bias, bias_bits, \
        ep_acc, ep_nf, ep_zneg \
    ); \
    uint enc = encode_moe_sticky_i64_state_to_dtype_int(ep_acc, ep_nf, ep_zneg, stage_dt); \
    if (stage_dt == LSI4_GPU_DTYPE_F32) return enc; \
    return (stage_dt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(enc) : bf16_to_f32_bits_int(enc); \
} \
void eval_and_store_moe_down_sticky_epilogue( \
    uint pbase, \
    uint r_slot, \
    uint rm_local, \
    uint row_global, \
    uint act_row, \
    uint K, \
    uint act_dt, \
    uint dot_bits, \
    bool skip_csr, \
    uint out_dim, \
    uint out_dt, \
    bool direct_y \
) { \
    bool row_has_csr, has_row_sc, unit_ps, has_bias; \
    StickyAccI64 csr_acc; \
    uint csr_nf, csr_all_neg_zero, row_sc_bits, ps_sig32, ps_ef, bias_bits; \
    load_moe_fast_epilogue_aux_int( \
        pbase, rm_local, row_global, act_row, K, act_dt, skip_csr, \
        row_has_csr, csr_acc, csr_nf, csr_all_neg_zero, \
        has_row_sc, row_sc_bits, ps_sig32, ps_ef, unit_ps, has_bias, bias_bits \
    ); \
    bool is_trivial = !row_has_csr && !has_row_sc && unit_ps && !has_bias; \
    if (direct_y) { \
        uint enc; \
        if (is_trivial) { \
            enc = (out_dt == LSI4_GPU_DTYPE_F32) \
                ? dot_bits \
                : ((out_dt == LSI4_GPU_DTYPE_F16) \
                    ? f32_bits_to_f16_rne_int(dot_bits) \
                    : f32_bits_to_bf16_rne_int(dot_bits)); \
        } else { \
            StickyAccI64 ep_acc; \
            uint ep_nf, ep_zneg; \
            eval_fast_moe_sticky_i64_epilogue_state_int( \
                dot_bits, row_has_csr, csr_acc, csr_nf, csr_all_neg_zero, \
                has_row_sc, row_sc_bits, ps_sig32, ps_ef, has_bias, bias_bits, \
                ep_acc, ep_nf, ep_zneg \
            ); \
            enc = encode_moe_sticky_i64_state_to_dtype_int(ep_acc, ep_nf, ep_zneg, out_dt); \
        } \
        uint out_idx = r_slot * out_dim + rm_local; \
        if (out_dt == LSI4_GPU_DTYPE_F32) { \
            out_buf.data[out_idx] = enc; \
        } else { \
            LSI4_ATOMIC_STORE_U16_SLOT(out_buf.data, out_idx, enc); \
        } \
        return; \
    } \
    StickyAccI64 s64; \
    uint nonfin; \
    if (is_trivial) { \
        uint fmag = dot_bits & 0x7FFFFFFFu; \
        nonfin = (fmag >= 0x7F800000u) ? dot_bits : 0u; \
        s64 = (nonfin != 0u) ? sticky_acc_i64_zero() : unpack_ieee_f32_bits_to_sticky_i64(dot_bits); \
    } else { \
        uint ep_zneg; \
        eval_fast_moe_sticky_i64_epilogue_state_int( \
            dot_bits, row_has_csr, csr_acc, csr_nf, csr_all_neg_zero, \
            has_row_sc, row_sc_bits, ps_sig32, ps_ef, has_bias, bias_bits, \
            s64, nonfin, ep_zneg \
        ); \
    } \
    StickySplitKPartI64 pt = sticky_part_i64_pack(s64, nonfin); \
    uint dst = (r_slot * out_dim + rm_local) * 4u; \
    out_buf.data[dst + 0u] = pt.acc_lo; \
    out_buf.data[dst + 1u] = pt.acc_hi; \
    out_buf.data[dst + 2u] = uint(pt.exp2); \
    out_buf.data[dst + 3u] = pt.nonfin_bits; \
}
#endif

// Constant-shift branchless 2-element (1-pair) SWAR unpack of BF16 `subfmt 30` (Lean Primary
// Theorem 9 `bf16_opt_anchor8_separated_mantissa_lane_mask_patch_exact`): `8`-octave optimal-anchor
// separated-mantissa (`sm_hi4`, `m_lo4`, `de_hi2`, `de_b0`), `+0.0` inline at `(sign=0, mant7=0, de3=7)`,
// and `0` `subgroupShuffle` / `0` dynamic shifts (`13` pure SWAR ops/pair = `6.5` ops/weight).
uint unpack_bf16_shifted_2bit_base8_pair_swar_u32(
    uint et_guard2,
    uint et_nz_mask,
    uint hi_byte,
    uint lo_byte,
    uint de_hi4,
    uint de_b0_2
) {
    uint hi2 = (hi_byte & 0xFu) | ((hi_byte & 0xF0u) << 12u);
    uint lo2 = (lo_byte & 0xFu) | ((lo_byte & 0xF0u) << 12u);
    uint de2 = ((de_hi4 & 3u) << 1u) | (de_b0_2 & 1u)
        | (((de_hi4 & 0xCu) | (de_b0_2 & 2u)) << 15u);
    uint exp2 = (et_guard2 - de2) & 0x00FF00FFu;
    uint sgn2 = (hi2 & 0x00080008u) << 12u;
    uint mant2 = ((hi2 & 0x00070007u) << 4u) | lo2;
    uint sm2 = (sgn2 >> 8u) | mant2;
    uint z = sm2 | (de2 ^ 0x00070007u);
    uint nz = (z + 0x00FF00FFu) & 0x01000100u;
    uint zm = (nz << 8u) - (nz >> 8u);
    return (((sgn2 | (exp2 << 7u) | mant2) & zm) & et_nz_mask);
}

uvec4 unpack_bf16_shifted_2bit_base8_quad_uvec4(
    uint et_guard2,
    uint et_nz_mask,
    uint nw_hi,
    uint nw_lo,
    uint de_hi16,
    uint de_b0_8
) {
    return uvec4(
        unpack_bf16_shifted_2bit_base8_pair_swar_u32(et_guard2, et_nz_mask, nw_hi, nw_lo, de_hi16, de_b0_8),
        unpack_bf16_shifted_2bit_base8_pair_swar_u32(et_guard2, et_nz_mask, nw_hi >> 8u, nw_lo >> 8u, de_hi16 >> 4u, de_b0_8 >> 2u),
        unpack_bf16_shifted_2bit_base8_pair_swar_u32(et_guard2, et_nz_mask, nw_hi >> 16u, nw_lo >> 16u, de_hi16 >> 8u, de_b0_8 >> 4u),
        unpack_bf16_shifted_2bit_base8_pair_swar_u32(et_guard2, et_nz_mask, nw_hi >> 24u, nw_lo >> 24u, de_hi16 >> 12u, de_b0_8 >> 6u)
    );
}

// Branchless single-outlier `h16 = [valid1(15) | exp8(12:5) | b5(4:0)]` exponent patch for quad `g`.
void patch_quad_shifted_2bit_h16(uint h16, uint g, inout uvec4 q) {
    if (((h16 >> 3u) & 0x1003u) == (0x1000u | g)) {
        uint jb = h16 & 7u;
        uint sh = (jb & 1u) << 4u;
        uint clr = ~(0x7F80u << sh);
        uint ins = ((h16 >> 5u) & 0xFFu) << (7u + sh);
        uint kp = jb >> 1u;
        q.x = (kp == 0u) ? ((q.x & clr) | ins) : q.x;
        q.y = (kp == 1u) ? ((q.y & clr) | ins) : q.y;
        q.z = (kp == 2u) ? ((q.z & clr) | ins) : q.z;
        q.w = (kp == 3u) ? ((q.w & clr) | ins) : q.w;
    }
}

// Exact un-prescaled IEEE-754 BF16 `raw16` reconstructor for `subfmt 26` (`BF16_SPLIT15_6P6`),
// matching Rust `bf16_sign_mant8_shift4_decode_raw(e_top, (sm_hi4 << 4) | m_lo4, sh_nib)` across `+0.0`,
// `-0.0` (`0x8000`), `15`-octave normals (`1 <= sh_nib <= e_top`), and IEEE-754 BF16 subnormals
// (`sh_nib == e_top + 1` -> `exp8 == 0`, `1 <= e_top <= 14`).
uint unpack_bf16_split15_raw16_elem(uint e_top, uint sh_nib, uint sm_hi4, uint m_lo4) {
    uint sgn15 = (sm_hi4 & 8u) << 12u;
    if (e_top == 0u || sh_nib == 0u || sh_nib > e_top + 1u) {
        return sgn15;
    }
    uint exp8 = (e_top + 1u - sh_nib) & 0xFFu;
    uint mant7 = ((sm_hi4 & 7u) << 4u) | (m_lo4 & 0xFu);
    return sgn15 | (exp8 << 7u) | mant7;
}

// Single-element `h16 = [valid1(15) | exp8(12:5) | b5(4:0)]` exponent patch for `subfmt 30`.
void patch_elem_shifted_2bit_h16(uint h16, uint b5, inout uint raw16) {
    if ((h16 & 0x801Fu) == (0x8000u | b5)) {
        raw16 = (raw16 & 0x807Fu) | (((h16 >> 5u) & 0xFFu) << 7u);
    }
}

#endif // LSI4_GPU_VULKAN_PACKED_FLOAT_UNPACK_GLSL

#if defined(LSI4_VK_ENABLE_SUB30_UNPACK) && !defined(LSI4_GPU_VULKAN_PACKED_FLOAT_SUB30_DEFINED)
#define LSI4_GPU_VULKAN_PACKED_FLOAT_SUB30_DEFINED
// Inline `0`-loop patch for `1..2` outliers (`98.3%–99.3%` of lanes) plus tile-gated overflow for `>= 3`.
#define LSI4_PATCH_BF16_SUB30_QUAD_FROM_PK(PLANES_DATA, ck_base_w, w0_tile, raw_pk, g_idx, q_vec) \
{ \
    patch_quad_shifted_2bit_h16((raw_pk) & 0xBFFFu, (g_idx), (q_vec)); \
    if (((raw_pk) & 0x4000u) == 0u) { \
        patch_quad_shifted_2bit_h16((raw_pk) >> 16u, (g_idx), (q_vec)); \
    } else if (((w0_tile) & 0x80000000u) != 0u) { \
        uint _ebeg = (ck_base_w) + ((raw_pk) >> 20u); \
        uint _eend = _ebeg + (((raw_pk) >> 16u) & 0xFu) + 1u; \
        [[dont_unroll]] for (uint _ei = _ebeg; _ei < _eend; ++_ei) { \
            uint _ew = (PLANES_DATA)[_ei]; \
            patch_quad_shifted_2bit_h16(_ew & 0xFFFFu, (g_idx), (q_vec)); \
            patch_quad_shifted_2bit_h16(_ew >> 16u, (g_idx), (q_vec)); \
        } \
    } \
}

// General `subfmt 30` unpack for `MODE = 0/1/3` and `gemm_bf16_fast_coop.comp` (`0` `subgroupShuffle`,
// `100%` subgroup-size-agnostic across `S in {8, 16, 32, 64, 128}`).
#define LSI4_UNPACK_BF16_SHIFTED_2BIT_FROM_REGS(PLANES_DATA, v_hi01, v_hi23, v_de_hi2, v_lo01, v_lo23, weight_slice_base_w, aux_base_w, tid_b, et_val, lane32_v, q0, q1, q2, q3) \
{ \
    uint _tcnt = ((aux_base_w) - (weight_slice_base_w)) / 320u; \
    uint _de_b0_32 = (PLANES_DATA)[(aux_base_w) + (tid_b) * 32u + (lane32_v)]; \
    uint _hdr_base = (aux_base_w) + _tcnt * 32u + (tid_b) * 2u; \
    uint _w0_t = (PLANES_DATA)[_hdr_base]; \
    uint _lm_t = (PLANES_DATA)[_hdr_base + 1u]; \
    uint _et_g2 = (((et_val) & 0xFFu) * 0x00010001u) | 0x01000100u; \
    uint _et_nz = ((et_val) == 0u) ? 0u : 0xFFFFFFFFu; \
    (q0) = unpack_bf16_shifted_2bit_base8_quad_uvec4(_et_g2, _et_nz, (v_hi01).x, (v_lo01).x, (v_de_hi2).x & 0xFFFFu, _de_b0_32 & 0xFFu); \
    (q1) = unpack_bf16_shifted_2bit_base8_quad_uvec4(_et_g2, _et_nz, (v_hi01).y, (v_lo01).y, (v_de_hi2).x >> 16u, (_de_b0_32 >> 8u) & 0xFFu); \
    (q2) = unpack_bf16_shifted_2bit_base8_quad_uvec4(_et_g2, _et_nz, (v_hi23).x, (v_lo23).x, (v_de_hi2).y & 0xFFFFu, (_de_b0_32 >> 16u) & 0xFFu); \
    (q3) = unpack_bf16_shifted_2bit_base8_quad_uvec4(_et_g2, _et_nz, (v_hi23).y, (v_lo23).y, (v_de_hi2).y >> 16u, _de_b0_32 >> 24u); \
    if (((_lm_t >> (lane32_v)) & 1u) != 0u) { \
        uint _ck_b = (aux_base_w) + _tcnt * 34u + (_w0_t & 0x7FFFFFFFu); \
        uint _rk = uint(bitCount(_lm_t & ((1u << (lane32_v)) - 1u))); \
        uint _rpk = (PLANES_DATA)[_ck_b + _rk]; \
        LSI4_PATCH_BF16_SUB30_QUAD_FROM_PK(PLANES_DATA, _ck_b, _w0_t, _rpk, 0u, q0); \
        LSI4_PATCH_BF16_SUB30_QUAD_FROM_PK(PLANES_DATA, _ck_b, _w0_t, _rpk, 1u, q1); \
        LSI4_PATCH_BF16_SUB30_QUAD_FROM_PK(PLANES_DATA, _ck_b, _w0_t, _rpk, 2u, q2); \
        LSI4_PATCH_BF16_SUB30_QUAD_FROM_PK(PLANES_DATA, _ck_b, _w0_t, _rpk, 3u, q3); \
    } \
}

// Canonical `READ_PLANES(word_idx)`-parameterized single-element `BF16` `raw16` reconstructor
// across `subfmt 26, 27, 28, 29, 30` (`Core Rule 2`: reuses `unpack_bf16_split15_raw16_elem`,
// `unpack_bf16_split8_exact_pair_swar_u32`, `unpack_bf16_tapered10_pair_u32`,
// `unpack_bf16_tapered9_pair_u32`, `unpack_bf16_shifted_2bit_base8_pair_swar_u32`, and
// `patch_elem_shifted_2bit_h16` with `0` duplicated bit math across SSBO and BDA/Slab callers).
#define LSI4_DECODE_BF16_SUB26_TO_30_ELEM_RAW16( \
    READ_PLANES, subfmt_val, weight_slice_base_w, weight_slice_tile_w, aux_base_w, aux_tile_w, \
    t_idx_val, et_val, r16_val, j64_val, raw16_out \
) \
    do { \
        uint _s26 = (subfmt_val); \
        uint _vab_26 = (weight_slice_base_w); \
        uint _vat_26 = (weight_slice_tile_w); \
        uint _axb_26 = (aux_base_w); \
        uint _axt_26 = (aux_tile_w); \
        uint _tid_26 = (t_idx_val); \
        uint _et_26  = (et_val); \
        uint _r_26   = (r16_val) & 15u; \
        uint _j_26   = (j64_val) & 63u; \
        uint _g_26   = _j_26 >> 4u; \
        uint _gp_26  = _g_26 >> 1u; \
        uint _sg_26  = _g_26 & 1u; \
        uint _jb_26  = _j_26 & 7u; \
        uint _kp_26  = _jb_26 >> 1u; \
        uint _hi_26  = _jb_26 & 1u; \
        uint _l32_26 = (((_j_26 >> 3u) & 1u) << 4u) | _r_26; \
        uint _nw_off = _gp_26 * 64u + _l32_26 * 2u + _sg_26; \
        (raw16_out) = 0u; \
        if (_s26 == LSI4_GPU_TILE_SUBFMT_BF16_SPLIT15_6P6) { \
            uint _nw_sh = READ_PLANES(_vat_26 + _nw_off); \
            uint _nw_hi = READ_PLANES(_vat_26 + 128u + _nw_off); \
            uint _nw_lo = READ_PLANES(_axt_26 + _nw_off); \
            uint _nsh4 = _jb_26 * 4u; \
            (raw16_out) = unpack_bf16_split15_raw16_elem( \
                _et_26, (_nw_sh >> _nsh4) & 0xFu, (_nw_hi >> _nsh4) & 0xFu, (_nw_lo >> _nsh4) & 0xFu \
            ); \
        } else if (_s26 == LSI4_GPU_TILE_SUBFMT_BF16_SPLIT8_6P5) { \
            uint _nw_sde = READ_PLANES(_vat_26 + _nw_off); \
            uint _cr_u   = READ_PLANES(_vat_26 + 128u + _l32_26 * 2u + _gp_26); \
            uint _cr16   = (_cr_u >> (_sg_26 * 16u)) & 0xFFFFu; \
            uint _nw_lo  = READ_PLANES(_axt_26 + _nw_off); \
            uint _b4_8   = (READ_PLANES(_axt_26 + 128u + _l32_26) >> (_g_26 * 8u)) & 0xFFu; \
            uint _et_g2  = ((_et_26 & 0xFFu) * 0x00010001u) | 0x01000100u; \
            uint _et_nz  = (_et_26 == 0u) ? 0u : 0xFFFFFFFFu; \
            uint _pu27 = unpack_bf16_split8_exact_pair_swar_u32( \
                _et_g2, _et_nz, _nw_sde >> (_kp_26 * 8u), _cr16 >> (_kp_26 * 4u), \
                _nw_lo >> (_kp_26 * 8u), _b4_8 >> (_kp_26 * 2u) \
            ); \
            (raw16_out) = (_pu27 >> (_hi_26 * 16u)) & 0xFFFFu; \
        } else if (_s26 == LSI4_GPU_TILE_SUBFMT_BF16_TAPERED10) { \
            uvec2 _w0_p = uvec2( \
                READ_PLANES(_vat_26 + _g_26 * 64u + _l32_26 * 2u + 0u), \
                READ_PLANES(_vat_26 + _g_26 * 64u + _l32_26 * 2u + 1u) \
            ); \
            uint _sw8 = (READ_PLANES(_axt_26 + _l32_26 * 2u + 0u) >> (_g_26 * 8u)) & 0xFFu; \
            uint _hw8 = (READ_PLANES(_axt_26 + _l32_26 * 2u + 1u) >> (_g_26 * 8u)) & 0xFFu; \
            uint _pu28 = unpack_bf16_tapered10_pair_u32(_et_26, _w0_p, _sw8, _hw8, _kp_26); \
            (raw16_out) = (_pu28 >> (_hi_26 * 16u)) & 0xFFFFu; \
        } else if (_s26 == LSI4_GPU_TILE_SUBFMT_BF16_TAPERED9) { \
            uvec2 _w0_p = uvec2( \
                READ_PLANES(_vat_26 + _g_26 * 64u + _l32_26 * 2u + 0u), \
                READ_PLANES(_vat_26 + _g_26 * 64u + _l32_26 * 2u + 1u) \
            ); \
            uint _sw8 = (READ_PLANES(_axt_26 + _l32_26) >> (_g_26 * 8u)) & 0xFFu; \
            uint _pu29 = unpack_bf16_tapered9_pair_u32(_et_26, _w0_p, _sw8, _kp_26); \
            (raw16_out) = (_pu29 >> (_hi_26 * 16u)) & 0xFFFFu; \
        } else if (_s26 == LSI4_GPU_TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT) { \
            uint _tcnt30 = (_axb_26 - _vab_26) / 320u; \
            uint _nw_hi  = READ_PLANES(_vat_26 + _nw_off); \
            uint _de_hi16 = (READ_PLANES(_vat_26 + 128u + _l32_26 * 2u + _gp_26) >> (_sg_26 * 16u)) & 0xFFFFu; \
            uint _nw_lo  = READ_PLANES(_vat_26 + 192u + _nw_off); \
            uint _deb0_8 = (READ_PLANES(_axb_26 + _tid_26 * 32u + _l32_26) >> (_g_26 * 8u)) & 0xFFu; \
            uint _et_g2  = ((_et_26 & 0xFFu) * 0x00010001u) | 0x01000100u; \
            uint _et_nz  = (_et_26 == 0u) ? 0u : 0xFFFFFFFFu; \
            uint _pu30 = unpack_bf16_shifted_2bit_base8_pair_swar_u32( \
                _et_g2, _et_nz, _nw_hi >> (_kp_26 * 8u), _nw_lo >> (_kp_26 * 8u), \
                _de_hi16 >> (_kp_26 * 4u), _deb0_8 >> (_kp_26 * 2u) \
            ); \
            (raw16_out) = (_pu30 >> (_hi_26 * 16u)) & 0xFFFFu; \
            uint _hdr_b30 = _axb_26 + _tcnt30 * 32u + _tid_26 * 2u; \
            uint _w0_30   = READ_PLANES(_hdr_b30); \
            uint _lm_30   = READ_PLANES(_hdr_b30 + 1u); \
            if (((_lm_30 >> _l32_26) & 1u) != 0u) { \
                uint _b5_30 = _g_26 * 8u + _jb_26; \
                uint _ck_30 = _axb_26 + _tcnt30 * 34u + (_w0_30 & 0x7FFFFFFFu); \
                uint _rk_30 = uint(bitCount(_lm_30 & ((1u << _l32_26) - 1u))); \
                uint _rpk30 = READ_PLANES(_ck_30 + _rk_30); \
                patch_elem_shifted_2bit_h16(_rpk30 & 0xBFFFu, _b5_30, (raw16_out)); \
                if ((_rpk30 & 0x4000u) == 0u) { \
                    patch_elem_shifted_2bit_h16(_rpk30 >> 16u, _b5_30, (raw16_out)); \
                } else if ((_w0_30 & 0x80000000u) != 0u) { \
                    uint _ebeg30 = _ck_30 + (_rpk30 >> 20u); \
                    uint _eend30 = _ebeg30 + ((_rpk30 >> 16u) & 0xFu) + 1u; \
                    for (uint _ei30 = _ebeg30; _ei30 < _eend30; ++_ei30) { \
                        uint _ew30 = READ_PLANES(_ei30); \
                        patch_elem_shifted_2bit_h16(_ew30 & 0xFFFFu, _b5_30, (raw16_out)); \
                        patch_elem_shifted_2bit_h16(_ew30 >> 16u, _b5_30, (raw16_out)); \
                    } \
                } \
            } \
        } \
    } while (false)
#endif // LSI4_VK_ENABLE_SUB30_UNPACK
