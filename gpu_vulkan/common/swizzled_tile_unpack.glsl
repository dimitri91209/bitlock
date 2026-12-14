// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_SWIZZLED_TILE_UNPACK_GLSL
#define LSI4_GPU_VULKAN_SWIZZLED_TILE_UNPACK_GLSL

// gpu_vulkan/common/swizzled_tile_unpack.glsl — Canonical Single-Definition Pure-Integer
// Unpackers, Limb-Layout Metadata, and Dual-INT4 / Mixed-Radix Combiners Across All Version 0.3
// Swizzled Matrix-Core Tile Subformats (Subformats 1..15, 17, 20, 25) and Block-64 Dual-INT4
// Codecs (0 Floating-Point Ops, 0 Cross-Width Accumulator Bloat).
//
// What this module computes:
//   Single vendor-neutral source of truth shared across GEMV, GEMM, MoE, ExactFunnel, and Embed
//   shaders (enforcing Core Rule 2: Define Once, Import Everywhere):
//     1. Multi-limb byte decomposition flags (`LSI4_W_LIMB_*`), base binary-exponent offsets
//        (`swizzled_subfmt_exp_delta`), affine zero-point presence (`swizzled_subfmt_has_f32_affine_zp`),
//        and unsigned INT4 `+8` shift queries (`swizzled_subfmt_needs_u4_shift8`).
//     2. Exact Dual-INT4 integer combiners (`combine_dual_s4_u4_mixed_i32`,
//        `combine_dual_s4_s4_balanced_i32`, `combine_dual_u4_mid_riser_i32`, proved in
//        `Hadamard64AndResidualPeeling.lean::t4_three_dual_int4_codecs_exact`).
//     3. Branchless SWAR and structured `2:4` 8-column unpackers producing up to 4 byte-wide
//        weight limbs `(hi_w, lo_w, lo0_w, lo00_w)` matching `swizzled_matrix_tiles.rs` and
//        `gpu_amd/rdna4/gemm/gemm_direct_int_mc.hpp` bit-for-bit across subformats
//        `{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 25}`.
//     4. Canonical `StickyAccI64` post-limb `tile_scale` + `F32_AFFINE_16` zero-point +
//        companion `izp` (at exact `unit_e`) + `comp_scale` combiner (`apply_swizzled_tile_zp_and_comp_scale_i64`,
//        enabled when `ieee754_chunk_epilogue.glsl` is included prior to this header).
//
// Used by:
//   - gpu_vulkan/gemv/gemv_prequant_vdot.comp
//   - gpu_vulkan/gemm/gemm_direct_int_coop.comp
//   - gpu_vulkan/moe/{moe_int_dot, moe_int_coop}.comp
//   - gpu_vulkan/funnel/{embed_gather, funnel_pass1_dot_coop, funnel_pass3_exact}.comp
//
// Calls:
//   - gpu_vulkan/include/{common_types, integer_float_bijections}.glsl
//   - gpu_vulkan/common/packed_float_unpack.glsl (and optional `ieee754_chunk_epilogue.glsl` when pre-included).

#include "common_types.glsl"
#include "integer_float_bijections.glsl"
#include "packed_float_unpack.glsl"

// ============================================================================
// 1. Canonical Multi-Limb Byte Layout Bitflags & Subformat Metadata Queries
// ============================================================================

const uint LSI4_W_LIMB_HAS_LO     = (1u << 3u); // Secondary limb `lo_w` active (default unsigned u8 at -8 exp)
const uint LSI4_W_LIMB_HAS_LO0    = (1u << 4u); // Tertiary unsigned u8 limb `lo0_w` active (-16 exp)
const uint LSI4_W_LIMB_HAS_LO00   = (1u << 5u); // Quaternary unsigned u8 limb `lo00_w` active (-24 exp)
const uint LSI4_W_LIMB_LO_SIGNED  = (1u << 6u); // `lo_w` holds two's-complement signed int8 (`subfmt 4, 9, 11`)
const uint LSI4_W_LIMB_LO_SHIFT4  = (1u << 7u); // `lo_w` exponent offset relative to `hi_w` is -4 instead of -8
const uint LSI4_W_LIMB_LO_PAIR_SC = (1u << 8u); // `subfmt 4` `BF16_PAIR_16`: `hi_w` uses slot 0, `lo_w` uses slot 1

uint swizzled_subfmt_limb_flags(uint eff_sub, uint scf_0) {
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4) {
        return LSI4_W_LIMB_HAS_LO | LSI4_W_LIMB_LO_SIGNED
            | ((scf_0 == LSI4_GPU_TILE_SCALE_BF16_PAIR_16) ? LSI4_W_LIMB_LO_PAIR_SC : LSI4_W_LIMB_LO_SHIFT4);
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4) {
        return LSI4_W_LIMB_HAS_LO | LSI4_W_LIMB_LO_SIGNED | LSI4_W_LIMB_LO_SHIFT4;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8) {
        return LSI4_W_LIMB_HAS_LO | LSI4_W_LIMB_LO_SIGNED;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_HYBRID_12B_INT8_DENSE4
        || eff_sub == LSI4_GPU_TILE_SUBFMT_DUAL_16B_INT8
        || eff_sub == LSI4_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
        || eff_sub == LSI4_GPU_TILE_SUBFMT_OCTAVE8_FP8_7B) {
        return LSI4_W_LIMB_HAS_LO;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT3_24B_INT8) {
        return LSI4_W_LIMB_HAS_LO | LSI4_W_LIMB_HAS_LO0;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT4_28B_INT8_INT4
        || eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT4_32B_INT8) {
        return LSI4_W_LIMB_HAS_LO | LSI4_W_LIMB_HAS_LO0 | LSI4_W_LIMB_HAS_LO00;
    }
    return 0u;
}

int swizzled_subfmt_exp_delta(uint eff_sub, uint elem_dt, uint scf_0) {
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_NVFP4_E2M1_INT8
        || (eff_sub == LSI4_GPU_TILE_SUBFMT_SPARSE_INT4_2OF4 && elem_dt == LSI4_GPU_DTYPE_NVFP4)) {
        return -1; // 2 * E2M1 * 2^-1 == exact E2M1
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4) {
        return (scf_0 == LSI4_GPU_TILE_SCALE_BF16_PAIR_16) ? 0 : 4;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4
        || eff_sub == LSI4_GPU_TILE_SUBFMT_HYBRID_12B_INT8_DENSE4) {
        return 4;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8
        || eff_sub == LSI4_GPU_TILE_SUBFMT_DUAL_16B_INT8
        || eff_sub == LSI4_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
        || eff_sub == LSI4_GPU_TILE_SUBFMT_OCTAVE8_FP8_7B) {
        return 8;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT3_24B_INT8) {
        return 16;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT4_28B_INT8_INT4) {
        return 20;
    }
    if (eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT4_32B_INT8) {
        return 24;
    }
    return 0;
}

int swizzled_lo_limb_exp_shift(uint limb_flags) {
    if ((limb_flags & LSI4_W_LIMB_LO_PAIR_SC) != 0u) {
        return 0;
    }
    return ((limb_flags & LSI4_W_LIMB_LO_SHIFT4) != 0u) ? 4 : 8;
}

bool swizzled_subfmt_has_f32_affine_zp(uint eff_sub) {
    return (eff_sub == LSI4_GPU_TILE_SUBFMT_DENSE_INT4_WMMA
        || eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT3_24B_INT8
        || eff_sub == LSI4_GPU_TILE_SUBFMT_ASYM_AFFINE_INT4
        || eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT4_28B_INT8_INT4
        || eff_sub == LSI4_GPU_TILE_SUBFMT_SPLIT4_32B_INT8);
}

bool swizzled_subfmt_needs_u4_shift8(uint eff_sub, uint scf_0, uint native_dt) {
    return (native_dt == LSI4_GPU_DTYPE_U4_PACKED)
        && (scf_0 == LSI4_GPU_TILE_SCALE_NONE)
        && (eff_sub == LSI4_GPU_TILE_SUBFMT_DENSE_INT4_WMMA
            || eff_sub == LSI4_GPU_TILE_SUBFMT_ASYM_AFFINE_INT4);
}

// ============================================================================
// 2. Canonical Dual-INT4 Combiners & Byte Extraction Helpers
//    (Hadamard64AndResidualPeeling.lean::t4_three_dual_int4_codecs_exact)
// ============================================================================

// ENC_MIXED_S4_U4 (1): 16 * s4_hi + u4_lo in [-128, +127].
int combine_dual_s4_u4_mixed_i32(int s4_hi, uint u4_lo) {
    return sign_extend_i8(uint(shl_i32_safe(s4_hi, 4u) + int(u4_lo & 0xFu)) & 0xFFu);
}

// ENC_BALANCED_DUAL_S4 (2): 16 * s4_hi + s4_lo in [-128, +119] (wrapped to i8 matching Rust).
int combine_dual_s4_s4_balanced_i32(int s4_hi, int s4_lo) {
    return sign_extend_i8(uint(shl_i32_safe(s4_hi, 4u) + s4_lo) & 0xFFu);
}

// ENC_UNSIGNED_MID_RISER (3): (16 * s4_hi + s4_lo + 136) in [0, 255].
int combine_dual_u4_mid_riser_i32(int s4_hi, int s4_lo) {
    return int(uint(shl_i32_safe(s4_hi, 4u) + s4_lo + 136) & 0xFFu);
}

int extract_i8_from_uvec2(uvec2 w, uint jb) {
    uint src = (jb < 4u) ? w.x : w.y;
    return bitfieldExtract(int(src), int((jb & 3u) * 8u), 8);
}

uint extract_u8_from_uvec2(uvec2 w, uint jb) {
    uint src = (jb < 4u) ? w.x : w.y;
    return (src >> ((jb & 3u) * 8u)) & 0xFFu;
}

// ============================================================================
// 3. Pure-Register 8-Column SWAR & Structured 2:4 Unpackers
// ============================================================================

// Unpack 8 packed signed INT4 nibbles `wn` -> 8 packed signed INT8 bytes `uvec2(w0, w1)`.
uvec2 unpack_dense_s4x8_to_i8x8(uint wn) {
    uint lo16 = wn & 0xFFFFu;
    uint hi16 = wn >> 16u;
    uint u0 = (lo16 & 0x000Fu)
            | ((lo16 & 0x00F0u) << 4u)
            | ((lo16 & 0x0F00u) << 8u)
            | ((lo16 & 0xF000u) << 12u);
    uint u1 = (hi16 & 0x000Fu)
            | ((hi16 & 0x00F0u) << 4u)
            | ((hi16 & 0x0F00u) << 8u)
            | ((hi16 & 0xF000u) << 12u);
    return uvec2(
        u0 | ((u0 & 0x08080808u) * 0x1Eu),
        u1 | ((u1 & 0x08080808u) * 0x1Eu)
    );
}

// Unpack 8 packed unsigned UINT4 nibbles `wn` shifted left by 4 (`nib << 4`) -> `uvec2(w0, w1)`.
uvec2 unpack_dense_u4_shl4_to_u8x8(uint wn) {
    uint lo16 = wn & 0xFFFFu;
    uint hi16 = wn >> 16u;
    uint p0 = ((lo16 & 0x000Fu) << 4u)
            | ((lo16 & 0x00F0u) << 8u)
            | ((lo16 & 0x0F00u) << 12u)
            | ((lo16 & 0xF000u) << 16u);
    uint p1 = ((hi16 & 0x000Fu) << 4u)
            | ((hi16 & 0x00F0u) << 8u)
            | ((hi16 & 0x0F00u) << 12u)
            | ((hi16 & 0xF000u) << 16u);
    return uvec2(p0, p1);
}

// Unpack 8 packed unsigned UINT4 nibbles `wn` into low nibbles `[3:0]` of 8 bytes.
uvec2 unpack_dense_u4_lo_to_u8x8(uint wn) {
    uint lo16 = wn & 0xFFFFu;
    uint hi16 = wn >> 16u;
    uint p0 = (lo16 & 0x000Fu)
            | ((lo16 & 0x00F0u) << 4u)
            | ((lo16 & 0x0F00u) << 8u)
            | ((lo16 & 0xF000u) << 12u);
    uint p1 = (hi16 & 0x000Fu)
            | ((hi16 & 0x00F0u) << 4u)
            | ((hi16 & 0x0F00u) << 8u)
            | ((hi16 & 0xF000u) << 12u);
    return uvec2(p0, p1);
}

// De-interleave SWMMAC even/odd 2-quad nibbles (`ev16`, `od16`) into linear 8-nibble word.
uint deinterleave_even_odd_2quads_u32(uint ev16, uint od16) {
    return (ev16 & 0x00FFu)
         | ((od16 & 0x00FFu) << 8u)
         | (((ev16 >> 8u) & 0x00FFu) << 16u)
         | ((od16 & 0xFF00u) << 16u);
}

// Unpack 2 quads (8 cols) of SWMMAC even/odd signed INT4 (`subfmt 3`, `subfmt 4` coarse).
uvec2 unpack_even_odd_s4_2quads_to_i8x8(uint ev16, uint od16) {
    return unpack_dense_s4x8_to_i8x8(deinterleave_even_odd_2quads_u32(ev16, od16));
}

// Unpack 2 quads (8 cols) of `subfmt 6` (`T4_DUAL_S4U4_SWMMAC`: `16 * s4_hi + u4_lo` in `[-128, 127]`)
// directly into a single signed INT8 limb `uvec2` (`(hi_nib << 4) | lo_nib` is exact two's-complement!).
uvec2 unpack_dual_s4u4_mixed_2quads_to_i8x8(uint ev_h16, uint od_h16, uint ev_l16, uint od_l16) {
    uvec2 hi_shl4 = unpack_dense_u4_shl4_to_u8x8(deinterleave_even_odd_2quads_u32(ev_h16, od_h16));
    uvec2 lo_nib  = unpack_dense_u4_lo_to_u8x8(deinterleave_even_odd_2quads_u32(ev_l16, od_l16));
    return hi_shl4 | lo_nib;
}

// Subgroup-ballot `NVFP4` `q_b` skip query (`GL_KHR_shader_subgroup_ballot`): returns `true` iff
// ANY active lane in the subgroup has an `E2M1` nibble with `|2 * E2M1| >= 6` (`q_b != 0`),
// certified by `VulkanPortableRuntime.lean::vulkan_nvfp4_swar_qb_ballot_skip_exact` (L4521) and
// `ExactFunnelAndDirectLayout.lean::nvfp4_qb_active_iff_top2_mag` (L554).
bool nvfp4_subgroup_ballot_has_qb(uint packed8) {
    return any(notEqual(subgroupBallot(nvfp4_packed8_has_qb_swar(packed8)), uvec4(0u)));
}

// Unpack `subfmt 8` (`T2_NVFP4_WMMA_IU8`) packed word `pk` -> `2 * E2M1` signed INT8x8
// branchlessly (`0xC8643210u`, certified by `ExactFunnelAndDirectLayout.lean::nvfp4_inreg_lut_bijection`).
uvec2 unpack_nvfp4_pk8_to_2e2m1_i8x8(uint pk) {
    uint lo0 = uint(decode_e2m1_twice_i32(pk & 0xFu)) & 0xFFu;
    uint lo1 = uint(decode_e2m1_twice_i32((pk >> 8u) & 0xFu)) & 0xFFu;
    uint lo2 = uint(decode_e2m1_twice_i32((pk >> 16u) & 0xFu)) & 0xFFu;
    uint lo3 = uint(decode_e2m1_twice_i32((pk >> 24u) & 0xFu)) & 0xFFu;
    uint hi0 = uint(decode_e2m1_twice_i32((pk >> 4u) & 0xFu)) & 0xFFu;
    uint hi1 = uint(decode_e2m1_twice_i32((pk >> 12u) & 0xFu)) & 0xFFu;
    uint hi2 = uint(decode_e2m1_twice_i32((pk >> 20u) & 0xFu)) & 0xFFu;
    uint hi3 = uint(decode_e2m1_twice_i32((pk >> 28u) & 0xFu)) & 0xFFu;
    return uvec2(
        lo0 | (lo1 << 8u) | (lo2 << 16u) | (lo3 << 24u),
        hi0 | (hi1 << 8u) | (hi2 << 16u) | (hi3 << 24u)
    );
}

// Unpack 8 linear NVFP4 nibbles `pk` (`nib j` at bits `4*j..4*j+3`) primary `q_a` slice -> signed INT8x8.
uvec2 unpack_nvfp4_linear8_qa_to_i8x8(uint pk) {
    uint p0 = (uint(decode_e2m1_qa_i32(pk & 0xFu)) & 0xFFu)
            | ((uint(decode_e2m1_qa_i32((pk >> 4u) & 0xFu)) & 0xFFu) << 8u)
            | ((uint(decode_e2m1_qa_i32((pk >> 8u) & 0xFu)) & 0xFFu) << 16u)
            | ((uint(decode_e2m1_qa_i32((pk >> 12u) & 0xFu)) & 0xFFu) << 24u);
    uint p1 = (uint(decode_e2m1_qa_i32((pk >> 16u) & 0xFu)) & 0xFFu)
            | ((uint(decode_e2m1_qa_i32((pk >> 20u) & 0xFu)) & 0xFFu) << 8u)
            | ((uint(decode_e2m1_qa_i32((pk >> 24u) & 0xFu)) & 0xFFu) << 16u)
            | ((uint(decode_e2m1_qa_i32((pk >> 28u) & 0xFu)) & 0xFFu) << 24u);
    return uvec2(p0, p1);
}

// Unpack 8 linear NVFP4 nibbles `pk` -> full `2 * E2M1` signed INT8x8.
uvec2 unpack_nvfp4_linear8_to_2e2m1_i8x8(uint pk) {
    uint p0 = (uint(decode_e2m1_twice_i32(pk & 0xFu)) & 0xFFu)
            | ((uint(decode_e2m1_twice_i32((pk >> 4u) & 0xFu)) & 0xFFu) << 8u)
            | ((uint(decode_e2m1_twice_i32((pk >> 8u) & 0xFu)) & 0xFFu) << 16u)
            | ((uint(decode_e2m1_twice_i32((pk >> 12u) & 0xFu)) & 0xFFu) << 24u);
    uint p1 = (uint(decode_e2m1_twice_i32((pk >> 16u) & 0xFu)) & 0xFFu)
            | ((uint(decode_e2m1_twice_i32((pk >> 20u) & 0xFu)) & 0xFFu) << 8u)
            | ((uint(decode_e2m1_twice_i32((pk >> 24u) & 0xFu)) & 0xFFu) << 16u)
            | ((uint(decode_e2m1_twice_i32((pk >> 28u) & 0xFu)) & 0xFFu) << 24u);
    return uvec2(p0, p1);
}

// Unpack 2 quads (`q0`, `q0 + 1` -> 8 cols) of structured `2:4` 4-bit weights:
//   mode == 0u: signed INT4 (`subfmt 1` INT4, `subfmt 4` fine, `subfmt 9` fine)
//   mode == 1u: `2 * E2M1` (`subfmt 1` NVFP4)
//   mode == 2u: unsigned UINT4 (`subfmt 20` fine `0..15`)
uvec2 unpack_2of4_iu4_2quads_to_x8(uint sb16, uint vidx, uint q0, uint mode) {
    uint sel0 = (vidx >> (4u * q0)) & 0xFu;
    uint l0a = sel0 & 3u;
    uint l0b = (sel0 >> 2u) & 3u;
    uint m0 = (l0a != l0b) ? 0xFFu : 0u;
    uint n0a = sb16 & 0xFu;
    uint n0b = (sb16 >> 4u) & 0xFu;
    int v0a = (mode == 1u) ? decode_e2m1_twice_i32(n0a) : ((mode == 2u) ? int(n0a) : sign_extend_i4(n0a));
    int v0b = (mode == 1u) ? decode_e2m1_twice_i32(n0b) : ((mode == 2u) ? int(n0b) : sign_extend_i4(n0b));
    uint p0 = ((uint(v0a) & m0) << (l0a * 8u)) | ((uint(v0b) & m0) << (l0b * 8u));

    uint sel1 = (vidx >> (4u * (q0 + 1u))) & 0xFu;
    uint l1a = sel1 & 3u;
    uint l1b = (sel1 >> 2u) & 3u;
    uint m1 = (l1a != l1b) ? 0xFFu : 0u;
    uint n1a = (sb16 >> 8u) & 0xFu;
    uint n1b = (sb16 >> 12u) & 0xFu;
    int v1a = (mode == 1u) ? decode_e2m1_twice_i32(n1a) : ((mode == 2u) ? int(n1a) : sign_extend_i4(n1a));
    int v1b = (mode == 1u) ? decode_e2m1_twice_i32(n1b) : ((mode == 2u) ? int(n1b) : sign_extend_i4(n1b));
    uint p1 = ((uint(v1a) & m1) << (l1a * 8u)) | ((uint(v1b) & m1) << (l1b * 8u));
    return uvec2(p0, p1);
}

// Unpack 2 quads (`q0`, `q0 + 1` -> 8 cols) of structured `2:4` signed INT8 (`subfmt 5`, `subfmt 11` fine).
uvec2 unpack_2of4_iu8_2quads_to_i8x8(uint vw, uint vidx16, uint q0) {
    uint sel0 = (vidx16 >> (4u * q0)) & 0xFu;
    uint l0a = sel0 & 3u;
    uint l0b = (sel0 >> 2u) & 3u;
    uint m0 = (l0a != l0b) ? 0xFFu : 0u;
    uint p0 = ((vw & m0) << (l0a * 8u)) | (((vw >> 8u) & m0) << (l0b * 8u));

    uint sel1 = (vidx16 >> (4u * (q0 + 1u))) & 0xFu;
    uint l1a = sel1 & 3u;
    uint l1b = (sel1 >> 2u) & 3u;
    uint m1 = (l1a != l1b) ? 0xFFu : 0u;
    uint p1 = (((vw >> 16u) & m1) << (l1a * 8u)) | (((vw >> 24u) & m1) << (l1b * 8u));
    return uvec2(p0, p1);
}

// Unpack 8 columns of `subfmt 25` (`OCTAVE8_FP8_7B`) into `(hi_w signed i8, lo_w unsigned u8)`.
void unpack_fp8_8oct_7bit_8col(
    uint nw,
    uint cw_sub,
    uint hi1_g,
    out uvec2 hi_w,
    out uvec2 lo_w
) {
    uint h0 = 0u, h1 = 0u, l0 = 0u, l1 = 0u;
    for (uint jb = 0u; jb < 8u; ++jb) {
        uint sm4 = (nw >> (jb * 4u)) & 0xFu;
        uint de3 = (((hi1_g >> jb) & 1u) << 2u) | ((cw_sub >> (jb * 2u)) & 0x3u);
        int nz = int((sm4 | (de3 ^ 7u)) != 0u);
        int mag = int((8u | (sm4 & 7u)) << (7u - de3)) & (-nz);
        int q15 = ((sm4 & 8u) != 0u) ? -mag : mag;
        uint hb = uint(q15 >> 8) & 0xFFu;
        uint lb = uint(q15) & 0xFFu;
        uint sh = (jb & 3u) * 8u;
        if (jb < 4u) { h0 |= hb << sh; l0 |= lb << sh; }
        else         { h1 |= hb << sh; l1 |= lb << sh; }
    }
    hi_w = uvec2(h0, h1);
    lo_w = uvec2(l0, l1);
}

// ============================================================================
// 4. Single Canonical Swizzled 8-Column Tile Unpacker Macro
//    Parameterized by `READ_U32_FN(word_idx)` so SSBO `planes_buf.data[w]` and
//    BDA/slab `LSI4_MOE_READ(planes_ref, w)` share 100% of the unpack logic!
// ============================================================================

#define LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, byte_off) \
    (((READ_U32_FN((byte_off) >> 2u)) >> (((byte_off) & 2u) << 3u)) & 0xFFFFu)

#define LSI4_LOAD_FUNNEL_PLANE_A_ETOP(READ_U32_FN, scale_fmt, subfmt, sc_off, id16, etop_out) \
    do { \
        uint _esf = (scale_fmt); \
        uint _esco = (sc_off); \
        uint _eid16 = (id16); \
        if (_esf == LSI4_GPU_TILE_SCALE_EXP8_16) { \
            uint _ebo = _esco + _eid16; \
            (etop_out) = (READ_U32_FN(_ebo >> 2u) >> ((_ebo & 3u) << 3u)) & 0xFFu; \
        } else if (_esf == LSI4_GPU_TILE_SCALE_BF16_PAIR_16 \
                   && (subfmt) == LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4) { \
            uint _bl16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _esco + 32u + (_eid16 << 1u)); \
            uint _eb_lo = (_bl16 >> 7u) & 0xFFu; \
            (etop_out) = (_eb_lo == 0u) ? 0u : min(_eb_lo + 14u, 254u); \
        } else { \
            (etop_out) = 141u; \
        } \
    } while (false)

// 3-layer nested single-definition unpackers (`1LIMB` -> `LE2LIMB` -> `8COL`, `0` duplicated code)
// so single-limb / <=2-limb callers avoid emitting dead 3/4-limb FP32 (`subfmt 13, 15, 17`) SPIR-V.
#define LSI4_UNPACK_SWIZZLED_TILE_1LIMB_8COL( \
    READ_U32_FN, eff_sub, elem_dt, weight_slice_off, aux_off, g, lane32, id16, h, hi_w \
) \
    do { \
        uint _s1 = (eff_sub); \
        uint _edt1 = (elem_dt); \
        uint _vao1 = (weight_slice_off); \
        uint _auxo1 = (aux_off); \
        uint _vaw1 = _vao1 >> 2u; \
        uint _g1 = (g); \
        uint _l32_1 = (lane32); \
        uint _id16_1 = (id16); \
        uint _h1 = (h); \
        (hi_w) = uvec2(0u, 0u); \
        if (_s1 == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) { \
            (hi_w) = uvec2(READ_U32_FN(_vaw1 + _g1 * 64u + _l32_1 * 2u + 0u), \
                           READ_U32_FN(_vaw1 + _g1 * 64u + _l32_1 * 2u + 1u)); \
        } else if (_s1 == LSI4_GPU_TILE_SUBFMT_NVFP4_E2M1_INT8) { \
            (hi_w) = unpack_nvfp4_pk8_to_2e2m1_i8x8(READ_U32_FN(_vaw1 + _g1 * 32u + _l32_1)); \
        } else if (_s1 == LSI4_GPU_TILE_SUBFMT_DENSE_INT4_WMMA \
                   || _s1 == LSI4_GPU_TILE_SUBFMT_ASYM_AFFINE_INT4) { \
            uint _wn1 = READ_U32_FN(_vaw1 + (_g1 >> 1u) * 64u + (((_g1 & 1u) << 4u) | _id16_1) * 2u + _h1); \
            (hi_w) = unpack_dense_s4x8_to_i8x8(_wn1); \
        } else if (_s1 == LSI4_GPU_TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE) { \
            uint _tl1 = ((_g1 >> 1u) << 4u) | _id16_1; \
            uint _q0_1 = ((_g1 & 1u) << 2u) | (_h1 << 1u); \
            uint _ev16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao1 + _tl1 * 8u + _q0_1); \
            uint _od16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao1 + 256u + _tl1 * 8u + _q0_1); \
            (hi_w) = unpack_even_odd_s4_2quads_to_i8x8(_ev16, _od16); \
        } else if (_s1 == LSI4_GPU_TILE_SUBFMT_DUAL_S4U4_INT8) { \
            uint _tl1 = ((_g1 >> 1u) << 4u) | _id16_1; \
            uint _q0_1 = ((_g1 & 1u) << 2u) | (_h1 << 1u); \
            uint _ev_h = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao1 + _tl1 * 8u + _q0_1); \
            uint _od_h = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao1 + 256u + _tl1 * 8u + _q0_1); \
            uint _ev_l = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao1 + 512u + _tl1 * 8u + _q0_1); \
            uint _od_l = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao1 + 768u + _tl1 * 8u + _q0_1); \
            (hi_w) = unpack_dual_s4u4_mixed_2quads_to_i8x8(_ev_h, _od_h, _ev_l, _od_l); \
        } else if (_s1 == LSI4_GPU_TILE_SUBFMT_SPARSE_INT4_2OF4) { \
            uint _tl1 = ((_g1 >> 1u) << 4u) | _id16_1; \
            uint _q0_1 = ((_g1 & 1u) << 2u) | (_h1 << 1u); \
            uint _vidx1 = READ_U32_FN((_auxo1 + _tl1 * 4u) >> 2u); \
            uint _sb16_1 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao1 + _tl1 * 8u + _q0_1); \
            (hi_w) = unpack_2of4_iu4_2quads_to_x8(_sb16_1, _vidx1, _q0_1, (_edt1 == LSI4_GPU_DTYPE_NVFP4) ? 1u : 0u); \
        } else if (_s1 == LSI4_GPU_TILE_SUBFMT_SPARSE_INT8_2OF4) { \
            uint _sp_s = _g1 >> 1u; \
            uint _tl_sp = ((_g1 & 1u) << 4u) | _id16_1; \
            uint _vidx16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _auxo1 + _sp_s * 64u + _tl_sp * 2u); \
            uint _vw = READ_U32_FN((_vao1 + _sp_s * 256u + _tl_sp * 8u + _h1 * 4u) >> 2u); \
            (hi_w) = unpack_2of4_iu8_2quads_to_i8x8(_vw, _vidx16, _h1 << 1u); \
        } \
    } while (false)

#define LSI4_UNPACK_SWIZZLED_TILE_LE2LIMB_8COL( \
    READ_U32_FN, eff_sub, elem_dt, weight_slice_off, aux_off, g, lane32, id16, h, hi_w, lo_w \
) \
    do { \
        uint _s2 = (eff_sub); \
        uint _vao2 = (weight_slice_off); \
        uint _auxo2 = (aux_off); \
        uint _vaw2 = _vao2 >> 2u; \
        uint _g2 = (g); \
        uint _l32_2 = (lane32); \
        uint _id16_2 = (id16); \
        uint _h2 = (h); \
        (hi_w) = uvec2(0u, 0u); \
        (lo_w) = uvec2(0u, 0u); \
        if (_s2 == LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4) { \
            uint _tl2 = ((_g2 >> 1u) << 4u) | _id16_2; \
            uint _q0_2 = ((_g2 & 1u) << 2u) | (_h2 << 1u); \
            uint _ev16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao2 + _tl2 * 8u + _q0_2); \
            uint _od16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao2 + 256u + _tl2 * 8u + _q0_2); \
            uint _vidx = READ_U32_FN((_auxo2 + _tl2 * 4u) >> 2u); \
            uint _sb16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao2 + 512u + _tl2 * 8u + _q0_2); \
            (hi_w) = unpack_even_odd_s4_2quads_to_i8x8(_ev16, _od16); \
            (lo_w) = unpack_2of4_iu4_2quads_to_x8(_sb16, _vidx, _q0_2, 0u); \
        } else if (_s2 == LSI4_GPU_TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4) { \
            uint _tl2 = ((_g2 >> 1u) << 4u) | _id16_2; \
            uint _q0_2 = ((_g2 & 1u) << 2u) | (_h2 << 1u); \
            uint _vidx = READ_U32_FN((_auxo2 + _tl2 * 4u) >> 2u); \
            uint _sb16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao2 + 1024u + _tl2 * 8u + _q0_2); \
            (hi_w) = uvec2(READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 0u), \
                           READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 1u)); \
            (lo_w) = unpack_2of4_iu4_2quads_to_x8(_sb16, _vidx, _q0_2, 0u); \
        } else if (_s2 == LSI4_GPU_TILE_SUBFMT_HYBRID_12B_INT8_DENSE4) { \
            uint _wn2 = READ_U32_FN(_vaw2 + (4u + (_g2 >> 1u)) * 64u + (((_g2 & 1u) << 4u) | _id16_2) * 2u + _h2); \
            (hi_w) = uvec2(READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 0u), \
                           READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 1u)); \
            (lo_w) = unpack_dense_u4_shl4_to_u8x8(_wn2); \
        } else if (_s2 == LSI4_GPU_TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8) { \
            uint _sp_s = _g2 >> 1u; \
            uint _tl_sp = ((_g2 & 1u) << 4u) | _id16_2; \
            uint _vidx16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _auxo2 + _sp_s * 64u + _tl_sp * 2u); \
            uint _vw = READ_U32_FN((_vao2 + 1024u + _sp_s * 256u + _tl_sp * 8u + _h2 * 4u) >> 2u); \
            (hi_w) = uvec2(READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 0u), \
                           READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 1u)); \
            (lo_w) = unpack_2of4_iu8_2quads_to_i8x8(_vw, _vidx16, _h2 << 1u); \
        } else if (_s2 == LSI4_GPU_TILE_SUBFMT_DUAL_16B_INT8) { \
            (hi_w) = uvec2(READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 0u), \
                           READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 1u)); \
            (lo_w) = uvec2(READ_U32_FN(_vaw2 + (4u + _g2) * 64u + _l32_2 * 2u + 0u), \
                           READ_U32_FN(_vaw2 + (4u + _g2) * 64u + _l32_2 * 2u + 1u)); \
        } else if (_s2 == LSI4_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4) { \
            uint _wn_mid = READ_U32_FN(_vaw2 + (4u + (_g2 >> 1u)) * 64u + (((_g2 & 1u) << 4u) | _id16_2) * 2u + _h2); \
            uint _tl2 = ((_g2 >> 1u) << 4u) | _id16_2; \
            uint _q0_2 = ((_g2 & 1u) << 2u) | (_h2 << 1u); \
            uint _vidx = READ_U32_FN((_auxo2 + _tl2 * 4u) >> 2u); \
            uint _sb16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _vao2 + 1536u + _tl2 * 8u + _q0_2); \
            (hi_w) = uvec2(READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 0u), \
                           READ_U32_FN(_vaw2 + _g2 * 64u + _l32_2 * 2u + 1u)); \
            (lo_w) = unpack_dense_u4_shl4_to_u8x8(_wn_mid) \
                   | unpack_2of4_iu4_2quads_to_x8(_sb16, _vidx, _q0_2, 2u); \
        } else if (_s2 == LSI4_GPU_TILE_SUBFMT_OCTAVE8_FP8_7B) { \
            uint _gp = _g2 >> 1u; \
            uint _gs = _g2 & 1u; \
            uint _nw = READ_U32_FN((_vao2 + _gp * 256u + _l32_2 * 8u + _gs * 4u) >> 2u); \
            uint _cw = READ_U32_FN((_vao2 + 512u + _l32_2 * 8u + _gp * 4u) >> 2u); \
            uint _hi1w = READ_U32_FN((_auxo2 + _l32_2 * 4u) >> 2u); \
            unpack_fp8_8oct_7bit_8col( \
                _nw, (_gs == 0u) ? _cw : (_cw >> 16u), (_hi1w >> (_g2 * 8u)) & 0xFFu, \
                (hi_w), (lo_w) \
            ); \
        } else { \
            LSI4_UNPACK_SWIZZLED_TILE_1LIMB_8COL( \
                READ_U32_FN, _s2, (elem_dt), _vao2, _auxo2, _g2, _l32_2, _id16_2, _h2, (hi_w) \
            ); \
        } \
    } while (false)

#define LSI4_UNPACK_SWIZZLED_TILE_8COL( \
    READ_U32_FN, eff_sub, elem_dt, weight_slice_off, aux_off, g, lane32, id16, h, \
    hi_w, lo_w, lo0_w, lo00_w \
) \
    do { \
        uint _sub = (eff_sub); \
        uint _vao = (weight_slice_off); \
        uint _vaw = _vao >> 2u; \
        uint _g = (g); \
        uint _l32 = (lane32); \
        uint _id16 = (id16); \
        uint _h = (h); \
        (lo0_w) = uvec2(0u, 0u); \
        (lo00_w) = uvec2(0u, 0u); \
        if (_sub == LSI4_GPU_TILE_SUBFMT_SPLIT3_24B_INT8) { \
            (hi_w) = uvec2(READ_U32_FN(_vaw + _g * 64u + _l32 * 2u + 0u), \
                           READ_U32_FN(_vaw + _g * 64u + _l32 * 2u + 1u)); \
            (lo_w) = uvec2(READ_U32_FN(_vaw + (4u + _g) * 64u + _l32 * 2u + 0u), \
                           READ_U32_FN(_vaw + (4u + _g) * 64u + _l32 * 2u + 1u)); \
            (lo0_w) = uvec2(READ_U32_FN(_vaw + (8u + _g) * 64u + _l32 * 2u + 0u), \
                            READ_U32_FN(_vaw + (8u + _g) * 64u + _l32 * 2u + 1u)); \
        } else if (_sub == LSI4_GPU_TILE_SUBFMT_SPLIT4_28B_INT8_INT4) { \
            uint _wn = READ_U32_FN(_vaw + (12u + (_g >> 1u)) * 64u + (((_g & 1u) << 4u) | _id16) * 2u + _h); \
            (hi_w) = uvec2(READ_U32_FN(_vaw + _g * 64u + _l32 * 2u + 0u), \
                           READ_U32_FN(_vaw + _g * 64u + _l32 * 2u + 1u)); \
            (lo_w) = uvec2(READ_U32_FN(_vaw + (4u + _g) * 64u + _l32 * 2u + 0u), \
                           READ_U32_FN(_vaw + (4u + _g) * 64u + _l32 * 2u + 1u)); \
            (lo0_w) = uvec2(READ_U32_FN(_vaw + (8u + _g) * 64u + _l32 * 2u + 0u), \
                            READ_U32_FN(_vaw + (8u + _g) * 64u + _l32 * 2u + 1u)); \
            (lo00_w) = unpack_dense_u4_shl4_to_u8x8(_wn); \
        } else if (_sub == LSI4_GPU_TILE_SUBFMT_SPLIT4_32B_INT8) { \
            (hi_w) = uvec2(READ_U32_FN(_vaw + _g * 64u + _l32 * 2u + 0u), \
                           READ_U32_FN(_vaw + _g * 64u + _l32 * 2u + 1u)); \
            (lo_w) = uvec2(READ_U32_FN(_vaw + (4u + _g) * 64u + _l32 * 2u + 0u), \
                           READ_U32_FN(_vaw + (4u + _g) * 64u + _l32 * 2u + 1u)); \
            (lo0_w) = uvec2(READ_U32_FN(_vaw + (8u + _g) * 64u + _l32 * 2u + 0u), \
                            READ_U32_FN(_vaw + (8u + _g) * 64u + _l32 * 2u + 1u)); \
            (lo00_w) = uvec2(READ_U32_FN(_vaw + (12u + _g) * 64u + _l32 * 2u + 0u), \
                             READ_U32_FN(_vaw + (12u + _g) * 64u + _l32 * 2u + 1u)); \
        } else { \
            LSI4_UNPACK_SWIZZLED_TILE_LE2LIMB_8COL( \
                READ_U32_FN, _sub, (elem_dt), _vao, (aux_off), _g, _l32, _id16, _h, (hi_w), (lo_w) \
            ); \
        } \
    } while (false)

// ============================================================================
// 5. Canonical Multi-Subformat ExactFunnel Plane-A & Plane-B Plane-B Helpers
//    (Certified by Rdna4SubformatsAndFunnel.lean::funnel_multidtype_plane_a_and_fp64_plane_b_exact;
//     0 Floating-Point Ops, 0 u128 Symbols)
// ============================================================================

void funnel_plane_b_format_params(
    uint native_dt,
    out uint e_bits,
    out uint p_bits,
    out int bias_e,
    out uint w_raw,
    out uint blk_len_bias
) {
    if (native_dt == LSI4_GPU_DTYPE_F64) {
        e_bits = 11u; p_bits = 52u; bias_e = 1023; w_raw = 64u; blk_len_bias = 257u;
    } else if (native_dt == LSI4_GPU_DTYPE_F32) {
        e_bits = 8u;  p_bits = 23u; bias_e = 127;  w_raw = 32u; blk_len_bias = 1u;
    } else if (native_dt == LSI4_GPU_DTYPE_F16) {
        e_bits = 5u;  p_bits = 10u; bias_e = 15;   w_raw = 16u; blk_len_bias = 1u;
    } else if (native_dt == LSI4_GPU_DTYPE_F8_E4M3) {
        e_bits = 4u;  p_bits = 3u;  bias_e = 7;    w_raw = 8u;  blk_len_bias = 1u;
    } else if (native_dt == LSI4_GPU_DTYPE_F8_E5M2) {
        e_bits = 5u;  p_bits = 2u;  bias_e = 15;   w_raw = 8u;  blk_len_bias = 1u;
    } else {
        e_bits = 8u;  p_bits = 7u;  bias_e = 127;  w_raw = 16u; blk_len_bias = 1u;
    }
}

uint funnel_plane_b_residual_bitwidth(int q_a, uint p_bits, uint w_raw) {
    if (q_a == 0) {
        return w_raw;
    }
    return p_bits - uint(findMSB(u32_abs_i32(q_a)));
}

uint reconstruct_funnel_plane_b_raw32(
    int q_a,
    uint e_top,
    uint val_lo,
    uint e_bits,
    uint p_bits,
    int bias_e
) {
    if (q_a == 0) {
        return val_lo;
    }
    uint sign_w = (q_a < 0) ? 1u : 0u;
    uint aq = u32_abs_i32(q_a);
    uint m_msb = uint(findMSB(aq));
    uint lo_b = p_bits - m_msb;
    uint exp_ieee = uint(int(e_top) - 141 + bias_e + int(m_msb));
    uint mant_ieee = ((aq & ((1u << m_msb) - 1u)) << lo_b) | val_lo;
    return (sign_w << (e_bits + p_bits)) | (exp_ieee << p_bits) | mant_ieee;
}

// Reconstruct exact 64-bit IEEE-754 binary64 (`uvec2(raw_lo, raw_hi)`) from `Plane-A` `q_a`
// (`1 <= |q_a| <= 127` -> `0 <= m_msb <= 6` -> `46 <= lo_b <= 52`) and `Plane-B` `val_u64`.
uvec2 reconstruct_funnel_plane_b_fp64_raw64(int q_a, uint e_top, uvec2 val_u64) {
    if (q_a == 0) {
        return val_u64;
    }
    uint sign_w = (q_a < 0) ? 1u : 0u;
    uint aq = u32_abs_i32(q_a);
    uint m_msb = uint(findMSB(aq));
    uint lo_b = 52u - m_msb;
    uint exp_ieee = uint(int(e_top) - 141 + 1023 + int(m_msb)) & 0x7FFu;
    uint aq_rem = aq & ((1u << m_msb) - 1u);
    uint mant_hi20 = (aq_rem << (lo_b - 32u)) | (val_u64.y & 0x000FFFFFu);
    uint raw_hi = (sign_w << 31u) | (exp_ieee << 20u) | mant_hi20;
    return uvec2(val_u64.x, raw_hi);
}

// Unpack IEEE-754 binary64 (`uvec2(raw_lo, raw_hi)`) into exact 53-bit integer significand
// `sig53_out` (`< 2^53`), binary exponent `exp2_out` (`value = (-1)^sign * sig53 * 2^exp2`),
// and canonical non-finite FP32 indicator `nonfin_f32_out` (`0u` when finite).
void unpack_ieee_f64_bits_to_dyadic53_int(
    uvec2 raw64,
    out uint sign_out,
    out Lsi4U64 sig53_out,
    out int exp2_out,
    out uint nonfin_f32_out
) {
    sign_out = raw64.y >> 31u;
    uint exp11 = (raw64.y >> 20u) & 0x7FFu;
    uint mant_hi20 = raw64.y & 0x000FFFFFu;
    uint mant_lo32 = raw64.x;
    if (exp11 == 2047u) {
        sig53_out = lsi4_u64_zero();
        exp2_out = 0;
        bool is_nan = (mant_hi20 | mant_lo32) != 0u;
        nonfin_f32_out = (sign_out << 31u) | (is_nan ? 0x7FC00000u : 0x7F800000u);
        return;
    }
    nonfin_f32_out = 0u;
    if (exp11 == 0u) {
        if ((mant_hi20 | mant_lo32) == 0u) {
            sig53_out = lsi4_u64_zero();
            exp2_out = 0;
        } else {
            sig53_out = lsi4_u64_from_uvec2(uvec2(mant_lo32, mant_hi20));
            exp2_out = -1074;
        }
        return;
    }
    sig53_out = lsi4_u64_from_uvec2(uvec2(mant_lo32, 0x00100000u | mant_hi20));
    exp2_out = int(exp11) - 1075;
}

// Dedicated <=2-limb Plane-A unpacker restricted strictly to ExactFunnel Plane-A subformats
// `{1, 2, 3, 4, 5, 6, 7}` (`0` dead `subfmt 9..25` or 3/4-limb `FP32` branches).
#define LSI4_UNPACK_FUNNEL_PLANE_A_8COL( \
    READ_U32_FN, eff_sub, elem_dt, weight_slice_off, aux_off, g, lane32, id16, h, hi_w, lo_w \
) \
    do { \
        uint _fpa_sub = (eff_sub); \
        uint _fpa_vao = (weight_slice_off); \
        uint _fpa_auxo = (aux_off); \
        uint _fpa_g = (g); \
        uint _fpa_id16 = (id16); \
        uint _fpa_h = (h); \
        (hi_w) = uvec2(0u, 0u); \
        (lo_w) = uvec2(0u, 0u); \
        if (_fpa_sub == LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4) { \
            uint _tl_pa = ((_fpa_g >> 1u) << 4u) | _fpa_id16; \
            uint _q0_pa = ((_fpa_g & 1u) << 2u) | (_fpa_h << 1u); \
            uint _ev16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _fpa_vao + _tl_pa * 8u + _q0_pa); \
            uint _od16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _fpa_vao + 256u + _tl_pa * 8u + _q0_pa); \
            uint _vidx = READ_U32_FN((_fpa_auxo + _tl_pa * 4u) >> 2u); \
            uint _sb16 = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _fpa_vao + 512u + _tl_pa * 8u + _q0_pa); \
            (hi_w) = unpack_even_odd_s4_2quads_to_i8x8(_ev16, _od16); \
            (lo_w) = unpack_2of4_iu4_2quads_to_x8(_sb16, _vidx, _q0_pa, 0u); \
        } else { \
            LSI4_UNPACK_SWIZZLED_TILE_1LIMB_8COL( \
                READ_U32_FN, _fpa_sub, (elem_dt), _fpa_vao, _fpa_auxo, \
                _fpa_g, (lane32), _fpa_id16, _fpa_h, (hi_w) \
            ); \
        } \
    } while (false)

#define LSI4_UNPACK_FUNNEL_PLANE_A_QA( \
    READ_U32_FN, subfmt, elem_dt, weight_slice_off, aux_off, id16, j_col, qa_out \
) \
    do { \
        uint _fsub = (subfmt); \
        uint _fj = (j_col); \
        uint _fg = _fj >> 4u; \
        uint _fh = (_fj >> 3u) & 1u; \
        uint _fjb = _fj & 7u; \
        uint _fid16 = (id16); \
        uint _ftlane8 = (_fh << 4u) | _fid16; \
        if (_fsub == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) { \
            uint _bo = (weight_slice_off) + _fg * 256u + _ftlane8 * 8u + _fjb; \
            uint _b = (READ_U32_FN(_bo >> 2u) >> ((_bo & 3u) << 3u)) & 0xFFu; \
            (qa_out) = sign_extend_i8(_b); \
        } else { \
            uvec2 _fhi, _flo; \
            LSI4_UNPACK_FUNNEL_PLANE_A_8COL( \
                READ_U32_FN, _fsub, (elem_dt), (weight_slice_off), (aux_off), \
                _fg, _ftlane8, _fid16, _fh, _fhi, _flo \
            ); \
            int _qhi = extract_i8_from_uvec2(_fhi, _fjb); \
            (qa_out) = (_fsub == LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4) \
                ? (shl_i32_safe(_qhi, 4u) + extract_i8_from_uvec2(_flo, _fjb)) \
                : _qhi; \
        } \
    } while (false)

#define LSI4_UNPACK_FUNNEL_PLANE_A_QA_PAIR( \
    READ_U32_FN, subfmt, elem_dt, weight_slice_off, aux_off, id16, j_even, qa0_out, qa1_out \
) \
    do { \
        uint _fsub = (subfmt); \
        uint _fj0 = (j_even); \
        uint _fg = _fj0 >> 4u; \
        uint _fh = (_fj0 >> 3u) & 1u; \
        uint _fjb = _fj0 & 7u; \
        uint _fid16 = (id16); \
        uint _ftlane8 = (_fh << 4u) | _fid16; \
        if (_fsub == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) { \
            uint _bo2 = (weight_slice_off) + _fg * 256u + _ftlane8 * 8u + _fjb; \
            uint _qp = LSI4_SWIZZLED_READ_U16_ALIGNED(READ_U32_FN, _bo2); \
            (qa0_out) = sign_extend_i8(_qp & 0xFFu); \
            (qa1_out) = sign_extend_i8((_qp >> 8u) & 0xFFu); \
        } else { \
            uvec2 _fhi, _flo; \
            LSI4_UNPACK_FUNNEL_PLANE_A_8COL( \
                READ_U32_FN, _fsub, (elem_dt), (weight_slice_off), (aux_off), \
                _fg, _ftlane8, _fid16, _fh, _fhi, _flo \
            ); \
            int _qhi0 = extract_i8_from_uvec2(_fhi, _fjb); \
            int _qhi1 = extract_i8_from_uvec2(_fhi, _fjb + 1u); \
            if (_fsub == LSI4_GPU_TILE_SUBFMT_SPARSE_FINE_INT4) { \
                (qa0_out) = shl_i32_safe(_qhi0, 4u) + extract_i8_from_uvec2(_flo, _fjb); \
                (qa1_out) = shl_i32_safe(_qhi1, 4u) + extract_i8_from_uvec2(_flo, _fjb + 1u); \
            } else { \
                (qa0_out) = _qhi0; \
                (qa1_out) = _qhi1; \
            } \
        } \
    } while (false)

// Return true iff packed `(ps_sig32, ps_exp_flags)` represents exact `+1.0` (with or without POW2 flag).
bool is_unit_post_scale_swiz(uint ps_sig32, uint ps_exp_flags) {
    uint ps_flags = ps_exp_flags >> 16u;
    int ps_exp2 = unpack_i16_from_lo16(ps_exp_flags);
    return (ps_sig32 == 0x80000000u)
        && (ps_exp2 == 1)
        && ((ps_flags & ~LSI4_POST_SCALE_FLAG_POW2) == 0u);
}

#ifdef LSI4_GPU_VULKAN_SPLITK_EPILOGUE_COMMON_GLSL
// Canonical single-step StickyAccI64 epilogue for fast BF16/FP16 GEMM (`Core Rule 2` & `Core Rule 14`,
// `0` float ops, `0` u128):
//   - Fast zero-overhead path when `!row_has_csr && !has_bias && !has_acc && is_unit_post_scale_swiz`:
//     casts `acc_f32_bits` directly to `out_dt` via single-step integer RNE.
//   - Exact StickyAccI64 path when `row_has_csr || has_bias || has_acc || !unit_ps`:
//     merges `acc_f32_bits` + pre-accumulated `(csr_acc, csr_nonfin_bits, csr_all_neg_zero)`,
//     applies `(ps_sig32, ps_exp_flags)`, `bias_bits`, and `ACCUMULATE` `prev_bits` in 62-bit
//     `StickyAccI64`, and executes ONE final IEEE-754 RNE output cast.
uint finalize_fast_gemm_sticky_i64_epilogue_int(
    uint acc_f32_bits,
    bool row_has_csr,
    StickyAccI64 csr_acc,
    uint csr_nonfin_bits,
    uint csr_all_neg_zero,
    uint ps_sig32,
    uint ps_exp_flags,
    bool has_bias,
    uint bias_bits,
    bool has_acc,
    uint prev_bits,
    uint out_dt
) {
    bool unit_ps = is_unit_post_scale_swiz(ps_sig32, ps_exp_flags);
    if (!row_has_csr && !has_bias && !has_acc && unit_ps) {
        if (out_dt == LSI4_GPU_DTYPE_F32) return acc_f32_bits;
        return (out_dt == LSI4_GPU_DTYPE_F16)
            ? f32_bits_to_f16_rne_int(acc_f32_bits)
            : f32_bits_to_bf16_rne_int(acc_f32_bits);
    }

    uint val_mag = acc_f32_bits & 0x7FFFFFFFu;
    uint sum_nonfin = (val_mag >= 0x7F800000u) ? acc_f32_bits : 0u;
    uint sum_neg_sign = acc_f32_bits >> 31u;
    StickyAccI64 acc = (sum_nonfin == 0u && val_mag != 0u)
        ? unpack_ieee_f32_bits_to_sticky_i64(acc_f32_bits)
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

    uint neg_scale = 0u;
    uint is_zero_scale = 0u;
    uint nonfin_scale = 0u;
    StickyAccI64 scaled_sum = sticky_acc_i64_zero();
    if (unit_ps) {
        if (sum_nonfin == 0u && sum_was_zero == 0u) {
            scaled_sum = acc;
        }
    } else {
        Lsi4U64 comb_sig56;
        int comb_exp;
        combine_post_sig32_and_row_sc_int(
            ps_sig32, ps_exp_flags, false, 0x3F800000u,
            comb_sig56, comb_exp, neg_scale, is_zero_scale, nonfin_scale
        );
        if (sum_nonfin == 0u && sum_was_zero == 0u && nonfin_scale == 0u && is_zero_scale == 0u) {
            scaled_sum = apply_int_post_scale_sig56_sticky_i64(acc, comb_sig56, comb_exp, neg_scale);
        }
    }

    return finalize_sticky_i64_with_optional_addends_int(
        scaled_sum, sum_was_zero, sum_neg_sign, sum_nonfin,
        neg_scale, is_zero_scale, nonfin_scale,
        has_bias, bias_bits, has_acc, prev_bits, out_dt
    );
}
#endif

// ============================================================================
// 6. Canonical StickyAccI64 Post-Limb Tile-Scale + Companion `qzero` (`izp`) +
//    Companion-Scale Combiner (Core Rule 2 & Core Rule 14; 0 Intra-Step Float Rounding)
// ============================================================================

#ifdef LSI4_GPU_VULKAN_IEEE754_CHUNK_EPILOGUE_GLSL
// Reconstruct `(q_raw - izp) . x * comp_scale` in exact 62-bit `StickyAccI64` across all
// swizzled subformats `{1..15, 17, 20, 25}` and raw passthrough (matching
// `gpu_amd/rdna4/gemm/gemm_direct_int_mc.hpp:325-385` and `embed_gather.comp:1123-1155`):
//   1. Applies `!pair_sc` per-tile scale `w_sc_b` (`0x3F800000u` on `EXP8_16`/`NONE`) to `sub_acc`
//      (`pair_sc` `subfmt 4` `BF16_PAIR_16` already scaled `hi * sc_hi + lo * sc_lo`).
//   2. Merges `!pair_sc` per-tile `F32_AFFINE_16` zero-point `w_zp_b * sum_x16 * 2^unit_e`
//      when `apply_16col_terms` is true, completing exact `q_raw . x`.
//   3. Merges companion `-izp * sum_x16 * 2^unit_e` strictly at exponent `unit_e` (`0`
//      `exp_delta` / `tile_exp_adj` added, never gated behind `!pair_sc` or `w_sc_b != 0`).
//   4. Scales `(q_raw - izp) . x` by `comp_sc_b` (`0x3F800000u` when hoisted/deferred or unit).
StickyAccI64 apply_swizzled_tile_zp_and_comp_scale_i64(
    StickyAccI64 sub_acc,
    bool pair_sc,
    uint w_sc_b,
    uint w_zp_b,
    bool apply_16col_terms,
    int izp,
    int sum_x16,
    int unit_e,
    uint comp_sc_b
) {
    if (!pair_sc && !lsi4_i64_is_zero(sub_acc.acc) && w_sc_b != 0x3F800000u) {
        sub_acc = scale_sticky_f32_bits_compact_vk(sub_acc, w_sc_b);
    }
    if (apply_16col_terms && sum_x16 != 0) {
        if (!pair_sc && (w_zp_b & 0x7FFFFFFFu) != 0u) {
            StickyAccI64 aff_t = scale_sticky_f32_bits_compact_vk(
                sticky_acc_i64_from_i64(lsi4_i64_from_i32(sum_x16), unit_e),
                w_zp_b
            );
            sub_acc = sticky_acc_i64_merge(sub_acc, aff_t);
        }
        if (izp != 0) {
            Lsi4I64 zp_t = lsi4_i64_mul_i32_i32(-izp, sum_x16);
            sub_acc = sticky_acc_i64_merge(sub_acc, sticky_acc_i64_from_i64(zp_t, unit_e));
        }
    }
    if (!lsi4_i64_is_zero(sub_acc.acc) && comp_sc_b != 0x3F800000u) {
        sub_acc = scale_sticky_f32_bits_compact_vk(sub_acc, comp_sc_b);
    }
    return sub_acc;
}
#endif

// ============================================================================
// 7. Vulkan Extended `mc_plan_buf` Header Words (`0..19`) & `STATIC_FLAGS` Bits
//    (Stored in Vulkan-unused HIP pointer slots `0..21` of `mc_words[0..32]`,
//     preserving 100% of `LSI4_MC_WORD_*` 22..31 and `MC_BUCKET_*` ABI slots)
// ============================================================================

const uint LSI4_VK_MC_WORD_BLK_DIR_A_OFF  = 0u;
const uint LSI4_VK_MC_WORD_UNI_A_OFF      = 1u;
const uint LSI4_VK_MC_WORD_UNI_A_META     = 2u;
const uint LSI4_VK_MC_WORD_UNI_A_STRIDE   = 3u;
const uint LSI4_VK_MC_WORD_BLK_DIR_B_OFF  = 4u;
const uint LSI4_VK_MC_WORD_UNI_B_OFF      = 5u;
const uint LSI4_VK_MC_WORD_UNI_B_META     = 6u;
const uint LSI4_VK_MC_WORD_UNI_B_STRIDE   = 7u;
const uint LSI4_VK_MC_WORD_PLANE_B_BASE   = 8u;
const uint LSI4_VK_MC_WORD_PLANE_B_LEN    = 9u;
const uint LSI4_VK_MC_WORD_SIGN_SEED_LO   = 10u;
const uint LSI4_VK_MC_WORD_SIGN_SEED_HI   = 11u;
const uint LSI4_VK_MC_WORD_SIGN_MASK_OFF  = 12u;
const uint LSI4_VK_MC_WORD_H64_CSR_RO_OFF = 14u;
const uint LSI4_VK_MC_WORD_H64_CSR_CK_OFF = 15u;
const uint LSI4_VK_MC_WORD_H64_CSR_CV_OFF = 16u;

const uint LSI4_VK_MC_FLAG_HAS_BLK64_A    = (1u << 16u);
const uint LSI4_VK_MC_FLAG_HAS_PLANE_B    = (1u << 17u);
const uint LSI4_VK_MC_FLAG_HAS_SIGN_MASK  = (1u << 18u);
const uint LSI4_VK_MC_FLAG_ANY_H64        = (1u << 19u);
const uint LSI4_VK_MC_FLAG_PLANE_B_SPLIT  = (1u << 20u);
const uint LSI4_VK_MC_FLAG_GIDX_HAS_PERM_K = (1u << 21u);

const uint LSI4_VK_MOE_CALL_HAS_H64       = (1u << 4u);

// ============================================================================
// 8. Canonical Pure-Integer 8-Octave (`subfmt 21..25`) & Exp-Delta (`subfmt 16, 18, 19`)
//    Swizzled Element Unpackers (Core Rule 2; Shared by Embed, GEMV, GEMM & MoE)
// ============================================================================

#define LSI4_SWIZ_READ_BYTE_FROM_U32(READ_U32_FN, byte_off) \
    (((READ_U32_FN((byte_off) >> 2u)) >> (((byte_off) & 3u) << 3u)) & 0xFFu)

// Reconstruct exact native IEEE bit pattern `raw_bits_out` (16-bit BF16/FP16 on subfmt 21/22/23,
// 32-bit FP32 on subfmt 24, 8-bit FP8 E4M3 on subfmt 25), `is_zero_out`, and `neg_zero_out`
// (`Rdna4SubformatsAndFunnel.lean:202-209, 533`, `Rdna4PackedFloatUnpack.lean:887, 1379`).
#define LSI4_UNPACK_OCTAVE8_SWIZ_RAW_BITS( \
    READ_U32_FN, subfmt, weight_slice_off, aux_off, e_top_exp8, r16, j64, \
    raw_bits_out, is_zero_out, neg_zero_out \
) \
    do { \
        uint _os_sub = (subfmt); \
        uint _os_et = (e_top_exp8); \
        uint _os_va = (weight_slice_off); \
        uint _os_aux = (aux_off); \
        uint _os_j = (j64); \
        uint _os_g = _os_j >> 4u; \
        uint _os_gp = _os_g >> 1u; \
        uint _os_sg = _os_g & 1u; \
        uint _os_tl = (((_os_j >> 3u) & 1u) << 4u) | ((r16) & 15u); \
        uint _os_jb = _os_j & 7u; \
        uint _os_bo = _os_g * 256u + _os_tl * 8u + _os_jb; \
        uint _os_p = (_os_sub == 24u) ? 23u : ((_os_sub == 23u) ? 10u : ((_os_sub == 25u) ? 3u : 7u)); \
        uint _os_e = (_os_sub == 23u) ? 5u : ((_os_sub == 25u) ? 4u : 8u); \
        uint _os_sgn = 0u; \
        uint _os_man = 0u; \
        uint _os_de = 0u; \
        bool _os_z = (_os_et == 0u); \
        if (_os_sub == 25u) { \
            uint _nw = READ_U32_FN((_os_va + _os_gp * 256u + _os_tl * 8u + _os_sg * 4u) >> 2u); \
            uint _cw = READ_U32_FN((_os_va + 512u + _os_tl * 8u + _os_gp * 4u) >> 2u); \
            uint _hw = READ_U32_FN((_os_aux + _os_tl * 4u) >> 2u); \
            uint _sm4 = (_nw >> (_os_jb * 4u)) & 0xFu; \
            _os_sgn = (_sm4 >> 3u) & 1u; \
            _os_man = _sm4 & 0x7u; \
            _os_de = (((_hw >> (_os_g * 8u + _os_jb)) & 1u) << 2u) | ((_cw >> (_os_sg * 16u + _os_jb * 2u)) & 0x3u); \
            _os_z = _os_z || (_os_sgn == 0u && _os_man == 0u && _os_de == 7u); \
        } else if (_os_sub == 26u) { \
            uint _nw_sh = READ_U32_FN((_os_va + _os_gp * 256u + _os_tl * 8u + _os_sg * 4u) >> 2u); \
            uint _nw_hi = READ_U32_FN((_os_va + 512u + _os_gp * 256u + _os_tl * 8u + _os_sg * 4u) >> 2u); \
            uint _nw_lo = READ_U32_FN((_os_aux + _os_gp * 256u + _os_tl * 8u + _os_sg * 4u) >> 2u); \
            uint _sh = (_nw_sh >> (_os_jb * 4u)) & 0xFu; \
            uint _sm_hi4 = (_nw_hi >> (_os_jb * 4u)) & 0xFu; \
            uint _m_lo4 = (_nw_lo >> (_os_jb * 4u)) & 0xFu; \
            _os_sgn = (_sm_hi4 >> 3u) & 1u; \
            _os_man = ((_sm_hi4 & 7u) << 4u) | _m_lo4; \
            _os_de = _sh - 1u; \
            _os_z = _os_z || (_sh == 0u); \
        } else if (_os_sub == 27u) { \
            uint _nw_sde = READ_U32_FN((_os_va + _os_gp * 256u + _os_tl * 8u + _os_sg * 4u) >> 2u); \
            uint _cw_mh = READ_U32_FN((_os_va + 512u + _os_tl * 8u + _os_gp * 4u) >> 2u); \
            uint _nw_lo = READ_U32_FN((_os_aux + _os_gp * 256u + _os_tl * 8u + _os_sg * 4u) >> 2u); \
            uint _b4w = READ_U32_FN((_os_aux + 512u + _os_tl * 4u) >> 2u); \
            uint _sde4 = (_nw_sde >> (_os_jb * 4u)) & 0xFu; \
            uint _m_hi2 = (_cw_mh >> (_os_sg * 16u + _os_jb * 2u)) & 0x3u; \
            uint _m_lo4 = (_nw_lo >> (_os_jb * 4u)) & 0xFu; \
            uint _m_b4 = (_b4w >> (_os_g * 8u + _os_jb)) & 1u; \
            _os_sgn = (_sde4 >> 3u) & 1u; \
            _os_de = _sde4 & 0x7u; \
            _os_man = (_m_hi2 << 5u) | (_m_b4 << 4u) | _m_lo4; \
            _os_z = _os_z || (_os_sgn == 0u && _os_man == 0u && _os_de == 7u); \
        } else if (_os_sub == 28u || _os_sub == 29u) { \
            uint _c8 = LSI4_SWIZ_READ_BYTE_FROM_U32(READ_U32_FN, _os_va + _os_bo); \
            uint _bit = _os_g * 8u + _os_jb; \
            uint _sw = READ_U32_FN((_os_aux + _os_tl * ((_os_sub == 28u) ? 8u : 4u)) >> 2u); \
            _os_sgn = (_sw >> _bit) & 1u; \
            uint _q_abs; \
            int _exp_bias; \
            if (_os_sub == 29u) { \
                uint _top2 = _c8 >> 6u; \
                uint _sh = (_top2 >= 2u) ? (_top2 - 1u) : 0u; \
                _q_abs = (_c8 == 1u) ? 512u : ((_c8 - (_sh << 6u)) << _sh); \
                _exp_bias = 135; \
            } else { \
                uint _hw = READ_U32_FN((_os_aux + _os_tl * 8u + 4u) >> 2u); \
                uint _c9 = _c8 | (((_hw >> _bit) & 1u) << 8u); \
                uint _top2 = _c9 >> 7u; \
                uint _sh = (_top2 >= 2u) ? (_top2 - 1u) : 0u; \
                _q_abs = (_c9 - (_sh << 7u)) << _sh; \
                _exp_bias = 136; \
            } \
            if (_os_et == 0u || _q_abs == 0u) { \
                (is_zero_out) = true; \
                (raw_bits_out) = 0u; \
                (neg_zero_out) = 0u; \
            } else { \
                int _msb = findMSB(_q_abs); \
                int _ebf = int(_os_et) - (_exp_bias - 127) + _msb; \
                uint _m7 = (_ebf >= 1) \
                    ? ((_msb >= 7) ? ((_q_abs >> uint(_msb - 7)) & 0x7Fu) : ((_q_abs << uint(7 - _msb)) & 0x7Fu)) \
                    : ((_q_abs << uint(max(int(_os_et) - (_exp_bias - 133), 0))) & 0x7Fu); \
                uint _e_bits = (_ebf >= 1) ? ((uint(_ebf) & 0xFFu) << 7u) : 0u; \
                (is_zero_out) = false; \
                (raw_bits_out) = (_os_sgn << 15u) | _e_bits | _m7; \
                (neg_zero_out) = 0u; \
            } \
        } else { \
            uint _sm_hi = LSI4_SWIZ_READ_BYTE_FROM_U32(READ_U32_FN, _os_va + _os_bo); \
            _os_sgn = (_sm_hi >> 7u) & 1u; \
            if (_os_sub == 21u) { \
                uint _nw = READ_U32_FN((_os_va + 1024u + _os_gp * 256u + _os_tl * 8u + _os_sg * 4u) >> 2u); \
                uint _sh = (_nw >> (_os_jb * 4u)) & 0xFu; \
                _os_man = _sm_hi & 0x7Fu; \
                _os_de = _sh - 1u; \
                _os_z = _os_z || (_sh == 0u); \
            } else if (_os_sub == 23u) { \
                uint _nw = READ_U32_FN((_os_va + 1024u + _os_gp * 256u + _os_tl * 8u + _os_sg * 4u) >> 2u); \
                uint _cw = READ_U32_FN((_os_va + 1536u + _os_tl * 8u + _os_gp * 4u) >> 2u); \
                uint _nib4 = (_nw >> (_os_jb * 4u)) & 0xFu; \
                _os_man = ((_sm_hi & 0x7Fu) << 3u) | (_nib4 & 0x7u); \
                _os_de = (((_cw >> (_os_sg * 16u + _os_jb * 2u)) & 0x3u) << 1u) | ((_nib4 >> 3u) & 1u); \
                _os_z = _os_z || (_os_sgn == 0u && _os_man == 0u && _os_de == 7u); \
            } else { \
                uint _cw = READ_U32_FN((_os_va + ((_os_sub == 24u) ? 3072u : 1024u) + _os_tl * 8u + _os_gp * 4u) >> 2u); \
                uint _hw = READ_U32_FN((_os_aux + _os_tl * 4u) >> 2u); \
                _os_de = (((_hw >> (_os_g * 8u + _os_jb)) & 1u) << 2u) | ((_cw >> (_os_sg * 16u + _os_jb * 2u)) & 0x3u); \
                if (_os_sub == 24u) { \
                    uint _mid = LSI4_SWIZ_READ_BYTE_FROM_U32(READ_U32_FN, _os_va + 1024u + _os_bo); \
                    uint _lo = LSI4_SWIZ_READ_BYTE_FROM_U32(READ_U32_FN, _os_va + 2048u + _os_bo); \
                    _os_man = ((_sm_hi & 0x7Fu) << 16u) | (_mid << 8u) | _lo; \
                } else { \
                    _os_man = _sm_hi & 0x7Fu; \
                } \
                _os_z = _os_z || (_os_sgn == 0u && _os_man == 0u && _os_de == 7u); \
            } \
        } \
        if (_os_sub != 28u && _os_sub != 29u) { \
            (is_zero_out) = _os_z; \
            if (_os_z) { \
                (raw_bits_out) = 0u; \
                (neg_zero_out) = (_os_sub == 21u || _os_sub == 26u) ? _os_sgn : 0u; \
            } else { \
                (raw_bits_out) = (_os_sgn << (_os_p + _os_e)) \
                    | (((_os_et - _os_de) & ((1u << _os_e) - 1u)) << _os_p) \
                    | _os_man; \
                (neg_zero_out) = 0u; \
            } \
        } \
    } while (false)

#define LSI4_UNPACK_EXPDELTA_SWIZ_F32_BITS( \
    READ_U32_FN, subfmt, weight_slice_count, scale_fmt, weight_slice_off, aux_off, e_top_exp8, sc_hi_b, \
    r16, j64, fb_out, is_zero_out \
) \
    do { \
        uint _ed_sub = (subfmt); \
        uint _ed_vas = (weight_slice_count); \
        uint _ed_scf = (scale_fmt); \
        uint _ed_et8 = (e_top_exp8); \
        uint _ed_scb = (sc_hi_b); \
        uint _ed_va = (weight_slice_off); \
        uint _ed_aux = (aux_off); \
        uint _ed_j = (j64); \
        uint _ed_g = _ed_j >> 4u; \
        uint _ed_gp = _ed_g >> 1u; \
        uint _ed_sg = _ed_g & 1u; \
        uint _ed_tl = (((_ed_j >> 3u) & 1u) << 4u) | ((r16) & 15u); \
        uint _ed_jb = _ed_j & 7u; \
        uint _ed_bo = _ed_g * 256u + _ed_tl * 8u + _ed_jb; \
        bool _is14 = (_ed_sub == 18u || _ed_vas == 14u); \
        bool _is7 = (_ed_sub == 19u || _ed_vas == 7u); \
        uint _nw = READ_U32_FN((_ed_va + (_is14 ? 3072u : 1024u) + _ed_gp * 256u + _ed_tl * 8u + _ed_sg * 4u) >> 2u); \
        uint _b0v = LSI4_SWIZ_READ_BYTE_FROM_U32(READ_U32_FN, _ed_va + _ed_bo); \
        uint _b1v = _is14 ? LSI4_SWIZ_READ_BYTE_FROM_U32(READ_U32_FN, _ed_va + 1024u + _ed_bo) : 0u; \
        uint _b2v = _is14 ? LSI4_SWIZ_READ_BYTE_FROM_U32(READ_U32_FN, _ed_va + 2048u + _ed_bo) : 0u; \
        uint _cw = _is7 ? READ_U32_FN((_ed_va + 1536u + _ed_tl * 8u + _ed_gp * 4u) >> 2u) : 0u; \
        uint _sw = _is7 ? READ_U32_FN((_ed_aux + _ed_tl * 4u) >> 2u) : 0u; \
        uint _nib = (_nw >> (_ed_jb * 4u)) & 0xFu; \
        uint _c14 = _b0v | (_nib << 8u) | (((_cw >> (_ed_sg * 16u + _ed_jb * 2u)) & 0x3u) << 12u); \
        uint _c28 = _b0v | (_b1v << 8u) | (_b2v << 16u) | (_nib << 24u); \
        uint _edp1 = _is14 ? ((_c28 >> 23u) & 0xFu) : (_is7 ? ((_c14 >> 10u) & 0xFu) : ((_c14 >> 7u) & 0xFu)); \
        if (_edp1 == 0u) { \
            (fb_out) = 0u; \
            (is_zero_out) = true; \
        } else { \
            (is_zero_out) = false; \
            uint _et = (_ed_scf == 5u) \
                ? ((_is7 && _ed_et8 > 112u) ? (_ed_et8 - 112u) : _ed_et8) \
                : (_is14 ? ((_ed_scb >> 23u) + 37u) : (_is7 ? ((_ed_scb >> 23u) - 91u) : ((_ed_scb >> 23u) + 21u))); \
            uint _eu = _et + 1u - _edp1; \
            uint _sgn = _is14 ? ((_c28 >> 27u) & 1u) : (_is7 ? ((_sw >> (_ed_g * 8u + _ed_jb)) & 1u) : ((_c14 >> 11u) & 1u)); \
            uint _m10 = _c14 & 0x3FFu; \
            (fb_out) = _is14 ? ((_sgn << 31u) | ((_eu & 0xFFu) << 23u) | (_c28 & 0x7FFFFFu)) \
                : (_is7 ? f16_to_f32_bits_int((_sgn << 15u) | ((_edp1 <= 12u) ? ((_eu << 10u) | _m10) : _m10)) \
                        : (((_sgn << 15u) | (_eu << 7u) | (_c14 & 0x7Fu)) << 16u)); \
        } \
    } while (false)

// ============================================================================
// 9. Canonical 112-Word Stage-1 `H_64` Activation Tile (`b_out_h64`) Metadata &
//    `H_64` CSR Accumulator Helpers (0 Float Ops, 0 u128 Symbols)
// ============================================================================

// Decode 16-column subblock `g` (`0..3`) metadata from a Stage-1 112-word `ActTile` record
// (`activation_integer_slicer.comp`), normalizing `sum16` across all 3 precision tiers
// (`W8A8_I32_I64`, `BFP16_STICKY_I64`, `BFP24_STICKY_I128`) so `sum16_scaled * 2^(b2_exp - 16)
// == sum16_raw * 2^exp_x_blk` identically to natural inline activation staging.
void decode_h64_act_tile_subblock_meta(
    uint flags_word,
    uint mx_word,
    int sum16_raw,
    uint g,
    out int b2_exp_out,
    out int sum16_scaled_out,
    out uint xfl_out
) {
    if (flags_word == 0u && mx_word == 0u) {
        b2_exp_out = 0;
        sum16_scaled_out = 0;
        xfl_out = 1u;
        return;
    }
    uint flags_lo = flags_word & 0xFFFFu;
    int exp_x_blk = unpack_i16_from_hi16(flags_word);
    uint is_single_i8 = (flags_lo >> 3u) & 1u;
    uint prec_tier = (flags_lo >> 4u) & 3u;
    uint align_sh = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 0u
                  : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 16u : 8u);
    b2_exp_out = exp_x_blk + int(16u - align_sh);
    sum16_scaled_out = shl_i32_safe(sum16_raw, align_sh);
    uint has_b1 = (is_single_i8 == 0u) ? 2u : 0u;
    uint has_b0 = (((flags_lo >> (8u + g)) & 1u) != 0u) ? 4u : 0u;
    xfl_out = has_b1 | has_b0;
}


#endif // LSI4_GPU_VULKAN_SWIZZLED_TILE_UNPACK_GLSL
