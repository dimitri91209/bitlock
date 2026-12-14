// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_INTEGER_FLOAT_BIJECTIONS_HPP
#define LSI4_GPU_AMD_INTEGER_FLOAT_BIJECTIONS_HPP

// gpu_amd/include/integer_float_bijections.hpp — Shared Pure-Integer IEEE-754 / Micro-Format
// Bit Bijections, NVFP4 1-Instruction Pair-Splitters, FP8/UE4M3 Integer Lifters, Dtype-Sized
// Barrel-Shift Activation Slicers, and Block-64 Decoders for RDNA 4 (Wave32) & CDNA 3/4 (Wave64).
//
// What this module computes:
//   Defines once for both AMD RDNA 4 (gfx1201, gfx1200) and Instinct CDNA 3/4 (gfx942, gfx950)
//   using 100% pure integer bitfield manipulation (zero floating-point instructions):
//     1. Exact 4-bit and 8-bit two's-complement sign extension and carry-rippled byte coalescing.
//     2. Count-leading-zeros octave bijections recovering exact BF16 and FP32 IEEE-754 bit patterns.
//     3. Branchless v_perm_b32 decoders and 1-instruction v_swmmac_i32_16x16x64_iu4 pair-splitters
//        for 4-bit E2M1 (NVFP4) and 4-bit NormalFloat.
//     4. Pure-integer decoders, integer significand/exponent lifters, NaN/Inf/subnormal/-0.0
//        sanitizers, and Round-to-Nearest-Even encoders for BF16, FP16, FP32, FP8 (E4M3, E5M2),
//        UE4M3, and E8M0 (zero 16-bit sub-register True16 instructions, zero v_rcp_f32).
//     5. Dtype-matched single-barrel-shift integer activation slicing helpers (1-limb INT8 for
//        W8A8, 2-limb BFP16 for BF16/FP16/W4A16/GPTQ, 3-limb BFP24 exclusively for FP32), plus
//        backward-compatible pure-integer element/scale/block-64 decoders.
//
// Why its math is exact:
//   All IEEE-754 and micro-scaled values are decomposed directly into integer (sign, normalized
//   significand, unbiased base-2 exponent, nonfinite flag) tuples via count-leading-zeros and
//   shift-mask operations, multiplied in 48/64-bit unsigned integers, summed in 62-bit sticky-LSB
//   accumulators, and rounded once via exact integer ties-to-even masks.
//
// Used by:
//   - gpu_amd/include/{walsh_hadamard_integer, inline_outlier_strip, exact_funnel_bounds,
//     splitk_epilogue_common}.hpp
//   - All stage headers in gpu_amd/rdna4/ and gpu_amd/cdna/
//
// Calls:
//   - Primitives in gpu_amd/include/common_types.hpp.

#include "common_types.hpp"
#if !defined(__gfx1200__) && !defined(__gfx1201__)
#include "sticky_int32_accumulator.hpp"
#include "sticky_int64_accumulator.hpp"
#include "sticky_int128_accumulator.hpp"

static __attribute__((always_inline)) StickyAccI64 sticky_superacc_i128_to_sticky_i64(
    StickySuperAccI128 s
) {
    i64 acc = 0LL;
    i32 exp2 = 0;
    sticky_superacc_i128_compact_to_i64_raw(s, acc, exp2);
    return StickyAccI64{acc, exp2};
}

static __attribute__((always_inline)) StickyAccI64 apply_int_post_scale_sig56_u128_to_i64(
    StickySuperAccI128 s,
    u64 comb_sig56,
    i32 comb_exp,
    u32 neg_scale
) {
    return sticky_superacc_i128_to_sticky_i64(
        apply_int_post_scale_sig56_u128(s, comb_sig56, comb_exp, neg_scale));
}
#endif

// ============================================================================
// 1. Sub-Byte Two's-Complement Sign Extension & Carry-Rippled Slice Coalescing
// ============================================================================

// Sign-extend a 4-bit two's-complement nibble in [0x0, 0xF] to a 32-bit signed integer in [-8, +7].
static __attribute__((always_inline)) i32 sign_extend_i4(u32 nib) {
    return (i32)(((nib & 0xFu) ^ 8u) - 8u);
}

// Sign-extend an 8-bit two's-complement byte in [0x00, 0xFF] to a 32-bit signed integer in [-128, +127].
static __attribute__((always_inline)) i32 sign_extend_i8(u32 byte_val) {
    return (i32)(((byte_val & 0xFFu) ^ 0x80u) - 0x80u);
}

// Extract one signed 8-bit limb in [-128, +127] from signed multi-nibble integer q_rem using
// O(1) carry-ripple propagation so sum_{q} c_q * 256^q == Q and (Q == 0 => c_q == 0 for every q).
static __attribute__((always_inline)) u32 carry_ripple_coalesce_byte(i32& q_rem) {
    u32 low_byte = (u32)q_rem & 0xFFu;
    i32 carry = (q_rem >> 7) & 1;
    q_rem = (q_rem >> 8) + carry;
    return low_byte;
}

// ============================================================================
// 2. Count-Leading-Zeros Octave Bijections & Shared Legacy Dequantizers
// ============================================================================

// Reconstruct the signed multi-slice integer Q for lane_in_block in [0, 15] from a 3-mode
// 2-of-4 sparse INT4 pass with n_slices 4-bit slices (zero signed left-shift UB).
static __attribute__((always_inline)) i32 decode_baost4_lane_q(
    u32 modes_sels,
    const u32* slice_words,
    u32 n_slices,
    u32 lane_in_block
) {
    u32 q = lane_in_block >> 2u;
    u32 l = lane_in_block & 3u;

    u32 m0 = modes_sels & 3u;
    u32 m1 = (modes_sels >> 2u) & 3u;
    u32 m2 = (modes_sels >> 4u) & 3u;
    u32 nib_off = ((q >= 1u) ? (2u * m0) : 0u)
                + ((q >= 2u) ? (2u * m1) : 0u)
                + ((q >= 3u) ? (2u * m2) : 0u);

    u32 mq = (modes_sels >> (2u * q)) & 3u;
    if (mq == 0u) {
        return 0;
    }

    u32 sub_nib = 0u;
    if (mq == 1u) {
        u32 sel = (modes_sels >> (8u + 4u * q)) & 0xFu;
        u32 s0 = sel & 3u;
        u32 s1 = (sel >> 2u) & 3u;
        if (l == s0) {
            sub_nib = nib_off;
        } else if (l == s1) {
            sub_nib = nib_off + 1u;
        } else {
            return 0;
        }
    } else {
        sub_nib = nib_off + l;
    }

    u32 word_idx = sub_nib >> 3u;
    u32 shift = (sub_nib & 7u) << 2u;

    u32 top_r = n_slices - 1u;
    u32 top_nib = (slice_words[top_r * 2u + word_idx] >> shift) & 0xFu;
    i32 q_val = sign_extend_i4(top_nib);

    for (u32 step = 1u; step < n_slices; ++step) {
        u32 r = top_r - step;
        u32 u_nib = (slice_words[r * 2u + word_idx] >> shift) & 0xFu;
        q_val = shl_i32_safe(q_val, 4u) + (i32)u_nib;
    }
    return q_val;
}

// Recover exact 16-bit BF16 bits positioned in [31:16] of a 32-bit word from shared block
// exponent e_max and octave-encoded integer q_val via hardware count-leading-zeros.
static __attribute__((always_inline)) u32 clz_recover_bf16_hi16(u32 e_max, i32 q_val) {
    if (q_val == 0) {
        return 0u;
    }
    u32 sign = (q_val < 0) ? 1u : 0u;
    u32 abs_q = (q_val < 0) ? (0u - (u32)q_val) : (u32)q_val;
    u32 clz = (u32)__builtin_clz(abs_q);
    u32 k = (31u - clz) - 7u;
    u32 e = e_max - (3u - k);
    u32 m = (abs_q >> k) - 128u;
    return (sign << 31u) | (e << 23u) | (m << 16u);
}

// Recover exact 32-bit IEEE-754 FP32 bits from shared block exponent e_max and 7-nibble
// octave-encoded integer q_val via hardware count-leading-zeros.
static __attribute__((always_inline)) u32 clz_recover_f32_bits(u32 e_max, i32 q_val) {
    if (q_val == 0) {
        return 0u;
    }
    u32 sign = (q_val < 0) ? 1u : 0u;
    u32 abs_q = (q_val < 0) ? (0u - (u32)q_val) : (u32)q_val;
    u32 clz = (u32)__builtin_clz(abs_q);
    u32 k = (31u - clz) - 23u;
    u32 e = e_max - (3u - k);
    u32 m = (abs_q >> k) - (1u << 23u);
    return (sign << 31u) | (e << 23u) | m;
}

template <u32 WG_SIZE>
static __attribute__((always_inline)) void clz_dequant_bf16_common(
    const u32* __restrict__ block_pass_offsets,
    const u32* __restrict__ pass_headers,
    const u32* __restrict__ pass_slices,
    const u32* __restrict__ block_esc_offsets,
    const u32* __restrict__ esc_entries,
    u32* __restrict__ out_bf16_pairs,
    u32 num_pairs
) {
    u32 gid = __builtin_amdgcn_workgroup_id_x() * WG_SIZE + __builtin_amdgcn_workitem_id_x();
    if (gid >= num_pairs) {
        return;
    }

    u32 blk = gid >> 3u;
    u32 lane_even = (gid & 7u) << 1u;
    u32 lane_odd = lane_even + 1u;

    u32 lo_hi16 = 0u;
    u32 hi_hi16 = 0u;

    u32 p_begin = block_pass_offsets[blk];
    u32 p_end = block_pass_offsets[blk + 1u];
    for (u32 p = p_begin; p < p_end; ++p) {
        u32 e_max = pass_headers[p * 2u + 0u];
        u32 modes_sels = pass_headers[p * 2u + 1u];
        const u32* sw = pass_slices + p * 6u;

        i32 q_even = decode_baost4_lane_q(modes_sels, sw, 3u, lane_even);
        i32 q_odd = decode_baost4_lane_q(modes_sels, sw, 3u, lane_odd);

        lo_hi16 |= clz_recover_bf16_hi16(e_max, q_even);
        hi_hi16 |= clz_recover_bf16_hi16(e_max, q_odd);
    }

    u32 e_begin = block_esc_offsets[blk];
    u32 e_end = block_esc_offsets[blk + 1u];
    for (u32 e = e_begin; e < e_end; ++e) {
        u32 entry = esc_entries[e];
        u32 idx = entry & 0xFu;
        u32 raw_hi16 = entry & 0xFFFF0000u;
        if (idx == lane_even) {
            lo_hi16 = raw_hi16;
        }
        if (idx == lane_odd) {
            hi_hi16 = raw_hi16;
        }
    }

    out_bf16_pairs[gid] = __builtin_amdgcn_perm(hi_hi16, lo_hi16, 0x07060302u);
}

template <u32 WG_SIZE>
static __attribute__((always_inline)) void clz_dequant_f32_common(
    const u32* __restrict__ block_pass_offsets,
    const u32* __restrict__ pass_headers,
    const u32* __restrict__ pass_slices,
    const u32* __restrict__ block_esc_offsets,
    const u32* __restrict__ esc_indices,
    const u32* __restrict__ esc_raw_bits,
    u32* __restrict__ out_f32_bits,
    u32 num_elems
) {
    u32 gid = __builtin_amdgcn_workgroup_id_x() * WG_SIZE + __builtin_amdgcn_workitem_id_x();
    if (gid >= num_elems) {
        return;
    }

    u32 blk = gid >> 4u;
    u32 lane_in_blk = gid & 15u;
    u32 bits = 0u;

    u32 p_begin = block_pass_offsets[blk];
    u32 p_end = block_pass_offsets[blk + 1u];
    for (u32 p = p_begin; p < p_end; ++p) {
        u32 e_max = pass_headers[p * 2u + 0u];
        u32 modes_sels = pass_headers[p * 2u + 1u];
        const u32* sw = pass_slices + p * 14u;
        i32 q_val = decode_baost4_lane_q(modes_sels, sw, 7u, lane_in_blk);
        bits |= clz_recover_f32_bits(e_max, q_val);
    }

    u32 e_begin = block_esc_offsets[blk];
    u32 e_end = block_esc_offsets[blk + 1u];
    for (u32 e = e_begin; e < e_end; ++e) {
        if ((esc_indices[e] & 0xFu) == lane_in_blk) {
            bits = esc_raw_bits[e];
        }
    }

    out_f32_bits[gid] = bits;
}

// ============================================================================
// 3. Branchless v_perm_b32 NVFP4 (E2M1) Pair-Splitters, 1-Inst SWMMAC & NF4 LUTs
// ============================================================================

// Decode one 4-bit E2M1 nibble in [0x0, 0xF] into exact signed integer 2 * E2M1 in [-12, +12].
static __attribute__((always_inline)) i32 decode_e2m1_twice_i32(u32 nib) {
    i32 mag2 = (i32)((w64_vgpr_const(0xC8643210u) >> ((nib & 7u) << 2u)) & 0xFu);
    i32 smask = -(i32)((nib >> 3u) & 1u);
    return (mag2 ^ smask) - smask;
}

// Branchless zero-loop v_perm_b32 unpacker splitting 8 packed E2M1 nibbles in packed8 into two
// packed signed INT4 words (qa_u32, qb_u32) with qa + qb == 2 * E2M1 (qa in [-6, +6], qb in
// {-6, -2, 0, +2, +6}, matching engine/src/common/float_formats.rs::unpack_nvfp4_u32_to_dual_i4).
static __attribute__((always_inline)) void unpack_nvfp4_u32_to_dual_i4(
    u32 packed8,
    u32& qa_u32,
    u32& qb_u32
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    u32 ev_mag = packed8 & 0x07070707u;
    u32 ev_pos = __builtin_amdgcn_perm(0x66260604u, 0x03020100u, ev_mag);
    u32 ev_neg = __builtin_amdgcn_perm(0xAAEA0A0Cu, 0x0D0E0F00u, ev_mag);
    u32 ev_sel = ((packed8 >> 3u) & 0x01010101u) * 4u + 0x03020100u;
    u32 ev_ab  = __builtin_amdgcn_perm(ev_neg, ev_pos, ev_sel);

    u32 od = packed8 >> 4u;
    u32 od_mag = od & 0x07070707u;
    u32 od_pos = __builtin_amdgcn_perm(0x66260604u, 0x03020100u, od_mag);
    u32 od_neg = __builtin_amdgcn_perm(0xAAEA0A0Cu, 0x0D0E0F00u, od_mag);
    u32 od_sel = ((od >> 3u) & 0x01010101u) * 4u + 0x03020100u;
    u32 od_ab  = __builtin_amdgcn_perm(od_neg, od_pos, od_sel);

    qa_u32 = (ev_ab & 0x0F0F0F0Fu) | ((od_ab & 0x0F0F0F0Fu) << 4u);
    qb_u32 = ((ev_ab >> 4u) & 0x0F0F0F0Fu) | (od_ab & 0xF0F0F0F0u);
#else
    u32 qa_out = 0u;
    u32 qb_out = 0u;
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 nib = (packed8 >> (4u * j)) & 0xFu;
        u32 mag = nib & 7u;
        u32 qa_pos = (0x66643210u >> (4u * mag)) & 0xFu;
        u32 qb_pos = (0x62000000u >> (4u * mag)) & 0xFu;
        if ((nib & 8u) != 0u) {
            qa_pos = ((u32)(0 - (i32)qa_pos)) & 0xFu;
            qb_pos = ((u32)(0 - (i32)qb_pos)) & 0xFu;
        }
        qa_out |= (qa_pos << (4u * j));
        qb_out |= (qb_pos << (4u * j));
    }
    qa_u32 = qa_out;
    qb_u32 = qb_out;
#endif
}

// Convert 4 E2M1 nibbles in the low nibble of each byte of n4 into 4 interleaved signed INT4
// pair-split bytes ((b1_i << 4) | (b0_i & 0xF)) where b0_i, b1_i in [-6, +6] and b0_i + b1_i ==
// 2 * E2M1(nib_i) identically (matching float_formats.rs::e2m1_pair_split in 3 v_perm_b32 ops).
static __attribute__((always_inline)) u32 unpack_nvfp4_n4_to_pair_split_bytes(u32 n4) {
    u32 mag4 = n4 & 0x07070707u;
    u32 pos4 = __builtin_amdgcn_perm(0x66443322u, 0x12110100u, mag4);
    u32 neg4 = __builtin_amdgcn_perm(0xAACCDDEEu, 0xFEFF0F00u, mag4);
    u32 sgn_sel = ((n4 >> 3u) & 0x01010101u) * 4u + 0x03020100u;
    return __builtin_amdgcn_perm(neg4, pos4, sgn_sel);
}

// Split 8 contiguous E2M1 nibbles in packed8 into two 32-bit words (pair_lo_u32, pair_hi_u32) of
// interleaved (b0, b1) INT4 nibble pairs in chronological nibble order for 1-instruction SWMMAC.
static __attribute__((always_inline)) void unpack_nvfp4_u32_to_swmmac_pair_split(
    u32 packed8,
    u32& pair_lo_u32,
    u32& pair_hi_u32
) {
    u32 ev_bytes = unpack_nvfp4_n4_to_pair_split_bytes(packed8 & 0x0F0F0F0Fu);
    u32 od_bytes = unpack_nvfp4_n4_to_pair_split_bytes((packed8 >> 4u) & 0x0F0F0F0Fu);
    pair_lo_u32 = __builtin_amdgcn_perm(od_bytes, ev_bytes, 0x05010400u);
    pair_hi_u32 = __builtin_amdgcn_perm(od_bytes, ev_bytes, 0x07030602u);
}

// Duplicate 8 packed 4-bit nibbles x8 into two 32-bit words where each input nibble a_j occupies
// both halves of byte j ((a_j << 4) | a_j) so v_swmmac_i32_16x16x64_iu4 with dense selector
// 0x44444444u evaluates a_j * b0_j + a_j * b1_j == a_j * (2 * E2M1) in 1 instruction.
static __attribute__((always_inline)) void dup_i4x8_to_swmmac_pair_u32x2(
    u32 x8,
    u32& dup_lo_u32,
    u32& dup_hi_u32
) {
    u32 ev = x8 & 0x0F0F0F0Fu;
    u32 ev_dup = ev | (ev << 4u);
    u32 od = (x8 >> 4u) & 0x0F0F0F0Fu;
    u32 od_dup = od | (od << 4u);
    dup_lo_u32 = __builtin_amdgcn_perm(od_dup, ev_dup, 0x05010400u);
    dup_hi_u32 = __builtin_amdgcn_perm(od_dup, ev_dup, 0x07030602u);
}

#if defined(__gfx1200__) || defined(__gfx1201__)
// Execute a 1-instruction RDNA 4 v_swmmac_i32_16x16x64_iu4 NVFP4 pair-split dot product where
// va_dup holds duplicated 4-bit nibbles ((a << 4) | a) and vb_pair_split holds interleaved
// signed INT4 pair-split nibbles (b0 + b1 == 2 * E2M1) in positions (0, 1) of each 4-nibble quad.
static __attribute__((always_inline)) i32x8 swmmac_nvfp4_pair_split_1inst_iu4(
    u32 sign_a,
    i32x2 va_dup,
    i32x4 vb_pair_split,
    i32x8 vc_acc
) {
    return (sign_a != 0u)
        ? __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_dup, 1, vb_pair_split, vc_acc, (i32)0x44444444u, 0)
        : __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_dup, 1, vb_pair_split, vc_acc, (i32)0x44444444u, 0);
}
#endif

// Convert 4 E2M1 nibbles placed in the low nibble of each byte of n4 into 4 packed signed 8-bit
// integers representing 2 * E2M1 in [-12, +12] using 3 hardware v_perm_b32 instructions.
static __attribute__((always_inline)) i32 unpack_nvfp4_n4_to_2e2m1_i8x4(u32 n4) {
    u32 mag4 = n4 & 0x07070707u;
    u32 pos4 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag4);
    u32 neg4 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag4);
    u32 sgn_sel = ((n4 >> 3u) & 0x01010101u) * 4u + 0x03020100u;
    return (i32)__builtin_amdgcn_perm(neg4, pos4, sgn_sel);
}

// ============================================================================
// 4. Pure-Integer IEEE-754 Arithmetic, FP8 / UE4M3 / E8M0 Lifters & Encoders
// ============================================================================

// Construct the exact IEEE-754 FP32 bit pattern for 2^exp2 across normals (-126..127),
// subnormals (-149..-127), underflow (< -149 -> 0), and overflow (> 127 -> +Inf) with 0 float ops.
static __attribute__((always_inline)) u32 pow2_exp_to_ieee_f32_bits_int(i32 exp2) {
    u32 norm = (exp2 >= -126 && exp2 <= 127) ? ((u32)(exp2 + 127) << 23u) : 0u;
    u32 sub_sh = (exp2 >= -149 && exp2 < -126) ? (u32)(exp2 + 149) : 0u;
    u32 sub = (exp2 >= -149 && exp2 < -126) ? (1u << sub_sh) : 0u;
    return (exp2 > 127) ? 0x7F800000u : ((exp2 >= -126) ? norm : sub);
}

// Convert a bounded signed integer x (|x| < 2^24) scaled by 2^exp2 (|exp2| <= 102) into exact
// IEEE-754 FP32 bits in 9 pure-arithmetic 32-bit VALU instructions (0 v_cmp, 0 SGPRs, 0 float ops).
static __attribute__((always_inline)) u32 small_i32_exp2_to_f32_bits_int(i32 x, i32 exp2) {
    u32 ux = opaque_u32_v((u32)x);
    u32 smask = (u32)((i32)ux >> 31);
    u32 sign = smask & w64_vgpr_const(0x80000000u);
    u32 mag = (ux ^ smask) - smask;
    u32 nz_mask = (u32)((i32)(0u - mag) >> 31);
    u32 mag_safe = mag | (~nz_mask & 1u);
    u32 lz = (u32)__builtin_clz(mag_safe);
    u32 e_biased = (u32)(((i32)w64_vgpr_const(158u) + exp2) - (i32)lz);
    u32 frac = (mag_safe << (lz - 8u)) & w64_vgpr_const(0x007FFFFFu);
    return nz_mask & (sign | (e_biased << 23u) | frac);
}

// Convert a signed 32-bit integer z (|z| <= 2^31 - 128) scaled by 2^exp2 into exact IEEE-754 FP32
// bits via normalized 31-bit sticky significand + 32-bit RNE bias (0 u64, 0 float ops).
static __attribute__((always_inline)) u32 rne_i32_exp2_to_f32_bits_int(i32 z, i32 exp2) {
    u32 c_inf = w64_vgpr_const(0x7F800000u);
    u32 uz = opaque_u32_v((u32)z);
    u32 smask = (u32)((i32)uz >> 31);
    u32 sign = smask & w64_vgpr_const(0x80000000u);
    u32 mag = (uz ^ smask) - smask;
    u32 nz_mask = (u32)((i32)(0u - mag) >> 31);
    u32 mag_safe = mag | (~nz_mask & 1u);
    u32 lz = (u32)__builtin_clz(mag_safe);
    u32 m32 = mag_safe << lz;
    u32 m31 = (m32 >> 1u) | (m32 & 1u);
    i32 e_norm = exp2 + ((i32)w64_vgpr_const(158u) - (i32)lz);
    u32 s = 7u + (u32)__builtin_elementwise_min(__builtin_elementwise_max(1 - e_norm, 0), 24);
    u32 rne_bias = ((1u << (s - 1u)) - 1u) + ((m31 >> s) & 1u);
    u32 q = (e_norm <= (i32)w64_vgpr_const((u32)(-24))) ? 0u : ((m31 + rne_bias) >> s);
    u32 base_exp = (e_norm >= 1) ? ((u32)(e_norm - 1) << 23u) : 0u;
    u32 comb = base_exp + q;
    u32 clamped = (e_norm > (i32)w64_vgpr_const(254u) || comb >= c_inf) ? c_inf : comb;
    return nz_mask & (sign | clamped);
}

// Convert a signed 64-bit integer z * 2^exp2 into exact IEEE-754 FP32 bits via normalized 31-bit
// sticky significand + 32-bit RNE rounding (0 True16 ops, 0 float ops).
static __attribute__((always_inline)) u32 rne_i64_exp2_to_f32_bits_int(i64 z, i32 exp2) {
    u64 mag = u64_abs_i64(z);
    if (mag == 0ULL) return 0u;
    u32 sign = (z < 0LL) ? w64_vgpr_const(0x80000000u) : 0u;
    u32 lz = (u32)__builtin_clzll(mag);
    u64 m64 = mag << lz;
    u32 m31 = (u32)(m64 >> 33u) | (((m64 & 0x1FFFFFFFFULL) != 0ULL) ? 1u : 0u);
    i32 e_norm = exp2 + ((i32)w64_vgpr_const(190u) - (i32)lz);
    u32 c_inf = w64_vgpr_const(0x7F800000u);
    u32 s = 7u + (u32)__builtin_elementwise_min(__builtin_elementwise_max(1 - e_norm, 0), 24);
    u32 rne_bias = ((1u << (s - 1u)) - 1u) + ((m31 >> s) & 1u);
    u32 q = (e_norm <= (i32)w64_vgpr_const((u32)(-24))) ? 0u : ((m31 + rne_bias) >> s);
    u32 base_exp = (e_norm >= 1) ? ((u32)(e_norm - 1) << 23u) : 0u;
    u32 comb = base_exp + q;
    u32 clamped = (e_norm > (i32)w64_vgpr_const(254u) || comb >= c_inf) ? c_inf : comb;
    return sign | clamped;
}

// Convert a signed 32-bit integer x scaled by 2^exp2 into exact IEEE-754 FP32 bits via integer RNE.
static __attribute__((always_inline)) u32 i32_exp2_to_ieee_f32_bits_int(i32 x, i32 exp2) {
    return small_i32_exp2_to_f32_bits_int(x, exp2);
}

// Branchless 32-bit helper multiplying two normalized 24-bit significands sa, sb in [2^23, 2^24 - 1]
// representing (sa * 2^-23) * 2^ea and (sb * 2^-23) * 2^eb via stickyShr(sa * sb, 17) in 32-bit VALU.
static __attribute__((always_inline)) u32 mul_norm_sig24_to_f32_mag_int(
    u32 sa,
    i32 ea,
    u32 sb,
    i32 eb
) {
    u32 c_inf = w64_vgpr_const(0x7F800000u);
    u32 ua = sa << 8u;
    u32 ub = sb << 8u;
    u32 p_hi = (u32)(((u64)ua * (u64)ub) >> 32u);
    u32 p_lo = ua * ub;
    u32 hi_bit = p_hi >> 31u;
    u32 p31 = (p_hi >> 1u) | (p_hi & 1u) | ((p_lo != 0u) ? 1u : 0u);

    i32 e_norm = ea + eb + (i32)w64_vgpr_const(127u) + (i32)hi_bit;
    u32 sub_clamped = (u32)__builtin_elementwise_min(__builtin_elementwise_max(1 - e_norm, 0), 24);
    u32 s = 6u + hi_bit + sub_clamped;
    u32 rne_bias = ((1u << (s - 1u)) - 1u) + ((p31 >> s) & 1u);
    u32 q = (e_norm <= (i32)w64_vgpr_const((u32)(-24))) ? 0u : ((p31 + rne_bias) >> s);
    u32 base_exp = (e_norm < 1) ? 0u : ((u32)(e_norm - 1) << 23u);
    u32 comb = base_exp + q;
    return (e_norm > (i32)w64_vgpr_const(254u) || comb >= c_inf) ? c_inf : comb;
}

// Pure-integer branchless IEEE-754 FP32 multiplication (a_bits * b_bits) with exact subnormal,
// +-0.0, +-Inf, and quiet-NaN handling and single-step integer RNE rounding (0 float ops, 0 EXEC stack).
static __attribute__((always_inline)) u32 ieee_f32_mul_bits_int(u32 a_bits, u32 b_bits) {
    u32 c_abs = w64_vgpr_const(0x7FFFFFFFu);
    u32 c_frac = w64_vgpr_const(0x007FFFFFu);
    u32 c_min_norm = w64_vgpr_const(0x00800000u);
    u32 c_inf = w64_vgpr_const(0x7F800000u);
    u32 c_qnan = w64_vgpr_const(0x7FC00000u);
    u32 sign = (a_bits ^ b_bits) & w64_vgpr_const(0x80000000u);
    u32 ma = a_bits & c_abs;
    u32 mb = b_bits & c_abs;

    u32 fa = ma & c_frac;
    u32 lza = (u32)__builtin_clz(fa | 1u) - 8u;
    u32 sa = (ma < c_min_norm) ? (fa << lza) : (c_min_norm | fa);
    i32 ea = (ma < c_min_norm) ? (-126 - (i32)lza) : ((i32)(ma >> 23u) - 127);

    u32 fb = mb & c_frac;
    u32 lzb = (u32)__builtin_clz(fb | 1u) - 8u;
    u32 sb = (mb < c_min_norm) ? (fb << lzb) : (c_min_norm | fb);
    i32 eb = (mb < c_min_norm) ? (-126 - (i32)lzb) : ((i32)(mb >> 23u) - 127);

    u32 finite_mag = mul_norm_sig24_to_f32_mag_int(sa, ea, sb, eb);
    u32 m_min = __builtin_elementwise_min(ma, mb);
    u32 m_max = __builtin_elementwise_max(ma, mb);
    u32 fin_or_z = (m_min == 0u) ? sign : (sign | finite_mag);
    u32 inf_res = (m_min == 0u) ? c_qnan : (sign | c_inf);
    u32 res = (m_max == c_inf) ? inf_res : fin_or_z;
    return (m_max > c_inf) ? (((ma > c_inf) ? a_bits : b_bits) | w64_vgpr_const(0x00400000u)) : res;
}

// Multiply signed integer qv * 2^exp_adj (|qv| < 2^24) by IEEE-754 FP32 bit pattern sc_bits in
// pure branchless integer arithmetic (0 float ops).
static __attribute__((always_inline)) u32 mul_i32_ieee_f32_bits_int(
    i32 qv,
    u32 sc_bits,
    i32 exp_adj
) {
    return ieee_f32_mul_bits_int(rne_i32_exp2_to_f32_bits_int(qv, exp_adj), sc_bits);
}

// Pure-integer branchless 32-bit Guard-Round-Sticky IEEE-754 FP32 addition (a_bits + b_bits)
// with zero u64 arithmetic, zero float ops, and zero Wave64 EXEC-mask saves.
static __attribute__((always_inline)) u32 ieee_f32_add_bits_int(u32 a_bits, u32 b_bits) {
    u32 c_abs = w64_vgpr_const(0x7FFFFFFFu);
    u32 c_frac = w64_vgpr_const(0x007FFFFFu);
    u32 c_min_norm = w64_vgpr_const(0x00800000u);
    u32 c_inf = w64_vgpr_const(0x7F800000u);
    u32 c_sgn = w64_vgpr_const(0x80000000u);
    u32 ma0 = a_bits & c_abs;
    u32 mb0 = b_bits & c_abs;
    u32 hi = (ma0 < mb0) ? b_bits : a_bits;
    u32 lo = (ma0 < mb0) ? a_bits : b_bits;
    u32 m_hi = hi & c_abs;
    u32 m_lo = lo & c_abs;
    u32 s_hi = hi & c_sgn;
    u32 diff_sign = (hi ^ lo) >> 31u;

    u32 sig_hi = ((m_hi < c_min_norm) ? (m_hi & c_frac) : (c_min_norm | (m_hi & c_frac))) << 3u;
    u32 sig_lo_raw = ((m_lo < c_min_norm) ? (m_lo & c_frac) : (c_min_norm | (m_lo & c_frac))) << 3u;
    i32 e_hi = (m_hi < c_min_norm) ? -126 : ((i32)(m_hi >> 23u) - 127);
    i32 e_lo = (m_lo < c_min_norm) ? -126 : ((i32)(m_lo >> 23u) - 127);
    u32 d = (u32)(e_hi - e_lo);

    u32 d_clamp = __builtin_elementwise_min(d, 31u);
    u32 shifted_lo = (d >= 31u) ? 0u : (sig_lo_raw >> d_clamp);
    u32 rem_mask = (d == 0u) ? 0u : ((d >= 31u) ? 0xFFFFFFFFu : ((1u << d_clamp) - 1u));
    u32 sig_lo = shifted_lo | (((sig_lo_raw & rem_mask) != 0u) ? 1u : 0u);

    u32 sum = (diff_sign != 0u) ? (sig_hi - sig_lo) : (sig_hi + sig_lo);
    u32 lz = (u32)__builtin_clz(sum | 1u);

    u32 need_lsh = (u32)__builtin_elementwise_max((i32)lz - 5, 0);
    u32 max_lsh = (u32)__builtin_elementwise_max(e_hi + 126, 0);
    u32 lsh = __builtin_elementwise_min(need_lsh, max_lsh);
    u32 sum27 = (lz == 4u) ? ((sum >> 1u) | (sum & 1u)) : (sum << lsh);
    i32 e_res = (lz == 4u) ? (e_hi + 1) : (e_hi - (i32)lsh);

    u32 q24 = (sum27 + 3u + ((sum27 >> 3u) & 1u)) >> 3u;
    i32 c_max_e = (i32)w64_vgpr_const(127u);
    i32 c_min_e = (i32)w64_vgpr_const((u32)(-126));
    u32 exp_add = (e_res >= c_min_e && e_res <= c_max_e) ? ((u32)(e_res + 126) << 23u) : 0u;
    u32 comb = exp_add + q24;
    u32 finite_mag = (e_res > c_max_e || comb >= c_inf) ? c_inf : comb;

    u32 zero_bits = (diff_sign != 0u) ? 0u : (a_bits & b_bits & c_sgn);
    u32 fin_res = (sum == 0u) ? zero_bits : (s_hi | finite_mag);
    u32 inf_res = (m_lo == c_inf && diff_sign != 0u) ? w64_vgpr_const(0x7FC00000u) : hi;
    u32 res = (m_hi == c_inf) ? inf_res : fin_res;
    return (m_hi > c_inf) ? (((ma0 > c_inf) ? a_bits : b_bits) | w64_vgpr_const(0x00400000u)) : res;
}

// Expand 16-bit BF16 bits (in [15:0]) to exact 32-bit IEEE-754 FP32 bits.
static __attribute__((always_inline)) u32 bf16_to_f32_bits_int(u32 b16) {
    return (b16 & w64_vgpr_const(0xFFFFu)) << 16u;
}

static __attribute__((always_inline)) f32 bf16_to_f32(u32 b16) {
    return u32_to_f32(bf16_to_f32_bits_int(b16));
}

// NaN-safe integer RNE from 32-bit IEEE-754 FP32 bits to 16-bit BF16 bits in [15:0] (0 True16 ops).
static __attribute__((always_inline)) u32 f32_bits_to_bf16_rne_int(u32 u) {
    u32 nan16 = ((u >> 16u) | 0x0040u) & w64_vgpr_const(0xFFFFu);
    u32 rne16 = ((u + w64_vgpr_const(0x7FFFu) + ((u >> 16u) & 1u)) >> 16u) & w64_vgpr_const(0xFFFFu);
    return ((u & w64_vgpr_const(0x7FFFFFFFu)) > w64_vgpr_const(0x7F800000u)) ? nan16 : rne16;
}

static __attribute__((always_inline)) u32 f32_to_bf16_rne(f32 x) {
    return f32_bits_to_bf16_rne_int(f32_to_u32_bits(x));
}

// Pure-integer IEEE-754 binary16 (FP16) to FP32 bit decoder across subnormals, normals, Inf, and NaN
// (exponent tested in bits [30:26] so AMDGPU never narrows to 16-bit instructions).
static __attribute__((always_inline)) u32 f16_to_f32_bits_int(u32 h) {
    u32 h_hi = (h & w64_vgpr_const(0xFFFFu)) << 16u;
    u32 sign = h_hi & w64_vgpr_const(0x80000000u);
    u32 exp_hi = h_hi & w64_vgpr_const(0x7C000000u);
    u32 mant = h & w64_vgpr_const(0x3FFu);
    u32 lz = (u32)__builtin_clz(mant | 1u);
    u32 nz_m = (u32)((i32)(0u - mant) >> 31);
    u32 sub_mag = nz_m & (((134u - lz) << 23u) | ((mant << (lz - 8u)) & w64_vgpr_const(0x007FFFFFu)));
    u32 norm_mag = ((((h >> 10u) & 0x1Fu) + 112u) << 23u) | (mant << 13u);
    u32 inf_nan_mag = w64_vgpr_const(0x7F800000u) | (nz_m & w64_vgpr_const(0x00400000u)) | (mant << 13u);
    return sign | ((exp_hi == 0u) ? sub_mag : ((exp_hi == w64_vgpr_const(0x7C000000u)) ? inf_nan_mag : norm_mag));
}

static __attribute__((always_inline)) f32 f16_to_f32(u32 h) {
    return u32_to_f32(f16_to_f32_bits_int(h));
}

// Pure-integer branchless RNE from 32-bit IEEE-754 FP32 bits to 16-bit FP16 bits in [15:0].
static __attribute__((always_inline)) u32 f32_bits_to_f16_rne_int(u32 u) {
    u32 sign16 = (u >> 16u) & w64_vgpr_const(0x8000u);
    u32 mag = u & w64_vgpr_const(0x7FFFFFFFu);
    u32 exp32 = mag >> 23u;
    u32 sig24 = w64_vgpr_const(0x00800000u) | (mag & w64_vgpr_const(0x007FFFFFu));
    u32 c_min16 = w64_vgpr_const(0x38800000u);
    u32 s = (mag >= c_min16) ? 13u : __builtin_elementwise_min(126u - exp32, 25u);
    u32 q = (sig24 + ((1u << (s - 1u)) - 1u) + ((sig24 >> s) & 1u)) >> s;
    u32 fin16 = ((mag >= c_min16) ? ((exp32 - 113u) << 10u) : 0u) + q;
    u32 res16 = (mag >= w64_vgpr_const(0x477FF000u)) ? w64_vgpr_const(0x7C00u) : fin16;
    return sign16 | ((mag > w64_vgpr_const(0x7F800000u)) ? (w64_vgpr_const(0x7E00u) | ((mag >> 13u) & w64_vgpr_const(0x01FFu))) : res16);
}

static __attribute__((always_inline)) u32 f32_to_f16_rne(f32 x) {
    return f32_bits_to_f16_rne_int(f32_to_u32_bits(x));
}

// Pure-integer single-step RNE rounding of FP32 bits to BF16 / FP16 represented back as canonical
// 32-bit IEEE-754 FP32 bits (no-op for F32 / unknown dtypes; 0 float ops, 0 True16 ops).
static __attribute__((always_inline)) u32 round_f32_bits_to_dtype_f32_bits_int(
    u32 u_bits,
    u32 target_dtype
) {
    if (target_dtype == LSI4_GPU_DTYPE_BF16) {
        return bf16_to_f32_bits_int(f32_bits_to_bf16_rne_int(u_bits));
    }
    if (target_dtype == LSI4_GPU_DTYPE_F16) {
        return f16_to_f32_bits_int(f32_bits_to_f16_rne_int(u_bits));
    }
    return u_bits;
}

// Lift an 8-bit FP8_E4M3 byte into an exact signed dyadic integer z in [-229376, +229376] at
// fixed quantum 2^-9 (value = z * 2^-9), setting is_nan = 1 and returning 0 on 0x7F / 0xFF NaN.
static __attribute__((always_inline)) i32 lift_f8e4m3_to_dyadic_i32(u32 bval, u32& is_nan) {
    u32 mag7 = bval & 0x7Fu;
    is_nan = (mag7 == 0x7Fu) ? 1u : 0u;
    if (mag7 == 0u || mag7 == 0x7Fu) {
        return 0;
    }
    u32 exp = mag7 >> 3u;
    u32 mant = mag7 & 7u;
    u32 nz = (exp != 0u) ? 1u : 0u;
    i32 z = (i32)((mant | (nz << 3u)) << (exp - nz));
    return ((bval & 0x80u) != 0u) ? -z : z;
}

// Lift an unsigned 8-bit UE4M3 micro-scale byte into exact unsigned integer (sig_u32 * 2^-9) in
// [0, 229376], setting is_nan = 1 and returning 0 on 0x7F NaN (0 float instructions).
static __attribute__((always_inline)) u32 lift_ue4m3_to_dyadic_u32(u32 bval, u32& is_nan) {
    u32 mag7 = bval & 0x7Fu;
    is_nan = (mag7 == 0x7Fu) ? 1u : 0u;
    if (mag7 == 0u || mag7 == 0x7Fu) {
        return 0u;
    }
    u32 exp = mag7 >> 3u;
    u32 mant = mag7 & 7u;
    u32 nz = (exp != 0u) ? 1u : 0u;
    return (mant | (nz << 3u)) << (exp - nz);
}

// Pure-integer 8-bit FP8_E4M3 to 32-bit IEEE-754 FP32 bit decoder (0 True16 ops, 0 float ops).
static __attribute__((always_inline)) u32 decode_f8e4m3_to_f32_bits_int(u32 bval) {
    u32 b_hi = (bval & 0xFFu) << 24u;
    u32 sign = b_hi & w64_vgpr_const(0x80000000u);
    u32 mag_hi = b_hi & w64_vgpr_const(0x7F000000u);
    u32 mag = bval & w64_vgpr_const(0x7Fu);
    u32 exp = mag >> 3u;
    u32 mant = mag & 7u;
    u32 nz = (mag + w64_vgpr_const(0x78u)) >> 7u;
    u32 z = (mant | (nz << 3u)) << (exp - nz);
    u32 lz = (u32)__builtin_clz(z | 1u);
    u32 nz_z = (u32)((i32)(0u - z) >> 31);
    u32 fin_mag = nz_z & (((w64_vgpr_const(149u) - lz) << 23u) | ((z << (lz - 8u)) & w64_vgpr_const(0x007FFFFFu)));
    return sign | ((mag_hi == w64_vgpr_const(0x7F000000u)) ? w64_vgpr_const(0x7FC00000u) : fin_mag);
}

static __attribute__((always_inline)) f32 decode_f8e4m3_to_f32(u32 bval) {
    return u32_to_f32(decode_f8e4m3_to_f32_bits_int(bval));
}

// Pure-integer 8-bit FP8_E5M2 to 32-bit IEEE-754 FP32 bit decoder (0 True16 ops, 0 float ops).
static __attribute__((always_inline)) u32 decode_f8e5m2_to_f32_bits_int(u32 bval) {
    u32 b_hi = (bval & 0xFFu) << 24u;
    u32 sign = b_hi & w64_vgpr_const(0x80000000u);
    u32 exp_hi = b_hi & w64_vgpr_const(0x7C000000u);
    u32 exp = (bval >> 2u) & 0x1Fu;
    u32 mant = bval & 3u;
    u32 sh = (3u - mant) >> 1u;
    u32 nz_m = (u32)((i32)(0u - mant) >> 31);
    u32 c_bit22 = w64_vgpr_const(0x00400000u);
    u32 sub_mag = nz_m & (((w64_vgpr_const(112u) - sh) << 23u) | (((mant << sh) << 22u) & c_bit22));
    u32 norm_mag = ((exp + w64_vgpr_const(112u)) << 23u) | (mant << 21u);
    u32 inf_nan_mag = w64_vgpr_const(0x7F800000u) | (nz_m & c_bit22) | (mant << 21u);
    return sign | ((exp_hi == 0u) ? sub_mag : ((exp_hi == w64_vgpr_const(0x7C000000u)) ? inf_nan_mag : norm_mag));
}

static __attribute__((always_inline)) f32 decode_f8e5m2_to_f32(u32 bval) {
    return u32_to_f32(decode_f8e5m2_to_f32_bits_int(bval));
}

// Pure-integer unsigned 8-bit UE4M3 micro-scale byte to FP32 bit decoder (0x7F -> qNaN, 0 float ops).
static __attribute__((always_inline)) u32 decode_ue4m3_to_f32_bits_int(u32 bval) {
    return decode_f8e4m3_to_f32_bits_int(bval & 0x7Fu);
}

static __attribute__((always_inline)) f32 decode_ue4m3_to_f32(u32 bval) {
    return u32_to_f32(decode_ue4m3_to_f32_bits_int(bval));
}

// Pure-integer 8-bit E8M0 shared power-of-two exponent to FP32 bit decoder.
static __attribute__((always_inline)) u32 decode_e8m0_to_f32_bits_int(u32 bval) {
    u32 shifted = (bval & 0xFFu) << 23u;
    u32 edge_mask = (u32)(((i32)(shifted + w64_vgpr_const(0x00800000u)) | (i32)(shifted - 1u)) >> 31);
    return shifted | (edge_mask & w64_vgpr_const(0x00400000u));
}

static __attribute__((always_inline)) f32 decode_e8m0_to_f32(u32 bval) {
    return u32_to_f32(decode_e8m0_to_f32_bits_int(bval));
}

// Pure-integer 4-bit NormalFloat-4 index [0..15] to exact IEEE-754 FP32 bit pattern.
static __attribute__((always_inline)) u32 decode_nf4_exact_to_f32_bits_int(u32 nib) {
    u32 idx = nib & 0xFu;
    u32 p01 = ((idx & 1u) == 0u) ? 0xBF800000u : 0xBF3239B1u;
    u32 p23 = ((idx & 1u) == 0u) ? 0xBF066B30u : 0xBECA32A0u;
    u32 p45 = ((idx & 1u) == 0u) ? 0xBE91A24Du : 0xBE3D353Fu;
    u32 p67 = ((idx & 1u) == 0u) ? 0xBDBA7871u : 0x00000000u;
    u32 p89 = ((idx & 1u) == 0u) ? 0x3DA2FAFFu : 0x3E24CAE3u;
    u32 pab = ((idx & 1u) == 0u) ? 0x3E7C04DDu : 0x3EAD033Au;
    u32 pcd = ((idx & 1u) == 0u) ? 0x3EE1A4B8u : 0x3F1007ABu;
    u32 pef = ((idx & 1u) == 0u) ? 0x3F3913B3u : 0x3F800000u;
    u32 q0 = ((idx & 2u) == 0u) ? p01 : p23;
    u32 q1 = ((idx & 2u) == 0u) ? p45 : p67;
    u32 q2 = ((idx & 2u) == 0u) ? p89 : pab;
    u32 q3 = ((idx & 2u) == 0u) ? pcd : pef;
    u32 r0 = ((idx & 4u) == 0u) ? q0 : q1;
    u32 r1 = ((idx & 4u) == 0u) ? q2 : q3;
    return ((idx & 8u) == 0u) ? r0 : r1;
}

static __attribute__((always_inline)) f32 decode_nf4_exact_to_f32(u32 nib) {
    return u32_to_f32(decode_nf4_exact_to_f32_bits_int(nib));
}

// Decode a 4-bit integer-scaled Q16 NormalFloat-4 codebook level directly to signed i32 in [-119, +119].
static __attribute__((always_inline)) i32 decode_nf4_q16_level_i32(u32 idx) {
    u32 u = idx & 0xFu;
    u32 pos_i = (u < 8u) ? (7u - u) : (u - 8u);
    u32 packed = (pos_i < 4u)
        ? (w64_vgpr_const(0x291D1106u) >> (pos_i * 8u))
        : (w64_vgpr_const(0x775A4637u) >> ((pos_i - 4u) * 8u));
    i32 mag = (i32)(packed & 0xFFu);
    return (u < 8u) ? -mag : mag;
}

static __attribute__((always_inline)) f32 decode_nf4_q16_level_f32(u32 idx) {
    return u32_to_f32(i32_exp2_to_ieee_f32_bits_int(decode_nf4_q16_level_i32(idx), 0));
}

// ============================================================================
// 5. Pure-Integer Activation Unpacking, Sanitization & Dtype-Sized Barrel-Shift Slicing
// ============================================================================

// Normalized pure-integer representation of an unpacked activation element:
//   * sig24 == 0 && nonfin == 0: exact zero (+0.0 and -0.0 both canonicalized to sign = 0, sig24 = 0)
//   * nonfin == 1: NaN or +-Inf input (sig24 sanitized to 0 so butterflies and sums never poison)
//   * sig24 in [0x00800000, 0x00FFFFFF]: exact finite value (-1)^sign * sig24 * 2^(exp_top - 23).
struct ActDyadicElem {
    u32 sign;
    u32 sig24;
    i32 exp_top;
    u32 nonfin;
};

static __attribute__((always_inline)) ActDyadicElem act_dyadic_zero() {
    return ActDyadicElem{0u, 0u, 0, 0u};
}

// Unpack activation element idx from 32-bit word buffer x_u32 across BF16, FP16, FP32, FP8_E4M3,
// FP8_E5M2, UE4M3, INT8, UINT8, NVFP4, INT4, and UINT4 using pure 32-bit integer bitops
// (address-space polymorphic over PtrT; opaque_u32_v prevents Clang AMDGPU from narrowing 8-bit compares).
template <typename PtrT>
static __attribute__((always_inline)) ActDyadicElem unpack_act_elem_dyadic_int(
    PtrT x_u32,
    u32 idx,
    u32 act_dtype
) {
    ActDyadicElem out = act_dyadic_zero();
    if (act_dtype == LSI4_GPU_DTYPE_BF16) {
        u32 h = (x_u32[idx >> 1u] >> ((idx & 1u) << 4u)) & 0xFFFFu;
        u32 s = (h >> 15u) & 1u;
        u32 e = opaque_u32_v((h >> 7u) & 0xFFu);
        u32 m = opaque_u32_v(h & 0x7Fu);
        if (e == 0xFFu) {
            out.nonfin = 1u;
        } else if (e != 0u) {
            out.sign = s;
            out.sig24 = (0x80u | m) << 16u;
            out.exp_top = (i32)e - 127;
        } else if (m != 0u) {
            u32 lz = (u32)__builtin_clz(m) - 24u;
            out.sign = s;
            out.sig24 = (m << lz) << 16u;
            out.exp_top = -126 - (i32)lz;
        }
        return out;
    }
    if (act_dtype == LSI4_GPU_DTYPE_F16) {
        u32 h = (x_u32[idx >> 1u] >> ((idx & 1u) << 4u)) & 0xFFFFu;
        u32 s = (h >> 15u) & 1u;
        u32 e = opaque_u32_v((h >> 10u) & 0x1Fu);
        u32 m = opaque_u32_v(h & 0x3FFu);
        if (e == 31u) {
            out.nonfin = 1u;
        } else if (e != 0u) {
            out.sign = s;
            out.sig24 = (0x400u | m) << 13u;
            out.exp_top = (i32)e - 15;
        } else if (m != 0u) {
            u32 lz = (u32)__builtin_clz(m) - 21u;
            out.sign = s;
            out.sig24 = (m << lz) << 13u;
            out.exp_top = -14 - (i32)lz;
        }
        return out;
    }
    if (act_dtype == LSI4_GPU_DTYPE_F32) {
        u32 u = x_u32[idx];
        u32 s = (u >> 31u) & 1u;
        u32 e = opaque_u32_v((u >> 23u) & 0xFFu);
        u32 m = opaque_u32_v(u & 0x007FFFFFu);
        if (e == 0xFFu) {
            out.nonfin = 1u;
        } else if (e != 0u) {
            out.sign = s;
            out.sig24 = 0x00800000u | m;
            out.exp_top = (i32)e - 127;
        } else if (m != 0u) {
            u32 lz = (u32)__builtin_clz(m) - 8u;
            out.sign = s;
            out.sig24 = m << lz;
            out.exp_top = -126 - (i32)lz;
        }
        return out;
    }
    if (act_dtype == LSI4_GPU_DTYPE_F8_E4M3 || act_dtype == LSI4_GPU_DTYPE_UE4M3) {
        u32 b = (x_u32[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
        u32 mag7 = opaque_u32_v(b & 0x7Fu);
        u32 e = opaque_u32_v(mag7 >> 3u);
        u32 m = opaque_u32_v(mag7 & 7u);
        if (mag7 == 0x7Fu) {
            out.nonfin = 1u;
        } else if (e != 0u) {
            out.sign = (act_dtype == LSI4_GPU_DTYPE_UE4M3) ? 0u : ((b >> 7u) & 1u);
            out.sig24 = (8u | m) << 20u;
            out.exp_top = (i32)e - 7;
        } else if (m != 0u) {
            u32 lz = (u32)__builtin_clz(m) - 28u;
            out.sign = (act_dtype == LSI4_GPU_DTYPE_UE4M3) ? 0u : ((b >> 7u) & 1u);
            out.sig24 = (m << lz) << 20u;
            out.exp_top = -6 - (i32)lz;
        }
        return out;
    }
    if (act_dtype == LSI4_GPU_DTYPE_F8_E5M2) {
        u32 b = (x_u32[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
        u32 s = (b >> 7u) & 1u;
        u32 e = opaque_u32_v((b >> 2u) & 0x1Fu);
        u32 m = opaque_u32_v(b & 3u);
        if (e == 31u) {
            out.nonfin = 1u;
        } else if (e != 0u) {
            out.sign = s;
            out.sig24 = (4u | m) << 21u;
            out.exp_top = (i32)e - 15;
        } else if (m != 0u) {
            u32 lz = (u32)__builtin_clz(m) - 29u;
            out.sign = s;
            out.sig24 = (m << lz) << 21u;
            out.exp_top = -14 - (i32)lz;
        }
        return out;
    }
    bool is8 = (act_dtype == LSI4_GPU_DTYPE_I8 || act_dtype == LSI4_GPU_DTYPE_U8);
    u32 w = x_u32[idx >> (is8 ? 2u : 3u)];
    i32 vi = 0;
    i32 e_off = 0;
    if (is8) {
        u32 b = (w >> ((idx & 3u) << 3u)) & 0xFFu;
        vi = (act_dtype == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b;
    } else {
        u32 nib = (w >> ((idx & 7u) << 2u)) & 0xFu;
        if (act_dtype == LSI4_GPU_DTYPE_NVFP4) {
            vi = decode_e2m1_twice_i32(nib);
            e_off = -1;
        } else if (act_dtype == LSI4_GPU_DTYPE_I4_PACKED) {
            vi = sign_extend_i4(nib);
        } else {
            vi = (i32)nib;
        }
    }
    u32 uvi = opaque_u32_v((u32)vi);
    if (uvi != 0u) {
        out.sign = ((i32)uvi < 0) ? 1u : 0u;
        u32 mag = ((i32)uvi < 0) ? (0u - uvi) : uvi;
        u32 lz = (u32)__builtin_clz(mag);
        out.sig24 = mag << (lz - 8u);
        out.exp_top = (31 - (i32)lz) + e_off;
    }
    return out;
}

// Apply a raw 32-bit IEEE-754 scale factor scale_bits to an ActDyadicElem in pure integer RNE.
static __attribute__((always_inline)) ActDyadicElem scale_act_dyadic_elem_int(
    ActDyadicElem el,
    u32 scale_bits
) {
    if (scale_bits == 0x3F800000u) {
        return el;
    }
    u32 s_mag = scale_bits & 0x7FFFFFFFu;
    u32 s_sgn = (scale_bits >> 31u) & 1u;
    if (el.nonfin != 0u || s_mag >= 0x7F800000u) {
        el.nonfin = 1u;
        el.sig24 = 0u;
        el.exp_top = 0;
        return el;
    }
    if (el.sig24 == 0u || s_mag == 0u) {
        return act_dyadic_zero();
    }
    u32 s_eraw = s_mag >> 23u;
    u32 s_frac = s_mag & 0x007FFFFFu;
    u32 s_sig24 = 0u;
    i32 s_etop = 0;
    if (s_eraw == 0u) {
        u32 lz = (u32)__builtin_clz(s_frac) - 8u;
        s_sig24 = s_frac << lz;
        s_etop = -126 - (i32)lz;
    } else {
        s_sig24 = 0x00800000u | s_frac;
        s_etop = (i32)s_eraw - 127;
    }
    u64 prod48 = (u64)el.sig24 * (u64)s_sig24;
    u32 hi_bit = (u32)(prod48 >> 47u) & 1u;
    u32 shr = 23u + hi_bit;
    u64 qf = prod48 >> shr;
    u64 rem = prod48 & ((1ULL << shr) - 1ULL);
    u64 half = 1ULL << (shr - 1u);
    u64 q = qf + ((rem > half || (rem == half && ((qf & 1ULL) != 0ULL))) ? 1ULL : 0ULL);
    i32 etop = el.exp_top + s_etop + (i32)hi_bit;
    if (q >= (1ULL << 24u)) {
        q >>= 1u;
        etop += 1;
    }
    el.sign ^= s_sgn;
    el.sig24 = (u32)q;
    el.exp_top = etop;
    return el;
}

// Minimum representable subnormal quantum exponent for an input dtype (prevents shifting in
// artificial trailing zeros below the exact dyadic lattice of subnormal inputs).
static __attribute__((always_inline)) i32 min_subnormal_quantum_exp_for_dtype(u32 act_dtype) {
    if (act_dtype == LSI4_GPU_DTYPE_BF16) return -133;
    if (act_dtype == LSI4_GPU_DTYPE_F16) return -24;
    if (act_dtype == LSI4_GPU_DTYPE_F8_E4M3 || act_dtype == LSI4_GPU_DTYPE_UE4M3) return -9;
    if (act_dtype == LSI4_GPU_DTYPE_F8_E5M2) return -16;
    if (act_dtype == LSI4_GPU_DTYPE_NVFP4) return -1;
    if (act_dtype == LSI4_GPU_DTYPE_I8 || act_dtype == LSI4_GPU_DTYPE_U8
        || act_dtype == LSI4_GPU_DTYPE_I4_PACKED || act_dtype == LSI4_GPU_DTYPE_U4_PACKED) return 0;
    return -149;
}

// Single integer barrel-shift + ties-to-even slicer mapping a 26-bit sticky significand
// (sig26 in [2^25, 2^26 - 1], value = (-1)^sign * sig26 * 2^(exp_top - 25)) onto integer grid 2^exp_x.
static __attribute__((always_inline)) i32 barrel_slice_sig26_rne_int(
    u32 sign,
    u32 sig26,
    i32 exp_top,
    i32 exp_x
) {
    if (sig26 == 0u) {
        return 0;
    }
    i32 total_shr = (25 - exp_top) + exp_x;
    u32 q_mag = 0u;
    if (total_shr <= 0) {
        q_mag = sig26 << (u32)(-total_shr);
    } else if (total_shr < 27) {
        u32 s = (u32)total_shr;
        u32 qf = sig26 >> s;
        u32 rem = sig26 & ((1u << s) - 1u);
        u32 half = 1u << (s - 1u);
        q_mag = qf + ((rem > half || (rem == half && ((qf & 1u) != 0u))) ? 1u : 0u);
    }
    return (sign != 0u) ? -(i32)q_mag : (i32)q_mag;
}

// ============================================================================
// 6. Typed Tensor Element, Companion Scale & Backward-Compatible Pure-Integer Wrappers
// ============================================================================

template <typename PtrT>
static __attribute__((always_inline)) u32 load_act_elem_f32_bits_int(
    PtrT x_u32,
    u32 idx,
    u32 dtype
) {
    if (dtype == LSI4_GPU_DTYPE_F32) {
        return x_u32[idx];
    }
    u32 w = x_u32[idx >> 1u];
    u32 h = (w >> ((idx & 1u) << 4u)) & 0xFFFFu;
    return (dtype == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
}

template <typename PtrT>
static __attribute__((always_inline)) u32 load_act_any_dtype_f32_bits_int(
    PtrT x_u32,
    u32 idx,
    u32 dtype_in
) {
    u32 dtype = __builtin_amdgcn_readfirstlane(dtype_in);
    if (dtype == LSI4_GPU_DTYPE_F32 || dtype == LSI4_GPU_DTYPE_BF16 || dtype == LSI4_GPU_DTYPE_F16) {
        return load_act_elem_f32_bits_int(x_u32, idx, dtype);
    }
    if (dtype == LSI4_GPU_DTYPE_F8_E4M3 || dtype == LSI4_GPU_DTYPE_F8_E5M2 || dtype == LSI4_GPU_DTYPE_UE4M3) {
        u32 b = (x_u32[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
        return (dtype == LSI4_GPU_DTYPE_F8_E5M2)
            ? decode_f8e5m2_to_f32_bits_int(b)
            : decode_f8e4m3_to_f32_bits_int((dtype == LSI4_GPU_DTYPE_UE4M3) ? (b & 0x7Fu) : b);
    }
    if (dtype == LSI4_GPU_DTYPE_NF4) {
        u32 nib = (x_u32[idx >> 3u] >> ((idx & 7u) << 2u)) & 0xFu;
        return decode_nf4_exact_to_f32_bits_int(nib);
    }
    i32 vi = 0;
    i32 exp_adj = 0;
    if (dtype == LSI4_GPU_DTYPE_I8 || dtype == LSI4_GPU_DTYPE_U8) {
        u32 b = (x_u32[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
        vi = (dtype == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b;
    } else {
        u32 nib = (x_u32[idx >> 3u] >> ((idx & 7u) << 2u)) & 0xFu;
        if (dtype == LSI4_GPU_DTYPE_NVFP4) {
            vi = decode_e2m1_twice_i32(nib);
            exp_adj = -1;
        } else if (dtype == LSI4_GPU_DTYPE_I4_PACKED) {
            vi = sign_extend_i4(nib);
        } else {
            vi = (i32)nib;
        }
    }
    return small_i32_exp2_to_f32_bits_int(vi, exp_adj);
}

template <typename PtrT>
static __attribute__((always_inline)) f32 load_act_elem_f32(PtrT x_u32, u32 idx, u32 dtype) {
    return u32_to_f32(load_act_elem_f32_bits_int(x_u32, idx, dtype));
}

template <typename PtrT>
static __attribute__((always_inline)) u32 load_float_elem_f32_bits_int(
    PtrT w_u32,
    u32 idx,
    u32 dtype_in
) {
    u32 dtype = __builtin_amdgcn_readfirstlane(dtype_in);
    if (dtype == LSI4_GPU_DTYPE_F32) {
        return w_u32[idx];
    }
    if (dtype == LSI4_GPU_DTYPE_BF16 || dtype == LSI4_GPU_DTYPE_F16) {
        u32 w = w_u32[idx >> 1u];
        u32 h = (w >> ((idx & 1u) << 4u)) & 0xFFFFu;
        return (dtype == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
    }
    u32 w = w_u32[idx >> 2u];
    u32 b = (w >> ((idx & 3u) << 3u)) & 0xFFu;
    if (dtype == LSI4_GPU_DTYPE_E8M0) return decode_e8m0_to_f32_bits_int(b);
    return (dtype == LSI4_GPU_DTYPE_F8_E5M2)
        ? decode_f8e5m2_to_f32_bits_int(b)
        : decode_f8e4m3_to_f32_bits_int((dtype == LSI4_GPU_DTYPE_UE4M3) ? (b & 0x7Fu) : b);
}

template <typename PtrT>
static __attribute__((always_inline)) f32 load_float_elem_f32(PtrT w_u32, u32 idx, u32 dtype) {
    return u32_to_f32(load_float_elem_f32_bits_int(w_u32, idx, dtype));
}

template <typename PtrT>
static __attribute__((always_inline)) u32 load_int_fp4_elem_f32_bits_int(
    PtrT w_u32,
    u32 idx,
    u32 dtype_in
) {
    u32 dtype = __builtin_amdgcn_readfirstlane(dtype_in);
    bool is_8b = (dtype == LSI4_GPU_DTYPE_I8 || dtype == LSI4_GPU_DTYPE_U8);
    u32 w = w_u32[is_8b ? (idx >> 2u) : (idx >> 3u)];
    if (!is_8b && dtype == LSI4_GPU_DTYPE_NF4) {
        u32 nib = (w >> ((idx & 7u) << 2u)) & 0xFu;
        return decode_nf4_exact_to_f32_bits_int(nib);
    }
    i32 vi = 0;
    i32 exp_adj = 0;
    if (is_8b) {
        u32 b = (w >> ((idx & 3u) << 3u)) & 0xFFu;
        vi = (dtype == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b;
    } else {
        u32 nib = (w >> ((idx & 7u) << 2u)) & 0xFu;
        if (dtype == LSI4_GPU_DTYPE_I4_PACKED) {
            vi = sign_extend_i4(nib);
        } else if (dtype == LSI4_GPU_DTYPE_NVFP4) {
            vi = decode_e2m1_twice_i32(nib);
            exp_adj = -1;
        } else {
            vi = (i32)nib;
        }
    }
    return small_i32_exp2_to_f32_bits_int(vi, exp_adj);
}

template <typename PtrT>
static __attribute__((always_inline)) f32 load_int_fp4_elem_f32(PtrT w_u32, u32 idx, u32 dtype) {
    return u32_to_f32(load_int_fp4_elem_f32_bits_int(w_u32, idx, dtype));
}

template <typename PtrT>
static __attribute__((always_inline)) u32 load_scale_val_f32_bits_int(
    PtrT s_u32,
    u32 s_idx,
    u32 scale_dtype
) {
    u32 word_idx = (scale_dtype == LSI4_GPU_DTYPE_F32) ? s_idx
                 : ((scale_dtype == LSI4_GPU_DTYPE_BF16 || scale_dtype == LSI4_GPU_DTYPE_F16) ? (s_idx >> 1u) : (s_idx >> 2u));
    u32 w = s_u32[word_idx];
    asm volatile("" : "+v"(w));
    u32 h = (w >> ((s_idx & 1u) << 4u)) & 0xFFFFu;
    u32 b = (w >> ((s_idx & 3u) << 3u)) & 0xFFu;
    u32 v16 = (scale_dtype == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
    u32 b_e4m3 = (scale_dtype == LSI4_GPU_DTYPE_UE4M3) ? (b & 0x7Fu) : b;
    u32 v8 = (scale_dtype == LSI4_GPU_DTYPE_E8M0) ? decode_e8m0_to_f32_bits_int(b)
           : ((scale_dtype == LSI4_GPU_DTYPE_F8_E5M2) ? decode_f8e5m2_to_f32_bits_int(b) : decode_f8e4m3_to_f32_bits_int(b_e4m3));
    return (scale_dtype == LSI4_GPU_DTYPE_F32) ? w
         : ((scale_dtype == LSI4_GPU_DTYPE_BF16 || scale_dtype == LSI4_GPU_DTYPE_F16) ? v16 : v8);
}

template <typename PtrT>
static __attribute__((always_inline)) f32 load_scale_val_f32(
    PtrT s_u32,
    u32 s_idx,
    u32 scale_dtype
) {
    return u32_to_f32(load_scale_val_f32_bits_int(s_u32, s_idx, scale_dtype));
}

template <typename PtrT>
static __attribute__((always_inline)) u32 load_tile_scale_bits_at(
    PtrT sc_base_u32,
    u32 scale_fmt,
    u32 row16,
    u32 slot
) {
    if (scale_fmt == LSI4_GPU_TILE_SCALE_BF16_16 || (scale_fmt == LSI4_GPU_TILE_SCALE_BF16_PAIR_16 && slot != 2u)) {
        if (scale_fmt == LSI4_GPU_TILE_SCALE_BF16_16 && slot != 0u) return 0u;
        u32 base = (slot == 1u) ? 8u : 0u;
        u32 w = opaque_u32_v(sc_base_u32[base + (row16 >> 1u)]);
        u32 h = (w >> ((row16 & 1u) << 4u)) & 0xFFFFu;
        return bf16_to_f32_bits_int(h);
    }
    if (scale_fmt == LSI4_GPU_TILE_SCALE_F32_16 || (scale_fmt == LSI4_GPU_TILE_SCALE_F32_AFFINE_16 && slot != 1u)) {
        if (scale_fmt == LSI4_GPU_TILE_SCALE_F32_16 && slot != 0u) return 0u;
        u32 base = (slot == 2u) ? 16u : 0u;
        return sc_base_u32[base + row16];
    }
    return (scale_fmt == LSI4_GPU_TILE_SCALE_NONE && slot == 0u) ? 0x3F800000u : 0u;
}

template <typename PtrT>
static __attribute__((always_inline)) f32 load_tile_scale_at(
    PtrT sc_base_u32,
    u32 scale_fmt,
    u32 row16,
    u32 slot
) {
    return u32_to_f32(load_tile_scale_bits_at(sc_base_u32, scale_fmt, row16, slot));
}

// Pure-integer 6-instruction IEEE-754 FP32 bit-pattern Round-to-Nearest-Even to signed 32-bit
// integer across [-16777216, +16777216] via v_med3_u32 + RNE bias (0 v_cmp, 0 SGPRs, 0 float ops).
static __attribute__((always_inline)) i32 round_ieee_f32_bits_to_i32_rne_int(u32 bits) {
    u32 smask = (u32)((i32)bits >> 31);
    u32 mag = bits & 0x7FFFFFFFu;
    u32 exp_c = __builtin_elementwise_min(__builtin_elementwise_max(mag >> 23u, 125u), 150u);
    u32 s_clamp = 151u - exp_c;
    u32 sig25 = 0x01000000u | ((mag & 0x007FFFFFu) << 1u);
    u32 bias = ((1u << (s_clamp - 1u)) - 1u) + ((sig25 >> s_clamp) & 1u);
    u32 q = (sig25 + bias) >> s_clamp;
    return (i32)((q ^ smask) - smask);
}

// Backward-compatible wrapper preserved for CDNA callers until Phase 3C.4 (0 float instructions).
static __attribute__((always_inline)) i32 round_f32_to_i32_rne(f32 x) {
    return round_ieee_f32_bits_to_i32_rne_int(f32_to_u32_bits(x));
}

// Pure-integer BFP24 scale/shift derivation from maximum absolute IEEE-754 bits sub_mx_bits
// (preserved for CDNA callers until Phase 3C.4; 0 float instructions, 0 v_ldexp_f32).
static __attribute__((always_inline)) void bfp24_scales_from_mx(
    u32 sub_mx_bits,
    f32& out_sx24,
    f32& out_sx16,
    i32& out_inv_shift
) {
    if (sub_mx_bits == 0u) {
        out_sx24 = u32_to_f32(0u);
        out_sx16 = u32_to_f32(0u);
        out_inv_shift = 0;
        return;
    }
    if (sub_mx_bits >= 0x7F800000u) {
        out_sx24 = u32_to_f32(0x3F800000u);
        out_sx16 = u32_to_f32(0x43800000u);
        out_inv_shift = 0;
        return;
    }
    i32 e_unb = 0;
    u32 mant23 = 0u;
    if (sub_mx_bits < 0x00800000u) {
        u32 lz = (u32)__builtin_clz(sub_mx_bits) - 8u;
        u32 norm = sub_mx_bits << lz;
        mant23 = norm & 0x007FFFFFu;
        e_unb = -126 - (i32)lz;
    } else {
        mant23 = sub_mx_bits & 0x007FFFFFu;
        e_unb = (i32)((sub_mx_bits >> 23u) & 0xFFu) - 127;
    }
    if (mant23 == 0x007FFFFFu) {
        e_unb += 1;
    }
    i32 target_exp = e_unb - 22;
    if (target_exp < -149) {
        target_exp = -149;
    }
    out_sx24 = u32_to_f32(pow2_exp_to_ieee_f32_bits_int(target_exp));
    out_sx16 = u32_to_f32(pow2_exp_to_ieee_f32_bits_int(target_exp + 8));
    out_inv_shift = -target_exp;
}

// Pure-integer BFP24 lane quantizer (preserved for CDNA callers until Phase 3C.4; 0 float ops).
static __attribute__((always_inline)) i32 quant_bfp24_lane(
    f32 v,
    u32 sub_mx_bits,
    f32& out_sx24,
    f32& out_sx16
) {
    i32 inv_shift = 0;
    bfp24_scales_from_mx(sub_mx_bits, out_sx24, out_sx16, inv_shift);
    if (sub_mx_bits == 0u || sub_mx_bits >= 0x7F800000u) {
        return 0;
    }
    u32 v_bits = f32_to_u32_bits(v);
    u32 sign = (v_bits >> 31u) & 1u;
    u32 mag = v_bits & 0x7FFFFFFFu;
    if (mag == 0u || mag >= 0x7F800000u) {
        return 0;
    }
    u32 sig24 = 0u;
    i32 e_top = 0;
    if (mag < 0x00800000u) {
        u32 lz = (u32)__builtin_clz(mag) - 8u;
        sig24 = mag << lz;
        e_top = -126 - (i32)lz;
    } else {
        sig24 = 0x00800000u | (mag & 0x007FFFFFu);
        e_top = (i32)((mag >> 23u) & 0xFFu) - 127;
    }
    i32 q = barrel_slice_sig26_rne_int(sign, sig24 << 2u, e_top, -inv_shift);
    if (q > 8388607) q = 8388607;
    if (q < -8388607) q = -8388607;
    return q;
}

// ============================================================================
// 7. Shared Pure-Integer Block-64 Compressed Plane & Companion Scale Decoders
// ============================================================================

static __attribute__((always_inline)) u32 decode_raw_native_bits_at_v3(
    const u32* planes_u32,
    u32 planes_len,
    u32 byte_off,
    u32 lane_idx,
    u32 dt_in
) {
    u32 dt = __builtin_amdgcn_readfirstlane(dt_in);
    if (dt == LSI4_GPU_DTYPE_F32) {
        return load_u32_safe_v3(planes_u32, planes_len, byte_off + lane_idx * 4u);
    }
    if (dt == LSI4_GPU_DTYPE_BF16 || dt == LSI4_GPU_DTYPE_F16) {
        u32 h = load_u16_safe_v3(planes_u32, planes_len, byte_off + lane_idx * 2u);
        return (dt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
    }
    if (dt == LSI4_GPU_DTYPE_F8_E5M2 || dt == LSI4_GPU_DTYPE_F8_E4M3) {
        u32 b = load_byte_safe_v3(planes_u32, planes_len, byte_off + lane_idx);
        return (dt == LSI4_GPU_DTYPE_F8_E5M2) ? decode_f8e5m2_to_f32_bits_int(b) : decode_f8e4m3_to_f32_bits_int(b);
    }
    if (dt == LSI4_GPU_DTYPE_I8 || dt == LSI4_GPU_DTYPE_U8) {
        u32 b = load_byte_safe_v3(planes_u32, planes_len, byte_off + lane_idx);
        i32 vi = (dt == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b;
        return small_i32_exp2_to_f32_bits_int(vi, 0);
    }
    u32 b = load_byte_safe_v3(planes_u32, planes_len, byte_off + (lane_idx >> 1u));
    u32 nib = (b >> ((lane_idx & 1u) << 2u)) & 0xFu;
    if (dt == LSI4_GPU_DTYPE_NF4) {
        return decode_nf4_exact_to_f32_bits_int(nib);
    }
    i32 vi = (dt == LSI4_GPU_DTYPE_I4_PACKED) ? sign_extend_i4(nib)
           : ((dt == LSI4_GPU_DTYPE_NVFP4) ? decode_e2m1_twice_i32(nib) : (i32)nib);
    i32 exp_adj = (dt == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;
    return small_i32_exp2_to_f32_bits_int(vi, exp_adj);
}

static __attribute__((always_inline)) f32 decode_raw_native_at_v3(
    const u32* planes_u32,
    u32 planes_len,
    u32 byte_off,
    u32 lane_idx,
    u32 dt_in
) {
    return u32_to_f32(decode_raw_native_bits_at_v3(planes_u32, planes_len, byte_off, lane_idx, dt_in));
}

static __attribute__((always_inline)) u32 raw32_bits_to_f32_bits_by_dtype_int(u32 raw, u32 dt_in) {
    u32 dt = __builtin_amdgcn_readfirstlane(dt_in);
    if (dt == LSI4_GPU_DTYPE_BF16) return bf16_to_f32_bits_int(raw & 0xFFFFu);
    if (dt == LSI4_GPU_DTYPE_F16) return f16_to_f32_bits_int(raw & 0xFFFFu);
    if (dt == LSI4_GPU_DTYPE_F32) return raw;
    return (dt == LSI4_GPU_DTYPE_F8_E5M2)
        ? decode_f8e5m2_to_f32_bits_int(raw & 0xFFu)
        : decode_f8e4m3_to_f32_bits_int(raw & 0xFFu);
}

static __attribute__((always_inline)) f32 raw32_bits_to_f32_by_dtype(u32 raw, u32 dt_in) {
    return u32_to_f32(raw32_bits_to_f32_bits_by_dtype_int(raw, dt_in));
}

template <bool READFIRSTLANE = false, typename PtrT>
static __attribute__((always_inline)) void resolve_v3_plane_b_view(
    PtrT planes_u32,
    u32 planes_len,
    PtrT plan_desc_u32,
    PtrT& out_b_u32,
    u32& out_b_len,
    u32& out_b_base
) {
    out_b_u32 = planes_u32;
    out_b_len = planes_len;
    out_b_base = 0u;
    if (plan_desc_u32 != nullptr) {
        PtrT pb = load_desc_ptr_t_u32_v3(plan_desc_u32, LSI4_V3_DESC_PLANE_B_PTR_LO);
        if constexpr (READFIRSTLANE) {
            u32 blen = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_PLANE_B_BYTE_LEN]);
            if (pb != nullptr && blen > 0u) {
                out_b_u32 = pb;
                out_b_len = blen;
                out_b_base = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_PLANE_B_BASE_OFF]);
            }
        } else {
            u32 blen = plan_desc_u32[opaque_u32_v(LSI4_V3_DESC_PLANE_B_BYTE_LEN)];
            if (pb != nullptr && blen > 0u) {
                out_b_u32 = pb;
                out_b_len = blen;
                out_b_base = plan_desc_u32[opaque_u32_v(LSI4_V3_DESC_PLANE_B_BASE_OFF)];
            }
        }
    }
}

static __attribute__((always_inline)) u32 decode_v3_block64_lane_f32_bits_int(
    const u32* planes_u32,
    u32 planes_len,
    u32 off_a,
    u32 meta_a,
    u32 off_b,
    u32 meta_b,
    u32 native_dtype,
    u32 E_bits,
    u32 P_bits,
    u32 lane64,
    u32 include_plane_b,
    const u32* plane_b_u32 = nullptr,
    u32 plane_b_len = 0u
) {
    const u32* b_u32 = (plane_b_u32 != nullptr) ? plane_b_u32 : planes_u32;
    u32 b_len = (plane_b_u32 != nullptr) ? plane_b_len : planes_len;
    u32 enc_a = meta_a & LSI4_GPU_BLK_META_ENC_MASK;
    u32 edt_a = (meta_a >> LSI4_GPU_BLK_META_DTYPE_SHIFT) & LSI4_GPU_BLK_META_DTYPE_MASK;
    u32 dt = (edt_a != 0u) ? edt_a : native_dtype;

    u32 mode = 0u;
    const u32* raw_u32 = planes_u32;
    u32 raw_len = planes_len;
    u32 raw_off = 0u;
    u32 raw_idx = 0u;
    u32 raw_dt = native_dtype;
    u32 raw_bits = 0u;
    i32 qv_int = 0;
    i32 qv_exp = 0;
    u32 v_bits = 0u;
    u32 sc_bits = 0x3F800000u;
    u32 add_bits = 0u;
    u32 has_add = 0u;

#if defined(__gfx1200__) || defined(__gfx1201__)
    u32 done = 0u;
    #pragma clang loop unroll(disable)
    while (__builtin_amdgcn_ballot_w32(done == 0u) != 0u) {
        if (done == 0u) {
            u32 s_enc = __builtin_amdgcn_readfirstlane(enc_a);
            u32 s_dt = __builtin_amdgcn_readfirstlane(dt);
            if (enc_a == s_enc && dt == s_dt) {
#else
    {
        {
            u32 s_enc = opaque_u32_v(enc_a);
            u32 s_dt = dt;
            {
#endif
                bool need_hdr0 = (s_enc != LSI4_GPU_ENC_ZERO_SENTINEL)
                              && (s_enc != LSI4_GPU_ENC_PASSTHROUGH)
                              && (s_enc != LSI4_GPU_ENC_BF16_CAST)
                              && (s_enc != LSI4_GPU_ENC_F16_CAST)
                              && (s_enc != LSI4_GPU_ENC_F32_CAST);
                u32 hdr0 = need_hdr0 ? load_u32_safe_v3(planes_u32, planes_len, off_a) : 0u;

                switch (s_enc) {
                    case LSI4_GPU_ENC_ZERO_SENTINEL: {
                        break;
                    }
                    case LSI4_GPU_ENC_PASSTHROUGH:
                    case LSI4_GPU_ENC_BF16_CAST:
                    case LSI4_GPU_ENC_F16_CAST:
                    case LSI4_GPU_ENC_F32_CAST: {
                        mode = 1u;
                        raw_off = off_a;
                        raw_idx = lane64;
                        raw_dt = (s_enc == LSI4_GPU_ENC_BF16_CAST) ? LSI4_GPU_DTYPE_BF16
                               : ((s_enc == LSI4_GPU_ENC_F16_CAST) ? LSI4_GPU_DTYPE_F16
                               : ((s_enc == LSI4_GPU_ENC_F32_CAST) ? LSI4_GPU_DTYPE_F32 : native_dtype));
                        break;
                    }
                    case LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ:
                    case LSI4_GPU_ENC_SPLIT3_BF16: {
                        u32 e_max = hdr0 & 0xFFFFu;
                        u32 hdr_flags = (hdr0 >> 16u) & 0xFFu;
                        u32 esc_count = (hdr0 >> 24u) & 0xFFu;
                        u32 de_bits = hdr_flags & 0x0Fu;
                        bool has_z = (hdr_flags & 0x80u) != 0u;
                        bool has_e = esc_count > 0u;
                        u32 pos = off_a + 4u;
                        u32 z_lo = 0u, z_hi = 0u, e_lo = 0u, e_hi = 0u;
                        #pragma clang loop unroll(disable)
                        for (u32 m_id = 0u; m_id < 2u; ++m_id) {
                            if ((m_id == 0u) ? has_z : has_e) {
                                u32 mlo = load_u32_safe_v3(planes_u32, planes_len, pos);
                                u32 mhi = load_u32_safe_v3(planes_u32, planes_len, pos + 4u);
                                pos += 8u;
                                if (m_id == 0u) { z_lo = mlo; z_hi = mhi; }
                                else { e_lo = mlo; e_hi = mhi; }
                            }
                        }
                        if (mask64_test_bit_v3(z_lo, z_hi, lane64) == 0u) {
                            u32 s_lo = z_lo | e_lo;
                            u32 s_hi = z_hi | e_hi;
                            u32 n_coded = 64u - ((u32)__builtin_popcount(s_lo) + (u32)__builtin_popcount(s_hi));
                            bool is_esc = (mask64_test_bit_v3(e_lo, e_hi, lane64) != 0u);
                            u32 pop_below = mask64_popcnt_below_v3(is_esc ? e_lo : s_lo, is_esc ? e_hi : s_hi, lane64);
                            u32 coded_idx = lane64 - pop_below;
                            u32 esc_idx = pop_below;

                            if (s_enc == LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ) {
                                u32 L_bits = 1u + de_bits + P_bits;
                                if (is_esc) {
                                    mode = 1u;
                                    raw_off = pos + ((n_coded * L_bits + 7u) >> 3u);
                                    raw_idx = esc_idx;
                                } else {
                                    u32 bit_pos = coded_idx * L_bits;
                                    u32 w_m = load_u32_safe_v3(planes_u32, planes_len, pos + (bit_pos >> 3u)) >> (bit_pos & 7u);
                                    u32 mant = w_m & ((1u << P_bits) - 1u);
                                    u32 top_pos = bit_pos + P_bits;
                                    u32 w_t = load_u32_safe_v3(planes_u32, planes_len, pos + (top_pos >> 3u)) >> (top_pos & 7u);
                                    u32 de = w_t & ((1u << de_bits) - 1u);
                                    u32 sign = (w_t >> de_bits) & 1u;
                                    raw_bits = (sign << (E_bits + P_bits)) | ((e_max - de) << P_bits) | mant;
                                    mode = 2u;
                                }
                            } else {
                                u32 hi_m = 7u - de_bits;
                                u32 lo_m = P_bits - hi_m;
                                bool use_b = (include_plane_b != 0u) && ((meta_b & LSI4_GPU_BLK_META_ENC_MASK) != LSI4_GPU_ENC_ZERO_SENTINEL);
                                if (is_esc) {
                                    if (use_b) {
                                        mode = 1u;
                                        raw_u32 = b_u32;
                                        raw_len = b_len;
                                        raw_off = off_b + ((n_coded * lo_m + 7u) >> 3u);
                                        raw_idx = esc_idx;
                                    }
                                } else {
                                    u32 ba = load_byte_safe_v3(planes_u32, planes_len, pos + coded_idx);
                                    u32 sign = (ba >> 7u) & 1u;
                                    u32 de = (ba >> hi_m) & ((1u << de_bits) - 1u);
                                    u32 mant_hi = ba & ((1u << hi_m) - 1u);
                                    u32 bit_lo = coded_idx * lo_m;
                                    u32 w_lo = load_u32_safe_v3(b_u32, b_len, off_b + (bit_lo >> 3u)) >> (bit_lo & 7u);
                                    u32 b_part = (lo_m > 0u) ? (w_lo & ((1u << lo_m) - 1u)) : 0u;
                                    u32 mid_part = (lo_m >= 1u) ? (1u << (lo_m - 1u)) : 0u;
                                    u32 low_part = use_b ? b_part : mid_part;
                                    raw_bits = (sign << (E_bits + P_bits)) | ((e_max - de) << P_bits) | (mant_hi << lo_m) | low_part;
                                    mode = 2u;
                                }
                            }
                        }
                        break;
                    }
                    case LSI4_GPU_ENC_SPARSE_2OF4:
                    case LSI4_GPU_ENC_FINE_SLICE_2OF4: {
                        bool is_fine = (s_enc == LSI4_GPU_ENC_FINE_SLICE_2OF4);
                        sc_bits = is_fine ? bf16_to_f32_bits_int(hdr0 & 0xFFFFu) : hdr0;
                        if (is_fine) {
                            u32 bhi = load_byte_safe_v3(planes_u32, planes_len, off_a + 4u + (lane64 >> 1u));
                            qv_int = sign_extend_i4((bhi >> ((lane64 & 1u) << 2u)) & 0xFu);
                            mode = 3u;
                        }
                        u32 sp_base = off_a + (is_fine ? 32u : 0u);
                        u32 q = lane64 >> 2u;
                        u32 in_q = lane64 & 3u;
                        u32 sb = load_byte_safe_v3(planes_u32, planes_len, sp_base + 4u + (q >> 1u));
                        u32 sel = ((q & 1u) == 0u) ? (sb & 0xFu) : (sb >> 4u);
                        u32 l0 = sel & 3u;
                        u32 l1 = (sel >> 2u) & 3u;
                        if (l0 != l1 && (in_q == l0 || in_q == l1)) {
                            u32 vb = load_byte_safe_v3(planes_u32, planes_len, sp_base + 12u + q);
                            u32 nib = (in_q == l0) ? (vb & 0xFu) : (vb >> 4u);
                            if (is_fine) {
                                u32 slo16 = (hdr0 >> 16u) & 0xFFFFu;
                                u32 e8_lo = opaque_u32_v((slo16 >> 7u) & 0xFFu);
                                i32 m8_lo = (i32)((e8_lo == 0u) ? (slo16 & 0x7Fu) : (0x80u | (slo16 & 0x7Fu)));
                                if ((slo16 & 0x8000u) != 0u) m8_lo = -m8_lo;
                                i32 e_lo = (e8_lo == 0u) ? -133 : ((i32)e8_lo - 134);
                                add_bits = rne_i32_exp2_to_f32_bits_int(sign_extend_i4(nib) * m8_lo, e_lo);
                                has_add = 1u;
                            } else {
                                qv_int = (s_dt == LSI4_GPU_DTYPE_NVFP4) ? decode_e2m1_twice_i32(nib) : shl_i32_safe(sign_extend_i4(nib), 1u);
                                qv_exp = -1;
                                mode = 3u;
                            }
                        }
                        break;
                    }
                    case LSI4_GPU_ENC_H64_SLICE1_INT4:
                    case LSI4_GPU_ENC_E2M1_PAIR_SPLIT:
                    case LSI4_GPU_ENC_NF4_LUT_Q16:
                    case LSI4_GPU_ENC_ASYM_AFFINE_INT4:
                    case LSI4_GPU_ENC_MIXED_S4_U4:
                    case LSI4_GPU_ENC_BALANCED_DUAL_S4:
                    case LSI4_GPU_ENC_UNSIGNED_MID_RISER: {
                        sc_bits = hdr0;
                        bool is_asym = (s_enc == LSI4_GPU_ENC_ASYM_AFFINE_INT4);
                        if (is_asym) {
                            add_bits = load_u32_safe_v3(planes_u32, planes_len, off_a + 4u);
                            has_add = 1u;
                        }
                        u32 b0 = load_byte_safe_v3(planes_u32, planes_len, off_a + (is_asym ? 8u : 4u) + (lane64 >> 1u));
                        u32 nib0 = (b0 >> ((lane64 & 1u) << 2u)) & 0xFu;
                        if (is_asym) {
                            qv_int = (i32)nib0;
                        } else if (s_enc == LSI4_GPU_ENC_MIXED_S4_U4
                                   || s_enc == LSI4_GPU_ENC_BALANCED_DUAL_S4
                                   || s_enc == LSI4_GPU_ENC_UNSIGNED_MID_RISER) {
                            u32 blo = load_byte_safe_v3(planes_u32, planes_len, off_a + 36u + (lane64 >> 1u));
                            u32 ln = (blo >> ((lane64 & 1u) << 2u)) & 0xFu;
                            i32 s_hi = shl_i32_safe(sign_extend_i4(nib0), 4u);
                            qv_int = (s_enc == LSI4_GPU_ENC_MIXED_S4_U4)      ? (s_hi + (i32)ln)
                                   : (s_enc == LSI4_GPU_ENC_BALANCED_DUAL_S4) ? (s_hi + sign_extend_i4(ln))
                                                                              : (s_hi + sign_extend_i4(ln) + 136);
                        } else {
                            qv_int = (s_enc == LSI4_GPU_ENC_NF4_LUT_Q16) ? shl_i32_safe(decode_nf4_q16_level_i32(nib0), 1u)
                                   : (s_dt == LSI4_GPU_DTYPE_NVFP4)      ? decode_e2m1_twice_i32(nib0)
                                                                         : shl_i32_safe(sign_extend_i4(nib0), 1u);
                            qv_exp = -1;
                        }
                        mode = 3u;
                        break;
                    }
                    case LSI4_GPU_ENC_INT8_SCALED:
                    case LSI4_GPU_ENC_FP8_CAST: {
                        sc_bits = hdr0;
                        u32 b = load_byte_safe_v3(planes_u32, planes_len, off_a + 4u + lane64);
                        if (s_enc == LSI4_GPU_ENC_INT8_SCALED) {
                            qv_int = sign_extend_i8(b);
                            mode = 3u;
                        } else {
                            v_bits = decode_f8e4m3_to_f32_bits_int(b);
                            mode = 4u;
                        }
                        break;
                    }
                    case LSI4_GPU_ENC_COMPACT_DELTA_INT8: {
                        u32 bits_raw = hdr0 & 0xFFu;
                        u32 has_shift = bits_raw >> 7u;
                        u32 bits = bits_raw & 0x7Fu;
                        u32 base_b = (hdr0 >> 8u) & 0xFFu;
                        bool signed_i8 = (has_shift != 0u) || (native_dtype == LSI4_GPU_DTYPE_I8) || (s_dt == LSI4_GPU_DTYPE_I8);
                        i32 base_v = signed_i8 ? sign_extend_i8(base_b) : (i32)base_b;
                        qv_exp = (has_shift != 0u) ? sign_extend_i8((hdr0 >> 16u) & 0xFFu) : 0;
                        u32 hdr_len = 2u + has_shift;
                        u32 bit_pos = lane64 * bits;
                        u32 w = load_u32_safe_v3(planes_u32, planes_len, off_a + hdr_len + (bit_pos >> 3u));
                        u32 delta = (w >> (bit_pos & 7u)) & ((1u << bits) - 1u);
                        u32 raw_u8 = ((u32)base_v + delta) & 0xFFu;
                        qv_int = signed_i8 ? sign_extend_i8(raw_u8) : (i32)raw_u8;
                        v_bits = rne_i32_exp2_to_f32_bits_int(qv_int, qv_exp);
                        mode = 5u;
                        break;
                    }
                    default: {
                        break;
                    }
                }
                if (mode == 1u) {
                    v_bits = decode_raw_native_bits_at_v3(raw_u32, raw_len, raw_off, raw_idx, raw_dt);
                    mode = 5u;
                }
#if defined(__gfx1200__) || defined(__gfx1201__)
                done = 1u;
#endif
            }
        }
    }

    if (mode == 5u) {
        return v_bits;
    }
    if (mode == 2u) {
        return raw32_bits_to_f32_bits_by_dtype_int(raw_bits, native_dtype);
    }
    if (mode >= 3u) {
        if (mode == 3u) {
            v_bits = small_i32_exp2_to_f32_bits_int(qv_int, qv_exp);
        }
        u32 prod_bits = ieee_f32_mul_bits_int(v_bits, sc_bits);
        return (has_add != 0u) ? ieee_f32_add_bits_int(prod_bits, add_bits) : prod_bits;
    }
    return 0u;
}

static __attribute__((always_inline)) f32 decode_v3_block64_lane_f32(
    const u32* planes_u32,
    u32 planes_len,
    u32 off_a,
    u32 meta_a,
    u32 off_b,
    u32 meta_b,
    u32 native_dtype,
    u32 E_bits,
    u32 P_bits,
    u32 lane64,
    u32 include_plane_b,
    const u32* plane_b_u32 = nullptr,
    u32 plane_b_len = 0u
) {
    return u32_to_f32(decode_v3_block64_lane_f32_bits_int(
        planes_u32, planes_len, off_a, meta_a, off_b, meta_b,
        native_dtype, E_bits, P_bits, lane64, include_plane_b, plane_b_u32, plane_b_len));
}

// Resolve Plane-A / Plane-B block-64 directory offsets and decode one fallback element elem_idx
// (plus optional natural-domain Plane-B passthrough residual) in pure integer bitops.
static __attribute__((always_inline)) void decode_v3_fallback_block64_two_plane_lane_f32(
    const u32* planes_u32,
    u32 planes_len,
    const u32* plan_desc_u32,
    u32 native_dtype,
    u32 elem_idx,
    u32 include_plane_b,
    f32& out_w_a,
    u32& out_is_h64_a,
    f32& out_b_nat,
    bool& out_has_b_nat,
    u32& out_is_h64_b
) {
    u32 static_flags = (u32)__builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    bool has_plane_b = (include_plane_b != 0u) && ((static_flags & 1u) != 0u);
    u32 E_bits = 8u, P_bits = 7u;
    float_dtype_exp_mant_bits(native_dtype, E_bits, P_bits);

    const u32* b_u32 = planes_u32;
    u32 b_len = planes_len, b_base = 0u;
    resolve_v3_plane_b_view(planes_u32, planes_len, plan_desc_u32, b_u32, b_len, b_base);
    const u32* blk_dir_a_u32 = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO);
    const u32* blk_dir_b_u32 = has_plane_b
        ? load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO) : nullptr;

    u32 blk64 = elem_idx >> 6u;
    u32 lane64 = elem_idx & 63u;
    u32 off_a = (blk_dir_a_u32 != nullptr)
        ? blk_dir_a_u32[blk64 * 2u + 0u]
        : (plan_desc_u32[LSI4_V3_DESC_UNI_A_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_A_STRIDE]);
    u32 meta_a = (blk_dir_a_u32 != nullptr)
        ? blk_dir_a_u32[blk64 * 2u + 1u]
        : plan_desc_u32[LSI4_V3_DESC_UNI_A_META];
    u32 off_b = 0u, meta_b = LSI4_GPU_ENC_ZERO_SENTINEL;
    if (has_plane_b) {
        off_b = (blk_dir_b_u32 != nullptr)
            ? blk_dir_b_u32[blk64 * 2u + 0u]
            : (plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_B_STRIDE]);
        meta_b = (blk_dir_b_u32 != nullptr)
            ? blk_dir_b_u32[blk64 * 2u + 1u]
            : plan_desc_u32[LSI4_V3_DESC_UNI_B_META];
        off_b = (off_b >= b_base) ? (off_b - b_base) : 0u;
    }

    u32 enc_a = meta_a & LSI4_GPU_BLK_META_ENC_MASK;
    out_is_h64_a = (meta_a >> 11u) & 1u;
    bool need_b_nat = has_plane_b && enc_a != LSI4_GPU_ENC_SPLIT3_BF16
        && (meta_b & LSI4_GPU_BLK_META_ENC_MASK) == LSI4_GPU_ENC_PASSTHROUGH;
    u32 n_bp = need_b_nat ? 2u : 1u;
    #pragma clang loop unroll(disable)
    for (u32 bp = 0u; bp < n_bp; ++bp) {
        const u32* p_a = (bp == 0u) ? planes_u32 : b_u32;
        u32 l_a = (bp == 0u) ? planes_len : b_len;
        u32 o_a = (bp == 0u) ? off_a : off_b;
        u32 m_a = (bp == 0u) ? meta_a : meta_b;
        u32 o_b = (bp == 0u) ? off_b : 0u;
        u32 m_b = (bp == 0u) ? meta_b : LSI4_GPU_ENC_ZERO_SENTINEL;
        f32 v_bp = decode_v3_block64_lane_f32(
            p_a, l_a, o_a, m_a, o_b, m_b, native_dtype, E_bits, P_bits, lane64,
            (bp == 0u) ? include_plane_b : 0u, b_u32, b_len);
        if (bp == 0u) {
            out_w_a = v_bp;
        } else {
            out_b_nat = v_bp;
            out_has_b_nat = true;
            out_is_h64_b = (meta_b >> 11u) & 1u;
        }
    }
}

static __attribute__((always_inline)) f32 decode_embed_block64_lane_f32(
    const u32* planes_u32,
    u32 planes_len,
    u32 off_a,
    u32 meta_a,
    u32 off_b,
    u32 meta_b,
    u32 native_dtype,
    u32 E_bits,
    u32 P_bits,
    u32 lane64,
    const u32* plane_b_u32 = nullptr,
    u32 plane_b_len = 0u
) {
    const u32* b_u32 = (plane_b_u32 != nullptr) ? plane_b_u32 : planes_u32;
    u32 b_len = (plane_b_u32 != nullptr) ? plane_b_len : planes_len;
    u32 enc_a = opaque_u32_v(meta_a & LSI4_GPU_BLK_META_ENC_MASK);
    u32 mode = 0u;
    const u32* raw_u32 = planes_u32;
    u32 raw_len = planes_len;
    u32 raw_off = off_a;
    u32 raw_idx = lane64;
    u32 raw_dt = native_dtype;
    u32 raw_bits = 0u;

    if (enc_a == LSI4_GPU_ENC_PASSTHROUGH || enc_a == LSI4_GPU_ENC_BF16_CAST
        || enc_a == LSI4_GPU_ENC_F16_CAST || enc_a == LSI4_GPU_ENC_F32_CAST) {
        mode = 1u;
        raw_dt = (enc_a == LSI4_GPU_ENC_BF16_CAST) ? LSI4_GPU_DTYPE_BF16
               : ((enc_a == LSI4_GPU_ENC_F16_CAST) ? LSI4_GPU_DTYPE_F16
               : ((enc_a == LSI4_GPU_ENC_F32_CAST) ? LSI4_GPU_DTYPE_F32 : native_dtype));
    } else if (enc_a == LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ || enc_a == LSI4_GPU_ENC_SPLIT3_BF16) {
        u32 hdr = load_u32_safe_v3(planes_u32, planes_len, off_a);
        u32 e_max = hdr & 0xFFFFu;
        u32 hdr_flags = (hdr >> 16u) & 0xFFu;
        u32 esc_count = (hdr >> 24u) & 0xFFu;
        u32 de_bits = hdr_flags & 0x0Fu;
        bool has_z = (hdr_flags & 0x80u) != 0u;
        bool has_e = esc_count > 0u;
        u32 pos = off_a + 4u;
        u32 z_lo = has_z ? load_u32_safe_v3(planes_u32, planes_len, pos) : 0u;
        u32 z_hi = has_z ? load_u32_safe_v3(planes_u32, planes_len, pos + 4u) : 0u;
        pos += has_z ? 8u : 0u;
        u32 e_lo = has_e ? load_u32_safe_v3(planes_u32, planes_len, pos) : 0u;
        u32 e_hi = has_e ? load_u32_safe_v3(planes_u32, planes_len, pos + 4u) : 0u;
        pos += has_e ? 8u : 0u;
        if (mask64_test_bit_v3(z_lo, z_hi, lane64) == 0u) {
            u32 s_lo = z_lo | e_lo;
            u32 s_hi = z_hi | e_hi;
            u32 n_coded = 64u - ((u32)__builtin_popcount(s_lo) + (u32)__builtin_popcount(s_hi));
            bool is_esc = (mask64_test_bit_v3(e_lo, e_hi, lane64) != 0u);
            u32 coded_idx = lane64 - mask64_popcnt_below_v3(s_lo, s_hi, lane64);
            u32 esc_idx = mask64_popcnt_below_v3(e_lo, e_hi, lane64);
            if (enc_a == LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ) {
                u32 L_bits = 1u + de_bits + P_bits;
                if (is_esc) {
                    mode = 1u;
                    raw_off = pos + ((n_coded * L_bits + 7u) >> 3u);
                    raw_idx = esc_idx;
                } else {
                    u32 bit_pos = coded_idx * L_bits;
                    u32 w_m = load_u32_safe_v3(planes_u32, planes_len, pos + (bit_pos >> 3u)) >> (bit_pos & 7u);
                    u32 mant = w_m & ((1u << P_bits) - 1u);
                    u32 top_pos = bit_pos + P_bits;
                    u32 w_t = load_u32_safe_v3(planes_u32, planes_len, pos + (top_pos >> 3u)) >> (top_pos & 7u);
                    u32 de = w_t & ((1u << de_bits) - 1u);
                    u32 sign = (w_t >> de_bits) & 1u;
                    raw_bits = (sign << (E_bits + P_bits)) | ((e_max - de) << P_bits) | mant;
                    mode = 2u;
                }
            } else {
                u32 hi_m = 7u - de_bits;
                u32 lo_m = P_bits - hi_m;
                bool use_b = (meta_b & LSI4_GPU_BLK_META_ENC_MASK) != LSI4_GPU_ENC_ZERO_SENTINEL;
                if (is_esc) {
                    if (use_b) {
                        mode = 1u;
                        raw_u32 = b_u32;
                        raw_len = b_len;
                        raw_off = off_b + ((n_coded * lo_m + 7u) >> 3u);
                        raw_idx = esc_idx;
                    }
                } else {
                    u32 ba = load_byte_safe_v3(planes_u32, planes_len, pos + coded_idx);
                    u32 sign = (ba >> 7u) & 1u;
                    u32 de = (ba >> hi_m) & ((1u << de_bits) - 1u);
                    u32 mant_hi = ba & ((1u << hi_m) - 1u);
                    u32 bit_lo = coded_idx * lo_m;
                    u32 w_lo = load_u32_safe_v3(b_u32, b_len, off_b + (bit_lo >> 3u)) >> (bit_lo & 7u);
                    u32 b_part = (lo_m > 0u) ? (w_lo & ((1u << lo_m) - 1u)) : 0u;
                    u32 mid_part = (lo_m >= 1u) ? (1u << (lo_m - 1u)) : 0u;
                    u32 low_part = use_b ? b_part : mid_part;
                    raw_bits = (sign << (E_bits + P_bits)) | ((e_max - de) << P_bits) | (mant_hi << lo_m) | low_part;
                    mode = 2u;
                }
            }
        }
    }
    if (mode == 1u) {
        return u32_to_f32(decode_raw_native_bits_at_v3(raw_u32, raw_len, raw_off, raw_idx, raw_dt));
    }
    if (mode == 2u) {
        return u32_to_f32(raw32_bits_to_f32_bits_by_dtype_int(raw_bits, native_dtype));
    }
    return u32_to_f32(0u);
}

template <typename PtrT>
static __attribute__((always_inline)) i32 unpack_int_fp4_twice_i32(
    PtrT w_u32,
    u32 idx,
    u32 dtype_in
) {
    u32 dtype = __builtin_amdgcn_readfirstlane(dtype_in);
    bool is_8b = (dtype == LSI4_GPU_DTYPE_I8 || dtype == LSI4_GPU_DTYPE_U8);
    u32 w = w_u32[is_8b ? (idx >> 2u) : (idx >> 3u)];
    if (is_8b) {
        u32 b = (w >> ((idx & 3u) << 3u)) & 0xFFu;
        return shl_i32_safe((dtype == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b, 1u);
    }
    u32 nib = (w >> ((idx & 7u) << 2u)) & 0xFu;
    if (dtype == LSI4_GPU_DTYPE_NVFP4) {
        return decode_e2m1_twice_i32(nib);
    }
    return shl_i32_safe((dtype == LSI4_GPU_DTYPE_I4_PACKED) ? sign_extend_i4(nib) : (i32)nib, 1u);
}

static __attribute__((always_inline)) f32 apply_companion_scale_zp_v3(
    f32 raw_w,
    u32 rg,
    u32 kg,
    u32 M,
    u32 K,
    const u32* plan_desc_u32
) {
    const u32* scale_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_SCALE_PTR_LO);
    const u32* qzeros_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_QZEROS_PTR_LO);
    const u32* g_idx_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_G_IDX_PTR_LO);
    u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
    u32 scale_dtype = comp_cfg0 & 0xFFu;
    u32 zero_dtype = (comp_cfg0 >> 8u) & 0xFFu;
    u32 scale_mode = (comp_cfg0 >> 16u) & 0xFFu;
    bool gptq_v1_plus_one = ((comp_cfg0 >> 24u) & 1u) != 0u;
    u32 group_size_packed = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_GROUP_SIZE_PACKED]);
    u32 scale_cols = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_SCALE_COLS]);

    u32 gs = group_size_packed & 0xFFFFu;
    if (gs == 0u) gs = 16u;
    u32 g_col = (g_idx_u32 != nullptr) ? g_idx_u32[kg] : div_u32_pure_int(kg, gs);

    u32 wb = f32_to_u32_bits(raw_w);
    if (qzeros_u32 != nullptr && zero_dtype != 0u) {
        i32 zp2 = 0;
        if (scale_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) {
            u32 m8 = (M + 7u) >> 3u;
            u32 w = qzeros_u32[g_col * m8 + (rg >> 3u)];
            zp2 = shl_i32_safe((i32)((w >> ((rg & 7u) << 2u)) & 0xFu) + (gptq_v1_plus_one ? 1 : 0), 1u);
        } else {
            u32 z_idx = (scale_mode == LSI4_GPU_COMP_SCALE_PER_ROW || (scale_mode == LSI4_GPU_COMP_SCALE_NONE && scale_cols <= 1u))
                      ? rg : (rg * scale_cols + g_col);
            zp2 = unpack_int_fp4_twice_i32(qzeros_u32, z_idx, zero_dtype) + (gptq_v1_plus_one ? 2 : 0);
        }
        wb = ieee_f32_add_bits_int(wb, small_i32_exp2_to_f32_bits_int(-zp2, -1));
    }

    if (scale_u32 != nullptr && scale_mode != LSI4_GPU_COMP_SCALE_NONE) {
        u32 num_blks16 = (K + 15u) >> 4u;
        u32 s_idx = 0u;
        if (scale_mode == LSI4_GPU_COMP_SCALE_PER_ROW) s_idx = rg;
        else if (scale_mode == LSI4_GPU_COMP_SCALE_PER_BLK16 || scale_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4
                 || scale_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) s_idx = rg * num_blks16 + (kg >> 4u);
        else if (scale_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) {
            u32 bn = ((group_size_packed >> 16u) != 0u) ? (group_size_packed >> 16u) : gs;
            s_idx = div_u32_pure_int(rg, bn) * scale_cols + div_u32_pure_int(kg, gs);
        } else if (scale_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) s_idx = rg * scale_cols + g_col;
        else if (scale_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) s_idx = g_col * M + rg;
        wb = ieee_f32_mul_bits_int(wb, load_scale_val_f32_bits_int(scale_u32, s_idx, scale_dtype));
    }
    return u32_to_f32(wb);
}

template <typename PtrT>
static __attribute__((always_inline)) u32 eval_scaled_float_weight_f32_bits_int(
    PtrT w_u32,
    PtrT scale_u32,
    PtrT block_tiers_pk,
    f32 tensor_scale_s2,
    u32 rg,
    u32 kg,
    u32 M,
    u32 K,
    u32 num_blks16,
    u32 w_dtype,
    u32 scale_dtype,
    u32 scale_mode,
    u32 gs,
    u32 scale_cols,
    u32 active_tier
) {
    u32 blk_idx = rg * num_blks16 + (kg >> 4u);
    if (!block_matches_tier(block_tiers_pk, active_tier, blk_idx)) {
        return 0u;
    }
    u32 wb = load_float_elem_f32_bits_int(w_u32, rg * K + kg, w_dtype);
    u32 sb = f32_to_u32_bits(tensor_scale_s2);
    if (scale_u32 != nullptr && scale_mode != LSI4_GPU_COMP_SCALE_NONE) {
        u32 s_idx = 0u;
        if (scale_mode == LSI4_GPU_COMP_SCALE_PER_ROW) {
            s_idx = rg;
        } else if (scale_mode == LSI4_GPU_COMP_SCALE_PER_BLK16) {
            s_idx = blk_idx;
        } else if (scale_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) {
            u32 bn = ((gs >> 16u) != 0u) ? (gs >> 16u) : (gs & 0xFFFFu);
            u32 bk = ((gs & 0xFFFFu) != 0u) ? (gs & 0xFFFFu) : 1u;
            s_idx = div_u32_pure_int(rg, bn) * scale_cols + div_u32_pure_int(kg, bk);
        } else if (scale_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) {
            s_idx = rg * scale_cols + div_u32_pure_int(kg, gs);
        } else if (scale_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) {
            s_idx = div_u32_pure_int(kg, gs) * M + rg;
        }
        sb = ieee_f32_mul_bits_int(sb, load_scale_val_f32_bits_int(scale_u32, s_idx, scale_dtype));
    }
    return ieee_f32_mul_bits_int(wb, sb);
}

static __attribute__((always_inline)) f32 eval_scaled_float_weight_f32(
    const u32* w_u32,
    const u32* scale_u32,
    const u32* block_tiers_pk,
    f32 tensor_scale_s2,
    u32 rg,
    u32 kg,
    u32 M,
    u32 K,
    u32 num_blks16,
    u32 w_dtype,
    u32 scale_dtype,
    u32 scale_mode,
    u32 gs,
    u32 scale_cols,
    u32 active_tier
) {
    return u32_to_f32(eval_scaled_float_weight_f32_bits_int(
        w_u32, scale_u32, block_tiers_pk, tensor_scale_s2,
        rg, kg, M, K, num_blks16, w_dtype, scale_dtype, scale_mode, gs, scale_cols, active_tier));
}

template <typename PtrT>
static __attribute__((always_inline)) u32 eval_scaled_int_fp4_weight_f32_bits_int(
    PtrT w_u32,
    PtrT scale_u32,
    PtrT qzeros_u32,
    PtrT g_idx_u32,
    PtrT block_tiers_pk,
    f32 tensor_scale_s2,
    u32 rg,
    u32 kg,
    u32 K,
    u32 num_blks16,
    u32 w_dtype,
    u32 scale_dtype,
    u32 zero_dtype,
    u32 scale_mode,
    u32 gs,
    u32 scale_cols,
    u32 active_tier
) {
    u32 blk_idx = rg * num_blks16 + (kg >> 4u);
    if (!block_matches_tier(block_tiers_pk, active_tier, blk_idx)) {
        return 0u;
    }
    u32 sb = f32_to_u32_bits(tensor_scale_s2);
    u32 g_col = (g_idx_u32 != nullptr) ? g_idx_u32[kg] : div_u32_pure_int(kg, gs);
    if (scale_u32 != nullptr && scale_mode != LSI4_GPU_COMP_SCALE_NONE) {
        u32 s_idx = 0u;
        if (scale_mode == LSI4_GPU_COMP_SCALE_PER_ROW) {
            s_idx = rg;
        } else if (scale_mode == LSI4_GPU_COMP_SCALE_PER_BLK16 || scale_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4
                   || scale_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) {
            s_idx = blk_idx;
        } else if (scale_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) {
            s_idx = rg * scale_cols + g_col;
        }
        sb = ieee_f32_mul_bits_int(sb, load_scale_val_f32_bits_int(scale_u32, s_idx, scale_dtype));
    }
    u32 elem_idx = rg * K + kg;
    u32 w_bits = 0u;
    if (w_dtype == LSI4_GPU_DTYPE_NF4) {
        u32 nib = (w_u32[elem_idx >> 3u] >> ((elem_idx & 7u) << 2u)) & 0xFu;
        w_bits = decode_nf4_exact_to_f32_bits_int(nib);
    } else {
        i32 q2 = unpack_int_fp4_twice_i32(w_u32, elem_idx, w_dtype);
        if (qzeros_u32 != nullptr && zero_dtype != 0u) {
            u32 z_idx = (scale_mode == LSI4_GPU_COMP_SCALE_PER_ROW) ? rg : (rg * scale_cols + g_col);
            q2 -= unpack_int_fp4_twice_i32(qzeros_u32, z_idx, zero_dtype);
        }
        w_bits = small_i32_exp2_to_f32_bits_int(q2, -1);
    }
    return ieee_f32_mul_bits_int(w_bits, sb);
}

static __attribute__((always_inline)) f32 eval_scaled_int_fp4_weight_f32(
    const u32* w_u32,
    const u32* scale_u32,
    const u32* qzeros_u32,
    const u32* g_idx_u32,
    const u32* block_tiers_pk,
    f32 tensor_scale_s2,
    u32 rg,
    u32 kg,
    u32 K,
    u32 num_blks16,
    u32 w_dtype,
    u32 scale_dtype,
    u32 zero_dtype,
    u32 scale_mode,
    u32 gs,
    u32 scale_cols,
    u32 active_tier
) {
    return u32_to_f32(eval_scaled_int_fp4_weight_f32_bits_int(
        w_u32, scale_u32, qzeros_u32, g_idx_u32, block_tiers_pk, tensor_scale_s2,
        rg, kg, K, num_blks16, w_dtype, scale_dtype, zero_dtype, scale_mode, gs, scale_cols, active_tier));
}

template <typename PtrT>
static __attribute__((always_inline)) u32 eval_dual_int4_tier_weight_f32_bits_int(
    PtrT w_hi_u32,
    PtrT w_lo_u32,
    PtrT scale_u32,
    PtrT block_tiers_pk,
    f32 tensor_scale_s2,
    u32 rg,
    u32 kg,
    u32 K,
    u32 num_blks16,
    u32 scale_dtype,
    u32 variant,
    u32 active_tier
) {
    u32 elem_idx = rg * K + kg;
    u32 blk_idx = rg * num_blks16 + (kg >> 4u);
    if (!block_matches_tier(block_tiers_pk, active_tier, blk_idx)) {
        return 0u;
    }
    u32 s2_b = f32_to_u32_bits(tensor_scale_s2);
    if (variant == 5u) {
        u32 qw = w_hi_u32[elem_idx >> 2u];
        i32 q8 = sign_extend_i8((qw >> ((elem_idx & 3u) << 3u)) & 0xFFu);
        u32 em = (scale_u32[blk_idx >> 2u] >> ((blk_idx & 3u) << 3u)) & 0xFFu;
        return (em != 0u)
            ? ieee_f32_mul_bits_int(rne_i32_exp2_to_f32_bits_int(q8, (i32)em - 133), s2_b)
            : 0u;
    }
    u32 hi_nib = (w_hi_u32[elem_idx >> 3u] >> ((elem_idx & 7u) << 2u)) & 0xFu;
    i32 s_hi = sign_extend_i4(hi_nib);
    i32 q_twice = 0;
    i32 exp_adj = 0;
    if (variant == 4u) {
        q_twice = s_hi;
    } else {
        u32 lo_nib = (w_lo_u32[elem_idx >> 3u] >> ((elem_idx & 7u) << 2u)) & 0xFu;
        if (variant == 1u) {
            q_twice = shl_i32_safe(s_hi, 4u) + (i32)lo_nib;
        } else if (variant == 2u) {
            q_twice = shl_i32_safe(s_hi, 4u) + sign_extend_i4(lo_nib);
        } else {
            q_twice = shl_i32_safe(shl_i32_safe(s_hi, 4u) + sign_extend_i4(lo_nib), 1u) + 17;
            exp_adj = -1;
        }
    }
    u32 sc_b = (scale_u32 != nullptr) ? load_scale_val_f32_bits_int(scale_u32, blk_idx, scale_dtype) : 0x3F800000u;
    u32 w_sc_b = ieee_f32_mul_bits_int(small_i32_exp2_to_f32_bits_int(q_twice, exp_adj), sc_b);
    return ieee_f32_mul_bits_int(w_sc_b, s2_b);
}

static __attribute__((always_inline)) f32 eval_dual_int4_tier_weight_f32(
    const u32* w_hi_u32,
    const u32* w_lo_u32,
    const u32* scale_u32,
    const u32* block_tiers_pk,
    f32 tensor_scale_s2,
    u32 rg,
    u32 kg,
    u32 K,
    u32 num_blks16,
    u32 scale_dtype,
    u32 variant,
    u32 active_tier
) {
    return u32_to_f32(eval_dual_int4_tier_weight_f32_bits_int(
        w_hi_u32, w_lo_u32, scale_u32, block_tiers_pk, tensor_scale_s2,
        rg, kg, K, num_blks16, scale_dtype, variant, active_tier));
}

#endif // LSI4_GPU_AMD_INTEGER_FLOAT_BIJECTIONS_HPP
