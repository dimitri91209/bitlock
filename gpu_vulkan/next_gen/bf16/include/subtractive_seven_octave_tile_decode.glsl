// SPDX-License-Identifier: Apache-2.0
// Mode-0 Aligned Pure-ALU Quad-SWAR Subtractive Seven-Octave Pass 1A Half-Tile Decoder
//   Used by: gemm_subtractive_seven_octave_dual_window_verify_coop.comp,
//            gemm_subtractive_seven_octave_n16_verify_coop.comp,
//            moe_gemm_3d_subtractive_seven_octave_dual_window_coop.comp
//            (included after primary_weight_buf, secondary_weight_buf, and shared_pool declarations).
//   Calls:   subtractive_seven_octave_abi.glsl, subtractive_radix128_common.glsl
//   Proofs:  proofs/LosslessSparseInt4/NextGenSubtractiveRadix128.lean,
//            proofs/LosslessSparseInt4/NextGenSubtractiveSevenOctaveSpec.lean (Theorems 1-12b)
//   Architecture (Core Rules 1, 2, 4, 13, 14):
//     - ZERO lookup tables, ZERO bitCount in Phase B deposits (100% pure-ALU 0xE994A550u SWAR prefix-shift
//       deposit matching Lean Theorem 12b: zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact).
//     - Two-phase VGPR-lean Quad-SWAR decode (`Pass A: W_high` -> `subgroupBarrier()` -> `Pass B: W_low [+ W_diff]`)
//       so `quotient` & escape live ranges never overlap `bit4/bit3/bit2/low_pair` stream windows (`-10` Pre-Sched VGPRs).
#ifndef NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_TILE_DECODE_GLSL
#define NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_TILE_DECODE_GLSL

// Extract an unaligned 32-bit window across two adjacent u32 words (sentinel-safe via +2 trailing 0u words).
// Exact for all bit_shift in [0..31] with zero shift-UB and zero branch/cndmask:
//   bit_shift == 0: (word_high << 31u) << 1u == 0u; bit_shift in [1..31]: == word_high << (32u - bit_shift).
uint extract_unaligned_u32_window(uint word_low, uint word_high, uint bit_shift) {
    uint shift_clamped = bit_shift & 31u;
    return (word_low >> shift_clamped) | ((word_high << (31u - shift_clamped)) << 1u);
}

// 3-step SWAR dense mask collapse packing bit 4*i of an 0x11111111 mask word into bit i (0..7)
// (Theorem 12 Part 1: collapseEightNibbleLsbToByte).
uint collapse_eight_nibble_lsb_to_byte(uint nibble_mask_word) {
    uint step1 = (nibble_mask_word | (nibble_mask_word >> 3u)) & 0x03030303u;
    uint step2 = (step1 | (step1 >> 6u)) & 0x000F000Fu;
    return (step2 | (step2 >> 12u)) & 0xFFu;
}

// Compute 8-lane effective_quotient cutoff masks (<16, <8, <4, <2) and raw 0x11111111u escape nibble mask
// (q == 15) in borrow-free 8-nibble SWAR arithmetic (Theorem 12 Part 1). Deferring escape collapse to the
// rare `wave_has_esc` branch saves 18 VALU ops per half-tile on non-escaping tiles.
void build_subtractive_eight_nibble_masks_raw_esc(
    uint quotient_word,
    uint residual_word,
    out uint bit4_mask8,
    out uint bit3_mask8,
    out uint bit2_mask8,
    out uint low_pair_mask8,
    out uint escape_nib_mask
) {
    uint residual_sign_nib = (residual_word >> 3u) & 0x11111111u;
    uint inv_adjusted_q    = ~(quotient_word - residual_sign_nib);
    uint mask_bit4_nib     = (inv_adjusted_q >> 3u) & 0x11111111u;
    uint mask_bit3_nib     = mask_bit4_nib & (inv_adjusted_q >> 2u);
    uint mask_bit2_nib     = mask_bit3_nib & (inv_adjusted_q >> 1u);
    uint mask_low_pair_nib = mask_bit2_nib & inv_adjusted_q;
    escape_nib_mask        = quotient_word & (quotient_word >> 1u) & (quotient_word >> 2u)
                           & (quotient_word >> 3u) & 0x11111111u;
    bit4_mask8      = collapse_eight_nibble_lsb_to_byte(mask_bit4_nib);
    bit3_mask8      = collapse_eight_nibble_lsb_to_byte(mask_bit3_nib);
    bit2_mask8      = collapse_eight_nibble_lsb_to_byte(mask_bit2_nib);
    low_pair_mask8  = collapse_eight_nibble_lsb_to_byte(mask_low_pair_nib);
}

void build_subtractive_eight_nibble_masks(
    uint quotient_word,
    uint residual_word,
    out uint bit4_mask8,
    out uint bit3_mask8,
    out uint bit2_mask8,
    out uint low_pair_mask8,
    inout uint escape_count
) {
    uint escape_nib_mask;
    build_subtractive_eight_nibble_masks_raw_esc(
        quotient_word, residual_word, bit4_mask8, bit3_mask8, bit2_mask8, low_pair_mask8, escape_nib_mask
    );
    escape_count += uint(bitCount(escape_nib_mask));
}

// Theorem 12b (`zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact`, 0 LUTs):
// Exact `zeroBitCountDeposit1BitSwar4`: nibble (mask4 & 7) of 0xE994A550u packs (shift_lane2 | (shift_lane3 << 2)).
// Uses 1-cycle `v_bcnt_u32_b32(mask4)` for stream advance to break dependency on `shift_nibble`.
uint deposit_and_advance_four_1bit_lanes_pure_alu(uint mask4, inout uint stream_bits) {
    uint shift_nibble = 0xE994A550u >> ((mask4 & 7u) << 2u);
    uint shift_lane1  = mask4 & 1u;
    uint shift_lane2  = shift_nibble & 3u;
    uint shift_lane3  = (shift_nibble >> 2u) & 3u;
    uint stream_low4  = stream_bits & 0xFu;
    uint spread       = stream_low4
                      | ((stream_low4 >> shift_lane1) << 8u)
                      | ((stream_low4 >> shift_lane2) << 16u)
                      | ((stream_low4 >> shift_lane3) << 24u);
    stream_bits     >>= uint(bitCount(mask4));
    return spread & spread_nibble_to_bytes01(mask4);
}

// Theorem 12b (`zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact`, 0 LUTs):
// Exact `zeroBitCountDeposit2BitSwar8`: 4-lane 2-bit stream deposit into bytes {0..3} + 2*popcount4(mask4) advance.
uint deposit_and_advance_four_2bit_lanes_pure_alu(uint mask4, inout uint stream_bits) {
    uint shift_nibble = 0xE994A550u >> ((mask4 & 7u) << 2u);
    uint shift_lane1  = (mask4 & 1u) << 1u;
    uint shift_lane2  = (shift_nibble & 3u) << 1u;
    uint shift_lane3  = ((shift_nibble >> 2u) & 3u) << 1u;
    uint stream_low8  = stream_bits & 0xFFu;
    uint spread       = stream_low8
                      | ((stream_low8 >> shift_lane1) << 8u)
                      | ((stream_low8 >> shift_lane2) << 16u)
                      | ((stream_low8 >> shift_lane3) << 24u);
    stream_bits     >>= (uint(bitCount(mask4)) << 1u);
    uint mask_bytes01 = spread_nibble_to_bytes01(mask4);
    return spread & (mask_bytes01 * 3u);
}

// Pure-ALU unescaped Phase-A high-limb decode for 4 weights (1 quad, 0 LUTs, 0 escape branches).
uint decode_subtractive_high_quad_no_escape(uint quotient16, uint residual16, uint sign_nibble4) {
    uint sign_mask4         = expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_nibble4));
    uint q_spread_half      = (quotient16 & 0x00FFu) | ((quotient16 & 0xFF00u) << 8u);
    uint quotient_shl2      = ((q_spread_half & 0x000F000Fu) << 2u) | ((q_spread_half & 0x00F000F0u) << 6u);
    uint r_spread_half      = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
    uint residual_hi2_bytes = ((r_spread_half >> 2u) & 0x00030003u) | ((r_spread_half << 2u) & 0x03000300u);
    uint mag_high4          = quotient_shl2 + (residual_hi2_bytes ^ 0x02020202u) - 0x02020202u;
    return swar_borrow_free_neg4(mag_high4, sign_mask4);
}

// Pure-ALU Phase-B low [+ optional diff] decode for 4 weights (1 quad, 0 LUTs, 0 v_bcnt, 0 branches).
void decode_subtractive_low_diff_quad(
    uint residual16,
    uint sign_nibble4,
    uint bit4_mask4,
    uint bit3_mask4,
    uint bit2_mask4,
    uint low_pair_mask4,
    uint packed_high,
    uint lds_low_off,
    uint lds_diff_off,
    bool has_any_stream,
    bool write_wave_diff,
    inout uint bits_bit4,
    inout uint bits_bit3,
    inout uint bits_bit2,
    inout uint bits_low_pair
) {
    uint sign_mask4    = expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_nibble4));
    uint r_spread_half = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
    uint mag_low4      = ((r_spread_half & 0x00030003u) << 5u) | ((r_spread_half & 0x00300030u) << 9u);

    // 100% straight-line branchless 0-v_bcnt Theorem 12b 0xE994A550u SWAR deposit across all 4 streams
    // (exact no-op when mask4 == 0u; lets ACO freely interleave all 4 independent streams with 0 EXEC/branch stalls).
    if (has_any_stream) {
        mag_low4 |= deposit_and_advance_four_1bit_lanes_pure_alu(bit4_mask4, bits_bit4) << 4u;
        mag_low4 |= deposit_and_advance_four_1bit_lanes_pure_alu(bit3_mask4, bits_bit3) << 3u;
        mag_low4 |= deposit_and_advance_four_1bit_lanes_pure_alu(bit2_mask4, bits_bit2) << 2u;
        mag_low4 |= deposit_and_advance_four_2bit_lanes_pure_alu(low_pair_mask4, bits_low_pair);
    }

    uint packed_low = swar_borrow_free_neg4(mag_low4, sign_mask4);
    shared_pool[lds_low_off] = packed_low;
    if (write_wave_diff) {
        shared_pool[lds_diff_off] = swar_sub_sint8x4_carry_free(packed_high, packed_low);
    }
}

// Pack all 4 cutoff masks (bit4=bit0, bit3=bit1, bit2=bit2, low_pair=bit3 per nibble) + raw escape nibble mask
// directly in 32-bit nibble-aligned form (0 collapse_eight_nibble_lsb_to_byte calls on Wave32 fast path).
void build_subtractive_packed_nibble_masks_raw_esc(
    uint quotient_word,
    uint residual_word,
    out uint packed_four_masks,
    out uint escape_nib_mask
) {
    uint residual_sign_nib = (residual_word >> 3u) & 0x11111111u;
    uint inv_adjusted_q    = ~(quotient_word - residual_sign_nib);
    uint mask_bit4_nib     = (inv_adjusted_q >> 3u) & 0x11111111u;
    uint mask_bit3_nib     = mask_bit4_nib & (inv_adjusted_q >> 2u);
    uint mask_bit2_nib     = mask_bit3_nib & (inv_adjusted_q >> 1u);
    uint mask_low_pair_nib = mask_bit2_nib & inv_adjusted_q;
    escape_nib_mask        = quotient_word & (quotient_word >> 1u) & (quotient_word >> 2u)
                           & (quotient_word >> 3u) & 0x11111111u;
    packed_four_masks      = mask_bit4_nib
                           | (mask_bit3_nib     << 1u)
                           | (mask_bit2_nib     << 2u)
                           | (mask_low_pair_nib << 3u);
}

// Deposit 4 1-bit stream lanes directly into dst at bit positions {dst_bit_pos, +8, +16, +24},
// reading per-weight enable bits directly from nibble-packed masks at stride 4 (0 LUTs, 0 multiply, 0 popcount).
void deposit_four_1bit_nibble_strided(
    uint packed_masks,
    uint mask_bit_offset,
    uint dst_bit_pos,
    inout uint stream_bits,
    inout uint dst
) {
    uint lane0_on = bitfieldExtract(packed_masks, int(mask_bit_offset),       1);
    dst |= (stream_bits & lane0_on) << dst_bit_pos;
    stream_bits >>= lane0_on;
    uint lane1_on = bitfieldExtract(packed_masks, int(mask_bit_offset + 4u),  1);
    dst |= (stream_bits & lane1_on) << (dst_bit_pos + 8u);
    stream_bits >>= lane1_on;
    uint lane2_on = bitfieldExtract(packed_masks, int(mask_bit_offset + 8u),  1);
    dst |= (stream_bits & lane2_on) << (dst_bit_pos + 16u);
    stream_bits >>= lane2_on;
    uint lane3_on = bitfieldExtract(packed_masks, int(mask_bit_offset + 12u), 1);
    dst |= (stream_bits & lane3_on) << (dst_bit_pos + 24u);
    stream_bits >>= lane3_on;
}

// Deposit 4 2-bit stream lanes directly into dst bytes {0, 1, 2, 3}, reading per-weight enable bits
// directly from nibble-packed masks at stride 4 (0 LUTs, 0 multiply, 0 popcount).
void deposit_four_2bit_nibble_strided(
    uint packed_masks,
    uint mask_bit_offset,
    inout uint stream_bits,
    inout uint dst
) {
    uint lane0_on = bitfieldExtract(packed_masks, int(mask_bit_offset),       1);
    dst |= stream_bits & (lane0_on * 3u);
    stream_bits >>= (lane0_on << 1u);
    uint lane1_on = bitfieldExtract(packed_masks, int(mask_bit_offset + 4u),  1);
    dst |= (stream_bits & (lane1_on * 3u)) << 8u;
    stream_bits >>= (lane1_on << 1u);
    uint lane2_on = bitfieldExtract(packed_masks, int(mask_bit_offset + 8u),  1);
    dst |= (stream_bits & (lane2_on * 3u)) << 16u;
    stream_bits >>= (lane2_on << 1u);
    uint lane3_on = bitfieldExtract(packed_masks, int(mask_bit_offset + 12u), 1);
    dst |= (stream_bits & (lane3_on * 3u)) << 24u;
    stream_bits >>= (lane3_on << 1u);
}

// Pure-ALU Phase-B low [+ optional diff] decode for 4 weights reading nibble-packed masks directly.
void decode_subtractive_low_diff_quad_packed(
    uint residual16,
    uint sign_nibble4,
    uint packed_masks16,
    uint packed_high,
    uint lds_low_off,
    uint lds_diff_off,
    bool has_any_stream,
    bool write_wave_diff,
    inout uint bits_bit4,
    inout uint bits_bit3,
    inout uint bits_bit2,
    inout uint bits_low_pair
) {
    uint sign_mask4    = expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_nibble4));
    uint r_spread_half = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
    uint mag_low4      = ((r_spread_half & 0x00030003u) << 5u) | ((r_spread_half & 0x00300030u) << 9u);

    if (has_any_stream) {
        deposit_four_1bit_nibble_strided(packed_masks16, 0u, 4u, bits_bit4, mag_low4);
        deposit_four_1bit_nibble_strided(packed_masks16, 1u, 3u, bits_bit3, mag_low4);
        deposit_four_1bit_nibble_strided(packed_masks16, 2u, 2u, bits_bit2, mag_low4);
        deposit_four_2bit_nibble_strided(packed_masks16, 3u, bits_low_pair, mag_low4);
    }

    uint packed_low = swar_borrow_free_neg4(mag_low4, sign_mask4);
    shared_pool[lds_low_off] = packed_low;
    if (write_wave_diff) {
        shared_pool[lds_diff_off] = swar_sub_sint8x4_carry_free(packed_high, packed_low);
    }
}

// Fast-path two-phase pure-ALU Quad-SWAR decoder for one aligned 16x32 half-tile (Mode 0 PrimaryDense).
// Writes signed SINT8x4 limbs directly to wave_high_lds_base, wave_low_lds_base, and (when write_wave_diff) wave_diff_lds_base.
void decode_subtractive_half_tile_quad_swar_to_lds_impl(
    uint k_half,
    uint buf1_body,
    uint esc_base,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint lane_idx,
    uint last_lane,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint wave_diff_lds_base,
    bool write_wave_diff,
    inout uint esc_bit_cursor,
    inout uint bit4_bit_cursor,
    inout uint bit3_bit_cursor,
    inout uint bit2_bit_cursor,
    inout uint low_pair_bit_cursor
) {
    if (SPEC_SG_SIZE == 32u) {
        uint buf2_last_word = max(secondary_weight_buf.data.length(), 1u) - 1u;
        uint quotient_off   = buf1_body + k_half * 64u + (lane_idx << 1u);
        uint residual_off   = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
        uint sign_off       = buf1_body + 128u + k_half * 16u + (lane_idx >> 1u);
        uint lp_word_off    = low_pair_bit_cursor >> 5u;
        uint lp_start       = low_pair_base + lp_word_off;
        uint b4_start       = bit4_base + (bit4_bit_cursor >> 5u);
        uint b3_start       = bit3_base + (bit3_bit_cursor >> 5u);
        uint b2_start       = bit2_base + (bit2_bit_cursor >> 5u);

        // Single branchless unbroken VMEM s_clause for ALL half-tile streams:
        // Issue quotient, residual, and sign FIRST so they return while bit4/bit3/bit2/low_pair
        // preloads stay in flight during mask construction. Fixed in-tile caps (17 for b4/b3/b2,
        // 31 for lp, clamped by buf2_last_word) eliminate ~45 SALU/VALU + 14 s_wait_alu + 1 SMEM
        // per half-tile while staying within the active tile / next-tile L2 cache lines.
        uint quotient_lo    = primary_weight_buf.data[quotient_off];
        uint quotient_hi    = primary_weight_buf.data[quotient_off + 1u];
        uint residual_lo    = secondary_weight_buf.data[residual_off];
        uint residual_hi    = secondary_weight_buf.data[residual_off + 1u];
        uint sign_word_raw  = primary_weight_buf.data[sign_off];

        uint clamped_stream_word_offset = min(lane_idx, 17u);
        uint preload_lp                 = secondary_weight_buf.data[min(lp_start + lane_idx, buf2_last_word)];
        uint preload_b4                 = secondary_weight_buf.data[min(b4_start + clamped_stream_word_offset, buf2_last_word)];
        uint preload_b3                 = secondary_weight_buf.data[min(b3_start + clamped_stream_word_offset, buf2_last_word)];
        uint preload_b2                 = secondary_weight_buf.data[min(b2_start + clamped_stream_word_offset, buf2_last_word)];

        uint packed_masks_lo, packed_masks_hi, escape_nibble_mask_lo, escape_nibble_mask_hi;
        build_subtractive_packed_nibble_masks_raw_esc(quotient_lo, residual_lo, packed_masks_lo, escape_nibble_mask_lo);
        build_subtractive_packed_nibble_masks_raw_esc(quotient_hi, residual_hi, packed_masks_hi, escape_nibble_mask_hi);
        uint packed_escape_nibble_masks = escape_nibble_mask_lo | (escape_nibble_mask_hi << 1u);

        // Phase A: Scan low_pair + escape, shuffle coalesced low_pair window in-register only when active,
        // decode unescaped W_high straight-line (killing quotient_lo/hi immediately!), then patch rare escapes!
        uint low_pair_nibble_mask_lo       = (packed_masks_lo >> 3u) & 0x11111111u;
        uint low_pair_nibble_mask_hi       = (packed_masks_hi >> 3u) & 0x11111111u;
        uint combined_low_pair_nibble_bits = low_pair_nibble_mask_lo | (low_pair_nibble_mask_hi << 1u);
        uint packed_pair_escape            = (uint(bitCount(combined_low_pair_nibble_bits)) << 1u)
                                           | ((uint(bitCount(packed_escape_nibble_masks)) * 5u) << 11u);
        uint inclusive_pair_escape = subgroupInclusiveAdd(packed_pair_escape);
        uint exclusive_pair_escape = inclusive_pair_escape - packed_pair_escape;
        uint total_pair_escape     = subgroupBroadcast(inclusive_pair_escape, last_lane);

        uint total_lp_bits  = total_pair_escape & 0x7FFu;
        uint total_esc_bits = total_pair_escape >> 11u;
        bool wave_has_esc   = (total_esc_bits != 0u);

        uint sign_bits16 = (sign_word_raw >> ((lane_idx & 1u) << 4u)) & 0xFFFFu;

        // Compute Phase-B bit4/bit3/bit2 scan in the SAME basic block as the preloads so NIR/ACO issues
        // ALL 7 VMEM loads (quotient, residual, sign, preload_lp, preload_b4/b3/b2) in ONE overlapped round-trip
        // instead of sinking preload_lp & preload_b4/b3/b2 into 2 separate serial VMEM stalls!
        uint combined_bit4_nibble_bits = (packed_masks_lo & 0x11111111u) | ((packed_masks_hi & 0x11111111u) << 1u);
        uint combined_bit3_nibble_bits = ((packed_masks_lo >> 1u) & 0x11111111u) | (((packed_masks_hi >> 1u) & 0x11111111u) << 1u);
        uint combined_bit2_nibble_bits = ((packed_masks_lo >> 2u) & 0x11111111u) | (((packed_masks_hi >> 2u) & 0x11111111u) << 1u);
        uint packed_bit4_bit3_bit2     = uint(bitCount(combined_bit4_nibble_bits))
                                       | (uint(bitCount(combined_bit3_nibble_bits)) << 10u)
                                       | (uint(bitCount(combined_bit2_nibble_bits)) << 20u);
        uint inclusive_bit4_bit3_bit2 = subgroupInclusiveAdd(packed_bit4_bit3_bit2);
        uint exclusive_bit4_bit3_bit2 = inclusive_bit4_bit3_bit2 - packed_bit4_bit3_bit2;
        uint total_bit4_bit3_bit2     = subgroupBroadcast(inclusive_bit4_bit3_bit2, last_lane);

        uint total_b4_bits = total_bit4_bit3_bit2 & 0x3FFu;
        uint total_b3_bits = (total_bit4_bit3_bit2 >> 10u) & 0x3FFu;
        uint total_b2_bits = (total_bit4_bit3_bit2 >> 20u) & 0x3FFu;
        bool wave_has_b4   = (total_b4_bits != 0u);

        // Issue ALL 8 subgroupShuffles (lp, b4, b3, b2) BEFORE any branch (including preload_lp_32)
        // so preload_lp/b4/b3/b2 are consumed and die in BB0 -> 1 single overlapped VMEM round-trip!
        uint rel_lp     = (low_pair_bit_cursor & 31u) + (exclusive_pair_escape & 0x7FFu);
        uint w_lp       = rel_lp >> 5u;
        uint lp_lo      = subgroupShuffle(preload_lp, w_lp);
        uint lp_hi_shuf = subgroupShuffle(preload_lp, min(w_lp + 1u, last_lane));

        uint rel_b4     = (bit4_bit_cursor & 31u) + (exclusive_bit4_bit3_bit2 & 0x3FFu);
        uint w_b4       = rel_b4 >> 5u;
        uint rel_b3     = (bit3_bit_cursor & 31u) + ((exclusive_bit4_bit3_bit2 >> 10u) & 0x3FFu);
        uint w_b3       = rel_b3 >> 5u;
        uint rel_b2     = (bit2_bit_cursor & 31u) + ((exclusive_bit4_bit3_bit2 >> 20u) & 0x3FFu);
        uint w_b2       = rel_b2 >> 5u;
        uint b4_lo      = subgroupShuffle(preload_b4, w_b4);
        uint b4_hi      = subgroupShuffle(preload_b4, w_b4 + 1u);
        uint b3_lo      = subgroupShuffle(preload_b3, w_b3);
        uint b3_hi      = subgroupShuffle(preload_b3, w_b3 + 1u);
        uint b2_lo      = subgroupShuffle(preload_b2, w_b2);
        uint b2_hi      = subgroupShuffle(preload_b2, w_b2 + 1u);
        uint bits_bit4  = extract_unaligned_u32_window(b4_lo, b4_hi, rel_b4 & 31u);
        uint bits_bit3  = extract_unaligned_u32_window(b3_lo, b3_hi, rel_b3 & 31u);
        uint bits_bit2  = extract_unaligned_u32_window(b2_lo, b2_hi, rel_b2 & 31u);
        bit4_bit_cursor += total_b4_bits;
        bit3_bit_cursor += total_b3_bits;
        bit2_bit_cursor += total_b2_bits;

        uint preload_lp_32 = (((low_pair_bit_cursor & 31u) + total_lp_bits) > 1024u)
            ? subgroupBroadcastFirst(secondary_weight_buf.data[min(lp_start + 32u, buf2_last_word)]) : 0u;
        uint lp_hi         = (w_lp == last_lane) ? preload_lp_32 : lp_hi_shuf;
        uint bits_low_pair = extract_unaligned_u32_window(lp_lo, lp_hi, rel_lp & 31u);
        low_pair_bit_cursor += total_lp_bits;

        uint high0 = 0u, high1 = 0u, high2 = 0u, high3 = 0u;
        if (!wave_has_esc) {
            // Fast path (zero escapes in wave): straight-line unrolled Phase A -> LDS (+ VGPRs only when write_wave_diff)
            uint lds_a_base = lane_idx << 2u;
            uint quad_high0 = decode_subtractive_high_quad_no_escape(quotient_lo & 0xFFFFu, residual_lo & 0xFFFFu, sign_bits16 & 0xFu);
            uint quad_high1 = decode_subtractive_high_quad_no_escape(quotient_lo >> 16u,    residual_lo >> 16u,    (sign_bits16 >> 4u) & 0xFu);
            uint quad_high2 = decode_subtractive_high_quad_no_escape(quotient_hi & 0xFFFFu, residual_hi & 0xFFFFu, (sign_bits16 >> 8u) & 0xFu);
            uint quad_high3 = decode_subtractive_high_quad_no_escape(quotient_hi >> 16u,    residual_hi >> 16u,    sign_bits16 >> 12u);
            shared_pool[wave_high_lds_base + lds_a_base + 0u] = quad_high0;
            shared_pool[wave_high_lds_base + lds_a_base + 1u] = quad_high1;
            shared_pool[wave_high_lds_base + lds_a_base + 2u] = quad_high2;
            shared_pool[wave_high_lds_base + lds_a_base + 3u] = quad_high3;
            if (write_wave_diff) {
                high0 = quad_high0;
                high1 = quad_high1;
                high2 = quad_high2;
                high3 = quad_high3;
            }
        } else {
            // Sparse escape path: store unescaped W_high first so quotient_lo/hi DIE and high0..high3 are NOT live during escape loop!
            uint lds_e_base = lane_idx << 2u;
            shared_pool[wave_high_lds_base + lds_e_base + 0u] = decode_subtractive_high_quad_no_escape(quotient_lo & 0xFFFFu, residual_lo & 0xFFFFu, sign_bits16 & 0xFu);
            shared_pool[wave_high_lds_base + lds_e_base + 1u] = decode_subtractive_high_quad_no_escape(quotient_lo >> 16u,    residual_lo >> 16u,    (sign_bits16 >> 4u) & 0xFu);
            shared_pool[wave_high_lds_base + lds_e_base + 2u] = decode_subtractive_high_quad_no_escape(quotient_hi & 0xFFFFu, residual_hi & 0xFFFFu, (sign_bits16 >> 8u) & 0xFu);
            shared_pool[wave_high_lds_base + lds_e_base + 3u] = decode_subtractive_high_quad_no_escape(quotient_hi >> 16u,    residual_hi >> 16u,    sign_bits16 >> 12u);
            subgroupBarrier();

            uint escape_bit = esc_bit_cursor + (exclusive_pair_escape >> 11u);
            esc_bit_cursor += total_esc_bits;
            if (packed_escape_nibble_masks != 0u) {
                uint lane_escape_mask16 = collapse_eight_nibble_lsb_to_byte(packed_escape_nibble_masks & 0x11111111u)
                                        | (collapse_eight_nibble_lsb_to_byte((packed_escape_nibble_masks >> 1u) & 0x11111111u) << 8u);
                uint escape_word = esc_base + (escape_bit >> 5u);
                uint bits_escape = extract_unaligned_u32_window(
                    primary_weight_buf.data[escape_word], primary_weight_buf.data[escape_word + 1u], escape_bit & 31u
                );
                uint escape_slots_rem = 6u;
                uint rem_esc = lane_escape_mask16;
                [[dont_unroll]] while (rem_esc != 0u) {
                    uint w_idx = uint(findLSB(rem_esc));
                    rem_esc   &= (rem_esc - 1u);
                    uint esc5  = bits_escape & 0x1Fu;
                    bits_escape >>= 5u;
                    escape_slots_rem -= 1u;
                    if (escape_slots_rem == 0u && rem_esc != 0u) {
                        escape_bit += 30u;
                        uint refill_word = esc_base + (escape_bit >> 5u);
                        bits_escape = extract_unaligned_u32_window(
                            primary_weight_buf.data[refill_word], primary_weight_buf.data[refill_word + 1u], escape_bit & 31u
                        );
                        escape_slots_rem = 6u;
                    }
                    uint byte_shift = (w_idx & 3u) << 3u;
                    uint quad_i     = w_idx >> 2u;
                    uint lds_w_off  = wave_high_lds_base + lds_e_base + quad_i;
                    uint old_word   = shared_pool[lds_w_off];
                    uint delta_u8   = (((sign_bits16 >> w_idx) & 1u) != 0u) ? (0u - (esc5 << 2u)) : (esc5 << 2u);
                    uint new_byte   = (((old_word >> byte_shift) & 0xFFu) + delta_u8) & 0xFFu;
                    shared_pool[lds_w_off] = (old_word & ~(0xFFu << byte_shift)) | (new_byte << byte_shift);
                }
            }
            if (write_wave_diff) {
                high0 = shared_pool[wave_high_lds_base + lds_e_base + 0u];
                high1 = shared_pool[wave_high_lds_base + lds_e_base + 1u];
                high2 = shared_pool[wave_high_lds_base + lds_e_base + 2u];
                high3 = shared_pool[wave_high_lds_base + lds_e_base + 3u];
            }
        }

        // Scheduling fence: kill quotient_lo/hi, bits_escape, escape_bit, escape_slots_rem before Phase B!
        subgroupBarrier();

        // 2x-unrolled Phase B: 100% straight-line branchless 0-v_bcnt VALU when wave_has_b4 (99.9%+ of tiles),
        // or 1-cycle scalar skip to compact residual-only loop when !wave_has_b4 (0 inner branches, 0 EXEC churn!).
        uint lds_b_base = lane_idx << 2u;
        if (wave_has_b4) {
            [[dont_unroll]] for (uint quad_pair_idx = 0u; quad_pair_idx < 2u; ++quad_pair_idx) {
                uint quad_lds_offset = lds_b_base + (quad_pair_idx << 1u);
                decode_subtractive_low_diff_quad_packed(
                    residual_lo & 0xFFFFu, sign_bits16 & 0xFu,
                    packed_masks_lo,
                    high0, wave_low_lds_base + quad_lds_offset, wave_diff_lds_base + quad_lds_offset,
                    true, write_wave_diff,
                    bits_bit4, bits_bit3, bits_bit2, bits_low_pair
                );
                decode_subtractive_low_diff_quad_packed(
                    residual_lo >> 16u, (sign_bits16 >> 4u) & 0xFu,
                    packed_masks_lo >> 16u,
                    high1, wave_low_lds_base + quad_lds_offset + 1u, wave_diff_lds_base + quad_lds_offset + 1u,
                    true, write_wave_diff,
                    bits_bit4, bits_bit3, bits_bit2, bits_low_pair
                );
                if (write_wave_diff) {
                    high0 = high2;
                    high1 = high3;
                }
                residual_lo     = residual_hi;
                sign_bits16   >>= 8u;
                packed_masks_lo = packed_masks_hi;
            }
        } else {
            [[dont_unroll]] for (uint quad_idx = 0u; quad_idx < 4u; ++quad_idx) {
                uint quad_lds_offset = lds_b_base + quad_idx;
                decode_subtractive_low_diff_quad(
                    residual_lo & 0xFFFFu, sign_bits16 & 0xFu, 0u, 0u, 0u, 0u,
                    high0, wave_low_lds_base + quad_lds_offset, wave_diff_lds_base + quad_lds_offset,
                    false, write_wave_diff,
                    bits_bit4, bits_bit3, bits_bit2, bits_low_pair
                );
                if (write_wave_diff) {
                    high0 = high1;
                    high1 = high2;
                    high2 = high3;
                }
                residual_lo   = (quad_idx == 1u) ? residual_hi : (residual_lo >> 16u);
                sign_bits16 >>= 4u;
            }
        }
    } else if (SPEC_SG_SIZE == 64u) {
        bool active_lane = (lane_idx < 32u);
        uint quotient_lo = 0u;
        uint quotient_hi = 0u;
        uint residual_lo = 0u;
        uint residual_hi = 0u;
        uint masks_bit4_bit3     = 0u;
        uint masks_bit2_low_pair = 0u;
        uint lane_escape_count   = 0u;

        if (active_lane) {
            uint quotient_off = buf1_body + k_half * 64u + (lane_idx << 1u);
            uint residual_off = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
            quotient_lo = primary_weight_buf.data[quotient_off];
            quotient_hi = primary_weight_buf.data[quotient_off + 1u];
            residual_lo = secondary_weight_buf.data[residual_off];
            residual_hi = secondary_weight_buf.data[residual_off + 1u];

            uint bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo;
            build_subtractive_eight_nibble_masks(
                quotient_lo, residual_lo, bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo, lane_escape_count
            );
            masks_bit4_bit3     = bit4_mask_lo | (bit3_mask_lo     << 16u);
            masks_bit2_low_pair = bit2_mask_lo | (low_pair_mask_lo << 16u);

            build_subtractive_eight_nibble_masks(
                quotient_hi, residual_hi, bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo, lane_escape_count
            );
            masks_bit4_bit3     |= (bit4_mask_lo << 8u) | (bit3_mask_lo     << 24u);
            masks_bit2_low_pair |= (bit2_mask_lo << 8u) | (low_pair_mask_lo << 24u);
        }

        // Phase A: Scan low_pair + escape across lanes 0..31 (lanes 32..63 contribute 0u), broadcast total from 31u.
        uint packed_pair_escape    = active_lane
            ? ((uint(bitCount(masks_bit2_low_pair >> 16u)) << 1u) | ((lane_escape_count * 5u) << 11u))
            : 0u;
        uint inclusive_pair_escape = subgroupInclusiveAdd(packed_pair_escape);
        uint exclusive_pair_escape = inclusive_pair_escape - packed_pair_escape;
        uint total_pair_escape     = subgroupBroadcast(inclusive_pair_escape, min(31u, gl_SubgroupSize - 1u));

        uint low_pair_bit = low_pair_bit_cursor + (exclusive_pair_escape & 0x7FFu);
        uint escape_bit   = esc_bit_cursor      + (exclusive_pair_escape >> 11u);
        low_pair_bit_cursor += (total_pair_escape & 0x7FFu);
        esc_bit_cursor      += (total_pair_escape >> 11u);

        uint sign_bits16   = 0u;
        uint lds_lane_base = lane_idx << 2u;
        if (active_lane) {
            uint sign_off = buf1_body + 128u + k_half * 16u + (lane_idx >> 1u);
            sign_bits16   = (primary_weight_buf.data[sign_off] >> ((lane_idx & 1u) << 4u)) & 0xFFFFu;
            uint bits_escape = 0u;
            if (lane_escape_count != 0u) {
                uint escape_word = esc_base + (escape_bit >> 5u);
                bits_escape = extract_unaligned_u32_window(
                    primary_weight_buf.data[escape_word], primary_weight_buf.data[escape_word + 1u], escape_bit & 31u
                );
            }
            uint escape_slots_rem = 6u;
            [[dont_unroll]] for (uint quad_idx = 0u; quad_idx < 4u; ++quad_idx) {
                uint shift16    = (quad_idx & 1u) << 4u;
                uint quotient16 = (((quad_idx & 2u) == 0u ? quotient_lo : quotient_hi) >> shift16) & 0xFFFFu;
                uint residual16 = (((quad_idx & 2u) == 0u ? residual_lo : residual_hi) >> shift16) & 0xFFFFu;
                uint sign_mask4 = expand_bytes01_to_ff(spread_nibble_to_bytes01((sign_bits16 >> (quad_idx << 2u)) & 0xFu));

                uint quotient_bytes4 = (quotient16 & 0xFu)
                                     | ((quotient16 & 0xF0u) << 4u)
                                     | ((quotient16 & 0xF00u) << 8u)
                                     | ((quotient16 & 0xF000u) << 12u);
                uint escape_mask4 = quotient16 & (quotient16 >> 1u) & (quotient16 >> 2u) & (quotient16 >> 3u) & 0x1111u;
                if (escape_mask4 != 0u) {
                    [[dont_unroll]] while (escape_mask4 != 0u) {
                        uint nibble_bit   = uint(findLSB(escape_mask4));
                        escape_mask4     &= (escape_mask4 - 1u);
                        quotient_bytes4  += (bits_escape & 0x1Fu) << (nibble_bit << 1u);
                        bits_escape     >>= 5u;
                        escape_slots_rem -= 1u;
                        if (escape_slots_rem == 0u) {
                            escape_bit += 30u;
                            uint refill_word = esc_base + (escape_bit >> 5u);
                            bits_escape = extract_unaligned_u32_window(
                                primary_weight_buf.data[refill_word], primary_weight_buf.data[refill_word + 1u], escape_bit & 31u
                            );
                            escape_slots_rem = 6u;
                        }
                    }
                }

                uint residual_spread_half = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
                uint residual_bytes4      = (residual_spread_half & 0x000F000Fu) | ((residual_spread_half & 0x00F000F0u) << 4u);
                uint residual_hi2_bytes   = (residual_bytes4 >> 2u) & 0x03030303u;
                uint mag_high4            = (quotient_bytes4 << 2u) + (residual_hi2_bytes ^ 0x02020202u) - 0x02020202u;
                shared_pool[wave_high_lds_base + lds_lane_base + quad_idx] = swar_borrow_free_neg4(mag_high4, sign_mask4);
            }
        }

        subgroupBarrier();

        // Phase B: Scan bit4/bit3/bit2 across lanes 0..31, broadcast total from 31u.
        uint packed_bit4_bit3_bit2 = active_lane
            ? (uint(bitCount(masks_bit4_bit3 & 0xFFFFu))
               | (uint(bitCount(masks_bit4_bit3 >> 16u)) << 10u)
               | (uint(bitCount(masks_bit2_low_pair & 0xFFFFu)) << 20u))
            : 0u;
        uint inclusive_bit4_bit3_bit2 = subgroupInclusiveAdd(packed_bit4_bit3_bit2);
        uint exclusive_bit4_bit3_bit2 = inclusive_bit4_bit3_bit2 - packed_bit4_bit3_bit2;
        uint total_bit4_bit3_bit2     = subgroupBroadcast(inclusive_bit4_bit3_bit2, min(31u, gl_SubgroupSize - 1u));

        uint bit4_bit = bit4_bit_cursor + (exclusive_bit4_bit3_bit2 & 0x3FFu);
        uint bit3_bit = bit3_bit_cursor + ((exclusive_bit4_bit3_bit2 >> 10u) & 0x3FFu);
        uint bit2_bit = bit2_bit_cursor + ((exclusive_bit4_bit3_bit2 >> 20u) & 0x3FFu);
        bit4_bit_cursor += (total_bit4_bit3_bit2 & 0x3FFu);
        bit3_bit_cursor += ((total_bit4_bit3_bit2 >> 10u) & 0x3FFu);
        bit2_bit_cursor += ((total_bit4_bit3_bit2 >> 20u) & 0x3FFu);

        if (active_lane) {
            uint bit4_word = bit4_base + (bit4_bit >> 5u);
            uint bits_bit4 = extract_unaligned_u32_window(
                secondary_weight_buf.data[bit4_word], secondary_weight_buf.data[bit4_word + 1u], bit4_bit & 31u
            );
            uint bit3_word = bit3_base + (bit3_bit >> 5u);
            uint bits_bit3 = extract_unaligned_u32_window(
                secondary_weight_buf.data[bit3_word], secondary_weight_buf.data[bit3_word + 1u], bit3_bit & 31u
            );
            uint bit2_word = bit2_base + (bit2_bit >> 5u);
            uint bits_bit2 = extract_unaligned_u32_window(
                secondary_weight_buf.data[bit2_word], secondary_weight_buf.data[bit2_word + 1u], bit2_bit & 31u
            );
            uint low_pair_word = low_pair_base + (low_pair_bit >> 5u);
            uint bits_low_pair = extract_unaligned_u32_window(
                secondary_weight_buf.data[low_pair_word], secondary_weight_buf.data[low_pair_word + 1u], low_pair_bit & 31u
            );

            [[dont_unroll]] for (uint quad_idx = 0u; quad_idx < 4u; ++quad_idx) {
                uint residual16           = residual_lo & 0xFFFFu;
                uint sign_mask4           = expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_bits16 & 0xFu));
                uint residual_spread_half = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
                uint residual_bytes4      = (residual_spread_half & 0x000F000Fu) | ((residual_spread_half & 0x00F000F0u) << 4u);
                uint mag_low4             = (residual_bytes4 & 0x03030303u) << 5u;

                uint bit4_mask4 = masks_bit4_bit3 & 0xFu;
                mag_low4       |= deposit_and_advance_four_1bit_lanes_pure_alu(bit4_mask4, bits_bit4) << 4u;

                uint bit3_mask4 = (masks_bit4_bit3 >> 16u) & 0xFu;
                mag_low4       |= deposit_and_advance_four_1bit_lanes_pure_alu(bit3_mask4, bits_bit3) << 3u;

                uint bit2_mask4 = masks_bit2_low_pair & 0xFu;
                mag_low4       |= deposit_and_advance_four_1bit_lanes_pure_alu(bit2_mask4, bits_bit2) << 2u;

                uint low_pair_mask4 = (masks_bit2_low_pair >> 16u) & 0xFu;
                mag_low4           |= deposit_and_advance_four_2bit_lanes_pure_alu(low_pair_mask4, bits_low_pair);

                uint packed_low  = swar_borrow_free_neg4(mag_low4, sign_mask4);
                uint lds_off     = lds_lane_base + quad_idx;
                shared_pool[wave_low_lds_base + lds_off] = packed_low;
                if (write_wave_diff) {
                    uint packed_high = shared_pool[wave_high_lds_base + lds_off];
                    shared_pool[wave_diff_lds_base + lds_off] = swar_sub_sint8x4_carry_free(packed_high, packed_low);
                }

                residual_lo         = (quad_idx == 1u) ? residual_hi : (residual_lo >> 16u);
                sign_bits16       >>= 4u;
                masks_bit4_bit3   >>= 4u;
                masks_bit2_low_pair >>= 4u;
            }
        }
    } else {
        // SPEC_SG_SIZE == 16u: two 16-lane passes covering virtual lanes 0..15 then 16..31.
        [[dont_unroll]] for (uint half_pass = 0u; half_pass < 2u; ++half_pass) {
            uint virtual_lane = (half_pass << 4u) + lane_idx;
            uint quotient_off = buf1_body + k_half * 64u + (virtual_lane << 1u);
            uint residual_off = buf2_base + 1u + k_half * 64u + (virtual_lane << 1u);

            uint quotient_lo = primary_weight_buf.data[quotient_off];
            uint quotient_hi = primary_weight_buf.data[quotient_off + 1u];
            uint residual_lo = secondary_weight_buf.data[residual_off];
            uint residual_hi = secondary_weight_buf.data[residual_off + 1u];

            uint bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo;
            uint lane_escape_count = 0u;
            build_subtractive_eight_nibble_masks(
                quotient_lo, residual_lo, bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo, lane_escape_count
            );
            uint masks_bit4_bit3     = bit4_mask_lo | (bit3_mask_lo     << 16u);
            uint masks_bit2_low_pair = bit2_mask_lo | (low_pair_mask_lo << 16u);

            build_subtractive_eight_nibble_masks(
                quotient_hi, residual_hi, bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo, lane_escape_count
            );
            masks_bit4_bit3     |= (bit4_mask_lo << 8u) | (bit3_mask_lo     << 24u);
            masks_bit2_low_pair |= (bit2_mask_lo << 8u) | (low_pair_mask_lo << 24u);

            uint packed_pair_escape    = (uint(bitCount(masks_bit2_low_pair >> 16u)) << 1u)
                                       | ((lane_escape_count * 5u) << 11u);
            uint inclusive_pair_escape = subgroupInclusiveAdd(packed_pair_escape);
            uint exclusive_pair_escape = inclusive_pair_escape - packed_pair_escape;
            uint total_pair_escape     = subgroupBroadcast(inclusive_pair_escape, 15u);

            uint low_pair_bit = low_pair_bit_cursor + (exclusive_pair_escape & 0x7FFu);
            uint escape_bit   = esc_bit_cursor      + (exclusive_pair_escape >> 11u);
            low_pair_bit_cursor += (total_pair_escape & 0x7FFu);
            esc_bit_cursor      += (total_pair_escape >> 11u);

            uint sign_off    = buf1_body + 128u + k_half * 16u + (virtual_lane >> 1u);
            uint sign_bits16 = (primary_weight_buf.data[sign_off] >> ((virtual_lane & 1u) << 4u)) & 0xFFFFu;
            uint bits_escape = 0u;
            if (lane_escape_count != 0u) {
                uint escape_word = esc_base + (escape_bit >> 5u);
                bits_escape = extract_unaligned_u32_window(
                    primary_weight_buf.data[escape_word], primary_weight_buf.data[escape_word + 1u], escape_bit & 31u
                );
            }
            uint escape_slots_rem = 6u;
            uint lds_lane_base    = virtual_lane << 2u;

            [[dont_unroll]] for (uint quad_idx = 0u; quad_idx < 4u; ++quad_idx) {
                uint shift16    = (quad_idx & 1u) << 4u;
                uint quotient16 = (((quad_idx & 2u) == 0u ? quotient_lo : quotient_hi) >> shift16) & 0xFFFFu;
                uint residual16 = (((quad_idx & 2u) == 0u ? residual_lo : residual_hi) >> shift16) & 0xFFFFu;
                uint sign_mask4 = expand_bytes01_to_ff(spread_nibble_to_bytes01((sign_bits16 >> (quad_idx << 2u)) & 0xFu));

                uint quotient_bytes4 = (quotient16 & 0xFu)
                                     | ((quotient16 & 0xF0u) << 4u)
                                     | ((quotient16 & 0xF00u) << 8u)
                                     | ((quotient16 & 0xF000u) << 12u);
                uint escape_mask4 = quotient16 & (quotient16 >> 1u) & (quotient16 >> 2u) & (quotient16 >> 3u) & 0x1111u;
                if (escape_mask4 != 0u) {
                    [[dont_unroll]] while (escape_mask4 != 0u) {
                        uint nibble_bit   = uint(findLSB(escape_mask4));
                        escape_mask4     &= (escape_mask4 - 1u);
                        quotient_bytes4  += (bits_escape & 0x1Fu) << (nibble_bit << 1u);
                        bits_escape     >>= 5u;
                        escape_slots_rem -= 1u;
                        if (escape_slots_rem == 0u) {
                            escape_bit += 30u;
                            uint refill_word = esc_base + (escape_bit >> 5u);
                            bits_escape = extract_unaligned_u32_window(
                                primary_weight_buf.data[refill_word], primary_weight_buf.data[refill_word + 1u], escape_bit & 31u
                            );
                            escape_slots_rem = 6u;
                        }
                    }
                }

                uint residual_spread_half = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
                uint residual_bytes4      = (residual_spread_half & 0x000F000Fu) | ((residual_spread_half & 0x00F000F0u) << 4u);
                uint residual_hi2_bytes   = (residual_bytes4 >> 2u) & 0x03030303u;
                uint mag_high4            = (quotient_bytes4 << 2u) + (residual_hi2_bytes ^ 0x02020202u) - 0x02020202u;
                shared_pool[wave_high_lds_base + lds_lane_base + quad_idx] = swar_borrow_free_neg4(mag_high4, sign_mask4);
            }

            subgroupBarrier();

            uint packed_bit4_bit3_bit2 = uint(bitCount(masks_bit4_bit3 & 0xFFFFu))
                                       | (uint(bitCount(masks_bit4_bit3 >> 16u)) << 10u)
                                       | (uint(bitCount(masks_bit2_low_pair & 0xFFFFu)) << 20u);
            uint inclusive_bit4_bit3_bit2 = subgroupInclusiveAdd(packed_bit4_bit3_bit2);
            uint exclusive_bit4_bit3_bit2 = inclusive_bit4_bit3_bit2 - packed_bit4_bit3_bit2;
            uint total_bit4_bit3_bit2     = subgroupBroadcast(inclusive_bit4_bit3_bit2, 15u);

            uint bit4_bit  = bit4_bit_cursor + (exclusive_bit4_bit3_bit2 & 0x3FFu);
            uint bit4_word = bit4_base + (bit4_bit >> 5u);
            uint bits_bit4 = extract_unaligned_u32_window(
                secondary_weight_buf.data[bit4_word], secondary_weight_buf.data[bit4_word + 1u], bit4_bit & 31u
            );
            uint bit3_bit  = bit3_bit_cursor + ((exclusive_bit4_bit3_bit2 >> 10u) & 0x3FFu);
            uint bit3_word = bit3_base + (bit3_bit >> 5u);
            uint bits_bit3 = extract_unaligned_u32_window(
                secondary_weight_buf.data[bit3_word], secondary_weight_buf.data[bit3_word + 1u], bit3_bit & 31u
            );
            uint bit2_bit  = bit2_bit_cursor + ((exclusive_bit4_bit3_bit2 >> 20u) & 0x3FFu);
            uint bit2_word = bit2_base + (bit2_bit >> 5u);
            uint bits_bit2 = extract_unaligned_u32_window(
                secondary_weight_buf.data[bit2_word], secondary_weight_buf.data[bit2_word + 1u], bit2_bit & 31u
            );
            uint low_pair_word = low_pair_base + (low_pair_bit >> 5u);
            uint bits_low_pair = extract_unaligned_u32_window(
                secondary_weight_buf.data[low_pair_word], secondary_weight_buf.data[low_pair_word + 1u], low_pair_bit & 31u
            );
            bit4_bit_cursor += (total_bit4_bit3_bit2 & 0x3FFu);
            bit3_bit_cursor += ((total_bit4_bit3_bit2 >> 10u) & 0x3FFu);
            bit2_bit_cursor += ((total_bit4_bit3_bit2 >> 20u) & 0x3FFu);

            [[dont_unroll]] for (uint quad_idx = 0u; quad_idx < 4u; ++quad_idx) {
                uint residual16           = residual_lo & 0xFFFFu;
                uint sign_mask4           = expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_bits16 & 0xFu));
                uint residual_spread_half = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
                uint residual_bytes4      = (residual_spread_half & 0x000F000Fu) | ((residual_spread_half & 0x00F000F0u) << 4u);
                uint mag_low4             = (residual_bytes4 & 0x03030303u) << 5u;

                uint bit4_mask4 = masks_bit4_bit3 & 0xFu;
                mag_low4       |= deposit_and_advance_four_1bit_lanes_pure_alu(bit4_mask4, bits_bit4) << 4u;

                uint bit3_mask4 = (masks_bit4_bit3 >> 16u) & 0xFu;
                mag_low4       |= deposit_and_advance_four_1bit_lanes_pure_alu(bit3_mask4, bits_bit3) << 3u;

                uint bit2_mask4 = masks_bit2_low_pair & 0xFu;
                mag_low4       |= deposit_and_advance_four_1bit_lanes_pure_alu(bit2_mask4, bits_bit2) << 2u;

                uint low_pair_mask4 = (masks_bit2_low_pair >> 16u) & 0xFu;
                mag_low4           |= deposit_and_advance_four_2bit_lanes_pure_alu(low_pair_mask4, bits_low_pair);

                uint packed_low  = swar_borrow_free_neg4(mag_low4, sign_mask4);
                uint lds_off     = lds_lane_base + quad_idx;
                shared_pool[wave_low_lds_base + lds_off] = packed_low;
                if (write_wave_diff) {
                    uint packed_high = shared_pool[wave_high_lds_base + lds_off];
                    shared_pool[wave_diff_lds_base + lds_off] = swar_sub_sint8x4_carry_free(packed_high, packed_low);
                }

                residual_lo         = (quad_idx == 1u) ? residual_hi : (residual_lo >> 16u);
                sign_bits16       >>= 4u;
                masks_bit4_bit3   >>= 4u;
                masks_bit2_low_pair >>= 4u;
            }
        }
    }
    subgroupMemoryBarrierShared();
}

// Deferred-diff entry writing ONLY wave_high & wave_low (used by full-64-col preloaded n16_verify_coop).
void decode_subtractive_half_tile_quad_swar_to_lds_no_diff(
    uint k_half,
    uint buf1_body,
    uint esc_base,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint lane_idx,
    uint last_lane,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    inout uint esc_bit_cursor,
    inout uint bit4_bit_cursor,
    inout uint bit3_bit_cursor,
    inout uint bit2_bit_cursor,
    inout uint low_pair_bit_cursor
) {
    decode_subtractive_half_tile_quad_swar_to_lds_impl(
        k_half, buf1_body, esc_base, buf2_base,
        bit4_base, bit3_base, bit2_base, low_pair_base,
        lane_idx, last_lane,
        wave_high_lds_base, wave_low_lds_base, 0u,
        false,
        esc_bit_cursor, bit4_bit_cursor, bit3_bit_cursor, bit2_bit_cursor, low_pair_bit_cursor
    );
}

// Pure-integer cursor-only half-tile advance for inactive Pass 1A half-blocks (k_half == 0 skipped while k_half == 1 active).
// Loads ONLY quotient_lo/hi and residual_lo/hi (0 sign loads, 0 stream preloads, 0 shuffles, 0 LDS writes, 0 barriers)
// and advances all five stream bit cursors by the exact same bit totals as decode_subtractive_half_tile_quad_swar_to_lds_impl.
void advance_subtractive_half_tile_cursors_only(
    uint k_half,
    uint buf1_body,
    uint buf2_base,
    uint lane_idx,
    uint last_lane,
    inout uint esc_bit_cursor,
    inout uint bit4_bit_cursor,
    inout uint bit3_bit_cursor,
    inout uint bit2_bit_cursor,
    inout uint low_pair_bit_cursor
) {
    if (SPEC_SG_SIZE == 32u) {
        uint quotient_off = buf1_body + k_half * 64u + (lane_idx << 1u);
        uint residual_off = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
        uint quotient_lo  = primary_weight_buf.data[quotient_off];
        uint quotient_hi  = primary_weight_buf.data[quotient_off + 1u];
        uint residual_lo  = secondary_weight_buf.data[residual_off];
        uint residual_hi  = secondary_weight_buf.data[residual_off + 1u];

        uint bit4_cnt = 0u, bit3_cnt = 0u, bit2_cnt = 0u, low_pair_count = 0u, escape_count = 0u;
        uint residual_sign_nibbles_lo = (residual_lo >> 3u) & 0x11111111u;
        uint inv_adjusted_quotient_lo = ~(quotient_lo - residual_sign_nibbles_lo);
        uint mask_bit4_nib_lo         = (inv_adjusted_quotient_lo >> 3u) & 0x11111111u;
        uint mask_bit3_nib_lo         = mask_bit4_nib_lo & (inv_adjusted_quotient_lo >> 2u);
        uint mask_bit2_nib_lo         = mask_bit3_nib_lo & (inv_adjusted_quotient_lo >> 1u);
        uint mask_low_pair_nib_lo     = mask_bit2_nib_lo & inv_adjusted_quotient_lo;
        uint mask_escape_nib_lo       = quotient_lo & (quotient_lo >> 1u) & (quotient_lo >> 2u) & (quotient_lo >> 3u) & 0x11111111u;

        uint residual_sign_nibbles_hi = (residual_hi >> 3u) & 0x11111111u;
        uint inv_adjusted_quotient_hi = ~(quotient_hi - residual_sign_nibbles_hi);
        uint mask_bit4_nib_hi         = (inv_adjusted_quotient_hi >> 3u) & 0x11111111u;
        uint mask_bit3_nib_hi         = mask_bit4_nib_hi & (inv_adjusted_quotient_hi >> 2u);
        uint mask_bit2_nib_hi         = mask_bit3_nib_hi & (inv_adjusted_quotient_hi >> 1u);
        uint mask_low_pair_nib_hi     = mask_bit2_nib_hi & inv_adjusted_quotient_hi;
        uint mask_escape_nib_hi       = quotient_hi & (quotient_hi >> 1u) & (quotient_hi >> 2u) & (quotient_hi >> 3u) & 0x11111111u;

        bit4_cnt       = uint(bitCount(mask_bit4_nib_lo     | (mask_bit4_nib_hi     << 1u)));
        bit3_cnt       = uint(bitCount(mask_bit3_nib_lo     | (mask_bit3_nib_hi     << 1u)));
        bit2_cnt       = uint(bitCount(mask_bit2_nib_lo     | (mask_bit2_nib_hi     << 1u)));
        low_pair_count = uint(bitCount(mask_low_pair_nib_lo | (mask_low_pair_nib_hi << 1u)));
        escape_count   = uint(bitCount(mask_escape_nib_lo   | (mask_escape_nib_hi   << 1u)));

        uint packed_pair_escape    = (low_pair_count << 1u) | ((escape_count * 5u) << 11u);
        uint total_pair_escape     = subgroupAdd(packed_pair_escape);

        uint packed_bit4_bit3_bit2 = bit4_cnt | (bit3_cnt << 10u) | (bit2_cnt << 20u);
        uint total_bit4_bit3_bit2  = subgroupAdd(packed_bit4_bit3_bit2);

        low_pair_bit_cursor += (total_pair_escape & 0x7FFu);
        esc_bit_cursor      += (total_pair_escape >> 11u);
        bit4_bit_cursor     += (total_bit4_bit3_bit2 & 0x3FFu);
        bit3_bit_cursor     += ((total_bit4_bit3_bit2 >> 10u) & 0x3FFu);
        bit2_bit_cursor     += ((total_bit4_bit3_bit2 >> 20u) & 0x3FFu);
    } else if (SPEC_SG_SIZE == 64u) {
        bool active_lane         = (lane_idx < 32u);
        uint masks_bit4_bit3     = 0u;
        uint masks_bit2_low_pair = 0u;
        uint lane_escape_count   = 0u;

        if (active_lane) {
            uint quotient_off = buf1_body + k_half * 64u + (lane_idx << 1u);
            uint residual_off = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
            uint quotient_lo  = primary_weight_buf.data[quotient_off];
            uint quotient_hi  = primary_weight_buf.data[quotient_off + 1u];
            uint residual_lo  = secondary_weight_buf.data[residual_off];
            uint residual_hi  = secondary_weight_buf.data[residual_off + 1u];

            uint bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo;
            build_subtractive_eight_nibble_masks(
                quotient_lo, residual_lo, bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo, lane_escape_count
            );
            masks_bit4_bit3     = bit4_mask_lo | (bit3_mask_lo     << 16u);
            masks_bit2_low_pair = bit2_mask_lo | (low_pair_mask_lo << 16u);

            build_subtractive_eight_nibble_masks(
                quotient_hi, residual_hi, bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo, lane_escape_count
            );
            masks_bit4_bit3     |= (bit4_mask_lo << 8u) | (bit3_mask_lo     << 24u);
            masks_bit2_low_pair |= (bit2_mask_lo << 8u) | (low_pair_mask_lo << 24u);
        }

        uint broadcast_lane        = min(31u, gl_SubgroupSize - 1u);
        uint packed_pair_escape    = active_lane
            ? ((uint(bitCount(masks_bit2_low_pair >> 16u)) << 1u) | ((lane_escape_count * 5u) << 11u))
            : 0u;
        uint total_pair_escape     = subgroupBroadcast(subgroupInclusiveAdd(packed_pair_escape), broadcast_lane);

        uint packed_bit4_bit3_bit2 = active_lane
            ? (uint(bitCount(masks_bit4_bit3 & 0xFFFFu))
               | (uint(bitCount(masks_bit4_bit3 >> 16u)) << 10u)
               | (uint(bitCount(masks_bit2_low_pair & 0xFFFFu)) << 20u))
            : 0u;
        uint total_bit4_bit3_bit2  = subgroupBroadcast(subgroupInclusiveAdd(packed_bit4_bit3_bit2), broadcast_lane);

        low_pair_bit_cursor += (total_pair_escape & 0x7FFu);
        esc_bit_cursor      += (total_pair_escape >> 11u);
        bit4_bit_cursor     += (total_bit4_bit3_bit2 & 0x3FFu);
        bit3_bit_cursor     += ((total_bit4_bit3_bit2 >> 10u) & 0x3FFu);
        bit2_bit_cursor     += ((total_bit4_bit3_bit2 >> 20u) & 0x3FFu);
    } else {
        [[dont_unroll]] for (uint half_pass = 0u; half_pass < 2u; ++half_pass) {
            uint virtual_lane = (half_pass << 4u) + lane_idx;
            uint quotient_off = buf1_body + k_half * 64u + (virtual_lane << 1u);
            uint residual_off = buf2_base + 1u + k_half * 64u + (virtual_lane << 1u);
            uint quotient_lo  = primary_weight_buf.data[quotient_off];
            uint quotient_hi  = primary_weight_buf.data[quotient_off + 1u];
            uint residual_lo  = secondary_weight_buf.data[residual_off];
            uint residual_hi  = secondary_weight_buf.data[residual_off + 1u];

            uint bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo;
            uint lane_escape_count = 0u;
            build_subtractive_eight_nibble_masks(
                quotient_lo, residual_lo, bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo, lane_escape_count
            );
            uint masks_bit4_bit3     = bit4_mask_lo | (bit3_mask_lo     << 16u);
            uint masks_bit2_low_pair = bit2_mask_lo | (low_pair_mask_lo << 16u);

            build_subtractive_eight_nibble_masks(
                quotient_hi, residual_hi, bit4_mask_lo, bit3_mask_lo, bit2_mask_lo, low_pair_mask_lo, lane_escape_count
            );
            masks_bit4_bit3     |= (bit4_mask_lo << 8u) | (bit3_mask_lo     << 24u);
            masks_bit2_low_pair |= (bit2_mask_lo << 8u) | (low_pair_mask_lo << 24u);

            uint packed_pair_escape    = (uint(bitCount(masks_bit2_low_pair >> 16u)) << 1u)
                                       | ((lane_escape_count * 5u) << 11u);
            uint total_pair_escape     = subgroupBroadcast(subgroupInclusiveAdd(packed_pair_escape), 15u);

            uint packed_bit4_bit3_bit2 = uint(bitCount(masks_bit4_bit3 & 0xFFFFu))
                                       | (uint(bitCount(masks_bit4_bit3 >> 16u)) << 10u)
                                       | (uint(bitCount(masks_bit2_low_pair & 0xFFFFu)) << 20u);
            uint total_bit4_bit3_bit2  = subgroupBroadcast(subgroupInclusiveAdd(packed_bit4_bit3_bit2), 15u);

            low_pair_bit_cursor += (total_pair_escape & 0x7FFu);
            esc_bit_cursor      += (total_pair_escape >> 11u);
            bit4_bit_cursor     += (total_bit4_bit3_bit2 & 0x3FFu);
            bit3_bit_cursor     += ((total_bit4_bit3_bit2 >> 10u) & 0x3FFu);
            bit2_bit_cursor     += ((total_bit4_bit3_bit2 >> 20u) & 0x3FFu);
        }
    }
}

#endif // NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_TILE_DECODE_GLSL
