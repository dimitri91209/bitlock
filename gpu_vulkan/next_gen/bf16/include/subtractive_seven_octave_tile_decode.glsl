// SPDX-License-Identifier: Apache-2.0
// Mode-0 Aligned Pure-ALU Quad-SWAR Subtractive Seven-Octave Pass 1A Half-Tile Decoder
//   Used by: gemm_bf16_subtractive_seven_octave_dual_window_verify_coop.comp,
//            gemm_bf16_subtractive_seven_octave_n16_verify_coop.comp,
//            moe_bf16_gemm_3d_subtractive_seven_octave_dual_window_coop.comp
//            (included after primary_weight_buf, secondary_weight_buf, and shared_pool declarations).
//   Calls:   subtractive_seven_octave_abi.glsl, subtractive_radix128_common.glsl
//   Proofs:  proofs/BitLock/NextGenSubtractiveRadix128.lean,
//            proofs/BitLock/NextGenSubtractiveSevenOctaveSpec.lean (Theorems 1-12c)
//   Architecture (Core Rules 1, 2, 4, 13, 14):
//     - ZERO lookup tables anywhere (0 LDS/VRAM/const-array LUTs): 100% pure-ALU Phase-B deposits using
//       Theorem 12c (`deposit_four_nibble_strided_eq_pdep4_exact`) nibble-strided extraction on Wave32 and
//       Theorem 12b (`zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact`, pure-ALU in-register u32
//       constant bit-shift; 0 LUTs) on Wave16/64.
//     - Two-phase VGPR-lean Quad-SWAR decode (`Pass A: W_high` -> `subgroupBarrier()` -> `Pass B: W_low [+ W_diff]`)
//       so `quotient` & escape live ranges never overlap `bit4/bit3/bit2/low_pair` stream windows (`-10` Pre-Sched VGPRs).
#ifndef NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_TILE_DECODE_GLSL
#define NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_TILE_DECODE_GLSL

// Extract an unaligned 32-bit window across two adjacent u32 words (sentinel-safe via +2 trailing 0u words).
// Exact for all bit_shift in [0..31] with zero shift-UB; lowers to 1-cycle v_alignbit_b32 on RDNA 4
// when caller passes `bit_shift` in [0..31] without an `iand(x, 31)` def (e.g. `rel - (w << 5u)`).
uint extract_unaligned_u32_window(uint word_low, uint word_high, uint bit_shift) {
    return (bit_shift == 0u)
        ? word_low
        : ((word_low >> bit_shift) | (word_high << ((32u - bit_shift) & 31u)));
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
    escape_nib_mask        = extract_eight_nibble_escape_raw(quotient_word);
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

// Theorem 12b (`zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact`; pure-ALU in-register u32 constant bit-shift, 0 LUTs):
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

// Theorem 12b (`zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact`; pure-ALU in-register u32 constant bit-shift, 0 LUTs):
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

// Pack all 4 cutoff masks (bit4=bit0, bit3=bit1, bit2=bit2, low_pair=bit3 per nibble) + raw 0x11111111u
// per-stream nibble masks and escape mask directly in 32-bit nibble-aligned form (0 redundant unpack in Wave32).
void build_subtractive_packed_nibble_masks_and_raw(
    uint quotient_word,
    uint residual_word,
    out uint packed_four_masks,
    out uint mask_bit4_nib,
    out uint mask_bit3_nib,
    out uint mask_bit2_nib,
    out uint mask_low_pair_nib,
    out uint escape_nib_mask
) {
    uint residual_sign_nib = (residual_word >> 3u) & 0x11111111u;
    uint inv_adjusted_q    = ~(quotient_word - residual_sign_nib);
    mask_bit4_nib          = (inv_adjusted_q >> 3u) & 0x11111111u;
    mask_bit3_nib          = mask_bit4_nib & (inv_adjusted_q >> 2u);
    mask_bit2_nib          = mask_bit3_nib & (inv_adjusted_q >> 1u);
    mask_low_pair_nib      = mask_bit2_nib & inv_adjusted_q;
    escape_nib_mask        = extract_eight_nibble_escape_raw(quotient_word);
    packed_four_masks      = mask_bit4_nib
                           | (mask_bit3_nib     << 1u)
                           | (mask_bit2_nib     << 2u)
                           | (mask_low_pair_nib << 3u);
}

// Deposit 4 1-bit stream lanes directly into dst at bit positions {dst_bit_pos, +8, +16, +24},
// reading per-weight enable bits directly from nibble-packed masks at stride 4 (Theorem 12c: 0 LUTs, 0 multiply, 0 popcount).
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
// directly from nibble-packed masks at stride 4 (Theorem 12c: 0 LUTs, 0 multiply, 0 popcount).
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

// Fast-path two-phase pure-ALU Quad-SWAR decoder for one aligned 16x32 half-tile (Mode 0 PrimaryDense, 0 LUTs).
// Writes signed SINT8x4 limbs directly to wave_high_lds_base, wave_low_lds_base, and (when write_wave_diff) wave_diff_lds_base.
void decode_subtractive_half_tile_quad_swar_to_lds_impl(
    uint k_half,
    uint buf1_body,
    uint esc_base,
    uint esc_end_word,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint low_pair_end_word,
    uint lane_idx,
    uint last_lane,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint wave_diff_lds_base,
    bool write_wave_diff,
    bool unroll_phase_b_quads,
    inout uint esc_bit_cursor,
    inout uint bit4_bit_cursor,
    inout uint bit3_bit_cursor,
    inout uint bit2_bit_cursor,
    inout uint low_pair_bit_cursor
) {
    if (SPEC_SG_SIZE == 32u) {
        uint quotient_off   = buf1_body + k_half * 64u + (lane_idx << 1u);
        uint residual_off   = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
        uint sign_off       = buf1_body + 128u + k_half * 16u + (lane_idx >> 1u);
        uint esc_cap        = esc_end_word - 1u;
        uint b4_cap         = bit3_base - 1u;
        uint b3_cap         = bit2_base - 1u;
        uint b2_cap         = low_pair_base - 1u;
        uint lp_cap         = low_pair_end_word - 1u;

        // Single branchless unbroken VMEM s_clause for ALL half-tile streams INCLUDING escapes,
        // clamped strictly to each stream's exact end word from `buf1_next_off` & `micro_hdr_pref`
        // (0 cross-tile garbage overfetch: trims ~600 B/blk64 of wasted L1/L2/DRAM traffic!).
        uint quotient_lo    = primary_weight_buf.data[quotient_off];
        uint quotient_hi    = primary_weight_buf.data[quotient_off + 1u];
        uint residual_lo    = secondary_weight_buf.data[residual_off];
        uint residual_hi    = secondary_weight_buf.data[residual_off + 1u];
        uint sign_word_raw  = primary_weight_buf.data[sign_off];
        uint preload_esc    = primary_weight_buf.data[min(esc_base + (esc_bit_cursor >> 5u) + lane_idx, esc_cap)];

        uint preload_lp     = secondary_weight_buf.data[min(low_pair_base + (low_pair_bit_cursor >> 5u) + lane_idx, lp_cap)];
        uint preload_b4     = secondary_weight_buf.data[min(bit4_base + (bit4_bit_cursor >> 5u) + lane_idx, b4_cap)];
        uint preload_b3     = secondary_weight_buf.data[min(bit3_base + (bit3_bit_cursor >> 5u) + lane_idx, b3_cap)];
        uint preload_b2     = secondary_weight_buf.data[min(bit2_base + (bit2_bit_cursor >> 5u) + lane_idx, b2_cap)];

        uint packed_masks_lo, packed_masks_hi, escape_nibble_mask_lo, escape_nibble_mask_hi;
        uint b4_nib_lo, b3_nib_lo, b2_nib_lo, lp_nib_lo;
        uint b4_nib_hi, b3_nib_hi, b2_nib_hi, lp_nib_hi;
        build_subtractive_packed_nibble_masks_and_raw(
            quotient_lo, residual_lo, packed_masks_lo,
            b4_nib_lo, b3_nib_lo, b2_nib_lo, lp_nib_lo, escape_nibble_mask_lo
        );
        build_subtractive_packed_nibble_masks_and_raw(
            quotient_hi, residual_hi, packed_masks_hi,
            b4_nib_hi, b3_nib_hi, b2_nib_hi, lp_nib_hi, escape_nibble_mask_hi
        );
        uint packed_pair_escape    = (uint(bitCount(lp_nib_lo | (lp_nib_hi << 1u))) << 1u)
                                   | ((uint(bitCount(escape_nibble_mask_lo | (escape_nibble_mask_hi << 1u))) * 5u) << 11u);
        uint packed_bit4_bit3_bit2 = uint(bitCount(b4_nib_lo | (b4_nib_hi << 1u)))
                                   | (uint(bitCount(b3_nib_lo | (b3_nib_hi << 1u))) << 10u)
                                   | (uint(bitCount(b2_nib_lo | (b2_nib_hi << 1u))) << 20u);
        uint packed_escape_nibble_masks = escape_nibble_mask_lo | (escape_nibble_mask_hi << 1u);

        // Phase A: Scan low_pair + escape, shuffle coalesced low_pair window in-register only when active,
        // decode unescaped W_high straight-line (killing quotient_lo/hi immediately!), then patch rare escapes!
        uint inclusive_pair_escape = subgroupInclusiveAdd(packed_pair_escape);
        uint exclusive_pair_escape = inclusive_pair_escape - packed_pair_escape;
        uint total_pair_escape     = subgroupBroadcast(inclusive_pair_escape, last_lane);

        uint total_lp_bits  = total_pair_escape & 0x7FFu;
        uint total_esc_bits = total_pair_escape >> 11u;

        uint sign_bits16 = (sign_word_raw >> ((lane_idx & 1u) << 4u)) & 0xFFFFu;

        // Compute Phase-B bit4/bit3/bit2 scan in the SAME basic block as the preloads so NIR/ACO issues
        // ALL VMEM loads (quotient, residual, sign, preload_esc, preload_lp, preload_b4/b3/b2) in ONE
        // overlapped round-trip instead of sinking stream preloads into separate serial VMEM stalls!
        uint inclusive_bit4_bit3_bit2 = subgroupInclusiveAdd(packed_bit4_bit3_bit2);
        uint exclusive_bit4_bit3_bit2 = inclusive_bit4_bit3_bit2 - packed_bit4_bit3_bit2;
        uint total_bit4_bit3_bit2     = subgroupBroadcast(inclusive_bit4_bit3_bit2, last_lane);

        uint total_b4_bits = total_bit4_bit3_bit2 & 0x3FFu;
        uint total_b3_bits = (total_bit4_bit3_bit2 >> 10u) & 0x3FFu;
        uint total_b2_bits = (total_bit4_bit3_bit2 >> 20u) & 0x3FFu;
        bool wave_has_b4   = (total_b4_bits != 0u);

        // Issue ALL 10 subgroupShuffles (esc, b4, b3, b2, lp) BEFORE any branch so all 5 preload
        // registers are consumed and die in BB0 -> 1 single overlapped VMEM round-trip, while
        // retiring each stream's (rel, w, lo, hi, preload) immediately to minimize peak VGPRs!
        uint rel_esc     = (esc_bit_cursor & 31u) + (exclusive_pair_escape >> 11u);
        uint w_esc       = rel_esc >> 5u;
        uint esc_lo      = subgroupShuffle(preload_esc, min(w_esc, last_lane));
        uint esc_hi      = subgroupShuffle(preload_esc, min(w_esc + 1u, last_lane));
        uint bits_escape = extract_unaligned_u32_window(esc_lo, esc_hi, rel_esc - (w_esc << 5u));

        uint rel_b4     = (bit4_bit_cursor & 31u) + (exclusive_bit4_bit3_bit2 & 0x3FFu);
        uint w_b4       = rel_b4 >> 5u;
        uint b4_lo      = subgroupShuffle(preload_b4, w_b4);
        uint b4_hi      = subgroupShuffle(preload_b4, w_b4 + 1u);
        uint bits_bit4  = extract_unaligned_u32_window(b4_lo, b4_hi, rel_b4 - (w_b4 << 5u));
        bit4_bit_cursor += total_b4_bits;

        uint rel_b3     = (bit3_bit_cursor & 31u) + ((exclusive_bit4_bit3_bit2 >> 10u) & 0x3FFu);
        uint w_b3       = rel_b3 >> 5u;
        uint b3_lo      = subgroupShuffle(preload_b3, w_b3);
        uint b3_hi      = subgroupShuffle(preload_b3, w_b3 + 1u);
        uint bits_bit3  = extract_unaligned_u32_window(b3_lo, b3_hi, rel_b3 - (w_b3 << 5u));
        bit3_bit_cursor += total_b3_bits;

        uint rel_b2     = (bit2_bit_cursor & 31u) + ((exclusive_bit4_bit3_bit2 >> 20u) & 0x3FFu);
        uint w_b2       = rel_b2 >> 5u;
        uint b2_lo      = subgroupShuffle(preload_b2, w_b2);
        uint b2_hi      = subgroupShuffle(preload_b2, w_b2 + 1u);
        uint bits_bit2  = extract_unaligned_u32_window(b2_lo, b2_hi, rel_b2 - (w_b2 << 5u));
        bit2_bit_cursor += total_b2_bits;

        uint rel_lp     = (low_pair_bit_cursor & 31u) + (exclusive_pair_escape & 0x7FFu);
        uint w_lp       = rel_lp >> 5u;
        uint lp_lo      = subgroupShuffle(preload_lp, w_lp);
        uint lp_hi_shuf = subgroupShuffle(preload_lp, min(w_lp + 1u, last_lane));
        uint preload_lp_32 = (((low_pair_bit_cursor & 31u) + total_lp_bits) > 1024u)
            ? subgroupBroadcastFirst(secondary_weight_buf.data[min(low_pair_base + (low_pair_bit_cursor >> 5u) + 32u, lp_cap)]) : 0u;
        uint lp_hi         = (w_lp == last_lane) ? preload_lp_32 : lp_hi_shuf;
        uint bits_low_pair = extract_unaligned_u32_window(lp_lo, lp_hi, rel_lp - (w_lp << 5u));
        low_pair_bit_cursor += total_lp_bits;

        uint escape_bit = esc_bit_cursor + (exclusive_pair_escape >> 11u);
        if (((esc_bit_cursor & 31u) + total_esc_bits) > 1024u && packed_escape_nibble_masks != 0u) {
            uint escape_word = esc_base + (escape_bit >> 5u);
            bits_escape = extract_unaligned_u32_window(
                primary_weight_buf.data[escape_word], primary_weight_buf.data[escape_word + 1u], escape_bit & 31u
            );
        }
        esc_bit_cursor += total_esc_bits;

        // Single unified Phase A (empirically 100% of real tiles have escapes): decode all 4 unescaped
        // quads in registers (killing quotient_lo/hi immediately!), patch escapes IN-REGISTER from
        // preloaded `v_alignbit_b32` bits (0 serial DRAM loads, 0 LDS RMWs, 0 `s_wait_dscnt 0`, 0 barriers!),
        // then emit ONE coalesced `ds_store_b128` to `wave_high_lds_base`!
        uint quad_high0 = decode_subtractive_high_quad_no_escape(quotient_lo & 0xFFFFu, residual_lo & 0xFFFFu, sign_bits16 & 0xFu);
        uint quad_high1 = decode_subtractive_high_quad_no_escape(quotient_lo >> 16u,    residual_lo >> 16u,    (sign_bits16 >> 4u) & 0xFu);
        uint quad_high2 = decode_subtractive_high_quad_no_escape(quotient_hi & 0xFFFFu, residual_hi & 0xFFFFu, (sign_bits16 >> 8u) & 0xFu);
        uint quad_high3 = decode_subtractive_high_quad_no_escape(quotient_hi >> 16u,    residual_hi >> 16u,    sign_bits16 >> 12u);

        if (packed_escape_nibble_masks != 0u) {
            uint lane_escape_mask16 = collapse_eight_nibble_lsb_to_byte(packed_escape_nibble_masks & 0x11111111u)
                                    | (collapse_eight_nibble_lsb_to_byte((packed_escape_nibble_masks >> 1u) & 0x11111111u) << 8u);
            uint escape_slots_rem = 6u;
            uint rem_esc = lane_escape_mask16;
            [[dont_unroll]] while (rem_esc != 0u) {
                if (escape_slots_rem == 0u) {
                    escape_bit += 30u;
                    uint refill_word = esc_base + (escape_bit >> 5u);
                    bits_escape = extract_unaligned_u32_window(
                        primary_weight_buf.data[refill_word], primary_weight_buf.data[refill_word + 1u], escape_bit & 31u
                    );
                    escape_slots_rem = 6u;
                }
                uint w_idx = uint(findLSB(rem_esc));
                rem_esc   &= (rem_esc - 1u);
                uint esc5  = bits_escape & 0x1Fu;
                bits_escape >>= 5u;
                escape_slots_rem -= 1u;
                uint byte_shift = (w_idx & 3u) << 3u;
                uint quad_i     = w_idx >> 2u;
                uint old_word   = (quad_i < 2u) ? ((quad_i == 0u) ? quad_high0 : quad_high1)
                                                : ((quad_i == 2u) ? quad_high2 : quad_high3);
                uint delta_u8   = (((sign_bits16 >> w_idx) & 1u) != 0u) ? (0u - (esc5 << 2u)) : (esc5 << 2u);
                uint new_byte   = (((old_word >> byte_shift) & 0xFFu) + delta_u8) & 0xFFu;
                uint new_word   = (old_word & ~(0xFFu << byte_shift)) | (new_byte << byte_shift);
                if (quad_i == 0u) quad_high0 = new_word;
                if (quad_i == 1u) quad_high1 = new_word;
                if (quad_i == 2u) quad_high2 = new_word;
                if (quad_i == 3u) quad_high3 = new_word;
            }
        }

        uint lds_a_base = lane_idx << 2u;
        shared_pool[wave_high_lds_base + lds_a_base + 0u] = quad_high0;
        shared_pool[wave_high_lds_base + lds_a_base + 1u] = quad_high1;
        shared_pool[wave_high_lds_base + lds_a_base + 2u] = quad_high2;
        shared_pool[wave_high_lds_base + lds_a_base + 3u] = quad_high3;

        uint high0 = 0u, high1 = 0u, high2 = 0u, high3 = 0u;
        if (write_wave_diff) {
            high0 = quad_high0;
            high1 = quad_high1;
            high2 = quad_high2;
            high3 = quad_high3;
        }

        // Scheduling fence: kill quotient_lo/hi, bits_escape, escape_bit, escape_slots_rem before Phase B!
        subgroupBarrier();

        // Pure-ALU Phase B (Theorem 12c nibble-strided deposit, 0 LUTs):
        //   - `unroll_phase_b_quads && !write_wave_diff` (4-WMMA direct `dual_window` & `moe`):
        //     4x-unrolled straight-line emitting coalesced `ds_store_b128` (`0` loop branch, `PreV <= 71`).
        //   - Otherwise (`n16` with 8 live CoopMat accumulators): 2x-unrolled (`ds_store_b64`, `PreV <= 69`).
        //   - 1-cycle scalar skip when `!wave_has_b4`.
        uint lds_b_base = lane_idx << 2u;
        if (wave_has_b4) {
            if (unroll_phase_b_quads && !write_wave_diff) {
                decode_subtractive_low_diff_quad_packed(
                    residual_lo & 0xFFFFu, sign_bits16 & 0xFu,
                    packed_masks_lo,
                    0u, wave_low_lds_base + lds_b_base + 0u, wave_diff_lds_base,
                    true, false,
                    bits_bit4, bits_bit3, bits_bit2, bits_low_pair
                );
                decode_subtractive_low_diff_quad_packed(
                    residual_lo >> 16u, (sign_bits16 >> 4u) & 0xFu,
                    packed_masks_lo >> 16u,
                    0u, wave_low_lds_base + lds_b_base + 1u, wave_diff_lds_base,
                    true, false,
                    bits_bit4, bits_bit3, bits_bit2, bits_low_pair
                );
                decode_subtractive_low_diff_quad_packed(
                    residual_hi & 0xFFFFu, (sign_bits16 >> 8u) & 0xFu,
                    packed_masks_hi,
                    0u, wave_low_lds_base + lds_b_base + 2u, wave_diff_lds_base,
                    true, false,
                    bits_bit4, bits_bit3, bits_bit2, bits_low_pair
                );
                decode_subtractive_low_diff_quad_packed(
                    residual_hi >> 16u, (sign_bits16 >> 12u) & 0xFu,
                    packed_masks_hi >> 16u,
                    0u, wave_low_lds_base + lds_b_base + 3u, wave_diff_lds_base,
                    true, false,
                    bits_bit4, bits_bit3, bits_bit2, bits_low_pair
                );
            } else {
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

// Deferred-diff entry writing ONLY wave_high & wave_low (100% pure-ALU 0-LUT decode: Theorem 12c
// nibble-strided on Wave32, Theorem 12b 0xE994A550u bit-shift on Wave16/64) with exact per-stream
// word caps (`esc_end_word`, `low_pair_end_word`) for zero cross-tile overfetch.
void decode_subtractive_half_tile_quad_swar_to_lds_no_diff(
    uint k_half,
    uint buf1_body,
    uint esc_base,
    uint esc_end_word,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint low_pair_end_word,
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
        k_half, buf1_body, esc_base, esc_end_word, buf2_base,
        bit4_base, bit3_base, bit2_base, low_pair_base, low_pair_end_word,
        lane_idx, last_lane,
        wave_high_lds_base, wave_low_lds_base, 0u,
        false, false,
        esc_bit_cursor, bit4_bit_cursor, bit3_bit_cursor, bit2_bit_cursor, low_pair_bit_cursor
    );
}

// Coalesced `ds_store_b128` Wave32 Phase-B variant for 4-WMMA direct shaders (`dual_window` & `moe`)
// that have register headroom (`Pre-Sched VGPRs <= 71`) for 4x-unrolled Phase B (`0` LUTs).
void decode_subtractive_half_tile_quad_swar_to_lds_no_diff_unrolled_phase_b(
    uint k_half,
    uint buf1_body,
    uint esc_base,
    uint esc_end_word,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint low_pair_end_word,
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
        k_half, buf1_body, esc_base, esc_end_word, buf2_base,
        bit4_base, bit3_base, bit2_base, low_pair_base, low_pair_end_word,
        lane_idx, last_lane,
        wave_high_lds_base, wave_low_lds_base, 0u,
        false, true,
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

// Compute wave-private `W_diff = W_high - W_low` (`128 u32`) from wave-private LDS into `wave_diff_dst_base`
// (safe both when `wave_diff_dst_base == wave_high_lds_base` in-place AND when writing a separate diff slot).
// On SG=32, batches all 4 contiguous words per lane (`2x ds_load_b128` -> `1x ds_store_b128`), cutting
// `4` serial `s_wait_dscnt 0x0` stalls down to `1` with zero LDS bank conflicts.
void compute_wave_weight_diff_to_lds(
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint wave_diff_dst_base,
    uint lane_idx
) {
    subgroupMemoryBarrierShared();
    if (SPEC_SG_SIZE == 32u) {
        uint lane_word_base = lane_idx << 2u;
        uint high0 = shared_pool[wave_high_lds_base + lane_word_base + 0u];
        uint high1 = shared_pool[wave_high_lds_base + lane_word_base + 1u];
        uint high2 = shared_pool[wave_high_lds_base + lane_word_base + 2u];
        uint high3 = shared_pool[wave_high_lds_base + lane_word_base + 3u];
        uint low0  = shared_pool[wave_low_lds_base  + lane_word_base + 0u];
        uint low1  = shared_pool[wave_low_lds_base  + lane_word_base + 1u];
        uint low2  = shared_pool[wave_low_lds_base  + lane_word_base + 2u];
        uint low3  = shared_pool[wave_low_lds_base  + lane_word_base + 3u];
        shared_pool[wave_diff_dst_base + lane_word_base + 0u] = swar_sub_sint8x4_carry_free(high0, low0);
        shared_pool[wave_diff_dst_base + lane_word_base + 1u] = swar_sub_sint8x4_carry_free(high1, low1);
        shared_pool[wave_diff_dst_base + lane_word_base + 2u] = swar_sub_sint8x4_carry_free(high2, low2);
        shared_pool[wave_diff_dst_base + lane_word_base + 3u] = swar_sub_sint8x4_carry_free(high3, low3);
    } else {
        [[unroll]] for (uint word_off = lane_idx; word_off < 128u; word_off += SPEC_SG_SIZE) {
            uint high_word = shared_pool[wave_high_lds_base + word_off];
            uint low_word  = shared_pool[wave_low_lds_base  + word_off];
            shared_pool[wave_diff_dst_base + word_off] = swar_sub_sint8x4_carry_free(high_word, low_word);
        }
    }
    subgroupMemoryBarrierShared();
}

// Fast-path-only branchless merge of a finite signed 64-bit dot (`|total_s64| < 2^48`) into a compact
// `(slot_mag, slot_meta16)` accumulator slot using Lean-proved `sticky_i64_try_merge_signed_fast`
// (`wave110_shifted_tail_fused_signed_exact_i64_and_staging_exact`).
// Low 2-bit tag encoding in `slot_meta16`:
//   0 = exact zero, 1 = `SignedExactI64` (`STICKY64_FLAG_SIGNED_EXACT`), 2 = `+StickyAccI64`, 3 = `-StickyAccI64`.
// Returns `true` iff this lane must fall back to `slow_merge_signed_s64_into_meta16_slot` (keeping
// `sticky_merge_i64` at a single cold call site outside unrolled Fold loops -> 0 `v_cndmask` array muxes!).
bool try_merge_signed_s64_fast_meta16_slot(
    inout uvec2 slot_mag,
    inout uint  slot_meta16,
    uint        tracked_max_err_enc,
    uvec2       total_s64,
    int         term_exp2,
    bool        term_active
) {
    uint cur_tag     = slot_meta16 & 3u;
    int  cur_exp2    = unpack_finite_sticky_meta16_exp2(slot_meta16);
    uint cur_flags   = (cur_tag == 1u)
        ? STICKY64_FLAG_SIGNED_EXACT
        : unpack_finite_sticky_meta16_flags_tracked(slot_meta16, tracked_max_err_enc);
    uvec3 cur_packed = sticky_i64_pack_raw_uvec3(slot_mag, cur_exp2, cur_flags);
    uvec3 next_packed;
    bool need_slow   = sticky_i64_try_merge_signed_fast(cur_packed, total_s64, term_exp2, term_active, next_packed);
    if (term_active && !need_slow) {
        uint next_flags = sticky_i64_unpack_meta32_flags(next_packed.z);
        uint next_tag   = (next_flags == STICKY64_FLAG_SIGNED_EXACT) ? 1u : (next_flags & 3u);
        slot_mag        = next_packed.xy;
        slot_meta16     = pack_signed_exact_meta16(next_packed.z, next_tag);
    }
    return need_slow;
}

// Cold-path exact `sticky_merge_i64` fallback for a `(slot_mag, slot_meta16)` slot (handles both
// `SignedExactI64` tag=1 and normalized/dirty `StickyAccI64` tags 0/2/3).
void slow_merge_signed_s64_into_meta16_slot(
    inout uvec2 slot_mag,
    inout uint  slot_meta16,
    inout uint  tracked_max_err_enc,
    uvec2       total_s64,
    int         term_exp2
) {
    uint cur_tag          = slot_meta16 & 3u;
    int  cur_exp2         = unpack_finite_sticky_meta16_exp2(slot_meta16);
    uint cur_flags        = (cur_tag == 1u)
        ? STICKY64_FLAG_SIGNED_EXACT
        : unpack_finite_sticky_meta16_flags_tracked(slot_meta16, tracked_max_err_enc);
    StickyAccI64 prev_acc = (slot_meta16 == 0u)
        ? sticky_i64_zero()
        : sticky_i64_unpack_any_uvec3(sticky_i64_pack_raw_uvec3(slot_mag, cur_exp2, cur_flags));
    StickyAccI64 term_acc = sticky_i64_from_s64_lt48(total_s64, term_exp2);
    StickyAccI64 merged   = sticky_merge_i64(prev_acc, term_acc);
    slot_mag              = merged.mag;
    slot_meta16           = pack_finite_sticky_meta16_tracked(merged.exp2, merged.flags, tracked_max_err_enc);
}

// Convert a compact `(slot_mag, slot_meta16)` slot (either `SignedExactI64` tag=1 or normalized/dirty `StickyAccI64`)
// into canonical `StickyAccI64` for final `partials_out_buf` output store.
StickyAccI64 unpack_meta16_slot_to_sticky(uvec2 slot_mag, uint slot_meta16, uint tracked_max_err_enc) {
    if (slot_meta16 == 0u) {
        return sticky_i64_zero();
    }
    uint tag        = slot_meta16 & 3u;
    int  exp2_val   = unpack_finite_sticky_meta16_exp2(slot_meta16);
    uint full_flags = (tag == 1u)
        ? STICKY64_FLAG_SIGNED_EXACT
        : unpack_finite_sticky_meta16_flags_tracked(slot_meta16, tracked_max_err_enc);
    return sticky_i64_unpack_any_uvec3(sticky_i64_pack_raw_uvec3(slot_mag, exp2_val, full_flags));
}

#endif // NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_TILE_DECODE_GLSL
