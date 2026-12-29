// SPDX-License-Identifier: Apache-2.0
// Format 11 (Fp16SubtractiveFourOctave) Pass 1A Half-Tile Decoder
//   Used by: gemm_fp16_subtractive_four_octave_dual_window_verify_coop.comp,
//            gemm_fp16_subtractive_four_octave_n16_verify_coop.comp
//   Calls:   subtractive_seven_octave_abi.glsl, fp16_subtractive_four_octave_common.glsl
//   Architecture (Core Rules 2, 4, 13, 14):
//     - Fast parallel Wave32 Quad-SWAR decoder for aligned Mode 0 (PrimaryDense) and Mode 1 (DualDense):
//       all 32 lanes decode 16 rows x 2 half-rows in parallel (0 16-row serial loop, 0 per-row shuffles,
//       1 single packed subgroupInclusiveAdd for bit1+bit0+esc, 2 pure-ALU 0xE994A550u SWAR deposits).
//     - General subgroup-agnostic fallback for Mode 2 (QuadDense), ragged boundary tiles, and SG in {16, 64}.
#ifndef NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_TILE_DECODE_GLSL
#define NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_TILE_DECODE_GLSL

uint fp16_extract_unaligned_u32_window(uint word_low, uint word_high, uint bit_shift) {
    uint shift_clamped = bit_shift & 31u;
    return (word_low >> shift_clamped) | ((word_high << (31u - shift_clamped)) << 1u);
}

uint fp16_deposit_four_1bit_pure_alu(uint mask4, inout uint stream_bits) {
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

uint fp16_decode_high_quad_no_escape(uint quotient16, uint residual16, uint sign_nibble4) {
    uint sign_mask4         = expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_nibble4));
    uint q_spread_half      = (quotient16 & 0x00FFu) | ((quotient16 & 0xFF00u) << 8u);
    uint quotient_shl2      = ((q_spread_half & 0x000F000Fu) << 2u) | ((q_spread_half & 0x00F000F0u) << 6u);
    uint r_spread_half      = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
    uint residual_hi2_bytes = ((r_spread_half >> 2u) & 0x00030003u) | ((r_spread_half << 2u) & 0x03000300u);
    uint mag_high4          = quotient_shl2 + (residual_hi2_bytes ^ 0x02020202u) - 0x02020202u;
    return swar_borrow_free_neg4(mag_high4, sign_mask4);
}

void fp16_decode_low_diff_quad(
    uint residual16,
    uint pair43_byte,
    uint bit2_nib,
    uint sign_nibble4,
    uint bit1_mask4,
    uint bit0_mask4,
    uint keep_mask4,
    bool apply_band_mask,
    uint lds_high_off,
    uint lds_low_off,
    uint lds_diff_off,
    bool has_bit1_stream,
    bool has_bit0_stream,
    bool write_diff,
    inout uint bits_bit1,
    inout uint bits_bit0
) {
    uint sign_mask4    = expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_nibble4));
    uint r_spread_half = (residual16 & 0x00FFu) | ((residual16 & 0xFF00u) << 8u);
    uint mag_low4      = ((r_spread_half & 0x00030003u) << 5u) | ((r_spread_half & 0x00300030u) << 9u);
    mag_low4          |= spread_four_pair43_to_bytes_shl3(pair43_byte);
    mag_low4          |= spread_four_bit2_to_bytes_shl2(bit2_nib);
    if (has_bit1_stream) {
        mag_low4 |= fp16_deposit_four_1bit_pure_alu(bit1_mask4, bits_bit1) << 1u;
    }
    if (has_bit0_stream) {
        mag_low4 |= fp16_deposit_four_1bit_pure_alu(bit0_mask4, bits_bit0);
    }
    uint packed_low  = swar_borrow_free_neg4(mag_low4, sign_mask4);
    uint packed_high = shared_pool[lds_high_off];
    if (apply_band_mask) {
        packed_high &= keep_mask4;
        packed_low  &= keep_mask4;
        shared_pool[lds_high_off] = packed_high;
    }
    shared_pool[lds_low_off] = packed_low;
    if (write_diff) {
        shared_pool[lds_diff_off] = swar_sub_sint8x4_carry_free(packed_high, packed_low);
    }
}

uint fp16_pack_four_subgroup_lanes_u8(uint lane_byte) {
    uint byte0  = lane_byte & 0xFFu;
    uint byte1  = subgroupShuffleXor(byte0, 1u);
    uint pair16 = byte0 | (byte1 << 8u);
    uint hi16   = subgroupShuffleXor(pair16, 2u);
    return pair16 | (hi16 << 16u);
}

void decode_fp16_subtractive_half_tile_to_lds_impl(
    uint k_half,
    uint superblock_mode,
    uint dense_band_idx,
    bool has_non_primary_mode,
    bool is_ragged_tile,
    uint row_limit,
    uint col_limit,
    uint quotient_words,
    uint pair43_words,
    uint bit2_words,
    uint band_sel_base,
    uint buf1_body,
    uint esc_base,
    uint buf2_base,
    uint pair43_base,
    uint bit2_base,
    uint bit1_base,
    uint bit0_base,
    uint buf1_last_word,
    uint buf2_last_word,
    uint lane_idx,
    uint lane_lt_mask,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint wave_diff_lds_base,
    bool write_diff,
    inout uint esc_bit_cursor,
    inout uint bit1_bit_cursor,
    inout uint bit0_bit_cursor
) {
    if (SPEC_SG_SIZE == 32u && !is_ragged_tile && superblock_mode <= SUPERBLOCK_MODE_DUAL_DENSE) {
        // Fast parallel Wave32 Quad-SWAR decoder (32 lanes = 16 rows x 2 half-rows, 0 16-row serial loop!)
        uint quotient_off   = buf1_body + k_half * 64u + (lane_idx << 1u);
        uint residual_off   = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
        uint sign_off       = buf1_body + 128u + k_half * 16u + (lane_idx >> 1u);

        uint quotient_lo    = primary_weight_buf.data[quotient_off];
        uint quotient_hi    = primary_weight_buf.data[quotient_off + 1u];
        uint residual_lo    = secondary_weight_buf.data[residual_off];
        uint residual_hi    = secondary_weight_buf.data[residual_off + 1u];
        uint sign_word_raw  = primary_weight_buf.data[sign_off];

        uint bit1_mask8_lo, bit0_mask8_lo, esc_nib_lo;
        uint bit1_mask8_hi, bit0_mask8_hi, esc_nib_hi;
        build_fp16_subtractive_eight_nibble_masks_raw_esc(quotient_lo, residual_lo, bit1_mask8_lo, bit0_mask8_lo, esc_nib_lo);
        build_fp16_subtractive_eight_nibble_masks_raw_esc(quotient_hi, residual_hi, bit1_mask8_hi, bit0_mask8_hi, esc_nib_hi);

        uint bit1_mask16      = bit1_mask8_lo | (bit1_mask8_hi << 8u);
        uint bit0_mask16      = bit0_mask8_lo | (bit0_mask8_hi << 8u);
        uint packed_b10_masks = bit1_mask16 | (bit0_mask16 << 16u);
        uint esc_nib_all      = esc_nib_lo | (esc_nib_hi << 1u);

        // Single packed subgroupInclusiveAdd for all 3 cursors: bit1[9:0] | bit0[19:10] | esc_bits[31:20]
        uint packed_counts    = uint(bitCount(bit1_mask16))
                              | (uint(bitCount(bit0_mask16)) << 10u)
                              | ((uint(bitCount(esc_nib_all)) * 5u) << 20u);
        uint inclusive_counts = subgroupInclusiveAdd(packed_counts);
        uint exclusive_counts = inclusive_counts - packed_counts;
        uint total_counts     = subgroupBroadcast(inclusive_counts, gl_SubgroupSize - 1u);

        uint total_esc_bits = total_counts >> 20u;
        uint sign_bits16    = (sign_word_raw >> ((lane_idx & 1u) << 4u)) & 0xFFFFu;
        uint lds_base       = lane_idx << 2u;

        // Phase A: Unescaped W_high -> LDS, then sparse escape patch (quotient_lo/hi die here!)
        shared_pool[wave_high_lds_base + lds_base + 0u] = fp16_decode_high_quad_no_escape(quotient_lo & 0xFFFFu, residual_lo & 0xFFFFu, sign_bits16 & 0xFu);
        shared_pool[wave_high_lds_base + lds_base + 1u] = fp16_decode_high_quad_no_escape(quotient_lo >> 16u,    residual_lo >> 16u,    (sign_bits16 >> 4u) & 0xFu);
        shared_pool[wave_high_lds_base + lds_base + 2u] = fp16_decode_high_quad_no_escape(quotient_hi & 0xFFFFu, residual_hi & 0xFFFFu, (sign_bits16 >> 8u) & 0xFu);
        shared_pool[wave_high_lds_base + lds_base + 3u] = fp16_decode_high_quad_no_escape(quotient_hi >> 16u,    residual_hi >> 16u,    sign_bits16 >> 12u);

        if (total_esc_bits != 0u) {
            uint escape_bit    = esc_bit_cursor + (exclusive_counts >> 20u);
            uint rel_esc       = (esc_bit_cursor & 31u) + (exclusive_counts >> 20u);
            bool esc_in_wave   = (((esc_bit_cursor & 31u) + total_esc_bits) <= 992u);
            uint preload_esc   = esc_in_wave
                ? primary_weight_buf.data[min(esc_base + (esc_bit_cursor >> 5u) + lane_idx, buf1_last_word)]
                : 0u;
            uint w_esc         = min(rel_esc >> 5u, 30u);
            // Uniform subgroupShuffle across ALL 32 active lanes BEFORE divergent `if (esc_nib_all != 0u)`.
            uint esc_shuf_lo   = subgroupShuffle(preload_esc, w_esc);
            uint esc_shuf_hi   = subgroupShuffle(preload_esc, w_esc + 1u);
            esc_bit_cursor    += total_esc_bits;
            if (esc_nib_all != 0u) {
                uint lane_esc_mask16 = collapse_eight_nibble_escape_raw(esc_nib_all & 0x11111111u)
                                     | (collapse_eight_nibble_escape_raw((esc_nib_all >> 1u) & 0x11111111u) << 8u);
                uint bits_escape;
                if (esc_in_wave) {
                    bits_escape = fp16_extract_unaligned_u32_window(esc_shuf_lo, esc_shuf_hi, rel_esc & 31u);
                } else {
                    uint escape_word = esc_base + (escape_bit >> 5u);
                    bits_escape = fp16_extract_unaligned_u32_window(
                        primary_weight_buf.data[min(escape_word, buf1_last_word)],
                        primary_weight_buf.data[min(escape_word + 1u, buf1_last_word)],
                        escape_bit & 31u
                    );
                }
                uint escape_slots_rem = 6u;
                uint rem_esc = lane_esc_mask16;
                [[dont_unroll]] while (rem_esc != 0u) {
                    uint w_idx = uint(findLSB(rem_esc));
                    rem_esc   &= (rem_esc - 1u);
                    uint esc5  = bits_escape & 0x1Fu;
                    bits_escape >>= 5u;
                    escape_slots_rem -= 1u;
                    if (escape_slots_rem == 0u && rem_esc != 0u) {
                        escape_bit += 30u;
                        uint refill_word = esc_base + (escape_bit >> 5u);
                        bits_escape = fp16_extract_unaligned_u32_window(
                            primary_weight_buf.data[min(refill_word, buf1_last_word)],
                            primary_weight_buf.data[min(refill_word + 1u, buf1_last_word)],
                            escape_bit & 31u
                        );
                        escape_slots_rem = 6u;
                    }
                    uint byte_shift = (w_idx & 3u) << 3u;
                    uint lds_w_off  = wave_high_lds_base + lds_base + (w_idx >> 2u);
                    uint old_word   = shared_pool[lds_w_off];
                    uint delta_u8   = (((sign_bits16 >> w_idx) & 1u) != 0u) ? (0u - (esc5 << 2u)) : (esc5 << 2u);
                    uint new_byte   = (((old_word >> byte_shift) & 0xFFu) + delta_u8) & 0xFFu;
                    shared_pool[lds_w_off] = (old_word & ~(0xFFu << byte_shift)) | (new_byte << byte_shift);
                }
            }
        }
        subgroupBarrier();

        // Phase B: Load bit1/bit0 streams + dense pair43/bit2/band_sel + L1-cached residuals AFTER Phase A dies
        uint total_b1_bits  = total_counts & 0x3FFu;
        uint total_b0_bits  = (total_counts >> 10u) & 0x3FFu;
        uint clamped_w      = min(lane_idx, 17u);
        uint preload_b1     = secondary_weight_buf.data[min(bit1_base + (bit1_bit_cursor >> 5u) + clamped_w, buf2_last_word)];
        uint preload_b0     = secondary_weight_buf.data[min(bit0_base + (bit0_bit_cursor >> 5u) + clamped_w, buf2_last_word)];
        uint rel_b1         = (bit1_bit_cursor & 31u) + (exclusive_counts & 0x3FFu);
        uint w_b1           = rel_b1 >> 5u;
        uint rel_b0         = (bit0_bit_cursor & 31u) + ((exclusive_counts >> 10u) & 0x3FFu);
        uint w_b0           = rel_b0 >> 5u;
        uint bits_bit1      = fp16_extract_unaligned_u32_window(subgroupShuffle(preload_b1, w_b1), subgroupShuffle(preload_b1, w_b1 + 1u), rel_b1 & 31u);
        uint bits_bit0      = fp16_extract_unaligned_u32_window(subgroupShuffle(preload_b0, w_b0), subgroupShuffle(preload_b0, w_b0 + 1u), rel_b0 & 31u);
        bit1_bit_cursor    += total_b1_bits;
        bit0_bit_cursor    += total_b0_bits;

        uint half_row_shift = (lane_idx & 1u) << 4u;
        uint res_b_off      = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
        uint res_b_lo       = secondary_weight_buf.data[res_b_off];
        uint res_b_hi       = secondary_weight_buf.data[res_b_off + 1u];
        uint pair43_word    = secondary_weight_buf.data[pair43_base + k_half * 32u + lane_idx];
        uint bit2_bits16    = (secondary_weight_buf.data[bit2_base + k_half * 16u + (lane_idx >> 1u)] >> half_row_shift) & 0xFFFFu;
        bool is_dual_mode   = (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE);
        uint band_sel_16    = 0u;
        if (is_dual_mode) {
            uint band_sel_raw = primary_weight_buf.data[band_sel_base + k_half * 16u + (lane_idx >> 1u)];
            band_sel_16       = (band_sel_raw >> half_row_shift) & 0xFFFFu;
        }
        uint keep_bits16 = is_dual_mode ? ((dense_band_idx == 0u) ? (~band_sel_16 & 0xFFFFu) : band_sel_16) : 0xFFFFu;

        // 2x-unrolled Phase B (2 pairs of 2 quads -> halves loop branches/muxes while keeping Pre-Sched VGPRs <= 72)
        bool has_bit1_stream = (total_b1_bits != 0u);
        bool has_bit0_stream = (total_b0_bits != 0u);
        [[dont_unroll]] for (uint q_pair = 0u; q_pair < 2u; ++q_pair) {
            uint res_w  = (q_pair == 0u) ? res_b_lo : res_b_hi;
            uint q_base = q_pair << 1u;
            uint sh4_0  = q_pair << 3u;
            uint sh4_1  = sh4_0 + 4u;
            uint off0   = lds_base + q_base;
            fp16_decode_low_diff_quad(
                res_w & 0xFFFFu, (pair43_word >> (q_pair << 4u)) & 0xFFu,
                (bit2_bits16 >> sh4_0) & 0xFu, (sign_bits16 >> sh4_0) & 0xFu,
                (packed_b10_masks >> sh4_0) & 0xFu, (packed_b10_masks >> (16u + sh4_0)) & 0xFu,
                expand_bytes01_to_ff(spread_nibble_to_bytes01((keep_bits16 >> sh4_0) & 0xFu)), is_dual_mode,
                wave_high_lds_base + off0, wave_low_lds_base + off0, wave_diff_lds_base + off0,
                has_bit1_stream, has_bit0_stream, write_diff, bits_bit1, bits_bit0
            );
            fp16_decode_low_diff_quad(
                res_w >> 16u, (pair43_word >> ((q_pair << 4u) + 8u)) & 0xFFu,
                (bit2_bits16 >> sh4_1) & 0xFu, (sign_bits16 >> sh4_1) & 0xFu,
                (packed_b10_masks >> sh4_1) & 0xFu, (packed_b10_masks >> (16u + sh4_1)) & 0xFu,
                expand_bytes01_to_ff(spread_nibble_to_bytes01((keep_bits16 >> sh4_1) & 0xFu)), is_dual_mode,
                wave_high_lds_base + off0 + 1u, wave_low_lds_base + off0 + 1u, wave_diff_lds_base + off0 + 1u,
                has_bit1_stream, has_bit0_stream, write_diff, bits_bit1, bits_bit0
            );
        }
        return;
    }

    // General subgroup-agnostic fallback for Mode 2 (QuadDense), ragged boundary tiles, and SG in {16, 64}
    uint col_limit_half   = (k_half == 0u) ? min(32u, col_limit) : ((col_limit > 32u) ? (col_limit - 32u) : 0u);
    uint k_half_elem_base = (k_half == 0u) ? 0u : (row_limit * min(32u, col_limit));
    uint sg_col_step      = (SPEC_SG_SIZE >= 32u) ? 32u : 16u;

    [[dont_unroll]] for (uint row_local = 0u; row_local < 16u; ++row_local) {
        [[dont_unroll]] for (uint col_base = 0u; col_base < 32u; col_base += sg_col_step) {
            uint col_in_half    = col_base + lane_idx;
            bool lane_in_step   = (lane_idx < sg_col_step);
            bool lane_in_bounds = lane_in_step && (!is_ragged_tile || ((row_local < row_limit) && (col_in_half < col_limit_half)));
            uint rounded_quotient    = 0u;
            uint residual_low_nibble = 0u;
            uint residual_pair43     = 0u;
            uint residual_bit2       = 0u;
            uint sign_bit            = 0u;
            uint lane_band_id        = 0u;

            if (lane_in_bounds) {
                uint elem_idx       = k_half_elem_base + row_local * col_limit_half + col_in_half;
                uint quotient_word  = primary_weight_buf.data[buf1_body + (elem_idx >> 3u)];
                uint residual_word  = secondary_weight_buf.data[buf2_base + 1u + (elem_idx >> 3u)];
                uint sign_word      = primary_weight_buf.data[buf1_body + quotient_words + (elem_idx >> 5u)];
                uint p43_word       = secondary_weight_buf.data[pair43_base + (elem_idx >> 4u)];
                uint b2_word        = secondary_weight_buf.data[bit2_base + (elem_idx >> 5u)];
                rounded_quotient    = (quotient_word >> ((elem_idx & 7u) << 2u)) & 0xFu;
                residual_low_nibble = (residual_word >> ((elem_idx & 7u) << 2u)) & 0xFu;
                residual_pair43     = (p43_word >> ((elem_idx & 15u) << 1u)) & 3u;
                residual_bit2       = (b2_word >> (elem_idx & 31u)) & 1u;
                sign_bit            = (sign_word >> (elem_idx & 31u)) & 1u;
                if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                    uint band_selector_word = primary_weight_buf.data[band_sel_base + (elem_idx >> 5u)];
                    lane_band_id            = (band_selector_word >> (elem_idx & 31u)) & 1u;
                } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                    uint band_selector_word = primary_weight_buf.data[band_sel_base + (elem_idx >> 4u)];
                    lane_band_id            = (band_selector_word >> ((elem_idx & 15u) << 1u)) & 3u;
                }
            }

            bool is_escaped = lane_in_bounds && (rounded_quotient == 15u);
            uint esc_mask   = subgroupBallot(is_escaped).x;
            if (esc_mask != 0u) {
                if (is_escaped) {
                    uint esc_bit   = esc_bit_cursor + uint(bitCount(esc_mask & lane_lt_mask)) * 5u;
                    uint esc_word  = esc_bit >> 5u;
                    uint word_low  = primary_weight_buf.data[min(esc_base + esc_word, buf1_last_word)];
                    uint word_high = primary_weight_buf.data[min(esc_base + esc_word + 1u, buf1_last_word)];
                    rounded_quotient = 15u + extract_5bit_from_word_pair(word_low, word_high, esc_bit & 31u);
                }
                esc_bit_cursor += uint(bitCount(esc_mask)) * 5u;
            }

            uint residual_sign_bit  = residual_low_nibble >> 3u;
            uint effective_quotient = (rounded_quotient << 1u) - residual_sign_bit;

            bool need_bit1 = lane_in_bounds && (effective_quotient < 16u);
            uint bit1_mask = subgroupBallot(need_bit1).x;
            uint residual_bit1 = 0u;
            if (bit1_mask != 0u) {
                if (need_bit1) {
                    uint bit_pos = bit1_bit_cursor + uint(bitCount(bit1_mask & lane_lt_mask));
                    residual_bit1 = (secondary_weight_buf.data[min(bit1_base + (bit_pos >> 5u), buf2_last_word)] >> (bit_pos & 31u)) & 1u;
                }
                bit1_bit_cursor += uint(bitCount(bit1_mask));
            }

            bool need_bit0 = lane_in_bounds && (effective_quotient < 8u);
            uint bit0_mask = subgroupBallot(need_bit0).x;
            uint residual_bit0 = 0u;
            if (bit0_mask != 0u) {
                if (need_bit0) {
                    uint bit_pos = bit0_bit_cursor + uint(bitCount(bit0_mask & lane_lt_mask));
                    residual_bit0 = (secondary_weight_buf.data[min(bit0_base + (bit_pos >> 5u), buf2_last_word)] >> (bit_pos & 31u)) & 1u;
                }
                bit0_bit_cursor += uint(bitCount(bit0_mask));
            }

            int weight_high_limb = 0;
            int weight_low_limb  = 0;
            if (lane_in_bounds && (!has_non_primary_mode || lane_band_id == dense_band_idx)) {
                uint magnitude = combine_fp16_subtractive_four_octave_magnitude(
                    rounded_quotient, residual_low_nibble,
                    residual_pair43, residual_bit2, residual_bit1, residual_bit0
                );
                reconstruct_subtractive_radix128_from_mag_sign(
                    magnitude, sign_bit, weight_high_limb, weight_low_limb
                );
            }

            uint packed_high = fp16_pack_four_subgroup_lanes_u8(uint(weight_high_limb));
            uint packed_low  = fp16_pack_four_subgroup_lanes_u8(uint(weight_low_limb));
            if (lane_in_step && ((lane_idx & 3u) == 0u)) {
                uint lds_off = row_local * 8u + (col_in_half >> 2u);
                shared_pool[wave_high_lds_base + lds_off] = packed_high;
                shared_pool[wave_low_lds_base  + lds_off] = packed_low;
                if (write_diff) {
                    shared_pool[wave_diff_lds_base + lds_off] = swar_sub_sint8x4_carry_free(packed_high, packed_low);
                }
            }
        }
    }
}

#endif // NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_TILE_DECODE_GLSL
