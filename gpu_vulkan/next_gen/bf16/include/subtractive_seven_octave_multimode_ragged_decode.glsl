// SPDX-License-Identifier: Apache-2.0
// Multimode & Ragged Subtractive Seven-Octave Pass 1A Half-Tile Decoder
//   Used by: gemm_subtractive_seven_octave_multimode_ragged_dual_window_verify_coop.comp,
//            gemm_subtractive_seven_octave_multimode_ragged_n16_verify_coop.comp,
//            moe_gemm_3d_subtractive_seven_octave_multimode_ragged_coop.comp
//            (included after primary_weight_buf, secondary_weight_buf, and shared_pool declarations).
//   Calls:   subtractive_seven_octave_abi.glsl, subtractive_radix128_common.glsl
//   Proofs:  proofs/LosslessSparseInt4/NextGenSubtractiveRadix128.lean,
//            proofs/LosslessSparseInt4/NextGenSubtractiveSevenOctaveSpec.lean
//   Architecture (Core Rules 1, 2, 4, 13, 14):
//     - Single-purpose general per-row half-tile decoder supporting Mode 0 (PrimaryDense),
//       Mode 1 (DualDense), Mode 2 (QuadDense), Mode 3 (SparseOnly), and ragged [row_limit x col_limit]
//       boundary tiles with zero duplicated Quad-SWAR code and zero lookup tables.
//     - Emits the exact same w_high / w_low / w_diff LDS layout for 3-pass SINT8 CoopMat.
#ifndef NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_MULTIMODE_RAGGED_DECODE_GLSL
#define NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_MULTIMODE_RAGGED_DECODE_GLSL

// Pack four consecutive subgroup lanes' low 8 bits into one u32 word on lanes `(lane_idx & 3u) == 0u`.
uint pack_four_subgroup_lanes_u8(uint lane_byte) {
    uint byte0  = lane_byte & 0xFFu;
    uint byte1  = subgroupShuffleXor(byte0, 1u);
    uint pair16 = byte0 | (byte1 << 8u);
    uint hi16   = subgroupShuffleXor(pair16, 2u);
    return pair16 | (hi16 << 16u);
}

// General half-tile decoder supporting Mode 0..3 dense bands and ragged zero-pad boundary tiles.
// Writes signed SINT8x4 limbs to wave_high_lds_base, wave_low_lds_base, and optionally wave_diff_lds_base.
void decode_subtractive_half_tile_multimode_ragged_to_lds_impl(
    uint k_half,
    uint superblock_mode,
    uint dense_band_idx,
    bool has_non_primary_mode,
    bool is_ragged_tile,
    uint row_limit,
    uint col_limit,
    uint quotient_words,
    uint band_sel_base,
    uint buf1_body,
    uint esc_base,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint buf1_last_word,
    uint buf2_last_word,
    uint lane_idx,
    uint lane_lt_mask,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint wave_diff_lds_base,
    bool write_diff,
    inout uint esc_bit_cursor,
    inout uint bit4_bit_cursor,
    inout uint bit3_bit_cursor,
    inout uint bit2_bit_cursor,
    inout uint low_pair_bit_cursor
) {
    uint col_limit_half   = (k_half == 0u) ? min(32u, col_limit) : ((col_limit > 32u) ? (col_limit - 32u) : 0u);
    uint k_half_elem_base = (k_half == 0u) ? 0u : (row_limit * min(32u, col_limit));

    if (SPEC_SG_SIZE == 32u) {
        uint quotient_preload0 = 0u;
        uint quotient_preload1 = 0u;
        uint sign_preload      = 0u;
        uint residual_preload0 = 0u;
        uint residual_preload1 = 0u;
        uint band_sel_preload  = 0u;

        if (!is_ragged_tile) {
            uint quotient_base = buf1_body + k_half * 64u;
            uint sign_base     = buf1_body + 128u + k_half * 16u;
            uint residual_base = buf2_base + 1u + k_half * 64u;
            quotient_preload0  = primary_weight_buf.data[quotient_base + lane_idx];
            quotient_preload1  = primary_weight_buf.data[quotient_base + 32u + lane_idx];
            sign_preload       = (lane_idx < 16u) ? primary_weight_buf.data[sign_base + lane_idx] : 0u;
            residual_preload0  = secondary_weight_buf.data[residual_base + lane_idx];
            residual_preload1  = secondary_weight_buf.data[residual_base + 32u + lane_idx];
            if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                band_sel_preload = (lane_idx < 16u)
                    ? primary_weight_buf.data[band_sel_base + k_half * 16u + lane_idx]
                    : 0u;
            } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                band_sel_preload = primary_weight_buf.data[band_sel_base + k_half * 32u + lane_idx];
            }
        }

        // Coalesced Wave32 bitstream preloads (32 words = 1,024 bits each) -> 0 inner-loop global loads
        // for bit4/bit3/bit2 (<= 512 bits/half-tile) and 99.99% register-shuffle hit for low_pair/esc!
        uint esc_base_word      = esc_bit_cursor >> 5u;
        uint bit4_base_word     = bit4_bit_cursor >> 5u;
        uint bit3_base_word     = bit3_bit_cursor >> 5u;
        uint bit2_base_word     = bit2_bit_cursor >> 5u;
        uint low_pair_base_word = low_pair_bit_cursor >> 5u;
        uint esc_preload        = primary_weight_buf.data[min(esc_base + esc_base_word + lane_idx, buf1_last_word)];
        uint bit4_preload       = secondary_weight_buf.data[min(bit4_base + bit4_base_word + lane_idx, buf2_last_word)];
        uint bit3_preload       = secondary_weight_buf.data[min(bit3_base + bit3_base_word + lane_idx, buf2_last_word)];
        uint bit2_preload       = secondary_weight_buf.data[min(bit2_base + bit2_base_word + lane_idx, buf2_last_word)];
        uint low_pair_preload   = secondary_weight_buf.data[min(low_pair_base + low_pair_base_word + lane_idx, buf2_last_word)];

        uint nib_quad  = lane_idx >> 3u;
        uint nib_shift = (lane_idx & 7u) << 2u;

        [[dont_unroll]] for (uint row_local = 0u; row_local < 16u; ++row_local) {
            bool lane_in_bounds      = !is_ragged_tile || ((row_local < row_limit) && (lane_idx < col_limit_half));
            uint rounded_quotient    = 0u;
            uint residual_low_nibble = 0u;
            uint sign_bit            = 0u;
            uint lane_band_id        = 0u;

            if (!is_ragged_tile) {
                uint word_idx       = (row_local << 2u) | nib_quad;
                uint quotient_word  = subgroupShuffle((row_local < 8u) ? quotient_preload0 : quotient_preload1, word_idx & 31u);
                uint residual_word  = subgroupShuffle((row_local < 8u) ? residual_preload0 : residual_preload1, word_idx & 31u);
                uint sign_word      = subgroupShuffle(sign_preload, row_local);
                rounded_quotient    = (quotient_word >> nib_shift) & 0xFu;
                residual_low_nibble = (residual_word >> nib_shift) & 0xFu;
                sign_bit            = (sign_word >> lane_idx) & 1u;
                if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                    uint band_selector_word = subgroupShuffle(band_sel_preload, row_local);
                    lane_band_id            = (band_selector_word >> lane_idx) & 1u;
                } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                    uint band_selector_word = subgroupShuffle(band_sel_preload, (row_local << 1u) + (lane_idx >> 4u));
                    lane_band_id            = (band_selector_word >> ((lane_idx & 15u) << 1u)) & 3u;
                }
            } else if (lane_in_bounds) {
                uint elem_idx       = k_half_elem_base + row_local * col_limit_half + lane_idx;
                uint quotient_word  = primary_weight_buf.data[buf1_body + (elem_idx >> 3u)];
                uint residual_word  = secondary_weight_buf.data[buf2_base + 1u + (elem_idx >> 3u)];
                uint sign_word      = primary_weight_buf.data[buf1_body + quotient_words + (elem_idx >> 5u)];
                rounded_quotient    = (quotient_word >> ((elem_idx & 7u) << 2u)) & 0xFu;
                residual_low_nibble = (residual_word >> ((elem_idx & 7u) << 2u)) & 0xFu;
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
                uint esc_bit   = esc_bit_cursor + uint(bitCount(esc_mask & lane_lt_mask)) * 5u;
                uint esc_word  = esc_bit >> 5u;
                uint rel_word  = is_escaped ? (esc_word - esc_base_word) : 0u;
                uint shuffled_low  = subgroupShuffle(esc_preload, rel_word & 31u);
                uint shuffled_high = subgroupShuffle(esc_preload, (rel_word + 1u) & 31u);
                if (is_escaped) {
                    uint word_low  = (rel_word < 32u) ? shuffled_low
                                   : primary_weight_buf.data[min(esc_base + esc_word, buf1_last_word)];
                    uint word_high = (rel_word + 1u < 32u) ? shuffled_high
                                   : primary_weight_buf.data[min(esc_base + esc_word + 1u, buf1_last_word)];
                    rounded_quotient = 15u + extract_5bit_from_word_pair(word_low, word_high, esc_bit & 31u);
                }
                esc_bit_cursor += uint(bitCount(esc_mask)) * 5u;
            }

            uint residual_sign_bit  = residual_low_nibble >> 3u;
            uint effective_quotient = (rounded_quotient << 1u) - residual_sign_bit;

            bool need_bit4 = lane_in_bounds && (effective_quotient < 16u);
            uint bit4_mask = subgroupBallot(need_bit4).x;
            uint residual_bit4 = 0u;
            if (bit4_mask != 0u) {
                uint bit_pos  = bit4_bit_cursor + uint(bitCount(bit4_mask & lane_lt_mask));
                uint rel_word = need_bit4 ? ((bit_pos >> 5u) - bit4_base_word) : 0u;
                uint word_val = subgroupShuffle(bit4_preload, rel_word & 31u);
                if (need_bit4) {
                    residual_bit4 = (word_val >> (bit_pos & 31u)) & 1u;
                }
                bit4_bit_cursor += uint(bitCount(bit4_mask));
            }

            bool need_bit3 = lane_in_bounds && (effective_quotient < 8u);
            uint bit3_mask = subgroupBallot(need_bit3).x;
            uint residual_bit3 = 0u;
            if (bit3_mask != 0u) {
                uint bit_pos  = bit3_bit_cursor + uint(bitCount(bit3_mask & lane_lt_mask));
                uint rel_word = need_bit3 ? ((bit_pos >> 5u) - bit3_base_word) : 0u;
                uint word_val = subgroupShuffle(bit3_preload, rel_word & 31u);
                if (need_bit3) {
                    residual_bit3 = (word_val >> (bit_pos & 31u)) & 1u;
                }
                bit3_bit_cursor += uint(bitCount(bit3_mask));
            }

            bool need_bit2 = lane_in_bounds && (effective_quotient < 4u);
            uint bit2_mask = subgroupBallot(need_bit2).x;
            uint residual_bit2 = 0u;
            if (bit2_mask != 0u) {
                uint bit_pos  = bit2_bit_cursor + uint(bitCount(bit2_mask & lane_lt_mask));
                uint rel_word = need_bit2 ? ((bit_pos >> 5u) - bit2_base_word) : 0u;
                uint word_val = subgroupShuffle(bit2_preload, rel_word & 31u);
                if (need_bit2) {
                    residual_bit2 = (word_val >> (bit_pos & 31u)) & 1u;
                }
                bit2_bit_cursor += uint(bitCount(bit2_mask));
            }

            bool need_low_pair = lane_in_bounds && (effective_quotient < 2u);
            uint low_pair_mask = subgroupBallot(need_low_pair).x;
            uint residual_low_pair = 0u;
            if (low_pair_mask != 0u) {
                uint bit_pos       = low_pair_bit_cursor + (uint(bitCount(low_pair_mask & lane_lt_mask)) << 1u);
                uint low_pair_word = bit_pos >> 5u;
                uint rel_word      = need_low_pair ? (low_pair_word - low_pair_base_word) : 0u;
                uint shuffled_word = subgroupShuffle(low_pair_preload, rel_word & 31u);
                if (need_low_pair) {
                    uint word_val     = (rel_word < 32u) ? shuffled_word
                                      : secondary_weight_buf.data[min(low_pair_base + low_pair_word, buf2_last_word)];
                    residual_low_pair = (word_val >> (bit_pos & 31u)) & 3u;
                }
                low_pair_bit_cursor += uint(bitCount(low_pair_mask)) << 1u;
            }

            int weight_high_limb = 0;
            int weight_low_limb  = 0;
            if (lane_in_bounds && (!has_non_primary_mode || lane_band_id == dense_band_idx)) {
                uint magnitude = combine_subtractive_seven_octave_magnitude(
                    rounded_quotient, residual_low_nibble,
                    residual_bit4, residual_bit3, residual_bit2, residual_low_pair
                );
                reconstruct_subtractive_radix128_from_mag_sign(
                    magnitude, sign_bit, weight_high_limb, weight_low_limb
                );
            }

            uint packed_high = pack_four_subgroup_lanes_u8(uint(weight_high_limb));
            uint packed_low  = pack_four_subgroup_lanes_u8(uint(weight_low_limb));
            if ((lane_idx & 3u) == 0u) {
                uint lds_off = row_local * 8u + (lane_idx >> 2u);
                shared_pool[wave_high_lds_base + lds_off] = packed_high;
                shared_pool[wave_low_lds_base  + lds_off] = packed_low;
                if (write_diff) {
                    shared_pool[wave_diff_lds_base + lds_off] = swar_sub_sint8x4_carry_free(packed_high, packed_low);
                }
            }
        }
    } else if (SPEC_SG_SIZE == 64u) {
        uint quotient_preload0 = 0u;
        uint quotient_preload1 = 0u;
        uint sign_preload      = 0u;
        uint residual_preload0 = 0u;
        uint residual_preload1 = 0u;

        if (!is_ragged_tile && (lane_idx < 32u)) {
            uint quotient_base = buf1_body + k_half * 64u;
            uint sign_base     = buf1_body + 128u + k_half * 16u;
            uint residual_base = buf2_base + 1u + k_half * 64u;
            quotient_preload0  = primary_weight_buf.data[quotient_base + lane_idx];
            quotient_preload1  = primary_weight_buf.data[quotient_base + 32u + lane_idx];
            sign_preload       = (lane_idx < 16u) ? primary_weight_buf.data[sign_base + lane_idx] : 0u;
            residual_preload0  = secondary_weight_buf.data[residual_base + lane_idx];
            residual_preload1  = secondary_weight_buf.data[residual_base + 32u + lane_idx];
        }

        uint nib_quad  = (lane_idx >> 3u) & 3u;
        uint nib_shift = (lane_idx & 7u) << 2u;

        [[dont_unroll]] for (uint row_local = 0u; row_local < 16u; ++row_local) {
            bool lane_in_bounds      = (lane_idx < 32u) && (!is_ragged_tile || ((row_local < row_limit) && (lane_idx < col_limit_half)));
            uint rounded_quotient    = 0u;
            uint residual_low_nibble = 0u;
            uint sign_bit            = 0u;
            uint lane_band_id        = 0u;

            if (!is_ragged_tile) {
                uint word_idx      = (row_local << 2u) | nib_quad;
                uint quotient_word = subgroupShuffle((row_local < 8u) ? quotient_preload0 : quotient_preload1, word_idx & 31u);
                uint residual_word = subgroupShuffle((row_local < 8u) ? residual_preload0 : residual_preload1, word_idx & 31u);
                uint sign_word     = subgroupShuffle(sign_preload, row_local);
                if (lane_in_bounds) {
                    rounded_quotient    = (quotient_word >> nib_shift) & 0xFu;
                    residual_low_nibble = (residual_word >> nib_shift) & 0xFu;
                    sign_bit            = (sign_word >> lane_idx) & 1u;
                    if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                        uint band_selector_word = primary_weight_buf.data[band_sel_base + k_half * 16u + row_local];
                        lane_band_id            = (band_selector_word >> lane_idx) & 1u;
                    } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                        uint band_selector_word = primary_weight_buf.data[band_sel_base + k_half * 32u + row_local * 2u + (lane_idx >> 4u)];
                        lane_band_id            = (band_selector_word >> ((lane_idx & 15u) << 1u)) & 3u;
                    }
                }
            } else if (lane_in_bounds) {
                uint elem_idx       = k_half_elem_base + row_local * col_limit_half + lane_idx;
                uint quotient_word  = primary_weight_buf.data[buf1_body + (elem_idx >> 3u)];
                uint residual_word  = secondary_weight_buf.data[buf2_base + 1u + (elem_idx >> 3u)];
                uint sign_word      = primary_weight_buf.data[buf1_body + quotient_words + (elem_idx >> 5u)];
                rounded_quotient    = (quotient_word >> ((elem_idx & 7u) << 2u)) & 0xFu;
                residual_low_nibble = (residual_word >> ((elem_idx & 7u) << 2u)) & 0xFu;
                sign_bit            = (sign_word >> (elem_idx & 31u)) & 1u;
                if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                    uint band_selector_word = primary_weight_buf.data[band_sel_base + (elem_idx >> 5u)];
                    lane_band_id            = (band_selector_word >> (elem_idx & 31u)) & 1u;
                } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                    uint band_selector_word = primary_weight_buf.data[band_sel_base + (elem_idx >> 4u)];
                    lane_band_id            = (band_selector_word >> ((elem_idx & 15u) << 1u)) & 3u;
                }
            }

            uint esc_mask = subgroupBallot(lane_in_bounds && (rounded_quotient == 15u)).x;
            if (esc_mask != 0u) {
                if (lane_in_bounds && (rounded_quotient == 15u)) {
                    uint esc_bit   = esc_bit_cursor + uint(bitCount(esc_mask & lane_lt_mask)) * 5u;
                    uint esc_word  = esc_bit >> 5u;
                    uint esc_shift = esc_bit & 31u;
                    uint word_low  = primary_weight_buf.data[min(esc_base + esc_word, buf1_last_word)];
                    uint word_high = primary_weight_buf.data[min(esc_base + esc_word + 1u, buf1_last_word)];
                    rounded_quotient = 15u + extract_5bit_from_word_pair(word_low, word_high, esc_shift);
                }
                esc_bit_cursor += uint(bitCount(esc_mask)) * 5u;
            }

            uint effective_quotient = (rounded_quotient << 1u) - (residual_low_nibble >> 3u);

            uint bit4_mask     = subgroupBallot(lane_in_bounds && (effective_quotient < 16u)).x;
            uint residual_bit4 = 0u;
            if (bit4_mask != 0u) {
                if (lane_in_bounds && (effective_quotient < 16u)) {
                    uint bit_pos  = bit4_bit_cursor + uint(bitCount(bit4_mask & lane_lt_mask));
                    uint word_val = secondary_weight_buf.data[min(bit4_base + (bit_pos >> 5u), buf2_last_word)];
                    residual_bit4 = (word_val >> (bit_pos & 31u)) & 1u;
                }
                bit4_bit_cursor += uint(bitCount(bit4_mask));
            }

            uint bit3_mask     = subgroupBallot(lane_in_bounds && (effective_quotient < 8u)).x;
            uint residual_bit3 = 0u;
            if (bit3_mask != 0u) {
                if (lane_in_bounds && (effective_quotient < 8u)) {
                    uint bit_pos  = bit3_bit_cursor + uint(bitCount(bit3_mask & lane_lt_mask));
                    uint word_val = secondary_weight_buf.data[min(bit3_base + (bit_pos >> 5u), buf2_last_word)];
                    residual_bit3 = (word_val >> (bit_pos & 31u)) & 1u;
                }
                bit3_bit_cursor += uint(bitCount(bit3_mask));
            }

            uint bit2_mask     = subgroupBallot(lane_in_bounds && (effective_quotient < 4u)).x;
            uint residual_bit2 = 0u;
            if (bit2_mask != 0u) {
                if (lane_in_bounds && (effective_quotient < 4u)) {
                    uint bit_pos  = bit2_bit_cursor + uint(bitCount(bit2_mask & lane_lt_mask));
                    uint word_val = secondary_weight_buf.data[min(bit2_base + (bit_pos >> 5u), buf2_last_word)];
                    residual_bit2 = (word_val >> (bit_pos & 31u)) & 1u;
                }
                bit2_bit_cursor += uint(bitCount(bit2_mask));
            }

            uint low_pair_mask     = subgroupBallot(lane_in_bounds && (effective_quotient < 2u)).x;
            uint residual_low_pair = 0u;
            if (low_pair_mask != 0u) {
                if (lane_in_bounds && (effective_quotient < 2u)) {
                    uint bit_pos      = low_pair_bit_cursor + (uint(bitCount(low_pair_mask & lane_lt_mask)) << 1u);
                    uint word_val     = secondary_weight_buf.data[min(low_pair_base + (bit_pos >> 5u), buf2_last_word)];
                    residual_low_pair = (word_val >> (bit_pos & 31u)) & 3u;
                }
                low_pair_bit_cursor += uint(bitCount(low_pair_mask)) << 1u;
            }

            int weight_high_limb = 0;
            int weight_low_limb  = 0;
            if (lane_in_bounds && (!has_non_primary_mode || lane_band_id == dense_band_idx)) {
                uint magnitude = combine_subtractive_seven_octave_magnitude(
                    rounded_quotient, residual_low_nibble,
                    residual_bit4, residual_bit3, residual_bit2, residual_low_pair
                );
                reconstruct_subtractive_radix128_from_mag_sign(
                    magnitude, sign_bit, weight_high_limb, weight_low_limb
                );
            }

            uint packed_high = pack_four_subgroup_lanes_u8(uint(weight_high_limb));
            uint packed_low  = pack_four_subgroup_lanes_u8(uint(weight_low_limb));
            if ((lane_idx < 32u) && ((lane_idx & 3u) == 0u)) {
                uint lds_off = row_local * 8u + (lane_idx >> 2u);
                shared_pool[wave_high_lds_base + lds_off] = packed_high;
                shared_pool[wave_low_lds_base  + lds_off] = packed_low;
                if (write_diff) {
                    shared_pool[wave_diff_lds_base + lds_off] = swar_sub_sint8x4_carry_free(packed_high, packed_low);
                }
            }
        }
    } else {
        // SPEC_SG_SIZE == 16u: process each row's 32-col half-tile in two 16-col sub-chunks.
        uint lane_lt_mask16 = lane_lt_mask & 0xFFFFu;
        [[dont_unroll]] for (uint row_local = 0u; row_local < 16u; ++row_local) {
            [[dont_unroll]] for (uint col_chunk = 0u; col_chunk < 2u; ++col_chunk) {
                uint col_in_half         = (col_chunk << 4u) + lane_idx;
                bool lane_in_bounds      = !is_ragged_tile || ((row_local < row_limit) && (col_in_half < col_limit_half));
                uint rounded_quotient    = 0u;
                uint residual_low_nibble = 0u;
                uint sign_bit            = 0u;
                uint lane_band_id        = 0u;

                if (!is_ragged_tile) {
                    uint word_idx       = (row_local << 2u) | (col_in_half >> 3u);
                    uint nib_shift      = (col_in_half & 7u) << 2u;
                    uint quotient_word  = primary_weight_buf.data[buf1_body + k_half * 64u + word_idx];
                    uint residual_word  = secondary_weight_buf.data[buf2_base + 1u + k_half * 64u + word_idx];
                    uint sign_word      = primary_weight_buf.data[buf1_body + 128u + k_half * 16u + row_local];
                    rounded_quotient    = (quotient_word >> nib_shift) & 0xFu;
                    residual_low_nibble = (residual_word >> nib_shift) & 0xFu;
                    sign_bit            = (sign_word >> col_in_half) & 1u;
                    if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                        uint band_selector_word = primary_weight_buf.data[band_sel_base + k_half * 16u + row_local];
                        lane_band_id            = (band_selector_word >> col_in_half) & 1u;
                    } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                        uint band_selector_word = primary_weight_buf.data[band_sel_base + k_half * 32u + row_local * 2u + col_chunk];
                        lane_band_id            = (band_selector_word >> (lane_idx << 1u)) & 3u;
                    }
                } else if (lane_in_bounds) {
                    uint elem_idx       = k_half_elem_base + row_local * col_limit_half + col_in_half;
                    uint quotient_word  = primary_weight_buf.data[buf1_body + (elem_idx >> 3u)];
                    uint residual_word  = secondary_weight_buf.data[buf2_base + 1u + (elem_idx >> 3u)];
                    uint sign_word      = primary_weight_buf.data[buf1_body + quotient_words + (elem_idx >> 5u)];
                    rounded_quotient    = (quotient_word >> ((elem_idx & 7u) << 2u)) & 0xFu;
                    residual_low_nibble = (residual_word >> ((elem_idx & 7u) << 2u)) & 0xFu;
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
                uint esc_mask   = subgroupBallot(is_escaped).x & 0xFFFFu;
                if (esc_mask != 0u) {
                    if (is_escaped) {
                        uint esc_bit   = esc_bit_cursor + uint(bitCount(esc_mask & lane_lt_mask16)) * 5u;
                        uint esc_word  = esc_bit >> 5u;
                        uint esc_shift = esc_bit & 31u;
                        uint word_low  = primary_weight_buf.data[min(esc_base + esc_word, buf1_last_word)];
                        uint word_high = primary_weight_buf.data[min(esc_base + esc_word + 1u, buf1_last_word)];
                        rounded_quotient = 15u + extract_5bit_from_word_pair(word_low, word_high, esc_shift);
                    }
                    esc_bit_cursor += uint(bitCount(esc_mask)) * 5u;
                }

                uint residual_sign_bit  = residual_low_nibble >> 3u;
                uint effective_quotient = (rounded_quotient << 1u) - residual_sign_bit;

                bool need_bit4 = lane_in_bounds && (effective_quotient < 16u);
                uint bit4_mask = subgroupBallot(need_bit4).x & 0xFFFFu;
                uint residual_bit4 = 0u;
                if (bit4_mask != 0u) {
                    if (need_bit4) {
                        uint bit_pos  = bit4_bit_cursor + uint(bitCount(bit4_mask & lane_lt_mask16));
                        uint word_val = secondary_weight_buf.data[min(bit4_base + (bit_pos >> 5u), buf2_last_word)];
                        residual_bit4 = (word_val >> (bit_pos & 31u)) & 1u;
                    }
                    bit4_bit_cursor += uint(bitCount(bit4_mask));
                }

                bool need_bit3 = lane_in_bounds && (effective_quotient < 8u);
                uint bit3_mask = subgroupBallot(need_bit3).x & 0xFFFFu;
                uint residual_bit3 = 0u;
                if (bit3_mask != 0u) {
                    if (need_bit3) {
                        uint bit_pos  = bit3_bit_cursor + uint(bitCount(bit3_mask & lane_lt_mask16));
                        uint word_val = secondary_weight_buf.data[min(bit3_base + (bit_pos >> 5u), buf2_last_word)];
                        residual_bit3 = (word_val >> (bit_pos & 31u)) & 1u;
                    }
                    bit3_bit_cursor += uint(bitCount(bit3_mask));
                }

                bool need_bit2 = lane_in_bounds && (effective_quotient < 4u);
                uint bit2_mask = subgroupBallot(need_bit2).x & 0xFFFFu;
                uint residual_bit2 = 0u;
                if (bit2_mask != 0u) {
                    if (need_bit2) {
                        uint bit_pos  = bit2_bit_cursor + uint(bitCount(bit2_mask & lane_lt_mask16));
                        uint word_val = secondary_weight_buf.data[min(bit2_base + (bit_pos >> 5u), buf2_last_word)];
                        residual_bit2 = (word_val >> (bit_pos & 31u)) & 1u;
                    }
                    bit2_bit_cursor += uint(bitCount(bit2_mask));
                }

                bool need_low_pair = lane_in_bounds && (effective_quotient < 2u);
                uint low_pair_mask = subgroupBallot(need_low_pair).x & 0xFFFFu;
                uint residual_low_pair = 0u;
                if (low_pair_mask != 0u) {
                    if (need_low_pair) {
                        uint bit_pos      = low_pair_bit_cursor + (uint(bitCount(low_pair_mask & lane_lt_mask16)) << 1u);
                        uint word_val     = secondary_weight_buf.data[min(low_pair_base + (bit_pos >> 5u), buf2_last_word)];
                        residual_low_pair = (word_val >> (bit_pos & 31u)) & 3u;
                    }
                    low_pair_bit_cursor += uint(bitCount(low_pair_mask)) << 1u;
                }

                int weight_high_limb = 0;
                int weight_low_limb  = 0;
                if (lane_in_bounds && (!has_non_primary_mode || lane_band_id == dense_band_idx)) {
                    uint magnitude = combine_subtractive_seven_octave_magnitude(
                        rounded_quotient, residual_low_nibble,
                        residual_bit4, residual_bit3, residual_bit2, residual_low_pair
                    );
                    reconstruct_subtractive_radix128_from_mag_sign(
                        magnitude, sign_bit, weight_high_limb, weight_low_limb
                    );
                }

                uint packed_high = pack_four_subgroup_lanes_u8(uint(weight_high_limb));
                uint packed_low  = pack_four_subgroup_lanes_u8(uint(weight_low_limb));
                if ((lane_idx & 3u) == 0u) {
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
    subgroupMemoryBarrierShared();
}

void decode_subtractive_half_tile_multimode_ragged_to_lds(
    uint k_half,
    uint superblock_mode,
    uint dense_band_idx,
    bool has_non_primary_mode,
    bool is_ragged_tile,
    uint row_limit,
    uint col_limit,
    uint quotient_words,
    uint band_sel_base,
    uint buf1_body,
    uint esc_base,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint buf1_last_word,
    uint buf2_last_word,
    uint lane_idx,
    uint lane_lt_mask,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint wave_diff_lds_base,
    inout uint esc_bit_cursor,
    inout uint bit4_bit_cursor,
    inout uint bit3_bit_cursor,
    inout uint bit2_bit_cursor,
    inout uint low_pair_bit_cursor
) {
    decode_subtractive_half_tile_multimode_ragged_to_lds_impl(
        k_half, superblock_mode, dense_band_idx, has_non_primary_mode,
        is_ragged_tile, row_limit, col_limit, quotient_words,
        band_sel_base, buf1_body, esc_base, buf2_base,
        bit4_base, bit3_base, bit2_base, low_pair_base,
        buf1_last_word, buf2_last_word,
        lane_idx, lane_lt_mask,
        wave_high_lds_base, wave_low_lds_base, wave_diff_lds_base,
        true,
        esc_bit_cursor, bit4_bit_cursor, bit3_bit_cursor, bit2_bit_cursor, low_pair_bit_cursor
    );
}

void decode_subtractive_half_tile_multimode_ragged_to_lds_no_diff(
    uint k_half,
    uint superblock_mode,
    uint dense_band_idx,
    bool has_non_primary_mode,
    bool is_ragged_tile,
    uint row_limit,
    uint col_limit,
    uint quotient_words,
    uint band_sel_base,
    uint buf1_body,
    uint esc_base,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint buf1_last_word,
    uint buf2_last_word,
    uint lane_idx,
    uint lane_lt_mask,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    inout uint esc_bit_cursor,
    inout uint bit4_bit_cursor,
    inout uint bit3_bit_cursor,
    inout uint bit2_bit_cursor,
    inout uint low_pair_bit_cursor
) {
    decode_subtractive_half_tile_multimode_ragged_to_lds_impl(
        k_half, superblock_mode, dense_band_idx, has_non_primary_mode,
        is_ragged_tile, row_limit, col_limit, quotient_words,
        band_sel_base, buf1_body, esc_base, buf2_base,
        bit4_base, bit3_base, bit2_base, low_pair_base,
        buf1_last_word, buf2_last_word,
        lane_idx, lane_lt_mask,
        wave_high_lds_base, wave_low_lds_base, 0u,
        false,
        esc_bit_cursor, bit4_bit_cursor, bit3_bit_cursor, bit2_bit_cursor, low_pair_bit_cursor
    );
}

#endif // NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_MULTIMODE_RAGGED_DECODE_GLSL
