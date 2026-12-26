// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact lossless `FP16` decoder for `FormatId::Fp16SubtractiveFourOctave = 11`
//! (`100.000%` exact across all `65,536` `FP16` patterns, ragged shapes, `Mode 0..3`,
//! `deep_bands`, and `column_shift`).
//!
//! Used by: `mod.rs`, `anchor_and_pack.rs`, `verify_lossless.rs`.
//! Calls: `binary_format.rs`, `mod.rs`.

use super::{
    decode_four_octave_magnitude, decode_fp16_anchor_u8, denormalize_finite_nonzero_fp16,
    Fp16SuperblockMode, FP16_EMPTY_ROW_ANCHOR_EXP_U8,
};
use crate::next_gen_codec::binary_format::{
    ceil_div, decode_group_k_blocks_flag, read_bits_u32, SubtractiveFourOctaveFp16Buffer1Header,
    SubtractiveFourOctaveFp16Buffer2Header, ABSENT_WORD_OFF, BUF1_FLAG_HAS_COLUMN_SHIFT,
    BUF1_FLAG_HAS_DEEP_BANDS, BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, BUF1_FLAG_HAS_NONFINITE,
    BUF1_FLAG_RAGGED_ZERO_PAD, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};
use rayon::prelude::*;

/// Bit-exact lossless decoder for `FormatId::Fp16SubtractiveFourOctave = 11`.
pub fn decode_fp16_subtractive_four_octave_tensor(
    buf1_u32: &[u32],
    buf2_u32: &[u32],
    column_shifts_i8: &[i8],
) -> Result<Vec<u16>, String> {
    let header1 = SubtractiveFourOctaveFp16Buffer1Header::from_words(buf1_u32)?;
    let header2 = SubtractiveFourOctaveFp16Buffer2Header::from_words(buf2_u32)?;

    let num_experts = header1.num_experts as usize;
    let row_count = header1.orig_m as usize;
    let col_count = header1.orig_k as usize;
    let has_column_shift = (header1.flags & BUF1_FLAG_HAS_COLUMN_SHIFT) != 0;
    let has_multimode = (header1.flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS) != 0;
    let has_deep_bands = (header1.flags & BUF1_FLAG_HAS_DEEP_BANDS) != 0;
    let has_nonfinite = (header1.flags & BUF1_FLAG_HAS_NONFINITE) != 0;
    let is_ragged_tensor = (header1.flags & BUF1_FLAG_RAGGED_ZERO_PAD) != 0;
    let group_k_blocks = decode_group_k_blocks_flag(header1.flags) as usize;

    let row_tiles = ceil_div(row_count, TILE_ROWS);
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let num_groups = ceil_div(num_blk64, group_k_blocks);
    let tiles_per_expert = row_tiles
        .checked_mul(num_blk64)
        .ok_or_else(|| "Fp16SubtractiveFourOctave tiles_per_expert overflow".to_string())?;
    let total_tiles = header1.total_tiles as usize;
    let shared_shift_1d = has_column_shift && num_experts > 1 && column_shifts_i8.len() == col_count;

    let tile_off1_base = header1.tile_off_word_off as usize;
    let tiles_data1_base = header1.tiles_data_word_off as usize;
    let tile_off2_base = header2.tile_off_word_off as usize;
    let tiles_data2_base = header2.tiles_data_word_off as usize;
    let mode_dir_base = header1.superblock_mode_dir_word_off as usize;

    // Overflow-safe bounds & non-overlap validation before parallel decoding.
    let b1_off_last = tile_off1_base
        .checked_add(total_tiles)
        .ok_or_else(|| "FP16 Buffer1 tile_off_word_off + total_tiles overflow".to_string())?;
    if b1_off_last >= buf1_u32.len() {
        return Err(format!(
            "FP16 Buffer1 tile_off table out of bounds (last={}, len={})",
            b1_off_last,
            buf1_u32.len()
        ));
    }
    let b1_tile_end = tiles_data1_base
        .checked_add(buf1_u32[b1_off_last] as usize)
        .ok_or_else(|| "FP16 Buffer1 tiles_data end overflow".to_string())?;
    let b1_after_tiles = b1_tile_end
        .checked_add(2)
        .ok_or_else(|| "FP16 Buffer1 sentinel end overflow".to_string())?;
    if b1_after_tiles > buf1_u32.len()
        || buf1_u32[b1_tile_end] != 0u32
        || buf1_u32[b1_tile_end + 1] != 0u32
        || buf1_u32.last().copied() != Some(0u32)
    {
        return Err("FP16 Buffer1 tiles_data or sentinel bounds invalid".to_string());
    }
    if has_multimode {
        let total_superblocks = num_experts
            .checked_mul(row_tiles)
            .and_then(|v| v.checked_mul(num_groups))
            .ok_or_else(|| "FP16 Buffer1 superblock count overflow".to_string())?;
        let mode_words = ceil_div(total_superblocks, 16);
        let mode_end = mode_dir_base
            .checked_add(mode_words)
            .ok_or_else(|| "FP16 Buffer1 superblock_mode_dir_word_off overflow".to_string())?;
        if mode_dir_base < b1_after_tiles || mode_end >= buf1_u32.len() {
            return Err(format!(
                "FP16 Buffer1 superblock_mode_dir out of bounds (off={}, words={}, after_tiles={}, len={})",
                mode_dir_base,
                mode_words,
                b1_after_tiles,
                buf1_u32.len()
            ));
        }
    }
    if has_nonfinite {
        if header1.nonfinite_table_word_off == ABSENT_WORD_OFF {
            return Err("FP16 Buffer1 BUF1_FLAG_HAS_NONFINITE set with ABSENT_WORD_OFF".to_string());
        }
        let table_base = header1.nonfinite_table_word_off as usize;
        if table_base < b1_after_tiles || table_base >= buf1_u32.len() {
            return Err("FP16 Buffer1 nonfinite_table_word_off invalid".to_string());
        }
        let table_count = buf1_u32[table_base] as usize;
        if table_count == 0 {
            return Err("FP16 Buffer1 nonfinite_exception_table has 0 entries".to_string());
        }
        if header1.nonfinite_entry_count != 0
            && header1.nonfinite_entry_count as usize != table_count
        {
            return Err(format!(
                "FP16 Buffer1 nonfinite_entry_count ({}) != table_count ({})",
                header1.nonfinite_entry_count, table_count
            ));
        }
        let table_end = table_count
            .checked_mul(3)
            .and_then(|words| words.checked_add(1))
            .and_then(|words| table_base.checked_add(words))
            .ok_or_else(|| "FP16 Buffer1 nonfinite_exception_table end overflow".to_string())?;
        if table_end >= buf1_u32.len() {
            return Err("FP16 Buffer1 nonfinite_exception_table truncated".to_string());
        }
    }
    let b2_off_last = tile_off2_base
        .checked_add(total_tiles)
        .ok_or_else(|| "FP16 Buffer2 tile_off_word_off + total_tiles overflow".to_string())?;
    if b2_off_last >= buf2_u32.len() {
        return Err(format!(
            "FP16 Buffer2 tile_off table out of bounds (last={}, len={})",
            b2_off_last,
            buf2_u32.len()
        ));
    }
    let b2_tile_end = tiles_data2_base
        .checked_add(buf2_u32[b2_off_last] as usize)
        .ok_or_else(|| "FP16 Buffer2 tiles_data end overflow".to_string())?;
    let b2_after_tiles = b2_tile_end
        .checked_add(2)
        .ok_or_else(|| "FP16 Buffer2 sentinel end overflow".to_string())?;
    if b2_after_tiles > buf2_u32.len()
        || buf2_u32[b2_tile_end] != 0u32
        || buf2_u32[b2_tile_end + 1] != 0u32
        || buf2_u32.last().copied() != Some(0u32)
    {
        return Err("FP16 Buffer2 tiles_data or sentinel bounds invalid".to_string());
    }
    if has_deep_bands {
        if header2.deep_bands_dir_word_off == ABSENT_WORD_OFF
            || header2.deep_bands_groups_word_off == ABSENT_WORD_OFF
        {
            return Err("FP16 Buffer2 BUF1_FLAG_HAS_DEEP_BANDS set with ABSENT_WORD_OFF".to_string());
        }
        let dir_off = header2.deep_bands_dir_word_off as usize;
        let groups_off = header2.deep_bands_groups_word_off as usize;
        let expected_dir_words = num_experts
            .checked_mul(row_tiles)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "FP16 Buffer2 deep_bands directory size overflow".to_string())?;
        let dir_end = dir_off
            .checked_add(expected_dir_words)
            .ok_or_else(|| "FP16 Buffer2 deep_bands_dir_word_off overflow".to_string())?;
        if dir_off < b2_after_tiles || dir_end > groups_off || groups_off >= buf2_u32.len() {
            return Err("FP16 Buffer2 deep_bands offsets invalid".to_string());
        }
    }

    let mut out_fp16 = vec![0u16; num_experts * row_count * col_count];

    out_fp16
        .par_chunks_mut(row_count * col_count)
        .enumerate()
        .for_each(|(expert_idx, expert_out)| {
            let expert_shifts: &[i8] = if !has_column_shift {
                &[]
            } else if shared_shift_1d {
                column_shifts_i8
            } else {
                &column_shifts_i8[expert_idx * col_count..(expert_idx + 1) * col_count]
            };

            expert_out
                .par_chunks_mut(TILE_ROWS * col_count)
                .enumerate()
                .for_each(|(row_tile_idx, row_tile_out)| {
                    let row_base = row_tile_idx * TILE_ROWS;
                    let row_limit = (row_count - row_base).min(TILE_ROWS);
                    let global_row_tile_idx = expert_idx * row_tiles + row_tile_idx;

                    let mut primary_group_anchors: Vec<[u8; TILE_ROWS]> =
                        vec![[FP16_EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS]; num_groups];

                    for group_idx in 0..num_groups {
                        let superblock_flat_idx =
                            (expert_idx * row_tiles + row_tile_idx) * num_groups + group_idx;
                        let mode = if has_multimode {
                            let word = buf1_u32[mode_dir_base + (superblock_flat_idx >> 4)];
                            Fp16SuperblockMode::from_bits(word >> ((superblock_flat_idx & 15) * 2))
                        } else {
                            Fp16SuperblockMode::PrimaryDense
                        };

                        if mode == Fp16SuperblockMode::SparseOnly {
                            continue;
                        }

                        let first_blk64 = group_idx * group_k_blocks;
                        let tiles_in_group = (num_blk64 - first_blk64).min(group_k_blocks);
                        let num_bands = mode.anchor_band_count();
                        let selector_bits = mode.selector_bits_per_element();
                        let mut anchor_bands =
                            vec![[FP16_EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS]; num_bands];

                        for local_tile in 0..tiles_in_group {
                            let blk64_idx = first_blk64 + local_tile;
                            let tile_col_base = blk64_idx * TILE_COLS;
                            let col_limit_tile = (col_count - tile_col_base).min(TILE_COLS);
                            let is_ragged_tile = is_ragged_tensor
                                && (row_limit < TILE_ROWS || col_limit_tile < TILE_COLS);
                            let eff_rows = if is_ragged_tile { row_limit } else { TILE_ROWS };
                            let eff_cols = if is_ragged_tile {
                                col_limit_tile
                            } else {
                                TILE_COLS
                            };
                            let valid_count = eff_rows * eff_cols;

                            let tile_idx = expert_idx * tiles_per_expert
                                + row_tile_idx * num_blk64
                                + blk64_idx;
                            let mut b1_cursor =
                                tiles_data1_base + buf1_u32[tile_off1_base + tile_idx] as usize;
                            let b2_base =
                                tiles_data2_base + buf2_u32[tile_off2_base + tile_idx] as usize;

                            if local_tile == 0 {
                                let anchor_words_per_band = if is_ragged_tile {
                                    ceil_div(eff_rows, 4)
                                } else {
                                    4
                                };
                                for band_idx in 0..num_bands {
                                    for word_idx in 0..anchor_words_per_band {
                                        let packed = buf1_u32[b1_cursor + word_idx];
                                        for byte_idx in 0..4 {
                                            let row_local = word_idx * 4 + byte_idx;
                                            if row_local < eff_rows {
                                                anchor_bands[band_idx][row_local] =
                                                    ((packed >> (byte_idx * 8)) & 0xFF) as u8;
                                            }
                                        }
                                    }
                                    b1_cursor += anchor_words_per_band;
                                }
                                primary_group_anchors[group_idx] = anchor_bands[0];
                            }

                            let selector_word_count = if selector_bits == 0 {
                                0
                            } else {
                                ceil_div(valid_count * selector_bits, 32)
                            };
                            let nibble_word_count = ceil_div(valid_count, 8);
                            let pair43_word_count = ceil_div(valid_count, 16);
                            let sign_word_count = ceil_div(valid_count, 32);

                            let selector_base = b1_cursor;
                            let quotient_base = selector_base + selector_word_count;
                            let sign_base = quotient_base + nibble_word_count;
                            let escape_base = sign_base + sign_word_count;

                            let micro_header = buf2_u32[b2_base];
                            let bit1_words = (micro_header & 0xFF) as usize;
                            let residual_nibble_base = b2_base + 1;
                            let residual_pair43_base = residual_nibble_base + nibble_word_count;
                            let residual_bit2_base = residual_pair43_base + pair43_word_count;
                            let bit1_base = residual_bit2_base + sign_word_count;
                            let bit0_base = bit1_base + bit1_words;

                            let mut escape_bit_cursor = 0usize;
                            let mut bit1_cursor = 0usize;
                            let mut bit0_cursor = 0usize;
                            let mut elem_idx = 0usize;

                            for k_half in 0..2usize {
                                let half_col_start = k_half * HALF_ROW_COLS;
                                let col_limit_half = if k_half == 0 {
                                    eff_cols.min(HALF_ROW_COLS)
                                } else {
                                    eff_cols.saturating_sub(HALF_ROW_COLS)
                                };
                                for row_local in 0..eff_rows {
                                    for col_in_half in 0..col_limit_half {
                                        let nibble_word_idx = elem_idx >> 3;
                                        let nibble_shift = ((elem_idx & 7) << 2) as u32;
                                        let mut rounded_quotient =
                                            (buf1_u32[quotient_base + nibble_word_idx]
                                                >> nibble_shift)
                                                & 0xF;
                                        if rounded_quotient == 15 {
                                            let escape_val = read_bits_u32(
                                                &buf1_u32[escape_base..],
                                                escape_bit_cursor,
                                                5,
                                            );
                                            escape_bit_cursor += 5;
                                            rounded_quotient = 15 + escape_val;
                                        }
                                        let sign_bit = ((buf1_u32[sign_base + (elem_idx >> 5)]
                                            >> (elem_idx & 31))
                                            & 1) as u16;
                                        let band_id = if selector_bits == 1 {
                                            ((buf1_u32[selector_base + (elem_idx >> 5)]
                                                >> (elem_idx & 31))
                                                & 1) as usize
                                        } else if selector_bits == 2 {
                                            ((buf1_u32[selector_base + (elem_idx >> 4)]
                                                >> ((elem_idx & 15) * 2))
                                                & 3) as usize
                                        } else {
                                            0usize
                                        };

                                        let residual_low_nibble =
                                            (buf2_u32[residual_nibble_base + nibble_word_idx]
                                                >> nibble_shift)
                                                & 0xF;
                                        let residual_is_negative = (residual_low_nibble >> 3) & 1;
                                        let effective_quotient =
                                            (rounded_quotient << 1) - residual_is_negative;

                                        let pair43 = (buf2_u32
                                            [residual_pair43_base + (elem_idx >> 4)]
                                            >> ((elem_idx & 15) * 2))
                                            & 0x3;
                                        let bit2 = (buf2_u32[residual_bit2_base + (elem_idx >> 5)]
                                            >> (elem_idx & 31))
                                            & 1;

                                        let bit1 = if effective_quotient < 16 {
                                            let b = (buf2_u32[bit1_base + (bit1_cursor >> 5)]
                                                >> (bit1_cursor & 31))
                                                & 1;
                                            bit1_cursor += 1;
                                            b
                                        } else {
                                            0
                                        };
                                        let bit0 = if effective_quotient < 8 {
                                            let b = (buf2_u32[bit0_base + (bit0_cursor >> 5)]
                                                >> (bit0_cursor & 31))
                                                & 1;
                                            bit0_cursor += 1;
                                            b
                                        } else {
                                            0
                                        };

                                        let signed_nibble =
                                            ((residual_low_nibble as i32) << 28) >> 28;
                                        let magnitude = (((rounded_quotient as i32) << 9)
                                            + (signed_nibble << 5)) as u32
                                            | (pair43 << 3)
                                            | (bit2 << 2)
                                            | (bit1 << 1)
                                            | bit0;

                                        let col_in_tile = half_col_start + col_in_half;
                                        if row_local < row_limit && col_in_tile < col_limit_tile {
                                            let global_col = tile_col_base + col_in_tile;
                                            let raw_fp16 = if magnitude == 0 {
                                                sign_bit << 15
                                            } else {
                                                let anchor_u8 = anchor_bands[band_id][row_local];
                                                let anchor_exp = decode_fp16_anchor_u8(anchor_u8);
                                                let col_shift = if expert_shifts.is_empty() {
                                                    0i32
                                                } else {
                                                    expert_shifts[global_col] as i32
                                                };
                                                let (effective_exp, normalized_mantissa10) =
                                                    decode_four_octave_magnitude(
                                                        magnitude, anchor_exp, col_shift,
                                                    );
                                                denormalize_finite_nonzero_fp16(
                                                    sign_bit,
                                                    effective_exp,
                                                    normalized_mantissa10,
                                                )
                                            };
                                            row_tile_out[row_local * col_count + global_col] =
                                                raw_fp16;
                                        }

                                        elem_idx += 1;
                                    }
                                }
                            }
                        }
                    }

                    // Overlay arbitrary-depth `deep_bands` (`u32` entries) for this row tile.
                    if has_deep_bands {
                        let dir_off =
                            header2.deep_bands_dir_word_off as usize + global_row_tile_idx * 2;
                        let mut group_cursor = buf2_u32[dir_off] as usize;
                        let group_count = buf2_u32[dir_off + 1] as usize;

                        for _ in 0..group_count {
                            let header_word0 = buf2_u32[group_cursor];
                            let entry_count = buf2_u32[group_cursor + 1] as usize;
                            group_cursor += 2;

                            let group_idx = (header_word0 & 0xFFFF) as usize;
                            let deep_band_index = ((header_word0 >> 16) & 0x3F) as usize;
                            let use_bitmap = ((header_word0 >> 22) & 1) != 0;
                            let active_col_count = (((header_word0 >> 23) & 0x7F) + 1) as usize;

                            let mut active_cols = Vec::with_capacity(active_col_count);
                            if use_bitmap {
                                for word_idx in 0..4 {
                                    let mut mask = buf2_u32[group_cursor + word_idx];
                                    while mask != 0 {
                                        let bit = mask.trailing_zeros() as usize;
                                        active_cols.push(word_idx * 32 + bit);
                                        mask &= mask - 1;
                                    }
                                }
                                group_cursor += 4;
                            } else {
                                let col_words = ceil_div(active_col_count, 4);
                                for slot in 0..active_col_count {
                                    let word = buf2_u32[group_cursor + (slot >> 2)];
                                    active_cols.push(((word >> ((slot & 3) * 8)) & 0xFF) as usize);
                                }
                                group_cursor += col_words;
                            }

                            let mut explicit_anchors = [FP16_EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS];
                            if deep_band_index == 0 {
                                for word_idx in 0..4 {
                                    let packed = buf2_u32[group_cursor + word_idx];
                                    for byte_idx in 0..4 {
                                        explicit_anchors[word_idx * 4 + byte_idx] =
                                            ((packed >> (byte_idx * 8)) & 0xFF) as u8;
                                    }
                                }
                                group_cursor += 4;
                            }

                            let group_col_base = group_idx * group_k_blocks * TILE_COLS;
                            let mut col_slot_idx = 0usize;
                            for entry_idx in 0..entry_count {
                                let packed_u32 = buf2_u32[group_cursor + entry_idx];
                                let is_last_in_col = (packed_u32 >> 31) != 0;
                                let row_local = ((packed_u32 >> 16) & 0xF) as usize;
                                let sign_bit = ((packed_u32 >> 13) & 1) as u16;
                                let sub_delta = ((packed_u32 >> 10) & 0x7) as i32;
                                let mantissa_code10 = packed_u32 & 0x3FF;

                                let col_in_group = active_cols[col_slot_idx];
                                let global_col = group_col_base + col_in_group;

                                if row_local < row_limit && global_col < col_count {
                                    let raw_fp16 = if sub_delta == 7 && mantissa_code10 == 0 {
                                        sign_bit << 15
                                    } else {
                                        let anchor_u8 = if deep_band_index == 0 {
                                            explicit_anchors[row_local]
                                        } else {
                                            primary_group_anchors[group_idx][row_local]
                                        };
                                        let anchor_exp = decode_fp16_anchor_u8(anchor_u8);
                                        let total_delta = (deep_band_index as i32) * 4 + sub_delta;
                                        let col_shift = if expert_shifts.is_empty() {
                                            0i32
                                        } else {
                                            expert_shifts[global_col] as i32
                                        };
                                        let effective_exp = (anchor_exp - total_delta) + col_shift;
                                        denormalize_finite_nonzero_fp16(
                                            sign_bit,
                                            effective_exp,
                                            mantissa_code10,
                                        )
                                    };
                                    row_tile_out[row_local * col_count + global_col] = raw_fp16;
                                }

                                if is_last_in_col {
                                    col_slot_idx += 1;
                                }
                            }
                            group_cursor += entry_count;
                        }
                    }
                });
        });

    // Apply optional non-finite (`±Inf` / `NaN`) exception table (`0 B` on all finite tensors).
    if has_nonfinite && header1.nonfinite_table_word_off != ABSENT_WORD_OFF {
        let mut table_cursor = header1.nonfinite_table_word_off as usize;
        let entry_count = buf1_u32[table_cursor] as usize;
        table_cursor += 1;
        for _ in 0..entry_count {
            let global_row = buf1_u32[table_cursor] as usize;
            let global_col = buf1_u32[table_cursor + 1] as usize;
            let raw_bits = (buf1_u32[table_cursor + 2] & 0xFFFF) as u16;
            table_cursor += 3;
            let flat_idx = global_row * col_count + global_col;
            if flat_idx < out_fp16.len() {
                out_fp16[flat_idx] = raw_bits;
            }
        }
    }

    Ok(out_fp16)
}
