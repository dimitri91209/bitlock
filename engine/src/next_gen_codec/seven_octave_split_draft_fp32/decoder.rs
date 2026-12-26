// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact lossless decoder for `FormatId::Fp32SevenOctaveSplitDraft = 12`.
//!
//! Reconstructs every IEEE-754 `FP32` `u32` bit pattern (`±0.0`, all normals, all `2^23 - 1`
//! subnormals, and `±Inf`/`NaN`) with `0` hardware float math (`100%` exact integer arithmetic).
//!
//! Used by: `mod.rs`, `verify_lossless.rs`.
//! Calls: `binary_format.rs`, `deep_bands.rs`, `mod.rs`.

use super::deep_bands::DeepBandEntryFp32;
use super::{
    decode_draft_byte_and_mant_lo19, decode_fp32_anchor_u16, denormalize_finite_nonzero_fp32,
    Fp32SuperblockMode, FP32_DRAFT_DELTA_ESCAPE, FP32_EMPTY_ROW_ANCHOR_U16,
};
use crate::next_gen_codec::binary_format::{
    ceil_div, decode_group_k_blocks_flag, Buffer1Header, FormatId, ABSENT_WORD_OFF,
    BUF1_FLAG_HAS_DEEP_BANDS, BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, BUF1_FLAG_HAS_NONFINITE,
    BUF1_FLAG_RAGGED_ZERO_PAD, BUFFER2_MAGIC_U32, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};

#[inline]
fn extract_mant_lo19_from_slice(words: &[u32], elem_idx: usize) -> u32 {
    let bit_pos = elem_idx * 19;
    let word_idx = bit_pos >> 5;
    let bit_in_word = bit_pos & 31;
    let lo = words[word_idx] >> bit_in_word;
    let hi = if bit_in_word > 13 {
        words[word_idx + 1] << (32 - bit_in_word)
    } else {
        0
    };
    (lo | hi) & 0x7_FFFF
}

use rayon::prelude::*;

/// Bit-exact lossless decoder for `FormatId::Fp32SevenOctaveSplitDraft = 12`.
///
/// Decodes disjoint `m_tile` row slabs in parallel via `rayon` when `num_m_tiles >= 4`
/// (100% deterministic, zero locks, bit-exact identical output).
pub fn decode_fp32_seven_octave_split_draft_tensor(
    weight_buf1_u32: &[u32],
    weight_buf2_u32: &[u32],
) -> Result<(usize, usize, Vec<u32>), String> {
    if weight_buf1_u32.len() < 16 {
        return Err("FP32 Buffer 1 too short for 64 B header".to_string());
    }
    if weight_buf2_u32.len() < 6 {
        return Err("FP32 Buffer 2 too short for 24 B header".to_string());
    }
    let hdr1 = Buffer1Header::from_words(weight_buf1_u32)?;
    if hdr1.format_id != FormatId::Fp32SevenOctaveSplitDraft.as_u32() {
        return Err(format!(
            "Expected FormatId 12 (Fp32SevenOctaveSplitDraft), got {}",
            hdr1.format_id
        ));
    }
    if weight_buf2_u32[0] != BUFFER2_MAGIC_U32
        || weight_buf2_u32[1] != FormatId::Fp32SevenOctaveSplitDraft.as_u32()
    {
        return Err("Invalid FP32 Buffer 2 header magic or format_id".to_string());
    }

    let row_count = hdr1.orig_m as usize;
    let col_count = hdr1.orig_k as usize;
    let num_m_tiles = ceil_div(row_count, TILE_ROWS);
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let group_k_blocks = decode_group_k_blocks_flag(hdr1.flags) as usize;
    let num_groups_per_row = ceil_div(num_blk64, group_k_blocks);
    let is_ragged_tensor = (hdr1.flags & BUF1_FLAG_RAGGED_ZERO_PAD) != 0;
    let has_non_primary = (hdr1.flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS) != 0;
    let has_deep_bands = (hdr1.flags & BUF1_FLAG_HAS_DEEP_BANDS) != 0;
    let has_nonfinite = (hdr1.flags & BUF1_FLAG_HAS_NONFINITE) != 0;

    let tile_off1_base = hdr1.tile_off_word_off as usize;
    let tiles_data1_base = hdr1.tiles_data_word_off as usize;
    let tile_off2_base = weight_buf2_u32[2] as usize;
    let tiles_data2_base = weight_buf2_u32[3] as usize;
    let deep_dir_off = weight_buf2_u32[4] as usize;
    let deep_entries_off = weight_buf2_u32[5] as usize;
    let mode_dir_off = weight_buf1_u32[15] as usize;
    let nonfinite_off = weight_buf1_u32[9] as usize;

    let mut out = vec![0u32; row_count * col_count];
    let decode_m_tile = |m_tile: usize, tile_out: &mut [u32]| {
        let row_start = m_tile * TILE_ROWS;
        let row_limit = row_count.saturating_sub(row_start).min(TILE_ROWS);
        for grp_idx in 0..num_groups_per_row {
            let sb_idx = m_tile * num_groups_per_row + grp_idx;
            let mode = if has_non_primary && mode_dir_off != ABSENT_WORD_OFF as usize {
                let w = weight_buf1_u32[mode_dir_off + (sb_idx >> 4)];
                Fp32SuperblockMode::from_bits((w >> ((sb_idx & 15) * 2)) & 3)
            } else {
                Fp32SuperblockMode::PrimaryDense
            };

            let blk_start = grp_idx * group_k_blocks;
            let tiles_in_group = num_blk64.saturating_sub(blk_start).min(group_k_blocks);
            let col_start = blk_start * TILE_COLS;
            let group_col_limit = col_count.saturating_sub(col_start).min(tiles_in_group * TILE_COLS);

            if mode != Fp32SuperblockMode::SparseOnly {
                let mut anchor0_u16 = [FP32_EMPTY_ROW_ANCHOR_U16; TILE_ROWS];
                let mut anchor1_u16 = [FP32_EMPTY_ROW_ANCHOR_U16; TILE_ROWS];

                for local_tile_idx in 0..tiles_in_group {
                    let blk_idx = blk_start + local_tile_idx;
                    let flat_tile = m_tile * num_blk64 + blk_idx;
                    let off1 = weight_buf1_u32[tile_off1_base + flat_tile] as usize;
                    let off2 = weight_buf2_u32[tile_off2_base + flat_tile] as usize;

                    let tile_col_off = local_tile_idx * TILE_COLS;
                    let col_limit_tile = group_col_limit.saturating_sub(tile_col_off).min(TILE_COLS);
                    let is_ragged_tile =
                        is_ragged_tensor && (row_limit < TILE_ROWS || col_limit_tile < TILE_COLS);
                    let eff_rows = if is_ragged_tile { row_limit } else { TILE_ROWS };
                    let eff_cols = if is_ragged_tile { col_limit_tile } else { TILE_COLS };
                    let valid_count = eff_rows * eff_cols;

                    let mut cur1 = tiles_data1_base + off1;
                    if local_tile_idx == 0 {
                        let anchor_words = if is_ragged_tile { ceil_div(eff_rows, 2) } else { 8 };
                        for band_idx in 0..mode.anchor_band_count() {
                            let target = if band_idx == 0 { &mut anchor0_u16 } else { &mut anchor1_u16 };
                            for w_idx in 0..anchor_words {
                                let w = weight_buf1_u32[cur1 + w_idx];
                                let r0 = w_idx * 2;
                                let r1 = r0 + 1;
                                if r0 < eff_rows {
                                    target[r0] = (w & 0xFFFF) as u16;
                                }
                                if r1 < eff_rows {
                                    target[r1] = ((w >> 16) & 0xFFFF) as u16;
                                }
                            }
                            cur1 += anchor_words;
                        }
                    }

                    let band_sel_words_len = if mode.has_band_selector() {
                        ceil_div(valid_count, 32)
                    } else {
                        0
                    };
                    let band_sel_slice = &weight_buf1_u32[cur1..cur1 + band_sel_words_len];
                    cur1 += band_sel_words_len;
                    let draft_words_len = ceil_div(valid_count, 4);
                    let draft_slice = &weight_buf1_u32[cur1..cur1 + draft_words_len];
                    let mant_words_len = ceil_div(valid_count * 19, 32);
                    let mant_slice = &weight_buf2_u32[tiles_data2_base + off2..tiles_data2_base + off2 + mant_words_len];

                    let mut elem_idx = 0usize;
                    for k_half in 0..2usize {
                        let half_col_start = k_half * HALF_ROW_COLS;
                        let col_limit_half = if k_half == 0 {
                            eff_cols.min(HALF_ROW_COLS)
                        } else {
                            eff_cols.saturating_sub(HALF_ROW_COLS)
                        };
                        for r_loc in 0..eff_rows {
                            for c_half in 0..col_limit_half {
                                let c_tile = half_col_start + c_half;
                                if r_loc < row_limit && c_tile < col_limit_tile {
                                    let draft_byte = ((draft_slice[elem_idx >> 2] >> ((elem_idx & 3) << 3)) & 0xFF) as u8;
                                    let mant_lo19 = extract_mant_lo19_from_slice(mant_slice, elem_idx);
                                    let (sign_bit, delta3, mant23) =
                                        decode_draft_byte_and_mant_lo19(draft_byte, mant_lo19);
                                    let local_out_idx = r_loc * col_count + col_start + tile_col_off + c_tile;
                                    if delta3 < FP32_DRAFT_DELTA_ESCAPE as u32 {
                                        let band_id = if mode.has_band_selector() {
                                            (band_sel_slice[elem_idx >> 5] >> (elem_idx & 31)) & 1
                                        } else {
                                            0
                                        };
                                        let a_u16 = if band_id == 0 { anchor0_u16[r_loc] } else { anchor1_u16[r_loc] };
                                        let eff_exp = decode_fp32_anchor_u16(a_u16) - delta3 as i32;
                                        tile_out[local_out_idx] = denormalize_finite_nonzero_fp32(sign_bit, eff_exp, mant23);
                                    } else if (draft_byte & 0xF) == 0 {
                                        // Exact ±0.0
                                        tile_out[local_out_idx] = sign_bit << 31;
                                    }
                                }
                                elem_idx += 1;
                            }
                        }
                    }
                }
            }

            // Apply deep_bands for this superblock
            if has_deep_bands && deep_dir_off != ABSENT_WORD_OFF as usize {
                let s_off = weight_buf2_u32[deep_dir_off + sb_idx] as usize;
                let e_off = weight_buf2_u32[deep_dir_off + sb_idx + 1] as usize;
                let mut cur = s_off;
                while cur + 1 < e_off {
                    let coord = weight_buf2_u32[deep_entries_off + cur];
                    let raw = weight_buf2_u32[deep_entries_off + cur + 1];
                    let (r_loc, c_grp) = DeepBandEntryFp32::unpack_coord_word(coord);
                    if r_loc < row_limit && c_grp < group_col_limit {
                        tile_out[r_loc * col_count + col_start + c_grp] = raw;
                    }
                    cur += 2;
                }
            }
        }
    };

    let m_tile_elems = TILE_ROWS * col_count;
    if m_tile_elems > 0 {
        if num_m_tiles >= 4 {
            out.par_chunks_mut(m_tile_elems)
                .enumerate()
                .for_each(|(m_tile, tile_out)| decode_m_tile(m_tile, tile_out));
        } else {
            out.chunks_mut(m_tile_elems)
                .enumerate()
                .for_each(|(m_tile, tile_out)| decode_m_tile(m_tile, tile_out));
        }
    }

    // Apply non-finite exceptions
    if has_nonfinite && nonfinite_off != ABSENT_WORD_OFF as usize {
        let count = weight_buf1_u32[nonfinite_off] as usize;
        for i in 0..count {
            let base = nonfinite_off + 1 + i * 3;
            let r = weight_buf1_u32[base] as usize;
            let c = weight_buf1_u32[base + 1] as usize;
            let raw = weight_buf1_u32[base + 2];
            if r < row_count && c < col_count {
                out[r * col_count + c] = raw;
            }
        }
    }

    Ok((row_count, col_count, out))
}
