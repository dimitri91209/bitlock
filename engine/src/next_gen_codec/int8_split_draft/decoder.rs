// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact lossless decoder for `FormatId::Int8Centered7BitSwarTile = 7` (Split-Draft `W8A8 INT8`).
//!
//! Backed formally by `BitLock.NextGenInt8SplitDraftSpec::int8_split_draft_bijection_exact`.
//! All arithmetic is 100% exact integer / bit-exact (`0` hardware float math).
//!
//! Used by: `crate::next_gen_codec::{int8_split_draft, verify_lossless}`.
//! Calls: `crate::next_gen_codec::int8_split_draft`.

use rayon::prelude::*;

use crate::next_gen_codec::int8_split_draft::{
    Int8SplitDraftBuffer1Header, Int8SplitDraftBuffer2Header, INT8_BUF1_HALF_STRIDE_U32,
    INT8_BUF1_TILE_STRIDE_U32, INT8_BUF2_LOW3_HALF_U32, INT8_BUF2_LOW3_STRIDE_U32,
};

/// Reconstruct the exact `[M, K]` row-major `I8` weight matrix from Format 7 `Buffer 1` + `Buffer 2`.
pub fn decode_int8_split_draft_tensor(
    buf1_words: &[u32],
    buf2_words: &[u32],
) -> Result<Vec<i8>, String> {
    let hdr1 = Int8SplitDraftBuffer1Header::from_words(buf1_words)?;
    let hdr2 = Int8SplitDraftBuffer2Header::from_words(buf2_words)?;

    let num_experts = (hdr1.num_experts as usize).max(1);
    let row_count = hdr1.row_count as usize;
    let col_count = hdr1.col_count as usize;
    let num_m_tiles = hdr1.num_m_tiles as usize;
    let num_blk64 = hdr1.num_blk64 as usize;
    let tiles_per_expert = num_m_tiles
        .checked_mul(num_blk64)
        .ok_or_else(|| "Int8SplitDraft decode per-expert tile count overflow".to_string())?;
    let total_tiles = num_experts
        .checked_mul(tiles_per_expert)
        .ok_or_else(|| "Int8SplitDraft decode tile count overflow".to_string())?;

    let tiles_base = hdr1.tiles_data_word_off as usize;
    if tiles_base + total_tiles * INT8_BUF1_TILE_STRIDE_U32 > buf1_words.len() {
        return Err("Int8SplitDraft Buffer 1 truncated".to_string());
    }
    let esc_off_base = hdr2.esc_tile_off_word_off as usize;
    let low3_base = hdr2.low3_data_word_off as usize;
    let esc_data_base = hdr2.esc_data_word_off as usize;
    if esc_off_base + total_tiles + 1 > buf2_words.len() {
        return Err("Int8SplitDraft Buffer 2 esc_tile_off truncated".to_string());
    }
    if low3_base + total_tiles * INT8_BUF2_LOW3_STRIDE_U32 > buf2_words.len() {
        return Err("Int8SplitDraft Buffer 2 low3_data truncated".to_string());
    }

    let elems_per_expert = row_count * col_count;
    let mut out = vec![0i8; num_experts * elems_per_expert];

    let decode_expert = |expert_idx: usize, expert_out: &mut [i8]| -> Result<(), String> {
        let expert_tile_base = expert_idx * tiles_per_expert;
        for row_tile in 0..num_m_tiles {
            for blk_idx in 0..num_blk64 {
                let tile_idx = expert_tile_base + row_tile * num_blk64 + blk_idx;
                let mut esc_cursor = buf2_words[esc_off_base + tile_idx] as usize;
                let esc_end = buf2_words[esc_off_base + tile_idx + 1] as usize;

                let tile_buf1_base = tiles_base + tile_idx * INT8_BUF1_TILE_STRIDE_U32;
                let tile_low3_base = low3_base + tile_idx * INT8_BUF2_LOW3_STRIDE_U32;

                for k_half in 0..2usize {
                    let half_buf1_base = tile_buf1_base + k_half * INT8_BUF1_HALF_STRIDE_U32;
                    let half_low3_base = tile_low3_base + k_half * INT8_BUF2_LOW3_HALF_U32;
                    for chunk16 in 0..2usize {
                        for row_local in 0..16usize {
                            let global_row = row_tile * 16 + row_local;
                            let row_b1_base = half_buf1_base + row_local * 4 + chunk16 * 2;
                            let row_l3_base = half_low3_base + row_local * 3;
                            let nib_lo = buf1_words[row_b1_base + 0];
                            let nib_hi = buf1_words[row_b1_base + 1];
                            let half_shift = chunk16 * 16;
                            let b0_16 = (buf2_words[row_l3_base + 0] >> half_shift) & 0xFFFFu32;
                            let b1_16 = (buf2_words[row_l3_base + 1] >> half_shift) & 0xFFFFu32;
                            let b2_16 = (buf2_words[row_l3_base + 2] >> half_shift) & 0xFFFFu32;

                            for col_in_16 in 0..16usize {
                                let code4 = if col_in_16 < 8 {
                                    (nib_lo >> (col_in_16 * 4)) & 0xFu32
                                } else {
                                    (nib_hi >> ((col_in_16 - 8) * 4)) & 0xFu32
                                };
                                let r3 = ((b0_16 >> col_in_16) & 1u32)
                                    | (((b1_16 >> col_in_16) & 1u32) << 1)
                                    | (((b2_16 >> col_in_16) & 1u32) << 2);

                                let q: i32 = if code4 == 0 || code4 == 15 {
                                    let word_idx = esc_data_base + (esc_cursor >> 3);
                                    if word_idx >= buf2_words.len() {
                                        return Err(
                                            "Int8SplitDraft Buffer 2 esc_data out of bounds"
                                                .to_string(),
                                        );
                                    }
                                    let esc4 = ((buf2_words[word_idx] >> ((esc_cursor & 7) * 4))
                                        & 0xFu32) as i32;
                                    esc_cursor += 1;
                                    if code4 == 0 {
                                        -8 - esc4
                                    } else {
                                        7 + esc4
                                    }
                                } else {
                                    (code4 as i32) - 8
                                };

                                let global_col =
                                    blk_idx * 64 + k_half * 32 + chunk16 * 16 + col_in_16;
                                if global_row < row_count && global_col < col_count {
                                    expert_out[global_row * col_count + global_col] =
                                        ((q << 3) | (r3 as i32)) as i8;
                                }
                            }
                        }
                    }
                }

                if esc_cursor != esc_end {
                    return Err(format!(
                        "Int8SplitDraft tile {tile_idx} escape cursor mismatch: {esc_cursor} != {esc_end}"
                    ));
                }
            }
        }
        Ok(())
    };

    if num_experts >= 4 {
        out.par_chunks_mut(elems_per_expert)
            .enumerate()
            .try_for_each(|(expert_idx, expert_out)| decode_expert(expert_idx, expert_out))?;
    } else if num_m_tiles >= 16 {
        for (expert_idx, expert_out) in out.chunks_mut(elems_per_expert).enumerate() {
            let expert_tile_base = expert_idx * tiles_per_expert;
            let row_chunk_elems = 16 * col_count;
            expert_out
                .par_chunks_mut(row_chunk_elems)
                .enumerate()
                .try_for_each(|(row_tile, row_slice)| -> Result<(), String> {
                    let tile_rows = row_slice.len() / col_count;
                    for blk_idx in 0..num_blk64 {
                        let tile_idx = expert_tile_base + row_tile * num_blk64 + blk_idx;
                        let mut esc_cursor = buf2_words[esc_off_base + tile_idx] as usize;
                        let esc_end = buf2_words[esc_off_base + tile_idx + 1] as usize;
                        let tile_buf1_base = tiles_base + tile_idx * INT8_BUF1_TILE_STRIDE_U32;
                        let tile_low3_base = low3_base + tile_idx * INT8_BUF2_LOW3_STRIDE_U32;
                        for k_half in 0..2usize {
                            let half_buf1_base =
                                tile_buf1_base + k_half * INT8_BUF1_HALF_STRIDE_U32;
                            let half_low3_base =
                                tile_low3_base + k_half * INT8_BUF2_LOW3_HALF_U32;
                            for chunk16 in 0..2usize {
                                for row_local in 0..16usize {
                                    let row_b1_base = half_buf1_base + row_local * 4 + chunk16 * 2;
                                    let row_l3_base = half_low3_base + row_local * 3;
                                    let nib_lo = buf1_words[row_b1_base + 0];
                                    let nib_hi = buf1_words[row_b1_base + 1];
                                    let half_shift = chunk16 * 16;
                                    let b0_16 =
                                        (buf2_words[row_l3_base + 0] >> half_shift) & 0xFFFFu32;
                                    let b1_16 =
                                        (buf2_words[row_l3_base + 1] >> half_shift) & 0xFFFFu32;
                                    let b2_16 =
                                        (buf2_words[row_l3_base + 2] >> half_shift) & 0xFFFFu32;
                                    for col_in_16 in 0..16usize {
                                        let code4 = if col_in_16 < 8 {
                                            (nib_lo >> (col_in_16 * 4)) & 0xFu32
                                        } else {
                                            (nib_hi >> ((col_in_16 - 8) * 4)) & 0xFu32
                                        };
                                        let r3 = ((b0_16 >> col_in_16) & 1u32)
                                            | (((b1_16 >> col_in_16) & 1u32) << 1)
                                            | (((b2_16 >> col_in_16) & 1u32) << 2);
                                        let q: i32 = if code4 == 0 || code4 == 15 {
                                            let word_idx = esc_data_base + (esc_cursor >> 3);
                                            if word_idx >= buf2_words.len() {
                                                return Err(
                                                    "Int8SplitDraft Buffer 2 esc_data out of bounds"
                                                        .to_string(),
                                                );
                                            }
                                            let esc4 = ((buf2_words[word_idx]
                                                >> ((esc_cursor & 7) * 4))
                                                & 0xFu32)
                                                as i32;
                                            esc_cursor += 1;
                                            if code4 == 0 {
                                                -8 - esc4
                                            } else {
                                                7 + esc4
                                            }
                                        } else {
                                            (code4 as i32) - 8
                                        };
                                        let global_col =
                                            blk_idx * 64 + k_half * 32 + chunk16 * 16 + col_in_16;
                                        if row_local < tile_rows && global_col < col_count {
                                            row_slice[row_local * col_count + global_col] =
                                                ((q << 3) | (r3 as i32)) as i8;
                                        }
                                    }
                                }
                            }
                        }
                        if esc_cursor != esc_end {
                            return Err(format!(
                                "Int8SplitDraft tile {tile_idx} escape cursor mismatch: {esc_cursor} != {esc_end}"
                            ));
                        }
                    }
                    Ok(())
                })?;
        }
    } else {
        for (expert_idx, expert_out) in out.chunks_mut(elems_per_expert).enumerate() {
            decode_expert(expert_idx, expert_out)?;
        }
    }

    Ok(out)
}
