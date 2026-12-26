// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact `FP8 E4M3` Seven-Octave Split-Draft tensor and per-expert scale decoder.
//!
//! Used by: `fp8_seven_octave/mod.rs`, `verify_lossless.rs`, `inspect_and_dequantize.rs`.
//! Calls: `binary_format`.

use super::{
    Fp8SevenOctaveBuffer1Header, Fp8SevenOctaveBuffer2Header, FP8_BUF1_OFF_NIB4_U32,
    FP8_BUF1_OFF_SIGN_U32, FP8_BUF1_TILE_STRIDE_U32, FP8_BUF2_M10_WORDS_U32,
    FP8_PAR_TILE_THRESHOLD,
};
use crate::next_gen_codec::binary_format::{ceil_div, ABSENT_WORD_OFF, TILE_COLS, TILE_ROWS};
use rayon::prelude::*;

/// Decode one `[16 x 64]` row-tile strip (`rows_in_strip <= TILE_ROWS` rows across all `k_cols`
/// columns) into disjoint `strip_out` (`len == rows_in_strip * k_cols`).
#[allow(clippy::too_many_arguments)]
fn decode_fp8_row_tile_strip(
    buf1_words: &[u32],
    buf2_words: &[u32],
    t1_data_base: usize,
    t2_off_base: usize,
    t2_data_base: usize,
    tile_row_base: usize,
    num_blk64: usize,
    rows_in_strip: usize,
    k_cols: usize,
    strip_out: &mut [u8],
) -> Result<(), String> {
    for blk in 0..num_blk64 {
        let col_base = blk * TILE_COLS;
        let tile_idx = tile_row_base + blk;

        let t1_base = t1_data_base + tile_idx * FP8_BUF1_TILE_STRIDE_U32;
        if t1_base + FP8_BUF1_TILE_STRIDE_U32 > buf1_words.len() {
            return Err(format!("FP8 Buffer1 truncated at tile {}", tile_idx));
        }
        let anc0 = buf1_words[t1_base];
        let anc1 = buf1_words[t1_base + 1];

        let t2_off = buf2_words[t2_off_base + tile_idx] as usize;
        let t2_base = t2_data_base + t2_off;
        if t2_base + FP8_BUF2_M10_WORDS_U32 > buf2_words.len() {
            return Err(format!("FP8 Buffer2 truncated at tile {}", tile_idx));
        }
        let esc_base = t2_base + FP8_BUF2_M10_WORDS_U32;
        let mut esc_rank = 0usize;

        for kh in 0..2 {
            for r in 0..TILE_ROWS {
                let hr = kh * TILE_ROWS + r;
                let anc_word = if r < 8 { anc0 } else { anc1 };
                let row_anc = ((anc_word >> ((r & 7) * 4)) & 0xFu32) as u8;
                let sign_w = buf1_words[t1_base + FP8_BUF1_OFF_SIGN_U32 + hr];

                for c32 in 0..32 {
                    let nib_w = buf1_words[t1_base + FP8_BUF1_OFF_NIB4_U32 + hr * 4 + (c32 >> 3)];
                    let nib = ((nib_w >> ((c32 & 7) * 4)) & 0xFu32) as u8;
                    let c_code = nib >> 1;
                    let m2 = nib & 1;

                    let m10_w = buf2_words[t2_base + hr * 2 + (c32 >> 4)];
                    let m10 = ((m10_w >> ((c32 & 15) * 2)) & 3u32) as u8;
                    let m3 = (m2 << 2) | m10;
                    let sgn = ((sign_w >> c32) & 1u32) as u8;

                    let raw_exp = if c_code < 7 {
                        row_anc - c_code
                    } else {
                        let ew = buf2_words[esc_base + (esc_rank >> 3)];
                        let e = ((ew >> ((esc_rank & 7) * 4)) & 0xFu32) as u8;
                        esc_rank += 1;
                        e
                    };

                    let col_g = col_base + kh * 32 + c32;
                    if r < rows_in_strip && col_g < k_cols {
                        strip_out[r * k_cols + col_g] = (sgn << 7) | (raw_exp << 3) | m3;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Bit-exact lossless decoder for `FormatId::Fp8E4M3SevenOctaveSplitDraft = 14`.
/// Returns `(raw_fp8_bytes, orig_m, orig_k, weight_scale_bf16_u16)`.
/// Uses bounded deterministic `rayon` parallelism across disjoint row-tile strips when
/// `total_tiles >= FP8_PAR_TILE_THRESHOLD`.
pub fn decode_fp8_seven_octave_tensor(
    buf1_words: &[u32],
    buf2_words: &[u32],
) -> Result<(Vec<u8>, usize, usize, u16), String> {
    let hdr1 = Fp8SevenOctaveBuffer1Header::from_words(buf1_words)?;
    let hdr2 = Fp8SevenOctaveBuffer2Header::from_words(buf2_words)?;

    let num_experts = (hdr1.num_experts as usize).max(1);
    let m_rows = hdr1.orig_m as usize;
    let k_cols = hdr1.orig_k as usize;
    let num_m_tiles = ceil_div(m_rows, TILE_ROWS);
    let num_blk64 = ceil_div(k_cols, TILE_COLS);
    let tiles_per_expert = num_m_tiles * num_blk64;
    let total_tiles = num_experts * tiles_per_expert;
    if hdr1.total_tiles as usize != total_tiles {
        return Err(format!(
            "FP8 Buffer1 total_tiles mismatch: header {} != expected {}",
            hdr1.total_tiles, total_tiles
        ));
    }

    let t1_data_base = hdr1.tiles_data_word_off as usize;
    let t2_off_base = hdr2.tile_off_word_off as usize;
    let t2_data_base = hdr2.tiles_data_word_off as usize;

    let elems_per_expert = m_rows * k_cols;
    let strip_elems = TILE_ROWS * k_cols;
    let mut out = vec![0u8; num_experts * elems_per_expert];

    if total_tiles >= FP8_PAR_TILE_THRESHOLD && strip_elems > 0 {
        out.par_chunks_mut(elems_per_expert)
            .enumerate()
            .try_for_each(|(expert_idx, expert_out)| -> Result<(), String> {
                let expert_tile_base = expert_idx * tiles_per_expert;
                expert_out
                    .par_chunks_mut(strip_elems)
                    .enumerate()
                    .try_for_each(|(row_tile, strip_out)| -> Result<(), String> {
                        let rows_in_strip = (m_rows - row_tile * TILE_ROWS).min(TILE_ROWS);
                        decode_fp8_row_tile_strip(
                            buf1_words,
                            buf2_words,
                            t1_data_base,
                            t2_off_base,
                            t2_data_base,
                            expert_tile_base + row_tile * num_blk64,
                            num_blk64,
                            rows_in_strip,
                            k_cols,
                            strip_out,
                        )
                    })
            })?;
    } else {
        for (expert_idx, expert_out) in out.chunks_mut(elems_per_expert).enumerate() {
            let expert_tile_base = expert_idx * tiles_per_expert;
            for (row_tile, strip_out) in expert_out.chunks_mut(strip_elems).enumerate() {
                let rows_in_strip = (m_rows - row_tile * TILE_ROWS).min(TILE_ROWS);
                decode_fp8_row_tile_strip(
                    buf1_words,
                    buf2_words,
                    t1_data_base,
                    t2_off_base,
                    t2_data_base,
                    expert_tile_base + row_tile * num_blk64,
                    num_blk64,
                    rows_in_strip,
                    k_cols,
                    strip_out,
                )?;
            }
        }
    }

    Ok((out, m_rows, k_cols, (hdr1.weight_scale_bf16_u32 & 0xFFFF) as u16))
}

/// Decode the packed per-expert BF16 `weight_scale` table stored in `Buffer 1` of a 3D FP8 slab.
pub fn decode_fp8_expert_scales_bf16(buf1_words: &[u32]) -> Result<Vec<u16>, String> {
    let hdr1 = Fp8SevenOctaveBuffer1Header::from_words(buf1_words)?;
    let num_experts = (hdr1.num_experts as usize).max(1);
    if num_experts == 1 || hdr1.expert_desc_word_off == ABSENT_WORD_OFF {
        return Ok(vec![(hdr1.weight_scale_bf16_u32 & 0xFFFF) as u16; num_experts]);
    }
    let base = hdr1.expert_desc_word_off as usize;
    let num_words = ceil_div(num_experts, 2);
    if base + num_words > buf1_words.len() {
        return Err("FP8 Buffer1 expert_scale table truncated".to_string());
    }
    let mut scales = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let word = buf1_words[base + (e >> 1)];
        scales.push(((word >> ((e & 1) * 16)) & 0xFFFF) as u16);
    }
    Ok(scales)
}
