// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Lossless `FP8 E4M3` Seven-Octave Split-Draft 2D & 3D MoE tensor encoder.
//!
//! Used by: `fp8_seven_octave/mod.rs`, `fp8_seven_octave/checkpoint.rs`.
//! Calls: `binary_format`.

use super::{
    EncodedFp8SevenOctaveTensor, Fp8SevenOctaveBuffer1Header, Fp8SevenOctaveBuffer2Header,
    FP8_BUF1_OFF_NIB4_U32, FP8_BUF1_OFF_SIGN_U32, FP8_BUF1_TILE_STRIDE_U32,
    FP8_BUF2_M10_WORDS_U32, FP8_PAR_TILE_THRESHOLD, FP8_SEVEN_OCTAVE_FORMAT_ID,
};
use crate::next_gen_codec::binary_format::{
    ceil_div, ABSENT_WORD_OFF, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32, TILE_COLS, TILE_ROWS,
};
use rayon::prelude::*;

/// Encode a 2D `[m_rows, k_cols]` row-major `F8_E4M3` weight matrix losslessly into
/// `Buffer 1` (`weight_buf1_u32`) and `Buffer 2` (`weight_buf2_u32`).
pub fn encode_fp8_seven_octave_tensor(
    raw_fp8: &[u8],
    m_rows: usize,
    k_cols: usize,
    weight_scale_bf16_u16: u16,
) -> Result<EncodedFp8SevenOctaveTensor, String> {
    encode_fp8_seven_octave_3d_tensor(raw_fp8, 1, m_rows, k_cols, &[weight_scale_bf16_u16])
}

/// Encode a single `[16 x 64]` `F8_E4M3` tile deterministically into fixed `Buffer 1` words
/// (`162 u32`) and variable-length `Buffer 2` words (`64 u32 m10 + ceil(n_esc / 8) u32 escapes`).
///
/// Pure integer math (`0` floats); safe to run concurrently across disjoint `tile_idx` values.
pub(super) fn encode_one_fp8_tile(
    raw_fp8: &[u8],
    expert_base: usize,
    row_base: usize,
    col_base: usize,
    m_rows: usize,
    k_cols: usize,
) -> ([u32; FP8_BUF1_TILE_STRIDE_U32], Vec<u32>, u64) {
    // Step 1: Compute per-row max finite normal exponent (0..=15) across the 64 columns.
    // Note: while NextGenFp8SevenOctaveSpec Theorem 1 permits any rowAnchor < 16 for exact
    // round-trip, naive escape-minimizing anchors (< max_e) escape 1,385,842 largest-magnitude
    // spikes on tinyllama_1_1b_fp8 (7.67% of rows), which Draft Buffer 1 drops to 0 (crashing
    // graphed speculative burst from ~130 tok/s to ~47-60 tok/s while saving only 0.07% bytes).
    let mut row_anchors = [0u8; TILE_ROWS];
    for r in 0..TILE_ROWS {
        let row_g = row_base + r;
        if row_g >= m_rows {
            continue;
        }
        let row_off = expert_base + row_g * k_cols;
        let mut max_e: u8 = 0;
        let c_end = (col_base + TILE_COLS).min(k_cols);
        for c in col_base..c_end {
            let b = raw_fp8[row_off + c];
            let e = (b >> 3) & 0xF;
            let m = b & 7;
            if e > max_e && !(e == 15 && m == 7) {
                max_e = e;
            }
        }
        row_anchors[r] = max_e;
    }

    let mut anc0 = 0u32;
    let mut anc1 = 0u32;
    for r in 0..8 {
        anc0 |= (row_anchors[r] as u32 & 0xFu32) << (r * 4);
        anc1 |= (row_anchors[r + 8] as u32 & 0xFu32) << (r * 4);
    }

    // Step 2: Pack 32 half-rows (hr = kh * 16 + r) in canonical order.
    let mut b1_tile = [0u32; FP8_BUF1_TILE_STRIDE_U32];
    b1_tile[0] = anc0;
    b1_tile[1] = anc1;
    let mut m10_words = [0u32; FP8_BUF2_M10_WORDS_U32];
    let mut esc_exps: Vec<u8> = Vec::new();

    for kh in 0..2 {
        for r in 0..TILE_ROWS {
            let hr = kh * TILE_ROWS + r;
            let row_g = row_base + r;
            let row_anc = row_anchors[r];
            let mut s_word = 0u32;

            for c32 in 0..32 {
                let col_g = col_base + kh * 32 + c32;
                let b = if row_g < m_rows && col_g < k_cols {
                    raw_fp8[expert_base + row_g * k_cols + col_g]
                } else {
                    0u8
                };
                let sgn = (b >> 7) & 1;
                let raw_exp = (b >> 3) & 0xF;
                let m3 = b & 7;
                let m2 = (m3 >> 2) & 1;
                let m10 = m3 & 3;

                let inline_ok = raw_exp >= 1
                    && !(raw_exp == 15 && m3 == 7)
                    && raw_exp <= row_anc
                    && (row_anc - raw_exp) < 7;
                let c_code = if inline_ok {
                    row_anc - raw_exp
                } else {
                    esc_exps.push(raw_exp);
                    7u8
                };
                let nib4 = ((c_code << 1) | m2) as u32;
                b1_tile[FP8_BUF1_OFF_NIB4_U32 + hr * 4 + (c32 >> 3)] |= nib4 << ((c32 & 7) * 4);
                s_word |= (sgn as u32) << c32;
                m10_words[hr * 2 + (c32 >> 4)] |= (m10 as u32) << ((c32 & 15) * 2);
            }
            b1_tile[FP8_BUF1_OFF_SIGN_U32 + hr] = s_word;
        }
    }

    let esc_count = esc_exps.len() as u64;
    let esc_words = ceil_div(esc_exps.len(), 8);
    let mut b2_tile = Vec::with_capacity(FP8_BUF2_M10_WORDS_U32 + esc_words);
    b2_tile.extend_from_slice(&m10_words);
    for w_idx in 0..esc_words {
        let mut ew = 0u32;
        for j in 0..8 {
            let e_i = w_idx * 8 + j;
            if e_i < esc_exps.len() {
                ew |= (esc_exps[e_i] as u32 & 0xFu32) << (j * 4);
            }
        }
        b2_tile.push(ew);
    }

    (b1_tile, b2_tile, esc_count)
}

/// Encode a row-major `[num_experts, m_rows, k_cols]` `F8_E4M3` weight slab (2D when
/// `num_experts == 1`, fused 3D MoE slab when `num_experts > 1`) losslessly into
/// `Buffer 1` (`weight_buf1_u32`) and `Buffer 2` (`weight_buf2_u32`).
/// For `num_experts > 1`, per-expert BF16 `weight_scale` values are packed `2` per `u32`
/// immediately after the tile body at `header1.expert_desc_word_off`.
/// Uses bounded deterministic `rayon` parallelism across independent tiles when
/// `total_tiles >= FP8_PAR_TILE_THRESHOLD` (bit-exact identical to sequential emission).
pub fn encode_fp8_seven_octave_3d_tensor(
    raw_fp8: &[u8],
    num_experts: usize,
    m_rows: usize,
    k_cols: usize,
    expert_scales_bf16: &[u16],
) -> Result<EncodedFp8SevenOctaveTensor, String> {
    if num_experts == 0 || m_rows == 0 || k_cols == 0 {
        return Err(format!(
            "encode_fp8_seven_octave_3d_tensor: invalid zero dimension E={num_experts} M={m_rows} K={k_cols}"
        ));
    }
    let elems_per_expert = m_rows
        .checked_mul(k_cols)
        .ok_or_else(|| "encode_fp8_seven_octave_3d_tensor: expert element overflow".to_string())?;
    let expected_bytes = num_experts
        .checked_mul(elems_per_expert)
        .ok_or_else(|| "encode_fp8_seven_octave_3d_tensor: total element overflow".to_string())?;
    if raw_fp8.len() != expected_bytes {
        return Err(format!(
            "encode_fp8_seven_octave_3d_tensor: byte len {} != {} * {} * {}",
            raw_fp8.len(),
            num_experts,
            m_rows,
            k_cols
        ));
    }
    if expert_scales_bf16.len() != num_experts {
        return Err(format!(
            "encode_fp8_seven_octave_3d_tensor: scale count {} != num_experts {}",
            expert_scales_bf16.len(),
            num_experts
        ));
    }
    let num_m_tiles = ceil_div(m_rows, TILE_ROWS);
    let num_blk64 = ceil_div(k_cols, TILE_COLS);
    let tiles_per_expert = num_m_tiles * num_blk64;
    let total_tiles = num_experts
        .checked_mul(tiles_per_expert)
        .ok_or_else(|| "encode_fp8_seven_octave_3d_tensor: total_tiles overflow".to_string())?;

    let extra_scale_words = if num_experts > 1 {
        ceil_div(num_experts, 2)
    } else {
        0
    };
    let mut buf1_tiles: Vec<u32> =
        Vec::with_capacity(total_tiles * FP8_BUF1_TILE_STRIDE_U32 + extra_scale_words + 2);
    let mut tile_off2: Vec<u32> = Vec::with_capacity(total_tiles + 1);
    let mut buf2_tiles: Vec<u32> =
        Vec::with_capacity(total_tiles * (FP8_BUF2_M10_WORDS_U32 + 4) + 2);
    let mut total_escapes: u64 = 0;

    if total_tiles >= FP8_PAR_TILE_THRESHOLD {
        let encoded_tiles: Vec<([u32; FP8_BUF1_TILE_STRIDE_U32], Vec<u32>, u64)> =
            (0..total_tiles)
                .into_par_iter()
                .map(|tile_idx| {
                    let expert_idx = tile_idx / tiles_per_expert;
                    let in_expert = tile_idx % tiles_per_expert;
                    let row_tile = in_expert / num_blk64;
                    let blk = in_expert % num_blk64;
                    encode_one_fp8_tile(
                        raw_fp8,
                        expert_idx * elems_per_expert,
                        row_tile * TILE_ROWS,
                        blk * TILE_COLS,
                        m_rows,
                        k_cols,
                    )
                })
                .collect();
        for (b1_tile, b2_tile, esc_count) in encoded_tiles {
            buf1_tiles.extend_from_slice(&b1_tile);
            tile_off2.push(buf2_tiles.len() as u32);
            buf2_tiles.extend_from_slice(&b2_tile);
            total_escapes += esc_count;
        }
    } else {
        for expert_idx in 0..num_experts {
            let expert_base = expert_idx * elems_per_expert;
            for row_tile in 0..num_m_tiles {
                let row_base = row_tile * TILE_ROWS;
                for blk in 0..num_blk64 {
                    let (b1_tile, b2_tile, esc_count) = encode_one_fp8_tile(
                        raw_fp8,
                        expert_base,
                        row_base,
                        blk * TILE_COLS,
                        m_rows,
                        k_cols,
                    );
                    buf1_tiles.extend_from_slice(&b1_tile);
                    tile_off2.push(buf2_tiles.len() as u32);
                    buf2_tiles.extend_from_slice(&b2_tile);
                    total_escapes += esc_count;
                }
            }
        }
    }
    tile_off2.push(buf2_tiles.len() as u32);

    // Optional packed per-expert BF16 weight_scale table for 3D MoE slabs (2 x BF16 per u32).
    let expert_desc_word_off = if num_experts > 1 {
        let base_off = (Fp8SevenOctaveBuffer1Header::WORD_COUNT + buf1_tiles.len()) as u32;
        for pair in expert_scales_bf16.chunks(2) {
            let lo = pair[0] as u32;
            let hi = pair.get(1).copied().unwrap_or(0) as u32;
            buf1_tiles.push(lo | (hi << 16));
        }
        base_off
    } else {
        ABSENT_WORD_OFF
    };

    // Trailing 2-word sentinel guards for safe prefetch bounds.
    buf1_tiles.push(0);
    buf1_tiles.push(0);
    buf2_tiles.push(0);
    buf2_tiles.push(0);

    let total_escapes_u32 = u32::try_from(total_escapes)
        .map_err(|_| format!("FP8 total_escapes overflow: {}", total_escapes))?;

    let flags = if num_experts > 1 {
        crate::next_gen_codec::binary_format::BUF1_FLAG_IS_MOE_3D
    } else {
        0
    };

    let hdr1 = Fp8SevenOctaveBuffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: FP8_SEVEN_OCTAVE_FORMAT_ID,
        flags,
        orig_m: m_rows as u32,
        orig_k: k_cols as u32,
        num_experts: num_experts as u32,
        tile_off_word_off: ABSENT_WORD_OFF,
        tiles_data_word_off: Fp8SevenOctaveBuffer1Header::WORD_COUNT as u32,
        weight_scale_bf16_u32: expert_scales_bf16[0] as u32,
        aux_meta_word_off: ABSENT_WORD_OFF,
        expert_desc_word_off,
        funnel_norms_word_off: ABSENT_WORD_OFF,
        total_escape_count: total_escapes_u32,
        zero_finite_csr_sentinel: 0,
        total_tiles: total_tiles as u32,
        tile_stride_words_buf1: FP8_BUF1_TILE_STRIDE_U32 as u32,
    };

    let mut buf1_words =
        Vec::with_capacity(Fp8SevenOctaveBuffer1Header::WORD_COUNT + buf1_tiles.len());
    buf1_words.extend_from_slice(&hdr1.to_words());
    buf1_words.extend_from_slice(&buf1_tiles);

    let tile_off2_word_off = Fp8SevenOctaveBuffer2Header::WORD_COUNT as u32;
    let tiles_data2_word_off = tile_off2_word_off + tile_off2.len() as u32;
    let hdr2 = Fp8SevenOctaveBuffer2Header {
        magic_u32: BUFFER2_MAGIC_U32,
        format_id: FP8_SEVEN_OCTAVE_FORMAT_ID,
        tile_off_word_off: tile_off2_word_off,
        tiles_data_word_off: tiles_data2_word_off,
        total_escape_count: ABSENT_WORD_OFF,
        format_flags: ABSENT_WORD_OFF,
    };

    let mut buf2_words = Vec::with_capacity(
        Fp8SevenOctaveBuffer2Header::WORD_COUNT + tile_off2.len() + buf2_tiles.len(),
    );
    buf2_words.extend_from_slice(&hdr2.to_words());
    buf2_words.extend_from_slice(&tile_off2);
    buf2_words.extend_from_slice(&buf2_tiles);

    Ok(EncodedFp8SevenOctaveTensor {
        buf1_words,
        buf2_words,
        flags,
        total_tiles: total_tiles as u32,
        total_escapes: total_escapes_u32,
    })
}
