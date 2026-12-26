// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Offline bit-exact encoder for `FormatId::Nvfp4E2M1Delta4Scales = 9`.
//!
//! Splits `[M, K/2]` packed `E2M1` nibbles + `[M, K/16]` `F8_E4M3` block scales + optional
//! scalar `weight_global_scale` into fixed-stride `[16 x 64]` `Buffer 1` (`432 B/tile`,
//! `3`-bit Draft + compact `Delta-4` scales) and `Buffer 2` (`128 B/tile`, `1`-bit `m0` Verify
//! residual) with `0` byte duplication and `100%` lossless round-trip.
//!
//! Used by: `quantize_model.rs`, unit tests.
//! Calls: `nvfp4_e2m1_delta4_scales/mod.rs`, `binary_format.rs`.

use rayon::prelude::*;

use crate::next_gen_codec::binary_format::{
    ceil_div, FormatId, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32, TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
    compute_weight_global_scale_inv_bits, pack_four_rows24_to_three_u32,
    try_pack_delta4_scales_24, Nvfp4Delta4Buffer1Header, Nvfp4Delta4Buffer2Header,
    Nvfp4Moe3dSubheader, NVFP4_BUF1_HEADER_WORDS, NVFP4_BUF1_TILE_STRIDE_U32,
    NVFP4_BUF2_HEADER_WORDS, NVFP4_BUF2_TILE_STRIDE_U32, NVFP4_FLAG_GLOBAL_SCALE_IS_DIRECT,
    NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE, NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS,
    NVFP4_FLAG_IS_MOE_3D, NVFP4_FLAG_IS_RAGGED_SHAPE, NVFP4_MOE_SUBHEADER_WORDS,
    NVFP4_WORD_OFF_ABSENT,
};

/// Borrowed raw tensors for one `NVFP4` expert inside a `3D [E, M, K]` MoE slab.
pub struct Nvfp4ExpertRawInput<'a> {
    pub weight_packed_u8: &'a [u8],
    pub weight_scale_u8: &'a [u8],
    pub global_scale_raw_f32_bits: Option<u32>,
}

/// Result of encoding one `NVFP4` linear layer (`weight_packed` + `weight_scale` + optional `weight_global_scale`).
#[derive(Debug, Clone)]
pub struct EncodedNvfp4Tensor {
    pub weight_buf1_u32: Vec<u32>,
    pub weight_buf2_u32: Vec<u32>,
    pub header1: Nvfp4Delta4Buffer1Header,
    pub header2: Nvfp4Delta4Buffer2Header,
    pub wide_scale_exception_count: usize,
}

/// Pack one `[m_rows, k_cols]` matrix's `E2M1` nibbles + `Delta-4` scales into preallocated
/// Buffer 1/Buffer 2 tile windows starting at `global_tile_offset`, returning sorted
/// `(key, raw4_u32)` wide-scale exceptions with global tile indices.
///
/// When `parallel_row_tiles` is true and `num_m_tiles >= 4`, disjoint `row_tile` slices are encoded
/// in parallel via `rayon` and exceptions are merged strictly in ascending `row_tile` order
/// (bit-for-bit identical to single-threaded execution).
#[allow(clippy::too_many_arguments)]
fn pack_nvfp4_tiles_into_slice(
    weight_packed_u8: &[u8],
    weight_scale_u8: &[u8],
    m_rows: usize,
    k_cols: usize,
    global_tile_offset: usize,
    buf1_tiles_dst: &mut [u32],
    buf2_tiles_dst: &mut [u32],
    parallel_row_tiles: bool,
) -> Result<Vec<(u32, u32)>, String> {
    let expected_packed_bytes = m_rows * (k_cols / 2);
    let expected_scale_bytes = m_rows * (k_cols / 16);
    if weight_packed_u8.len() != expected_packed_bytes {
        return Err(format!(
            "weight_packed byte length mismatch: got {}, expected {} for [{m_rows}, {k_cols}]",
            weight_packed_u8.len(),
            expected_packed_bytes
        ));
    }
    if weight_scale_u8.len() != expected_scale_bytes {
        return Err(format!(
            "weight_scale byte length mismatch: got {}, expected {} for [{m_rows}, {k_cols}]",
            weight_scale_u8.len(),
            expected_scale_bytes
        ));
    }

    let num_m_tiles = ceil_div(m_rows, TILE_ROWS);
    let num_blk64 = ceil_div(k_cols, TILE_COLS);
    let packed_row_stride = k_cols / 2;
    let scale_row_stride = k_cols / 16;
    let b1_row_tile_words = num_blk64 * (NVFP4_BUF1_TILE_STRIDE_U32 as usize);
    let b2_row_tile_words = num_blk64 * (NVFP4_BUF2_TILE_STRIDE_U32 as usize);

    let encode_row_tile = |row_tile: usize, b1_slice: &mut [u32], b2_slice: &mut [u32]| {
        let mut tile_exceptions: Vec<(u32, u32)> = Vec::new();
        for blk64 in 0..num_blk64 {
            let global_tile_idx = global_tile_offset + row_tile * num_blk64 + blk64;
            let b1_base = blk64 * (NVFP4_BUF1_TILE_STRIDE_U32 as usize);
            let b2_base = blk64 * (NVFP4_BUF2_TILE_STRIDE_U32 as usize);
            let mut row_scale24 = [0u32; TILE_ROWS];

            for row_local in 0..TILE_ROWS {
                let global_row = row_tile * TILE_ROWS + row_local;
                if global_row >= m_rows {
                    continue;
                }
                let packed_row = &weight_packed_u8[global_row * packed_row_stride..];
                let scale_row = &weight_scale_u8[global_row * scale_row_stride..];

                for k_half in 0..2usize {
                    let mut p1b_e0_word = 0u32;
                    let mut p2_m0_word = 0u32;

                    for grp_in_half in 0..2usize {
                        let mut p1a_word = 0u32;
                        let col_grp_base = blk64 * 64 + k_half * 32 + grp_in_half * 16;
                        for elem in 0..16usize {
                            let col = col_grp_base + elem;
                            if col >= k_cols {
                                break;
                            }
                            let byte_val = packed_row[col >> 1];
                            let nib = ((byte_val >> ((col & 1) * 4)) & 0xF) as u32;
                            let p1a = nib >> 2;
                            let p1b = (nib >> 1) & 1;
                            let p2 = nib & 1;
                            let bit_in_half = grp_in_half * 16 + elem;
                            p1a_word |= p1a << (elem * 2);
                            p1b_e0_word |= p1b << bit_in_half;
                            p2_m0_word |= p2 << bit_in_half;
                        }
                        let p1a_off = (k_half * TILE_ROWS + row_local) * 2 + grp_in_half;
                        b1_slice[b1_base + p1a_off] = p1a_word;
                    }

                    let half_row_off = k_half * TILE_ROWS + row_local;
                    b1_slice[b1_base + 64 + half_row_off] = p1b_e0_word;
                    b2_slice[b2_base + half_row_off] = p2_m0_word;
                }

                let mut raw4 = [0u8; 4];
                for grp in 0..4usize {
                    let scale_col = blk64 * 4 + grp;
                    if scale_col < scale_row_stride {
                        raw4[grp] = scale_row[scale_col];
                    } else if blk64 * 4 < scale_row_stride {
                        // Pad unused tail scale slots on ragged `k_cols % 64 != 0` tiles with
                        // `raw4[0]` (decoder skips `scale_col >= scale_row_stride`) to prevent
                        // spurious `exp - 0 > 3` wide-scale exceptions.
                        raw4[grp] = raw4[0];
                    }
                }
                if let Some(word24) = try_pack_delta4_scales_24(raw4) {
                    row_scale24[row_local] = word24;
                } else {
                    row_scale24[row_local] = 0;
                    let key = ((global_tile_idx as u32) << 4) | (row_local as u32);
                    tile_exceptions.push((key, u32::from_le_bytes(raw4)));
                }
            }

            for quad in 0..4usize {
                let packed3 = pack_four_rows24_to_three_u32([
                    row_scale24[quad * 4],
                    row_scale24[quad * 4 + 1],
                    row_scale24[quad * 4 + 2],
                    row_scale24[quad * 4 + 3],
                ]);
                let dst = b1_base + 96 + quad * 3;
                b1_slice[dst] = packed3[0];
                b1_slice[dst + 1] = packed3[1];
                b1_slice[dst + 2] = packed3[2];
            }
        }
        tile_exceptions
    };

    if parallel_row_tiles && num_m_tiles >= 4 {
        let per_row_tile_exceptions: Vec<Vec<(u32, u32)>> = buf1_tiles_dst
            .par_chunks_mut(b1_row_tile_words)
            .zip(buf2_tiles_dst.par_chunks_mut(b2_row_tile_words))
            .enumerate()
            .map(|(row_tile, (b1_slice, b2_slice))| encode_row_tile(row_tile, b1_slice, b2_slice))
            .collect();
        let total_exc: usize = per_row_tile_exceptions.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total_exc);
        for chunk in per_row_tile_exceptions {
            merged.extend(chunk);
        }
        Ok(merged)
    } else {
        let mut merged = Vec::new();
        for (row_tile, (b1_slice, b2_slice)) in buf1_tiles_dst
            .chunks_mut(b1_row_tile_words)
            .zip(buf2_tiles_dst.chunks_mut(b2_row_tile_words))
            .enumerate()
        {
            merged.extend(encode_row_tile(row_tile, b1_slice, b2_slice));
        }
        Ok(merged)
    }
}

/// Populate `wide_scale_bitmap` from sorted `(key, raw4_u32)` wide-scale exception entries.
fn build_wide_scale_bitmap(total_tiles: usize, wide_scale_entries: &[(u32, u32)]) -> Vec<u32> {
    let mut bitmap = vec![0u32; ceil_div(total_tiles, 32)];
    for &(key, _) in wide_scale_entries {
        let global_tile_idx = (key >> 4) as usize;
        bitmap[global_tile_idx >> 5] |= 1u32 << (global_tile_idx & 31);
    }
    bitmap
}

/// Encode an `NVFP4` matrix with explicit global-scale semantics:
/// - `is_direct_global_scale = false`: `compressed-tensors` `weight_global_scale` (reciprocal stored).
/// - `is_direct_global_scale = true`: `modelopt` `weight_scale_2` (direct multiplier stored verbatim).
pub fn encode_nvfp4_e2m1_delta4_tensor_with_scale_mode(
    weight_packed_u8: &[u8],
    weight_scale_u8: &[u8],
    m_rows: usize,
    k_cols: usize,
    weight_global_scale_raw_f32_bits: Option<u32>,
    is_direct_global_scale: bool,
) -> Result<EncodedNvfp4Tensor, String> {
    if m_rows == 0 || k_cols == 0 || (k_cols % 16) != 0 {
        return Err(format!(
            "Invalid NVFP4 shape [{m_rows}, {k_cols}]: k_cols must be non-zero multiple of 16"
        ));
    }
    let num_m_tiles = ceil_div(m_rows, TILE_ROWS);
    let num_blk64 = ceil_div(k_cols, TILE_COLS);
    let total_tiles = num_m_tiles * num_blk64;
    let buf1_tiles_words = total_tiles * (NVFP4_BUF1_TILE_STRIDE_U32 as usize);
    let buf2_tiles_words = total_tiles * (NVFP4_BUF2_TILE_STRIDE_U32 as usize);

    let mut buf1 = vec![0u32; NVFP4_BUF1_HEADER_WORDS + buf1_tiles_words];
    let mut buf2 = vec![0u32; NVFP4_BUF2_HEADER_WORDS + buf2_tiles_words];

    let wide_scale_entries = pack_nvfp4_tiles_into_slice(
        weight_packed_u8,
        weight_scale_u8,
        m_rows,
        k_cols,
        0,
        &mut buf1[NVFP4_BUF1_HEADER_WORDS..],
        &mut buf2[NVFP4_BUF2_HEADER_WORDS..],
        true,
    )?;
    let wide_scale_bitmap = build_wide_scale_bitmap(total_tiles, &wide_scale_entries);

    let mut flags = 0u32;
    let (wide_bitmap_off, wide_table_off) = if !wide_scale_entries.is_empty() {
        flags |= NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS;
        let bmp_off = buf1.len() as u32;
        buf1.extend_from_slice(&wide_scale_bitmap);
        let tbl_off = buf1.len() as u32;
        for &(key, raw4_u32) in &wide_scale_entries {
            buf1.push(key);
            buf1.push(raw4_u32);
        }
        (bmp_off, tbl_off)
    } else {
        (NVFP4_WORD_OFF_ABSENT, NVFP4_WORD_OFF_ABSENT)
    };

    let (raw_s2_bits, eff_s2_bits) = match weight_global_scale_raw_f32_bits {
        Some(raw_bits) => {
            flags |= NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE;
            if is_direct_global_scale {
                flags |= NVFP4_FLAG_GLOBAL_SCALE_IS_DIRECT;
                (raw_bits, raw_bits)
            } else {
                (raw_bits, compute_weight_global_scale_inv_bits(raw_bits))
            }
        }
        None => (0x3F80_0000u32, 0x3F80_0000u32),
    };
    if (m_rows % TILE_ROWS) != 0 || (k_cols % TILE_COLS) != 0 {
        flags |= NVFP4_FLAG_IS_RAGGED_SHAPE;
    }

    let header1 = Nvfp4Delta4Buffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: FormatId::Nvfp4E2M1Delta4Scales.as_u32(),
        m_rows: m_rows as u32,
        k_cols: k_cols as u32,
        num_blk64: num_blk64 as u32,
        flags,
        tiles_data_word_off: NVFP4_BUF1_HEADER_WORDS as u32,
        wide_scale_bitmap_word_off: wide_bitmap_off,
        wide_scale_table_word_off: wide_table_off,
        wide_scale_exception_count: wide_scale_entries.len() as u32,
        weight_global_scale_raw_f32_bits: raw_s2_bits,
        weight_global_scale_inv_f32_bits: eff_s2_bits,
        tile_stride_u32: NVFP4_BUF1_TILE_STRIDE_U32,
        num_m_tiles: num_m_tiles as u32,
        scale_dtype_code: 0,
        total_buf1_words: buf1.len() as u32,
    };
    buf1[..NVFP4_BUF1_HEADER_WORDS].copy_from_slice(&header1.to_words());

    let header2 = Nvfp4Delta4Buffer2Header {
        magic_u32: BUFFER2_MAGIC_U32,
        format_id: FormatId::Nvfp4E2M1Delta4Scales.as_u32(),
        m_rows: m_rows as u32,
        k_cols: k_cols as u32,
        tiles_data_word_off: NVFP4_BUF2_HEADER_WORDS as u32,
        tile_stride_u32: NVFP4_BUF2_TILE_STRIDE_U32,
    };
    buf2[..NVFP4_BUF2_HEADER_WORDS].copy_from_slice(&header2.to_words());

    Ok(EncodedNvfp4Tensor {
        weight_buf1_u32: buf1,
        weight_buf2_u32: buf2,
        header1,
        header2,
        wide_scale_exception_count: wide_scale_entries.len(),
    })
}

/// Encode a `compressed-tensors` `NVFP4` matrix (`weight_global_scale` inverted).
pub fn encode_nvfp4_e2m1_delta4_tensor(
    weight_packed_u8: &[u8],
    weight_scale_u8: &[u8],
    m_rows: usize,
    k_cols: usize,
    weight_global_scale_raw_f32_bits: Option<u32>,
) -> Result<EncodedNvfp4Tensor, String> {
    encode_nvfp4_e2m1_delta4_tensor_with_scale_mode(
        weight_packed_u8,
        weight_scale_u8,
        m_rows,
        k_cols,
        weight_global_scale_raw_f32_bits,
        false,
    )
}

/// Encode `E` experts of shape `[m_rows, k_cols]` into one contiguous `3D [E, M, K]`
/// `FormatId::Nvfp4E2M1Delta4Scales` MoE slab (Buffer 1 + Buffer 2) with exact per-expert
/// global scale tables appended for bit-exact lossless verification and runtime execution.
pub fn encode_nvfp4_e2m1_delta4_moe_3d_slab(
    experts: &[Nvfp4ExpertRawInput<'_>],
    m_rows: usize,
    k_cols: usize,
    is_direct_global_scale: bool,
) -> Result<EncodedNvfp4Tensor, String> {
    let num_experts = experts.len();
    if num_experts == 0 {
        return Err("encode_nvfp4_e2m1_delta4_moe_3d_slab requires >= 1 expert".to_string());
    }
    if m_rows == 0 || k_cols == 0 || (k_cols % 16) != 0 {
        return Err(format!(
            "Invalid NVFP4 3D MoE shape [{num_experts}, {m_rows}, {k_cols}]: k_cols must be non-zero multiple of 16"
        ));
    }
    let num_m_tiles = ceil_div(m_rows, TILE_ROWS);
    let num_blk64 = ceil_div(k_cols, TILE_COLS);
    let tiles_per_expert = num_m_tiles * num_blk64;
    let total_tiles = num_experts * tiles_per_expert;
    let b1_tiles_base = NVFP4_BUF1_HEADER_WORDS + NVFP4_MOE_SUBHEADER_WORDS;
    let b1_stride = NVFP4_BUF1_TILE_STRIDE_U32 as usize;
    let b2_stride = NVFP4_BUF2_TILE_STRIDE_U32 as usize;

    let b1_expert_words = tiles_per_expert * b1_stride;
    let b2_expert_words = tiles_per_expert * b2_stride;
    let mut buf1 = vec![0u32; b1_tiles_base + total_tiles * b1_stride];
    let mut buf2 = vec![0u32; NVFP4_BUF2_HEADER_WORDS + total_tiles * b2_stride];

    // Encode all experts in parallel over disjoint slices, preserving exact ascending
    // `exp_idx` order when merging wide-scale exceptions and bitmap bits.
    let per_expert_exceptions: Vec<Vec<(u32, u32)>> = buf1[b1_tiles_base..]
        .par_chunks_mut(b1_expert_words)
        .zip(buf2[NVFP4_BUF2_HEADER_WORDS..].par_chunks_mut(b2_expert_words))
        .zip(experts.par_iter())
        .enumerate()
        .map(|(exp_idx, ((b1_dst, b2_dst), exp))| {
            let g_tile_off = exp_idx * tiles_per_expert;
            pack_nvfp4_tiles_into_slice(
                exp.weight_packed_u8,
                exp.weight_scale_u8,
                m_rows,
                k_cols,
                g_tile_off,
                b1_dst,
                b2_dst,
                false,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;

    let total_exc: usize = per_expert_exceptions.iter().map(Vec::len).sum();
    let mut wide_scale_entries: Vec<(u32, u32)> = Vec::with_capacity(total_exc);
    for chunk in per_expert_exceptions {
        wide_scale_entries.extend(chunk);
    }
    let wide_scale_bitmap = build_wide_scale_bitmap(total_tiles, &wide_scale_entries);

    let mut eff_scales = Vec::with_capacity(num_experts);
    let mut raw_scales = Vec::with_capacity(num_experts);
    let mut any_global_scale = false;
    for exp in experts {
        match exp.global_scale_raw_f32_bits {
            Some(raw_bits) => {
                any_global_scale = true;
                raw_scales.push(raw_bits);
                eff_scales.push(if is_direct_global_scale {
                    raw_bits
                } else {
                    compute_weight_global_scale_inv_bits(raw_bits)
                });
            }
            None => {
                raw_scales.push(0x3F80_0000u32);
                eff_scales.push(0x3F80_0000u32);
            }
        }
    }

    let mut flags = NVFP4_FLAG_IS_MOE_3D;
    let (wide_bitmap_off, wide_table_off) = if !wide_scale_entries.is_empty() {
        flags |= NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS;
        let bmp_off = buf1.len() as u32;
        buf1.extend_from_slice(&wide_scale_bitmap);
        let tbl_off = buf1.len() as u32;
        for &(key, raw4_u32) in &wide_scale_entries {
            buf1.push(key);
            buf1.push(raw4_u32);
        }
        (bmp_off, tbl_off)
    } else {
        (NVFP4_WORD_OFF_ABSENT, NVFP4_WORD_OFF_ABSENT)
    };

    let eff_scale_off = buf1.len() as u32;
    buf1.extend_from_slice(&eff_scales);
    let raw_scale_off = buf1.len() as u32;
    buf1.extend_from_slice(&raw_scales);

    if any_global_scale {
        flags |= NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE;
        if is_direct_global_scale {
            flags |= NVFP4_FLAG_GLOBAL_SCALE_IS_DIRECT;
        }
    }
    if (m_rows % TILE_ROWS) != 0 || (k_cols % TILE_COLS) != 0 {
        flags |= NVFP4_FLAG_IS_RAGGED_SHAPE;
    }

    let header1 = Nvfp4Delta4Buffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: FormatId::Nvfp4E2M1Delta4Scales.as_u32(),
        m_rows: m_rows as u32,
        k_cols: k_cols as u32,
        num_blk64: num_blk64 as u32,
        flags,
        tiles_data_word_off: b1_tiles_base as u32,
        wide_scale_bitmap_word_off: wide_bitmap_off,
        wide_scale_table_word_off: wide_table_off,
        wide_scale_exception_count: wide_scale_entries.len() as u32,
        weight_global_scale_raw_f32_bits: raw_scales[0],
        weight_global_scale_inv_f32_bits: eff_scales[0],
        tile_stride_u32: NVFP4_BUF1_TILE_STRIDE_U32,
        num_m_tiles: num_m_tiles as u32,
        scale_dtype_code: 0,
        total_buf1_words: buf1.len() as u32,
    };
    buf1[..NVFP4_BUF1_HEADER_WORDS].copy_from_slice(&header1.to_words());
    let subhdr = Nvfp4Moe3dSubheader {
        num_experts: num_experts as u32,
        tiles_per_expert: tiles_per_expert as u32,
        expert_effective_global_scale_word_off: eff_scale_off,
        expert_raw_global_scale_word_off: raw_scale_off,
    };
    buf1[NVFP4_BUF1_HEADER_WORDS..b1_tiles_base].copy_from_slice(&subhdr.to_words());

    let header2 = Nvfp4Delta4Buffer2Header {
        magic_u32: BUFFER2_MAGIC_U32,
        format_id: FormatId::Nvfp4E2M1Delta4Scales.as_u32(),
        m_rows: m_rows as u32,
        k_cols: k_cols as u32,
        tiles_data_word_off: NVFP4_BUF2_HEADER_WORDS as u32,
        tile_stride_u32: NVFP4_BUF2_TILE_STRIDE_U32,
    };
    buf2[..NVFP4_BUF2_HEADER_WORDS].copy_from_slice(&header2.to_words());

    Ok(EncodedNvfp4Tensor {
        weight_buf1_u32: buf1,
        weight_buf2_u32: buf2,
        header1,
        header2,
        wide_scale_exception_count: wide_scale_entries.len(),
    })
}
