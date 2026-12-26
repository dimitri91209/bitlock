// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Offline lossless encoder for `FormatId::Int8Centered7BitSwarTile = 7` (Split-Draft `W8A8 INT8`).
//!
//! Backed formally by `BitLock.NextGenInt8SplitDraftSpec::int8_split_draft_bijection_exact`.
//! All arithmetic is 100% exact integer / bit-exact (`0` hardware float math).
//!
//! Used by: `crate::next_gen_codec::{int8_split_draft, quantize_model}`.
//! Calls: `crate::next_gen_codec::binary_format`.

use rayon::prelude::*;

use crate::next_gen_codec::binary_format::{
    encode_group_k_blocks_flag, FormatId, BUF1_FLAG_FITS_STICKY_I32, BUF1_FLAG_HAS_O1_ROW_OFFSETS,
    BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32,
};
use crate::next_gen_codec::int8_split_draft::{
    Int8SplitDraftBuffer1Header, Int8SplitDraftBuffer2Header, INT8_BUF1_HALF_STRIDE_U32,
    INT8_BUF1_HEADER_WORDS, INT8_BUF1_TILE_STRIDE_U32, INT8_BUF2_HEADER_WORDS,
    INT8_BUF2_LOW3_HALF_U32, INT8_BUF2_LOW3_STRIDE_U32, INT8_TILE_OFF_ABSENT,
};

/// Result of encoding a single `[M, K]` `I8` weight tensor into Format 7 (`Buffer 1` + `Buffer 2`).
#[derive(Debug, Clone)]
pub struct EncodedInt8SplitDraftTensor {
    pub buf1_words: Vec<u32>,
    pub buf2_words: Vec<u32>,
    pub total_escape_nibbles: u32,
    pub total_bytes: usize,
}

/// Encode a row-major `[row_count, col_count]` `I8` weight tensor into Format 7 (`Buffer 1` + `Buffer 2`).
pub fn encode_int8_split_draft_tensor(
    weights_i8: &[i8],
    row_count: usize,
    col_count: usize,
    group_k_blocks: u32,
) -> Result<EncodedInt8SplitDraftTensor, String> {
    encode_int8_split_draft_3d_tensor(weights_i8, 1, row_count, col_count, group_k_blocks)
}

/// Encode a row-major `[num_experts, row_count, col_count]` `I8` weight tensor (2D when
/// `num_experts == 1`, fused 3D MoE slab when `num_experts > 1`) into Format 7 (`Buffer 1` + `Buffer 2`).
/// Each expert occupies a contiguous `num_m_tiles * num_blk64` tile block for O(1) GPU indexing.
pub fn encode_int8_split_draft_3d_tensor(
    weights_i8: &[i8],
    num_experts: usize,
    row_count: usize,
    col_count: usize,
    group_k_blocks: u32,
) -> Result<EncodedInt8SplitDraftTensor, String> {
    if num_experts == 0 || row_count == 0 || col_count == 0 {
        return Err(format!(
            "Int8SplitDraft invalid zero dimension: E={num_experts}, M={row_count}, K={col_count}"
        ));
    }
    let elems_per_expert = row_count
        .checked_mul(col_count)
        .ok_or_else(|| "Int8SplitDraft expert element count overflow".to_string())?;
    let expected_elems = num_experts
        .checked_mul(elems_per_expert)
        .ok_or_else(|| "Int8SplitDraft element count overflow".to_string())?;
    if weights_i8.len() != expected_elems {
        return Err(format!(
            "Int8SplitDraft weight length mismatch: got {}, expected {}",
            weights_i8.len(),
            expected_elems
        ));
    }

    let num_m_tiles = (row_count + 15) / 16;
    let num_blk64 = (col_count + 63) / 64;
    let tiles_per_expert = num_m_tiles
        .checked_mul(num_blk64)
        .ok_or_else(|| "Int8SplitDraft per-expert tile count overflow".to_string())?;
    let total_tiles = num_experts
        .checked_mul(tiles_per_expert)
        .ok_or_else(|| "Int8SplitDraft tile count overflow".to_string())?;

    let encode_tile = |tile_idx: usize| -> (
        [u32; INT8_BUF1_TILE_STRIDE_U32],
        [u32; INT8_BUF2_LOW3_STRIDE_U32],
        Vec<u8>,
    ) {
        let expert_idx = tile_idx / tiles_per_expert;
        let rem = tile_idx % tiles_per_expert;
        let row_tile = rem / num_blk64;
        let blk_idx = rem % num_blk64;
        let expert_elem_base = expert_idx * elems_per_expert;

        let mut tile_b1 = [0u32; INT8_BUF1_TILE_STRIDE_U32];
        let mut tile_l3 = [0u32; INT8_BUF2_LOW3_STRIDE_U32];
        let mut tile_escs: Vec<u8> = Vec::with_capacity(64);

        // Exact subgroup-size-invariant escape order: (k_half, chunk16, row_local, col_in_16)
        for k_half in 0..2usize {
            let half_buf1_base = k_half * INT8_BUF1_HALF_STRIDE_U32;
            let half_low3_base = k_half * INT8_BUF2_LOW3_HALF_U32;
            for chunk16 in 0..2usize {
                for row_local in 0..16usize {
                    let global_row = row_tile * 16 + row_local;
                    let row_b1_base = half_buf1_base + row_local * 4 + chunk16 * 2;
                    let row_l3_base = half_low3_base + row_local * 3;
                    let bit_base = chunk16 * 16;

                    let mut nib_lo = 0u32;
                    let mut nib_hi = 0u32;
                    let mut b0_bits = 0u32;
                    let mut b1_bits = 0u32;
                    let mut b2_bits = 0u32;

                    for col_in_16 in 0..16usize {
                        let global_col = blk_idx * 64 + k_half * 32 + chunk16 * 16 + col_in_16;
                        let w_i8 = if global_row < row_count && global_col < col_count {
                            weights_i8[expert_elem_base + global_row * col_count + global_col]
                        } else {
                            0i8
                        };

                        let q = (w_i8 >> 3) as i32;
                        let r3 = (w_i8 as u8 & 7u8) as u32;
                        let code4: u32 = if q < -7 {
                            tile_escs.push((-8 - q) as u8);
                            0u32
                        } else if q > 6 {
                            tile_escs.push((q - 7) as u8);
                            15u32
                        } else {
                            (q + 8) as u32
                        };

                        if col_in_16 < 8 {
                            nib_lo |= code4 << (col_in_16 * 4);
                        } else {
                            nib_hi |= code4 << ((col_in_16 - 8) * 4);
                        }
                        let bit_pos = bit_base + col_in_16;
                        b0_bits |= (r3 & 1u32) << bit_pos;
                        b1_bits |= ((r3 >> 1) & 1u32) << bit_pos;
                        b2_bits |= ((r3 >> 2) & 1u32) << bit_pos;
                    }

                    tile_b1[row_b1_base + 0] = nib_lo;
                    tile_b1[row_b1_base + 1] = nib_hi;
                    tile_l3[row_l3_base + 0] |= b0_bits;
                    tile_l3[row_l3_base + 1] |= b1_bits;
                    tile_l3[row_l3_base + 2] |= b2_bits;
                }
            }
        }

        (tile_b1, tile_l3, tile_escs)
    };

    let per_tile: Vec<_> = if total_tiles >= 16 {
        (0..total_tiles).into_par_iter().map(encode_tile).collect()
    } else {
        (0..total_tiles).map(encode_tile).collect()
    };

    let mut buf1_tiles = vec![0u32; total_tiles * INT8_BUF1_TILE_STRIDE_U32];
    let mut buf2_low3 = vec![0u32; total_tiles * INT8_BUF2_LOW3_STRIDE_U32];
    let mut esc_tile_offsets = Vec::with_capacity(total_tiles + 1);
    let total_escs: usize = per_tile.iter().map(|(_, _, e)| e.len()).sum();
    let mut esc_nibbles: Vec<u8> = Vec::with_capacity(total_escs);
    for (tile_idx, (tile_b1, tile_l3, tile_escs)) in per_tile.into_iter().enumerate() {
        esc_tile_offsets.push(esc_nibbles.len() as u32);
        let b1_base = tile_idx * INT8_BUF1_TILE_STRIDE_U32;
        buf1_tiles[b1_base..b1_base + INT8_BUF1_TILE_STRIDE_U32].copy_from_slice(&tile_b1);
        let l3_base = tile_idx * INT8_BUF2_LOW3_STRIDE_U32;
        buf2_low3[l3_base..l3_base + INT8_BUF2_LOW3_STRIDE_U32].copy_from_slice(&tile_l3);
        esc_nibbles.extend_from_slice(&tile_escs);
    }
    esc_tile_offsets.push(esc_nibbles.len() as u32);

    let total_escape_nibbles = esc_nibbles.len() as u32;
    let esc_words_len = (esc_nibbles.len() + 7) / 8;
    let mut esc_data_words = vec![0u32; esc_words_len.max(1)];
    for (nib_idx, &nib_val) in esc_nibbles.iter().enumerate() {
        esc_data_words[nib_idx >> 3] |= ((nib_val as u32) & 0xFu32) << ((nib_idx & 7) * 4);
    }

    let mut flags = BUF1_FLAG_HAS_O1_ROW_OFFSETS
        | BUF1_FLAG_FITS_STICKY_I32
        | encode_group_k_blocks_flag(group_k_blocks);
    if num_experts > 1 {
        flags |= crate::next_gen_codec::binary_format::BUF1_FLAG_IS_MOE_3D;
    }
    let hdr1 = Int8SplitDraftBuffer1Header {
        magic: BUFFER1_MAGIC_U32,
        format_id: FormatId::Int8Centered7BitSwarTile.as_u32(),
        row_count: row_count as u32,
        col_count: col_count as u32,
        num_m_tiles: num_m_tiles as u32,
        num_blk64: num_blk64 as u32,
        flags,
        tile_offsets_word_off: INT8_TILE_OFF_ABSENT,
        tiles_data_word_off: INT8_BUF1_HEADER_WORDS as u32,
        total_tiles: total_tiles as u32,
        total_escape_nibbles,
        num_experts: num_experts as u32,
        group_k_blocks,
        orig_byte_len: expected_elems as u32,
        header_version: 1,
        header_checksum: 0,
    };

    let mut buf1_words = Vec::with_capacity(INT8_BUF1_HEADER_WORDS + buf1_tiles.len());
    buf1_words.extend_from_slice(&hdr1.to_words());
    buf1_words.extend_from_slice(&buf1_tiles);

    let esc_tile_off_word_off = INT8_BUF2_HEADER_WORDS as u32;
    let low3_data_word_off = esc_tile_off_word_off + (esc_tile_offsets.len() as u32);
    let esc_data_word_off = low3_data_word_off + (buf2_low3.len() as u32);
    let hdr2 = Int8SplitDraftBuffer2Header {
        magic: BUFFER2_MAGIC_U32,
        format_id: FormatId::Int8Centered7BitSwarTile.as_u32(),
        esc_tile_off_word_off,
        low3_data_word_off,
        esc_data_word_off,
        total_escape_nibbles,
    };

    let mut buf2_words = Vec::with_capacity(
        INT8_BUF2_HEADER_WORDS + esc_tile_offsets.len() + buf2_low3.len() + esc_data_words.len(),
    );
    buf2_words.extend_from_slice(&hdr2.to_words());
    buf2_words.extend_from_slice(&esc_tile_offsets);
    buf2_words.extend_from_slice(&buf2_low3);
    buf2_words.extend_from_slice(&esc_data_words);

    let total_bytes = (buf1_words.len() + buf2_words.len()) * 4;
    Ok(EncodedInt8SplitDraftTensor {
        buf1_words,
        buf2_words,
        total_escape_nibbles,
        total_bytes,
    })
}
