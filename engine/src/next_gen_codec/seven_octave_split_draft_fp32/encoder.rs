// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Offline encoder for `FormatId::Fp32SevenOctaveSplitDraft = 12`.
//!
//! Evaluates Mode 0 (`PrimaryDense`, `7` octaves) vs Mode 1 (`DualDense`, `14` octaves)
//! per `[16 x (group_k_blocks * 64)]` super-block using exact integer word counts (`0` floats)
//! and selects the strictly smallest exact representation.
//!
//! Used by: `mod.rs`, `quantize_model.rs`.
//! Calls: `binary_format.rs`, `deep_bands.rs`, `mod.rs`.

use super::deep_bands::{append_deep_bands_fp32, DeepBandEntryFp32};
use super::{
    encode_draft_byte_and_mant_lo19, encode_escape_draft_byte, encode_fp32_anchor_u16,
    encode_zero_draft_byte, normalize_fp32_bits, Fp32SuperblockMode, NormalizedFp32,
    FP32_DEFAULT_SUPERBLOCK_K_BLOCKS, FP32_EMPTY_ROW_ANCHOR_U16,
};
use crate::next_gen_codec::anchor_and_pack::EncodedBf16Buffers;
use crate::next_gen_codec::binary_format::{
    ceil_div, encode_group_k_blocks_flag, Buffer1Header, FormatId, ABSENT_WORD_OFF,
    BUF1_FLAG_HAS_DEEP_BANDS, BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, BUF1_FLAG_HAS_NONFINITE,
    BUF1_FLAG_RAGGED_ZERO_PAD, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32, HALF_ROW_COLS, TILE_COLS,
    TILE_ROWS,
};
use rayon::prelude::*;

/// Candidate encoded payload for one `[16 x (group_k_blocks * 64)]` FP32 super-block.
struct EncodedSuperblockFp32 {
    mode: Fp32SuperblockMode,
    tile_buf1_words: Vec<Vec<u32>>,
    tile_buf2_words: Vec<Vec<u32>>,
    deep_entries: Vec<DeepBandEntryFp32>,
}

impl EncodedSuperblockFp32 {
    #[inline]
    fn total_words(&self) -> usize {
        let b1: usize = self.tile_buf1_words.iter().map(Vec::len).sum();
        let b2: usize = self.tile_buf2_words.iter().map(Vec::len).sum();
        b1 + b2 + self.deep_entries.len() * 2
    }
}

/// Pack `19`-bit `mant_lo19` values into a tightly packed `Vec<u32>` (`O(1)` random access at `elem_idx * 19`).
#[inline]
fn pack_mant_lo19_plane(mant_lo19_vals: &[u32]) -> Vec<u32> {
    let total_bits = mant_lo19_vals.len() * 19;
    let total_words = ceil_div(total_bits, 32);
    let mut words = vec![0u32; total_words];
    for (elem_idx, &m19) in mant_lo19_vals.iter().enumerate() {
        let bit_pos = elem_idx * 19;
        let word_idx = bit_pos >> 5;
        let bit_in_word = bit_pos & 31;
        let v = m19 & 0x7_FFFF;
        words[word_idx] |= v << bit_in_word;
        if bit_in_word > 13 {
            words[word_idx + 1] |= v >> (32 - bit_in_word);
        }
    }
    words
}

/// Encode one `[16 x (group_k_blocks * 64)]` super-block under a chosen `Fp32SuperblockMode`.
#[allow(clippy::too_many_arguments)]
fn encode_superblock_candidate(
    weights_fp32: &[u32],
    row_start: usize,
    row_limit: usize,
    col_start: usize,
    group_col_limit: usize,
    col_count: usize,
    tiles_in_group: usize,
    is_ragged_tensor: bool,
    mode: Fp32SuperblockMode,
) -> EncodedSuperblockFp32 {
    if mode == Fp32SuperblockMode::SparseOnly {
        let mut deep_entries = Vec::new();
        for r_loc in 0..row_limit {
            let row_base = (row_start + r_loc) * col_count + col_start;
            for c_grp in 0..group_col_limit {
                let raw = weights_fp32[row_base + c_grp];
                if let NormalizedFp32::FiniteNonZero { .. } = normalize_fp32_bits(raw) {
                    deep_entries.push(DeepBandEntryFp32 {
                        row_local: r_loc as u8,
                        col_in_group: c_grp as u16,
                        raw_fp32_u32: raw,
                    });
                } else if raw == 0x8000_0000 {
                    deep_entries.push(DeepBandEntryFp32 {
                        row_local: r_loc as u8,
                        col_in_group: c_grp as u16,
                        raw_fp32_u32: raw,
                    });
                }
            }
        }
        return EncodedSuperblockFp32 {
            mode,
            tile_buf1_words: vec![Vec::new(); tiles_in_group],
            tile_buf2_words: vec![Vec::new(); tiles_in_group],
            deep_entries,
        };
    }

    // Compute per-row Band-0 (and Band-1 for DualDense) anchor exponents.
    let mut anchor0_exp = [i32::MIN; TILE_ROWS];
    let mut anchor0_u16 = [FP32_EMPTY_ROW_ANCHOR_U16; TILE_ROWS];
    let mut anchor1_exp = [i32::MIN; TILE_ROWS];
    let mut anchor1_u16 = [FP32_EMPTY_ROW_ANCHOR_U16; TILE_ROWS];

    for r_loc in 0..row_limit {
        let row_base = (row_start + r_loc) * col_count + col_start;
        let mut max_exp = i32::MIN;
        for c_grp in 0..group_col_limit {
            if let NormalizedFp32::FiniteNonZero { effective_exp, .. } =
                normalize_fp32_bits(weights_fp32[row_base + c_grp])
            {
                if effective_exp > max_exp {
                    max_exp = effective_exp;
                }
            }
        }
        if max_exp != i32::MIN {
            anchor0_exp[r_loc] = max_exp;
            anchor0_u16[r_loc] = encode_fp32_anchor_u16(max_exp);
            if mode == Fp32SuperblockMode::DualDense {
                let b1_exp = max_exp - 7;
                anchor1_exp[r_loc] = b1_exp;
                anchor1_u16[r_loc] = encode_fp32_anchor_u16(b1_exp);
            }
        }
    }

    let mut tile_buf1_words = Vec::with_capacity(tiles_in_group);
    let mut tile_buf2_words = Vec::with_capacity(tiles_in_group);
    let mut deep_entries = Vec::new();

    for local_tile_idx in 0..tiles_in_group {
        let tile_col_off = local_tile_idx * TILE_COLS;
        let col_limit_tile = group_col_limit.saturating_sub(tile_col_off).min(TILE_COLS);
        let is_ragged_tile = is_ragged_tensor && (row_limit < TILE_ROWS || col_limit_tile < TILE_COLS);
        let eff_rows = if is_ragged_tile { row_limit } else { TILE_ROWS };
        let eff_cols = if is_ragged_tile { col_limit_tile } else { TILE_COLS };
        let valid_count = eff_rows * eff_cols;

        let mut b1 = Vec::new();
        // 1. Group anchor header (emitted ONLY on local_tile_idx == 0)
        if local_tile_idx == 0 {
            let anchor_words = if is_ragged_tile { ceil_div(eff_rows, 2) } else { 8 };
            for band_idx in 0..mode.anchor_band_count() {
                let anchors = if band_idx == 0 { &anchor0_u16 } else { &anchor1_u16 };
                for w_idx in 0..anchor_words {
                    let r0 = w_idx * 2;
                    let r1 = r0 + 1;
                    let a0 = if r0 < eff_rows { anchors[r0] } else { FP32_EMPTY_ROW_ANCHOR_U16 };
                    let a1 = if r1 < eff_rows { anchors[r1] } else { FP32_EMPTY_ROW_ANCHOR_U16 };
                    b1.push((a0 as u32) | ((a1 as u32) << 16));
                }
            }
        }

        // 2. Band selector (Mode 1) + draft_bytes (Buffer 1) + mant_lo19 (Buffer 2)
        let band_sel_words_len = if mode.has_band_selector() { ceil_div(valid_count, 32) } else { 0 };
        let mut band_sel_words = vec![0u32; band_sel_words_len];
        let mut draft_words = vec![0u32; ceil_div(valid_count, 4)];
        let mut mant_lo19_vals = vec![0u32; valid_count];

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
                    let (draft_byte, mant_lo19, band_id) = if r_loc < row_limit && c_tile < col_limit_tile {
                        let c_grp = tile_col_off + c_tile;
                        let raw = weights_fp32[(row_start + r_loc) * col_count + col_start + c_grp];
                        match normalize_fp32_bits(raw) {
                            NormalizedFp32::Zero { sign_bit } => (encode_zero_draft_byte(sign_bit), 0u32, 0u8),
                            NormalizedFp32::NonFinite { .. } => (encode_escape_draft_byte(), 0u32, 0u8),
                            NormalizedFp32::FiniteNonZero {
                                sign_bit,
                                effective_exp,
                                normalized_mantissa23,
                            } => {
                                let d0 = anchor0_exp[r_loc] - effective_exp;
                                if (0..=6).contains(&d0) {
                                    let (db, m19) = encode_draft_byte_and_mant_lo19(
                                        sign_bit,
                                        d0 as u32,
                                        normalized_mantissa23,
                                    );
                                    (db, m19, 0u8)
                                } else if mode == Fp32SuperblockMode::DualDense {
                                    let d1 = anchor1_exp[r_loc] - effective_exp;
                                    if (0..=6).contains(&d1) {
                                        let (db, m19) = encode_draft_byte_and_mant_lo19(
                                            sign_bit,
                                            d1 as u32,
                                            normalized_mantissa23,
                                        );
                                        (db, m19, 1u8)
                                    } else {
                                        deep_entries.push(DeepBandEntryFp32 {
                                            row_local: r_loc as u8,
                                            col_in_group: c_grp as u16,
                                            raw_fp32_u32: raw,
                                        });
                                        (encode_escape_draft_byte(), 0u32, 0u8)
                                    }
                                } else {
                                    deep_entries.push(DeepBandEntryFp32 {
                                        row_local: r_loc as u8,
                                        col_in_group: c_grp as u16,
                                        raw_fp32_u32: raw,
                                    });
                                    (encode_escape_draft_byte(), 0u32, 0u8)
                                }
                            }
                        }
                    } else {
                        (encode_zero_draft_byte(0), 0u32, 0u8)
                    };

                    if mode.has_band_selector() && band_id != 0 {
                        band_sel_words[elem_idx >> 5] |= 1u32 << (elem_idx & 31);
                    }
                    draft_words[elem_idx >> 2] |= (draft_byte as u32) << ((elem_idx & 3) << 3);
                    mant_lo19_vals[elem_idx] = mant_lo19;
                    elem_idx += 1;
                }
            }
        }

        b1.extend_from_slice(&band_sel_words);
        b1.extend_from_slice(&draft_words);
        let b2 = pack_mant_lo19_plane(&mant_lo19_vals);
        tile_buf1_words.push(b1);
        tile_buf2_words.push(b2);
    }

    EncodedSuperblockFp32 {
        mode,
        tile_buf1_words,
        tile_buf2_words,
        deep_entries,
    }
}

/// Encode a 2D `FP32` tensor (`row_count x col_count` raw `u32` IEEE-754 patterns) into
/// `FormatId::Fp32SevenOctaveSplitDraft = 12` `EncodedBf16Buffers` (universal next-gen Buffer1/Buffer2 container).
pub fn encode_fp32_seven_octave_split_draft_tensor(
    weights_fp32: &[u32],
    row_count: usize,
    col_count: usize,
) -> Result<EncodedBf16Buffers, String> {
    if weights_fp32.len() != row_count * col_count {
        return Err(format!(
            "FP32 tensor length mismatch: got {}, expected {}x{}={}",
            weights_fp32.len(),
            row_count,
            col_count,
            row_count * col_count
        ));
    }
    let num_m_tiles = ceil_div(row_count, TILE_ROWS);
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let group_k_blocks = if num_blk64 >= FP32_DEFAULT_SUPERBLOCK_K_BLOCKS {
        FP32_DEFAULT_SUPERBLOCK_K_BLOCKS
    } else {
        1
    };
    let num_groups_per_row = ceil_div(num_blk64, group_k_blocks);
    let is_ragged_tensor = (row_count % TILE_ROWS != 0) || (col_count % TILE_COLS != 0);

    // Collect any non-finite (`exp == 0xFF`) exceptions (`0 B` on all finite tensors).
    let mut nonfinite_entries: Vec<(u32, u32, u32)> = Vec::new();
    for r in 0..row_count {
        let base = r * col_count;
        for c in 0..col_count {
            let raw = weights_fp32[base + c];
            if ((raw >> 23) & 0xFF) == 0xFF {
                nonfinite_entries.push((r as u32, c as u32, raw));
            }
        }
    }

    let total_superblocks = num_m_tiles * num_groups_per_row;
    let encoded_sbs: Vec<EncodedSuperblockFp32> = (0..total_superblocks)
        .into_par_iter()
        .map(|sb_idx| {
            let m_tile = sb_idx / num_groups_per_row;
            let grp_idx = sb_idx % num_groups_per_row;
            let row_start = m_tile * TILE_ROWS;
            let row_limit = row_count.saturating_sub(row_start).min(TILE_ROWS);
            let blk_start = grp_idx * group_k_blocks;
            let tiles_in_group = num_blk64.saturating_sub(blk_start).min(group_k_blocks);
            let col_start = blk_start * TILE_COLS;
            let group_col_limit = col_count.saturating_sub(col_start).min(tiles_in_group * TILE_COLS);

            let cand_primary = encode_superblock_candidate(
                weights_fp32,
                row_start,
                row_limit,
                col_start,
                group_col_limit,
                col_count,
                tiles_in_group,
                is_ragged_tensor,
                Fp32SuperblockMode::PrimaryDense,
            );
            let cand_dual = encode_superblock_candidate(
                weights_fp32,
                row_start,
                row_limit,
                col_start,
                group_col_limit,
                col_count,
                tiles_in_group,
                is_ragged_tensor,
                Fp32SuperblockMode::DualDense,
            );
            if cand_dual.total_words() < cand_primary.total_words() {
                cand_dual
            } else {
                cand_primary
            }
        })
        .collect();

    let total_tiles = num_m_tiles * num_blk64;
    let has_non_primary = encoded_sbs
        .iter()
        .any(|sb| sb.mode != Fp32SuperblockMode::PrimaryDense);
    let has_deep_bands = encoded_sbs.iter().any(|sb| !sb.deep_entries.is_empty());
    let has_nonfinite = !nonfinite_entries.is_empty();

    let mut flags = encode_group_k_blocks_flag(group_k_blocks as u32);
    if has_non_primary {
        flags |= BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS;
    }
    if has_deep_bands {
        flags |= BUF1_FLAG_HAS_DEEP_BANDS;
    }
    if has_nonfinite {
        flags |= BUF1_FLAG_HAS_NONFINITE;
    }
    if is_ragged_tensor {
        flags |= BUF1_FLAG_RAGGED_ZERO_PAD;
    }

    // Assemble Buffer 1
    let mut tile_off1 = Vec::with_capacity(total_tiles + 1);
    let mut tiles_data1 = Vec::new();
    let mut tile_off2 = Vec::with_capacity(total_tiles + 1);
    let mut tiles_data2 = Vec::new();
    let mut deep_all: Vec<Vec<DeepBandEntryFp32>> = Vec::with_capacity(total_superblocks);

    for sb in &encoded_sbs {
        for (b1, b2) in sb.tile_buf1_words.iter().zip(sb.tile_buf2_words.iter()) {
            tile_off1.push(tiles_data1.len() as u32);
            tiles_data1.extend_from_slice(b1);
            tile_off2.push(tiles_data2.len() as u32);
            tiles_data2.extend_from_slice(b2);
        }
        deep_all.push(sb.deep_entries.clone());
    }
    tile_off1.push(tiles_data1.len() as u32);
    tile_off2.push(tiles_data2.len() as u32);

    let tile_off1_word_off = 16u32;
    let tiles_data1_word_off = tile_off1_word_off + tile_off1.len() as u32;
    let mut buf1 = vec![0u32; 16];
    buf1.extend_from_slice(&tile_off1);
    buf1.extend_from_slice(&tiles_data1);
    buf1.push(0);
    buf1.push(0); // +2 sentinel words

    let mode_dir_word_off = if has_non_primary {
        let off = buf1.len() as u32;
        let dir_words = ceil_div(total_superblocks, 16);
        let mut dir = vec![0u32; dir_words];
        for (sb_idx, sb) in encoded_sbs.iter().enumerate() {
            dir[sb_idx >> 4] |= (sb.mode as u32) << ((sb_idx & 15) * 2);
        }
        buf1.extend_from_slice(&dir);
        off
    } else {
        ABSENT_WORD_OFF
    };

    let nonfinite_word_off = if has_nonfinite {
        let off = buf1.len() as u32;
        buf1.push(nonfinite_entries.len() as u32);
        for &(r, c, bits) in &nonfinite_entries {
            buf1.push(r);
            buf1.push(c);
            buf1.push(bits);
        }
        off
    } else {
        ABSENT_WORD_OFF
    };
    buf1.push(0); // trailing sentinel

    // Write dedicated 64 B Buffer 1 header (slot-aligned with SubtractiveFourOctaveFp16Buffer1Header:
    // word 9 = nonfinite_table_word_off, word 15 = superblock_mode_dir_word_off).
    buf1[0] = BUFFER1_MAGIC_U32;
    buf1[1] = FormatId::Fp32SevenOctaveSplitDraft.as_u32();
    buf1[2] = flags;
    buf1[3] = row_count as u32;
    buf1[4] = col_count as u32;
    buf1[5] = 1; // num_experts
    buf1[6] = tile_off1_word_off;
    buf1[7] = tiles_data1_word_off;
    buf1[8] = ABSENT_WORD_OFF;
    buf1[9] = nonfinite_word_off;
    buf1[10] = ABSENT_WORD_OFF;
    buf1[11] = ABSENT_WORD_OFF;
    buf1[12] = nonfinite_entries.len() as u32;
    buf1[13] = 0; // zero finite Row-CSR sentinel
    buf1[14] = total_tiles as u32;
    buf1[15] = mode_dir_word_off;

    // Assemble Buffer 2 (6-word header + tile_off2 + tiles_data2 + 2 sentinels + optional deep_bands + 0u)
    let tile_off2_word_off = 6u32;
    let tiles_data2_word_off = tile_off2_word_off + tile_off2.len() as u32;
    let mut buf2 = vec![0u32; 6];
    buf2.extend_from_slice(&tile_off2);
    buf2.extend_from_slice(&tiles_data2);
    buf2.push(0);
    buf2.push(0);

    let (deep_dir_off, deep_entries_off) = if has_deep_bands {
        append_deep_bands_fp32(&mut buf2, &deep_all)
    } else {
        (ABSENT_WORD_OFF, ABSENT_WORD_OFF)
    };
    buf2.push(0);

    buf2[0] = BUFFER2_MAGIC_U32;
    buf2[1] = FormatId::Fp32SevenOctaveSplitDraft.as_u32();
    buf2[2] = tile_off2_word_off;
    buf2[3] = tiles_data2_word_off;
    buf2[4] = deep_dir_off;
    buf2[5] = deep_entries_off;

    let header1 = Buffer1Header::from_words(&buf1)?;
    let deep_count: usize = encoded_sbs.iter().map(|sb| sb.deep_entries.len()).sum();

    Ok(EncodedBf16Buffers {
        buf1_u32: buf1,
        buf2_u32: Some(buf2),
        header1,
        n_csr_entries: deep_count + nonfinite_entries.len(),
    })
}
