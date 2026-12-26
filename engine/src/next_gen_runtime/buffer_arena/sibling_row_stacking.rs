// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Load-time sibling projection row-stacking (`Q/K/V` and `Gate/Up`)
//! (`engine/src/next_gen_runtime/buffer_arena/sibling_row_stacking.rs`).
//!
//! Implements the Lean-proved `wave111_sibling_row_stacking_bijection_exact` host-side
//! buffer merger prior to VRAM upload (`0` extra VRAM, `0` on-disk checkpoint modifications).
//!
//! Used by: `crate::next_gen_runtime::buffer_arena` (re-exported flat) and `checkpoint_loader`.
//! Calls: `crate::next_gen_runtime::abi`.

use crate::next_gen_runtime::abi::{
    Buffer1Header, Buffer2Header, FormatId, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32,
    BUF1_FLAG_BITNEST_1R, BUF1_FLAG_BUF2_HAS_TAIL_CSR, BUF1_FLAG_FITS_STICKY_I32,
    BUF1_FLAG_HAS_DEEP_BANDS, BUF1_FLAG_HAS_FUNNEL_NORMS, BUF1_FLAG_HAS_NONFINITE,
    BUF1_FLAG_HAS_NON_PRIMARY_MODES, BUF1_FLAG_HAS_ROW_CSR, BUF1_FLAG_IS_MOE_3D,
    BUF1_FLAG_RAGGED_ZERO_PAD, WORD_OFFSET_ABSENT,
};

/// Check whether `>= 2` sibling `Buffer1Header`s satisfy the exact Lean-proved row-stacking
/// preconditions (`wave111_sibling_row_stacking_bijection_exact`): identical `format_id`,
/// `orig_k`, `csr_chunk_count`, layout flags, `num_experts == 1`, `orig_m % 16 == 0`, and no
/// `IS_MOE_3D` / `HAS_FUNNEL_NORMS` flags.
pub fn can_row_stack_headers(headers: &[Buffer1Header]) -> bool {
    if headers.len() < 2 {
        return false;
    }
    let h0 = headers[0];
    if h0.format_id == FormatId::Int8Centered7BitSwarTile.as_u32()
        || h0.format_id == FormatId::Nvfp4E2M1Delta4Scales.as_u32()
        || h0.format_id == FormatId::GptqInt4SplitThreeBitCore.as_u32()
        || h0.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32()
    {
        return false;
    }
    if h0.num_experts != 1 || h0.orig_m == 0 || h0.orig_m % 16 != 0 {
        return false;
    }
    if (h0.flags & (BUF1_FLAG_IS_MOE_3D | BUF1_FLAG_HAS_FUNNEL_NORMS)) != 0 {
        return false;
    }
    if (h0.is_subtractive_seven_octave() || h0.is_fp16_subtractive_four_octave())
        && (h0.flags
            & (BUF1_FLAG_HAS_NON_PRIMARY_MODES | BUF1_FLAG_HAS_NONFINITE | BUF1_FLAG_RAGGED_ZERO_PAD))
            != 0
    {
        return false;
    }
    let layout_mask = !(BUF1_FLAG_FITS_STICKY_I32
        | BUF1_FLAG_HAS_ROW_CSR
        | BUF1_FLAG_BUF2_HAS_TAIL_CSR
        | BUF1_FLAG_HAS_DEEP_BANDS);
    let layout0 = h0.flags & layout_mask;
    let mut sum_m: u32 = h0.orig_m;
    let mut sum_tiles: u32 = h0.total_tiles;
    let mut sum_csr: u32 = h0.n_csr_entries;
    for h in &headers[1..] {
        if h.format_id != h0.format_id
            || h.orig_k != h0.orig_k
            || h.num_experts != 1
            || h.csr_chunk_count != h0.csr_chunk_count
            || h.orig_m == 0
            || h.orig_m % 16 != 0
            || (h.flags & layout_mask) != layout0
        {
            return false;
        }
        let Some(nm) = sum_m.checked_add(h.orig_m) else {
            return false;
        };
        let Some(nt) = sum_tiles.checked_add(h.total_tiles) else {
            return false;
        };
        let Some(nc) = sum_csr.checked_add(h.n_csr_entries) else {
            return false;
        };
        sum_m = nm;
        sum_tiles = nt;
        sum_csr = nc;
    }
    true
}

/// Concatenate `>= 2` compatible sibling `(weight_buf1_bytes, Option<weight_buf2_bytes>)`
/// payloads along the output row axis `M` (`M_total = sum(M_i)`), preserving every tile's
/// internal bitstream verbatim and shifting `tile_off_u32` and `Row-CSR` pointers exactly
/// (`wave111_sibling_row_stacking_bijection_exact`, `0` float ops, `0` tile re-encoding).
#[allow(clippy::type_complexity)]
pub fn stack_sibling_weight_buffers(
    siblings: &[(&[u8], Option<&[u8]>)],
) -> Result<(Buffer1Header, Vec<u8>, Option<(Buffer2Header, Vec<u8>)>), String> {
    if siblings.len() < 2 {
        return Err("stack_sibling_weight_buffers requires at least 2 siblings".to_string());
    }
    let mut hdr1s: Vec<Buffer1Header> = Vec::with_capacity(siblings.len());
    let mut b1_words_list: Vec<Vec<u32>> = Vec::with_capacity(siblings.len());
    let mut b2_list: Vec<Option<(Buffer2Header, Vec<u32>)>> = Vec::with_capacity(siblings.len());

    for (idx, &(b1_bytes, b2_opt)) in siblings.iter().enumerate() {
        if b1_bytes.len() % 4 != 0 {
            return Err(format!("sibling {idx} weight_buf1 length not 4-byte aligned"));
        }
        let h1 = Buffer1Header::parse_bytes(b1_bytes)?;
        let words1: Vec<u32> = b1_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        hdr1s.push(h1);
        b1_words_list.push(words1);

        if let Some(b2_bytes) = b2_opt {
            if b2_bytes.len() % 4 != 0 {
                return Err(format!("sibling {idx} weight_buf2 length not 4-byte aligned"));
            }
            let h2 = Buffer2Header::parse_bytes(b2_bytes)?;
            let words2: Vec<u32> = b2_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            b2_list.push(Some((h2, words2)));
        } else {
            b2_list.push(None);
        }
    }

    if !can_row_stack_headers(&hdr1s) {
        return Err("siblings failed can_row_stack_headers preconditions".to_string());
    }
    let has_b2 = b2_list[0].is_some();
    if !b2_list.iter().all(|b| b.is_some() == has_b2) {
        return Err("inconsistent weight_buf2 presence across siblings".to_string());
    }

    let h0 = hdr1s[0];
    let total_m: u32 = hdr1s.iter().map(|h| h.orig_m).sum();
    let total_tiles: u32 = hdr1s.iter().map(|h| h.total_tiles).sum();
    let total_csr_entries: u32 = hdr1s.iter().map(|h| h.n_csr_entries).sum();
    let fits_sticky_i32 = hdr1s
        .iter()
        .all(|h| (h.flags & BUF1_FLAG_FITS_STICKY_I32) != 0);

    // 1. Merge `tile_off1` and `tiles_data1` verbatim with cumulative word offset `data1_base`.
    let mut stacked_tile_off1: Vec<u32> = Vec::with_capacity(total_tiles as usize + 1);
    let mut stacked_tiles_data1: Vec<u32> = Vec::new();
    let mut data1_base: u32 = 0;

    for (idx, (h1, w1)) in hdr1s.iter().zip(b1_words_list.iter()).enumerate() {
        let to_base = h1.tile_off_word_off as usize;
        let td_base = h1.tiles_data_word_off as usize;
        let n_tiles = h1.total_tiles as usize;
        let orig_to = &w1[to_base..to_base + n_tiles + 1];
        let data_words_len = orig_to[n_tiles] as usize;
        if td_base + data_words_len > w1.len() {
            return Err(format!("sibling {idx} tiles_data1 exceeds buffer bounds"));
        }
        for &off in &orig_to[..n_tiles] {
            let shifted = off
                .checked_add(data1_base)
                .ok_or_else(|| "stacked tile_off1 u32 overflow".to_string())?;
            stacked_tile_off1.push(shifted);
        }
        stacked_tiles_data1.extend_from_slice(&w1[td_base..td_base + data_words_len]);
        data1_base = data1_base
            .checked_add(data_words_len as u32)
            .ok_or_else(|| "stacked tiles_data1 word count overflow".to_string())?;
    }
    stacked_tile_off1.push(data1_base);

    // 2. Merge `Row-CSR` (`csr_rowptr_u32` + `csr_entries_u32`) when any sibling has CSR entries.
    let mut stacked_csr_rowptr: Vec<u32> = Vec::new();
    let mut stacked_csr_entries: Vec<u32> = Vec::new();
    if total_csr_entries > 0 {
        let chunks = h0.csr_chunk_count as usize;
        stacked_csr_rowptr.reserve((total_m as usize) * chunks + 1);
        stacked_csr_entries.reserve(total_csr_entries as usize);
        let mut csr_base: u32 = 0;
        for (idx, (h1, w1)) in hdr1s.iter().zip(b1_words_list.iter()).enumerate() {
            let rp_count = (h1.orig_m as usize) * chunks;
            if h1.n_csr_entries > 0 {
                let rp_base = h1.csr_rowptr_word_off as usize;
                let ent_base = h1.csr_entries_word_off as usize;
                let n_ent = h1.n_csr_entries as usize;
                if rp_base + rp_count + 1 > w1.len() || ent_base + n_ent > w1.len() {
                    return Err(format!("sibling {idx} Row-CSR exceeds buffer bounds"));
                }
                for &rp in &w1[rp_base..rp_base + rp_count] {
                    let shifted = rp
                        .checked_add(csr_base)
                        .ok_or_else(|| "stacked csr_rowptr u32 overflow".to_string())?;
                    stacked_csr_rowptr.push(shifted);
                }
                stacked_csr_entries.extend_from_slice(&w1[ent_base..ent_base + n_ent]);
                csr_base = csr_base
                    .checked_add(h1.n_csr_entries)
                    .ok_or_else(|| "stacked csr_entries count overflow".to_string())?;
            } else {
                stacked_csr_rowptr.resize(stacked_csr_rowptr.len() + rp_count, csr_base);
            }
        }
        stacked_csr_rowptr.push(csr_base);
    }

    let hdr1_words = core::mem::size_of::<Buffer1Header>() / 4;
    let tile_off_word_off = hdr1_words as u32;
    let tiles_data_word_off = tile_off_word_off + stacked_tile_off1.len() as u32;
    let mut cursor_words = tiles_data_word_off + stacked_tiles_data1.len() as u32;
    let (csr_rowptr_word_off, csr_entries_word_off) = if total_csr_entries > 0 {
        let rp_off = cursor_words;
        cursor_words += stacked_csr_rowptr.len() as u32;
        let ent_off = cursor_words;
        cursor_words += stacked_csr_entries.len() as u32;
        (rp_off, ent_off)
    } else {
        (WORD_OFFSET_ABSENT, WORD_OFFSET_ABSENT)
    };

    let is_subtractive_seven_octave =
        h0.is_subtractive_seven_octave() || h0.is_fp16_subtractive_four_octave();
    let any_buf2_tail_csr = !is_subtractive_seven_octave
        && has_b2
        && b2_list
            .iter()
            .any(|opt| opt.as_ref().is_some_and(|(header2, _)| header2.has_tail_csr()));
    let any_deep_bands = is_subtractive_seven_octave
        && has_b2
        && b2_list
            .iter()
            .any(|opt| opt.as_ref().is_some_and(|(header2, _)| header2.has_deep_bands()));
    let mut flags = h0.flags
        & !(BUF1_FLAG_FITS_STICKY_I32
            | BUF1_FLAG_HAS_ROW_CSR
            | BUF1_FLAG_BUF2_HAS_TAIL_CSR
            | BUF1_FLAG_HAS_DEEP_BANDS);
    if fits_sticky_i32 {
        flags |= BUF1_FLAG_FITS_STICKY_I32;
    }
    if total_csr_entries > 0 {
        flags |= BUF1_FLAG_HAS_ROW_CSR;
    }
    if any_buf2_tail_csr {
        flags |= BUF1_FLAG_BUF2_HAS_TAIL_CSR;
    }
    if any_deep_bands {
        flags |= BUF1_FLAG_HAS_DEEP_BANDS;
    }

    let stacked_hdr1 = Buffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: h0.format_id,
        flags,
        orig_m: total_m,
        orig_k: h0.orig_k,
        num_experts: 1,
        tile_off_word_off,
        tiles_data_word_off,
        csr_rowptr_word_off,
        csr_entries_word_off,
        expert_desc_word_off: WORD_OFFSET_ABSENT,
        funnel_norms_word_off: WORD_OFFSET_ABSENT,
        csr_chunk_count: h0.csr_chunk_count,
        n_csr_entries: total_csr_entries,
        total_tiles,
        reserved_zero: 0,
    };

    let mut buf1_bytes = Vec::with_capacity((cursor_words as usize + 2) * 4);
    buf1_bytes.extend_from_slice(bytemuck::bytes_of(&stacked_hdr1));
    buf1_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tile_off1));
    buf1_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tiles_data1));
    buf1_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_csr_rowptr));
    buf1_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_csr_entries));
    buf1_bytes.extend_from_slice(&0u32.to_le_bytes()); // buffer-end sentinel word 0
    buf1_bytes.extend_from_slice(&0u32.to_le_bytes()); // buffer-end sentinel word 1 (+8 B guard)
    stacked_hdr1.validate(buf1_bytes.len() / 4)?;

    // 3. Merge optional `weight_buf2_u32` (Mode-A split Plane-B) verbatim.
    let stacked_b2 = if has_b2 {
        let mut stacked_tile_off2: Vec<u32> = Vec::with_capacity(total_tiles as usize + 1);
        let mut stacked_tiles_data2: Vec<u32> = Vec::new();
        let mut data2_base: u32 = 0;
        for (idx, (h1, b2_opt)) in hdr1s.iter().zip(b2_list.iter()).enumerate() {
            let (h2, w2) = b2_opt.as_ref().unwrap();
            let to_base = h2.tile_off_word_off as usize;
            let td_base = h2.tiles_data_word_off as usize;
            let n_tiles = h1.total_tiles as usize;
            if to_base + n_tiles + 1 > w2.len() {
                return Err(format!("sibling {idx} tile_off2 exceeds buffer bounds"));
            }
            let orig_to = &w2[to_base..to_base + n_tiles + 1];
            let data_words_len = orig_to[n_tiles] as usize;
            if td_base + data_words_len > w2.len() {
                return Err(format!("sibling {idx} tiles_data2 exceeds buffer bounds"));
            }
            for &off in &orig_to[..n_tiles] {
                let shifted = off
                    .checked_add(data2_base)
                    .ok_or_else(|| "stacked tile_off2 u32 overflow".to_string())?;
                stacked_tile_off2.push(shifted);
            }
            stacked_tiles_data2.extend_from_slice(&w2[td_base..td_base + data_words_len]);
            data2_base = data2_base
                .checked_add(data_words_len as u32)
                .ok_or_else(|| "stacked tiles_data2 word count overflow".to_string())?;
        }
        stacked_tile_off2.push(data2_base);

        // Merge optional `Buffer 2` `Tail-CSR`:
        // - `BitNest-1R` (`BUF1_FLAG_BITNEST_1R`): `16b` tile-local `Tail-CSR` where `word[4]` is
        //   `tail16_row_ptr_word_off` (`M + 1` u16-entry indices), `word[5]` is overloaded as
        //   `tail16_blk_cnt_word_off` (`M * ceil(num_blk64 / 8)` u32s), followed immediately by
        //   packed `tail16_entries_u16` (`2 x u16` per `u32`).
        // - Legacy Mode-A (`e84e768`): chunked `32b` `Tail-CSR` (`M * csr_chunk_count + 1` rowptr + u32 entries).
        let is_bitnest_1r = (h0.flags & BUF1_FLAG_BITNEST_1R) != 0;
        let any_tail_csr = !is_subtractive_seven_octave
            && b2_list
                .iter()
                .any(|opt| opt.as_ref().is_some_and(|(header2, _)| header2.has_tail_csr()));
        let mut stacked_tail_csr_rowptr: Vec<u32> = Vec::new();
        let mut stacked_tail16_blk_cnt: Vec<u32> = Vec::new();
        let mut stacked_tail_csr_entries: Vec<u32> = Vec::new();
        let mut tail_csr_base: u32 = 0;
        if any_deep_bands {
            // Merge `SubtractiveSevenOctave` per-row-tile deep-band directories (`2 u32` per row tile:
            // `[first_group_word_off, total_groups]`) and concatenated group payloads.
            // Preserve the +2 `0u` sentinel words between `tiles_data2` and `deep_bands_dir`.
            stacked_tiles_data2.push(0u32);
            stacked_tiles_data2.push(0u32);
            let total_row_tiles = (total_m as usize).div_ceil(16);
            let hdr2_words_preview = (core::mem::size_of::<Buffer2Header>() / 4) as u32;
            let b2_dir_word_off = hdr2_words_preview
                + stacked_tile_off2.len() as u32
                + stacked_tiles_data2.len() as u32;
            let b2_groups_word_off = b2_dir_word_off + (total_row_tiles as u32) * 2;
            stacked_tail_csr_rowptr.reserve(total_row_tiles * 2);
            let mut groups_rel_cursor: u32 = 0;
            for (idx, (header1, buf2_opt)) in hdr1s.iter().zip(b2_list.iter()).enumerate() {
                let (header2, words2) = buf2_opt.as_ref().unwrap();
                let sibling_row_tiles = (header1.orig_m as usize).div_ceil(16);
                if header2.has_deep_bands() {
                    let dir_base = header2.deep_bands_dir_word_off() as usize;
                    let groups_base = header2.deep_bands_groups_word_off() as usize;
                    let groups_end = words2.len().saturating_sub(1);
                    if dir_base + sibling_row_tiles * 2 > words2.len() || groups_base > groups_end {
                        return Err(format!(
                            "sibling {idx} SubtractiveSevenOctave deep-band offsets exceed buffer bounds"
                        ));
                    }
                    for row_tile in 0..sibling_row_tiles {
                        let orig_first_off = words2[dir_base + row_tile * 2];
                        let total_groups = words2[dir_base + row_tile * 2 + 1];
                        if total_groups == 0 {
                            stacked_tail_csr_rowptr.push(0u32);
                            stacked_tail_csr_rowptr.push(0u32);
                        } else {
                            let rel_off = orig_first_off
                                .checked_sub(groups_base as u32)
                                .ok_or_else(|| {
                                    format!(
                                        "sibling {idx} deep-band first_group_word_off ({orig_first_off}) < groups_base ({groups_base})"
                                    )
                                })?;
                            let shifted_abs = b2_groups_word_off
                                .checked_add(groups_rel_cursor)
                                .and_then(|v| v.checked_add(rel_off))
                                .ok_or_else(|| "stacked deep-band group word offset overflow".to_string())?;
                            stacked_tail_csr_rowptr.push(shifted_abs);
                            stacked_tail_csr_rowptr.push(total_groups);
                        }
                    }
                    let sibling_groups_words = &words2[groups_base..groups_end];
                    stacked_tail_csr_entries.extend_from_slice(sibling_groups_words);
                    groups_rel_cursor = groups_rel_cursor
                        .checked_add(sibling_groups_words.len() as u32)
                        .ok_or_else(|| "stacked deep-band groups length overflow".to_string())?;
                } else {
                    for _ in 0..sibling_row_tiles {
                        stacked_tail_csr_rowptr.push(0u32);
                        stacked_tail_csr_rowptr.push(0u32);
                    }
                }
            }
            tail_csr_base = groups_rel_cursor.max(1);
        } else if any_tail_csr && is_bitnest_1r {
            let num_blk64 = h0.orig_k.div_ceil(64).max(1) as usize;
            let blk_cnt_words_per_row = num_blk64.div_ceil(8);
            stacked_tail_csr_rowptr.reserve(total_m as usize + 1);
            stacked_tail16_blk_cnt.reserve((total_m as usize) * blk_cnt_words_per_row);
            let mut stacked_tail16_u16: Vec<u16> = Vec::new();
            for (idx, (header1, buf2_opt)) in hdr1s.iter().zip(b2_list.iter()).enumerate() {
                let (header2, words2) = buf2_opt.as_ref().unwrap();
                let sibling_rows = header1.orig_m as usize;
                let sibling_blk_cnt_words = sibling_rows * blk_cnt_words_per_row;
                if header2.has_tail_csr() {
                    let rowptr_base = header2.tail_csr_rowptr_word_off as usize;
                    let blk_cnt_base = header2.tail_csr_entries_word_off as usize;
                    let entries_base = blk_cnt_base + sibling_blk_cnt_words;
                    if rowptr_base + sibling_rows + 1 > words2.len()
                        || entries_base > words2.len()
                    {
                        return Err(format!(
                            "sibling {idx} BitNest-1R Tail-CSR rowptr/blk_cnt exceeds buffer bounds"
                        ));
                    }
                    let sibling_u16_count = words2[rowptr_base + sibling_rows] as usize;
                    let sibling_entry_words = sibling_u16_count.div_ceil(2);
                    if entries_base + sibling_entry_words > words2.len() {
                        return Err(format!(
                            "sibling {idx} BitNest-1R Tail-CSR entries exceed buffer bounds"
                        ));
                    }
                    for &rowptr_val in &words2[rowptr_base..rowptr_base + sibling_rows] {
                        let shifted = rowptr_val
                            .checked_add(tail_csr_base)
                            .ok_or_else(|| "stacked tail16_row_ptr u32 overflow".to_string())?;
                        stacked_tail_csr_rowptr.push(shifted);
                    }
                    stacked_tail16_blk_cnt
                        .extend_from_slice(&words2[blk_cnt_base..blk_cnt_base + sibling_blk_cnt_words]);
                    for entry_idx in 0..sibling_u16_count {
                        let packed_word = words2[entries_base + (entry_idx >> 1)];
                        let entry_u16 = ((packed_word >> ((entry_idx & 1) * 16)) & 0xFFFF) as u16;
                        stacked_tail16_u16.push(entry_u16);
                    }
                    tail_csr_base = tail_csr_base
                        .checked_add(sibling_u16_count as u32)
                        .ok_or_else(|| "stacked tail16_entries u16 count overflow".to_string())?;
                } else {
                    stacked_tail_csr_rowptr
                        .resize(stacked_tail_csr_rowptr.len() + sibling_rows, tail_csr_base);
                    stacked_tail16_blk_cnt
                        .resize(stacked_tail16_blk_cnt.len() + sibling_blk_cnt_words, 0u32);
                }
            }
            stacked_tail_csr_rowptr.push(tail_csr_base);
            let packed_words = stacked_tail16_u16.len().div_ceil(2);
            stacked_tail_csr_entries.reserve(packed_words);
            for pair in stacked_tail16_u16.chunks(2) {
                let lo = pair[0] as u32;
                let hi = if pair.len() > 1 { pair[1] as u32 } else { 0u32 };
                stacked_tail_csr_entries.push(lo | (hi << 16));
            }
        } else if any_tail_csr {
            let chunk_count = h0.csr_chunk_count as usize;
            stacked_tail_csr_rowptr.reserve((total_m as usize) * chunk_count + 1);
            for (idx, (header1, buf2_opt)) in hdr1s.iter().zip(b2_list.iter()).enumerate() {
                let (header2, words2) = buf2_opt.as_ref().unwrap();
                let rowptr_count = (header1.orig_m as usize) * chunk_count;
                if header2.has_tail_csr() {
                    let rowptr_base = header2.tail_csr_rowptr_word_off as usize;
                    let entries_base = header2.tail_csr_entries_word_off as usize;
                    if rowptr_base + rowptr_count + 1 > words2.len() {
                        return Err(format!("sibling {idx} Tail-CSR rowptr exceeds buffer bounds"));
                    }
                    let sibling_tail_entries = words2[rowptr_base + rowptr_count] as usize;
                    if entries_base + sibling_tail_entries > words2.len() {
                        return Err(format!("sibling {idx} Tail-CSR entries exceed buffer bounds"));
                    }
                    for &rowptr_val in &words2[rowptr_base..rowptr_base + rowptr_count] {
                        let shifted = rowptr_val
                            .checked_add(tail_csr_base)
                            .ok_or_else(|| "stacked tail_csr_rowptr u32 overflow".to_string())?;
                        stacked_tail_csr_rowptr.push(shifted);
                    }
                    stacked_tail_csr_entries
                        .extend_from_slice(&words2[entries_base..entries_base + sibling_tail_entries]);
                    tail_csr_base = tail_csr_base
                        .checked_add(sibling_tail_entries as u32)
                        .ok_or_else(|| "stacked tail_csr_entries count overflow".to_string())?;
                } else {
                    stacked_tail_csr_rowptr
                        .resize(stacked_tail_csr_rowptr.len() + rowptr_count, tail_csr_base);
                }
            }
            stacked_tail_csr_rowptr.push(tail_csr_base);
        }

        let hdr2_words = core::mem::size_of::<Buffer2Header>() / 4;
        let b2_to_off = hdr2_words as u32;
        let b2_td_off = b2_to_off + stacked_tile_off2.len() as u32;
        let mut buf2_cursor_words = b2_td_off + stacked_tiles_data2.len() as u32;
        let (tail_csr_rowptr_word_off, tail_csr_entries_word_off) = if tail_csr_base > 0 {
            let rowptr_off = buf2_cursor_words;
            buf2_cursor_words += stacked_tail_csr_rowptr.len() as u32;
            let second_off = buf2_cursor_words;
            buf2_cursor_words += stacked_tail16_blk_cnt.len() as u32;
            buf2_cursor_words += stacked_tail_csr_entries.len() as u32;
            (rowptr_off, second_off)
        } else {
            stacked_tail_csr_rowptr.clear();
            stacked_tail16_blk_cnt.clear();
            stacked_tail_csr_entries.clear();
            (WORD_OFFSET_ABSENT, WORD_OFFSET_ABSENT)
        };
        let stacked_hdr2 = Buffer2Header {
            magic_u32: BUFFER2_MAGIC_U32,
            format_id: h0.format_id,
            tile_off_word_off: b2_to_off,
            tiles_data_word_off: b2_td_off,
            tail_csr_rowptr_word_off,
            tail_csr_entries_word_off,
        };
        let mut buf2_bytes = Vec::with_capacity((buf2_cursor_words as usize + 2) * 4);
        buf2_bytes.extend_from_slice(bytemuck::bytes_of(&stacked_hdr2));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tile_off2));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tiles_data2));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tail_csr_rowptr));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tail16_blk_cnt));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tail_csr_entries));
        buf2_bytes.extend_from_slice(&0u32.to_le_bytes()); // buffer-end sentinel word 0
        buf2_bytes.extend_from_slice(&0u32.to_le_bytes()); // buffer-end sentinel word 1 (+8 B guard)
        let parsed_h2 = Buffer2Header::parse_bytes(&buf2_bytes)?;
        Some((parsed_h2, buf2_bytes))
    } else {
        None
    };

    Ok((stacked_hdr1, buf1_bytes, stacked_b2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_runtime::abi::{BUF1_FLAG_BUF2_HAS_TAIL_CSR, BUF1_FLAG_USE_SWAR_4LANE};

    #[test]
    fn test_stack_sibling_weight_buffers_merges_buf2_tail_csr() {
        let make_sibling = |tail_entries_row0: &[u32]| -> (Vec<u8>, Vec<u8>) {
            let hdr1_words = (core::mem::size_of::<Buffer1Header>() / 4) as u32;
            let header1 = Buffer1Header {
                magic_u32: BUFFER1_MAGIC_U32,
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft as u32,
                flags: BUF1_FLAG_USE_SWAR_4LANE | BUF1_FLAG_BUF2_HAS_TAIL_CSR,
                orig_m: 16,
                orig_k: 64,
                num_experts: 1,
                tile_off_word_off: hdr1_words,
                tiles_data_word_off: hdr1_words + 2,
                csr_rowptr_word_off: WORD_OFFSET_ABSENT,
                csr_entries_word_off: WORD_OFFSET_ABSENT,
                expert_desc_word_off: WORD_OFFSET_ABSENT,
                funnel_norms_word_off: WORD_OFFSET_ABSENT,
                csr_chunk_count: 1,
                n_csr_entries: 0,
                total_tiles: 1,
                reserved_zero: 0,
            };
            let mut buf1_bytes = Vec::new();
            buf1_bytes.extend_from_slice(bytemuck::bytes_of(&header1));
            buf1_bytes.extend_from_slice(bytemuck::cast_slice(&[0u32, 1u32, 0xCAFE_BABEu32, 0u32]));

            let hdr2_words = (core::mem::size_of::<Buffer2Header>() / 4) as u32;
            let tile_off2 = [0u32, 1u32];
            let tiles_data2 = [0x1234_5678u32];
            let b2_to_off = hdr2_words;
            let b2_td_off = b2_to_off + tile_off2.len() as u32;
            let mut tail_rowptr = vec![0u32; 17];
            for slot in &mut tail_rowptr[1..] {
                *slot = tail_entries_row0.len() as u32;
            }
            let (tail_rp_off, tail_ent_off) = if tail_entries_row0.is_empty() {
                (WORD_OFFSET_ABSENT, WORD_OFFSET_ABSENT)
            } else {
                let rowptr_off = b2_td_off + tiles_data2.len() as u32;
                let entries_off = rowptr_off + tail_rowptr.len() as u32;
                (rowptr_off, entries_off)
            };
            let header2 = Buffer2Header {
                magic_u32: BUFFER2_MAGIC_U32,
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft as u32,
                tile_off_word_off: b2_to_off,
                tiles_data_word_off: b2_td_off,
                tail_csr_rowptr_word_off: tail_rp_off,
                tail_csr_entries_word_off: tail_ent_off,
            };
            let mut buf2_bytes = Vec::new();
            buf2_bytes.extend_from_slice(bytemuck::bytes_of(&header2));
            buf2_bytes.extend_from_slice(bytemuck::cast_slice(&tile_off2));
            buf2_bytes.extend_from_slice(bytemuck::cast_slice(&tiles_data2));
            if !tail_entries_row0.is_empty() {
                buf2_bytes.extend_from_slice(bytemuck::cast_slice(&tail_rowptr));
                buf2_bytes.extend_from_slice(bytemuck::cast_slice(tail_entries_row0));
            }
            buf2_bytes.extend_from_slice(&0u32.to_le_bytes());
            (buf1_bytes, buf2_bytes)
        };

        let (sib0_b1, sib0_b2) = make_sibling(&[0x0001_3F80u32, 0x0002_BF80u32]);
        let (sib1_b1, sib1_b2) = make_sibling(&[0x0005_4000u32]);
        let (stacked_h1, _stacked_b1, stacked_b2_opt) = stack_sibling_weight_buffers(&[
            (sib0_b1.as_slice(), Some(sib0_b2.as_slice())),
            (sib1_b1.as_slice(), Some(sib1_b2.as_slice())),
        ])
        .expect("stack siblings with Buffer 2 Tail-CSR");
        assert_eq!(stacked_h1.orig_m, 32);
        assert_ne!(stacked_h1.flags & BUF1_FLAG_BUF2_HAS_TAIL_CSR, 0);
        let (stacked_h2, stacked_b2_bytes) = stacked_b2_opt.expect("stacked buf2 present");
        assert_eq!(stacked_h2.tile_off_word_off, 6);
        assert!(stacked_h2.has_tail_csr());
        let words2: &[u32] = bytemuck::cast_slice(&stacked_b2_bytes);
        let rowptr_start = stacked_h2.tail_csr_rowptr_word_off as usize;
        let entries_start = stacked_h2.tail_csr_entries_word_off as usize;
        assert_eq!(words2[rowptr_start], 0);
        assert_eq!(words2[rowptr_start + 1], 2);
        assert_eq!(words2[rowptr_start + 16], 2);
        assert_eq!(words2[rowptr_start + 17], 3);
        assert_eq!(words2[rowptr_start + 32], 3);
        assert_eq!(
            &words2[entries_start..entries_start + 3],
            &[0x0001_3F80u32, 0x0002_BF80u32, 0x0005_4000u32]
        );
    }
}
