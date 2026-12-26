// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Described `BF16` / `FP16` / `FP32` tensor container validation and exact lossless decoding
//! (`verify_lossless::bf16_decoder`).
//!
//! Validates Buffer 1 and Buffer 2 trailing sentinels, expert descriptor tables, ExactFunnel norm
//! tables, overflow-safe subtractive seven/four-octave container offsets, `BitNest-1R` / `tail_csr`
//! bounds, column shifts, and inverse row/column/fiber permutations before returning exact `u16`
//! payloads (or 2x `u16` halves for `FP32`).
//!
//! Used by: `verify_lossless`, `verify_lossless::indexed_shard_verify`,
//! `verify_lossless::loaded_shard_verify`, and `next_gen_codec::inspect_and_dequantize`.
//! Calls: `anchor_and_pack::decode_bf16_tensor`, `seven_octave_split_draft_fp32`,
//! `binary_format`, `channel_copermute`.

use crate::next_gen_codec::anchor_and_pack::decode_bf16_tensor;
use crate::next_gen_codec::binary_format::{
    ceil_div, decode_group_k_blocks_flag, le_bytes_to_u16_vec, le_bytes_to_u32_vec,
    unpack_column_shift_i8, Buffer1Header, Buffer2Header, FormatId,
    SubtractiveFourOctaveFp16Buffer1Header, SubtractiveFourOctaveFp16Buffer2Header,
    SubtractiveSevenOctaveBuffer1Header, SubtractiveSevenOctaveBuffer2Header, TensorDescriptor,
    ABSENT_WORD_OFF, BUF1_FLAG_BITNEST_1R, BUF1_FLAG_HAS_COLUMN_SHIFT, BUF1_FLAG_HAS_DEEP_BANDS,
    BUF1_FLAG_HAS_FUNNEL_NORMS, BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, BUF1_FLAG_HAS_NONFINITE,
    BUF1_FLAG_IS_MOE_3D, TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::channel_copermute::{permute_cols_bf16, permute_rows_bf16};
use crate::next_gen_codec::safetensors_io::LoadedSafetensors;

/// Decode one described `BF16` / `FP16` / `FP32` tensor while checking every container sentinel,
/// table bound, column shift, and optional `verify_inv_perm_u16` / `lm_head_fiber_perm_u32`
/// inverse permutation (`D-16`).
///
/// Used by: `indexed_shard_verify`, `loaded_shard_verify`, and `inspect_and_dequantize`.
/// Calls: `validate_buffer1_sentinels_and_tables`, `validate_subtractive_seven_octave_buffers`,
/// `validate_chained_popcount_buffer2`, `unpack_described_column_shifts`, `decode_bf16_tensor`,
/// `apply_inverse_permutations`.
pub(crate) fn decode_described_bf16(
    quant: &LoadedSafetensors,
    base_name: &str,
    desc: &TensorDescriptor,
    mismatches: &mut Vec<String>,
) -> Result<Vec<u16>, String> {
    let b1_key = format!("{base_name}.weight_buf1_u32");
    let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b1_key)?)?;
    let hdr1 = Buffer1Header::from_words(&b1_u32)?;

    validate_buffer1_sentinels_and_tables(base_name, &hdr1, &b1_u32, mismatches);

    let is_subtractive_seven_octave =
        hdr1.format_id == FormatId::Bf16SubtractiveSevenOctave.as_u32();
    let is_subtractive_four_octave_fp16 =
        hdr1.format_id == FormatId::Fp16SubtractiveFourOctave.as_u32();
    let is_seven_octave_split_draft_fp32 =
        hdr1.format_id == FormatId::Fp32SevenOctaveSplitDraft.as_u32();

    if is_seven_octave_split_draft_fp32 {
        let b2_key = format!("{base_name}.weight_buf2_u32");
        let b2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b2_key)?)?;
        let (_m, _k, decoded_u32) =
            crate::next_gen_codec::seven_octave_split_draft_fp32::decode_fp32_seven_octave_split_draft_tensor(
                &b1_u32, &b2_u32,
            )?;
        let mut as_u16 = Vec::with_capacity(decoded_u32.len() * 2);
        for word in decoded_u32 {
            as_u16.push((word & 0xFFFF) as u16);
            as_u16.push((word >> 16) as u16);
        }
        return Ok(as_u16);
    }

    let has_split_buf2 = hdr1.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft.as_u32();
    let b2_u32 = if is_subtractive_seven_octave || is_subtractive_four_octave_fp16 {
        let b2_key = format!("{base_name}.weight_buf2_u32");
        let words = le_bytes_to_u32_vec(quant.tensor_bytes(&b2_key)?)?;
        validate_subtractive_seven_octave_buffers(
            base_name,
            &b1_u32,
            &words,
            is_subtractive_four_octave_fp16,
        )?;
        Some(words)
    } else if has_split_buf2 {
        let b2_key = format!("{base_name}.weight_buf2_u32");
        let words = le_bytes_to_u32_vec(quant.tensor_bytes(&b2_key)?)?;
        validate_chained_popcount_buffer2(base_name, &hdr1, &words, mismatches)?;
        Some(words)
    } else {
        None
    };

    let num_experts = hdr1.num_experts as usize;
    let rows = hdr1.orig_m as usize;
    let cols = hdr1.orig_k as usize;
    let shifts_i8 = unpack_described_column_shifts(quant, base_name, desc, &hdr1, num_experts, cols)?;

    let decoded = decode_bf16_tensor(&b1_u32, b2_u32.as_deref(), &shifts_i8)?;
    apply_inverse_permutations(quant, base_name, desc, num_experts, rows, cols, decoded, mismatches)
}

/// Verify trailing `0u32` sentinels plus `expert_desc` and `funnel_norms_u32` table bounds on
/// Buffer 1.
///
/// Used by: `decode_described_bf16`.
/// Calls: None.
fn validate_buffer1_sentinels_and_tables(
    base_name: &str,
    hdr1: &Buffer1Header,
    b1_u32: &[u32],
    mismatches: &mut Vec<String>,
) {
    let tile_off_base = hdr1.tile_off_word_off as usize;
    let tiles_data_base = hdr1.tiles_data_word_off as usize;
    let total_tiles = hdr1.total_tiles as usize;
    if let Some(off_last) = tile_off_base.checked_add(total_tiles) {
        if off_last < b1_u32.len() {
            let tiles_data_words = b1_u32[off_last] as usize;
            let sentinel_idx = tiles_data_base.checked_add(tiles_data_words);
            if sentinel_idx.is_none_or(|idx| idx >= b1_u32.len() || b1_u32[idx] != 0u32) {
                mismatches.push(format!(
                    "Buffer1 '{}' missing 0u sentinel after tiles_data (idx={:?})",
                    base_name, sentinel_idx
                ));
            }
        }
    }
    if b1_u32.last().copied() != Some(0u32) {
        mismatches.push(format!(
            "Buffer1 '{}' missing trailing 0u sentinel word",
            base_name
        ));
    }

    if (hdr1.flags & BUF1_FLAG_IS_MOE_3D) != 0 {
        let ed_off = hdr1.expert_desc_word_off as usize;
        let need_words = (hdr1.num_experts as usize).saturating_mul(2);
        if hdr1.expert_desc_word_off == u32::MAX
            || ed_off.checked_add(need_words).is_none_or(|end| end > b1_u32.len())
        {
            mismatches.push(format!(
                "Buffer1 '{}' invalid expert_desc_word_off={} for num_experts={}",
                base_name, hdr1.expert_desc_word_off, hdr1.num_experts
            ));
        }
    }

    if (hdr1.flags & BUF1_FLAG_HAS_FUNNEL_NORMS) != 0 {
        let fn_off = hdr1.funnel_norms_word_off as usize;
        let need_words = (hdr1.orig_m as usize).saturating_mul(5);
        if hdr1.funnel_norms_word_off == u32::MAX
            || fn_off.checked_add(need_words).is_none_or(|end| end > b1_u32.len())
        {
            mismatches.push(format!(
                "Buffer1 '{}' invalid funnel_norms_word_off={} for M={}",
                base_name, hdr1.funnel_norms_word_off, hdr1.orig_m
            ));
        }
    }
}

/// Overflow-safe container bounds and non-overlap validation for `FormatId::Bf16SubtractiveSevenOctave`
/// and `FormatId::Fp16SubtractiveFourOctave`.
///
/// Used by: `decode_described_bf16`.
/// Calls: `SubtractiveFourOctaveFp16Buffer1Header::from_words`,
/// `SubtractiveSevenOctaveBuffer1Header::from_words`,
/// `SubtractiveFourOctaveFp16Buffer2Header::from_words`,
/// `SubtractiveSevenOctaveBuffer2Header::from_words`.
fn validate_subtractive_seven_octave_buffers(
    base_name: &str,
    b1_words: &[u32],
    b2_words: &[u32],
    is_fp16_four_octave: bool,
) -> Result<(), String> {
    let sub_hdr1 = if is_fp16_four_octave {
        let hdr = SubtractiveFourOctaveFp16Buffer1Header::from_words(b1_words)?;
        SubtractiveSevenOctaveBuffer1Header {
            magic_u32: hdr.magic_u32,
            format_id: hdr.format_id,
            flags: hdr.flags,
            orig_m: hdr.orig_m,
            orig_k: hdr.orig_k,
            num_experts: hdr.num_experts,
            tile_off_word_off: hdr.tile_off_word_off,
            tiles_data_word_off: hdr.tiles_data_word_off,
            unused_slot8_word_off: hdr.unused_slot8_word_off,
            nonfinite_table_word_off: hdr.nonfinite_table_word_off,
            expert_desc_word_off: hdr.expert_desc_word_off,
            funnel_norms_word_off: hdr.funnel_norms_word_off,
            nonfinite_entry_count: hdr.nonfinite_entry_count,
            zero_finite_csr_sentinel: hdr.zero_finite_csr_sentinel,
            total_tiles: hdr.total_tiles,
            superblock_mode_dir_word_off: hdr.superblock_mode_dir_word_off,
        }
    } else {
        SubtractiveSevenOctaveBuffer1Header::from_words(b1_words)?
    };
    let sub_hdr2 = if is_fp16_four_octave {
        let hdr = SubtractiveFourOctaveFp16Buffer2Header::from_words(b2_words)?;
        SubtractiveSevenOctaveBuffer2Header {
            magic_u32: hdr.magic_u32,
            format_id: hdr.format_id,
            tile_off_word_off: hdr.tile_off_word_off,
            tiles_data_word_off: hdr.tiles_data_word_off,
            deep_bands_dir_word_off: hdr.deep_bands_dir_word_off,
            deep_bands_groups_word_off: hdr.deep_bands_groups_word_off,
        }
    } else {
        SubtractiveSevenOctaveBuffer2Header::from_words(b2_words)?
    };

    let total_tiles = sub_hdr1.total_tiles as usize;
    let b1_after_tiles = validate_double_sentinel_tile_region(
        "Buffer1",
        base_name,
        b1_words,
        sub_hdr1.tile_off_word_off as usize,
        sub_hdr1.tiles_data_word_off as usize,
        total_tiles,
    )?;

    let num_experts = sub_hdr1.num_experts as usize;
    let row_tiles = ceil_div(sub_hdr1.orig_m as usize, TILE_ROWS);
    let num_blk64 = ceil_div(sub_hdr1.orig_k as usize, TILE_COLS);
    let group_k = decode_group_k_blocks_flag(sub_hdr1.flags) as usize;
    let num_groups = ceil_div(num_blk64, group_k);

    if (sub_hdr1.flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS) != 0 {
        let total_superblocks = num_experts
            .checked_mul(row_tiles)
            .and_then(|v| v.checked_mul(num_groups))
            .ok_or_else(|| format!("Buffer1 '{}' superblock count overflow", base_name))?;
        let mode_words = ceil_div(total_superblocks, 16);
        let mode_off = sub_hdr1.superblock_mode_dir_word_off as usize;
        let mode_end = mode_off.checked_add(mode_words).ok_or_else(|| {
            format!("Buffer1 '{}' superblock_mode_dir_word_off overflow", base_name)
        })?;
        if mode_off < b1_after_tiles || mode_end >= b1_words.len() {
            return Err(format!(
                "Buffer1 '{}' invalid superblock_mode_dir_word_off={} (words={}, after_tiles={}, len={})",
                base_name,
                sub_hdr1.superblock_mode_dir_word_off,
                mode_words,
                b1_after_tiles,
                b1_words.len()
            ));
        }
    }

    if (sub_hdr1.flags & BUF1_FLAG_HAS_NONFINITE) != 0 {
        if sub_hdr1.nonfinite_table_word_off == ABSENT_WORD_OFF {
            return Err(format!(
                "Buffer1 '{}' BUF1_FLAG_HAS_NONFINITE set with ABSENT_WORD_OFF",
                base_name
            ));
        }
        let nf_off = sub_hdr1.nonfinite_table_word_off as usize;
        if nf_off < b1_after_tiles || nf_off >= b1_words.len() {
            return Err(format!(
                "Buffer1 '{}' invalid nonfinite_table_word_off={} (after_tiles={}, len={})",
                base_name,
                sub_hdr1.nonfinite_table_word_off,
                b1_after_tiles,
                b1_words.len()
            ));
        }
        let table_count = b1_words[nf_off] as usize;
        if table_count == 0 {
            return Err(format!(
                "Buffer1 '{}' nonfinite_exception_table has 0 entries while BUF1_FLAG_HAS_NONFINITE is set",
                base_name
            ));
        }
        if sub_hdr1.nonfinite_entry_count != 0
            && sub_hdr1.nonfinite_entry_count as usize != table_count
        {
            return Err(format!(
                "Buffer1 '{}' nonfinite_entry_count ({}) != table_count ({})",
                base_name, sub_hdr1.nonfinite_entry_count, table_count
            ));
        }
        let nf_end = table_count
            .checked_mul(3)
            .and_then(|words| words.checked_add(1))
            .and_then(|words| nf_off.checked_add(words))
            .ok_or_else(|| {
                format!(
                    "Buffer1 '{}' nonfinite_exception_table end overflow",
                    base_name
                )
            })?;
        if nf_end >= b1_words.len() {
            return Err(format!(
                "Buffer1 '{}' nonfinite_exception_table truncated (off={}, count={}, end={}, len={})",
                base_name,
                nf_off,
                table_count,
                nf_end,
                b1_words.len()
            ));
        }
    }

    let b2_after_tiles = validate_double_sentinel_tile_region(
        "Buffer2",
        base_name,
        b2_words,
        sub_hdr2.tile_off_word_off as usize,
        sub_hdr2.tiles_data_word_off as usize,
        total_tiles,
    )?;

    if (sub_hdr1.flags & BUF1_FLAG_HAS_DEEP_BANDS) != 0 {
        if sub_hdr2.deep_bands_dir_word_off == ABSENT_WORD_OFF
            || sub_hdr2.deep_bands_groups_word_off == ABSENT_WORD_OFF
        {
            return Err(format!(
                "Buffer2 '{}' BUF1_FLAG_HAS_DEEP_BANDS set with ABSENT_WORD_OFF",
                base_name
            ));
        }
        let dir_off = sub_hdr2.deep_bands_dir_word_off as usize;
        let groups_off = sub_hdr2.deep_bands_groups_word_off as usize;
        let expected_dir_words = num_experts
            .checked_mul(row_tiles)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| format!("Buffer2 '{}' deep_bands directory size overflow", base_name))?;
        let dir_end = dir_off.checked_add(expected_dir_words).ok_or_else(|| {
            format!("Buffer2 '{}' deep_bands_dir_word_off overflow", base_name)
        })?;
        if dir_off < b2_after_tiles || dir_end > groups_off || groups_off >= b2_words.len() {
            return Err(format!(
                "Buffer2 '{}' invalid deep_bands offsets (dir_off={}, dir_words={}, groups_off={}, after_tiles={}, len={})",
                base_name,
                dir_off,
                expected_dir_words,
                groups_off,
                b2_after_tiles,
                b2_words.len()
            ));
        }
    }

    Ok(())
}

/// Validate overflow-safe `tile_off` / `tiles_data` bounds and required trailing `0u32` double
/// sentinels for Buffer 1 or Buffer 2 of subtractive seven/four-octave containers, returning the
/// first word index after the two sentinel words.
///
/// Used by: `validate_subtractive_seven_octave_buffers`.
/// Calls: None.
fn validate_double_sentinel_tile_region(
    buf_label: &str,
    base_name: &str,
    words: &[u32],
    off_base: usize,
    tiles_base: usize,
    total_tiles: usize,
) -> Result<usize, String> {
    let off_last = off_base.checked_add(total_tiles).ok_or_else(|| {
        format!(
            "{} '{}' tile_off_word_off + total_tiles overflow",
            buf_label, base_name
        )
    })?;
    if off_last >= words.len() {
        return Err(format!(
            "{} '{}' tile_off out of bounds (last={}, len={})",
            buf_label,
            base_name,
            off_last,
            words.len()
        ));
    }
    let tile_end = tiles_base
        .checked_add(words[off_last] as usize)
        .ok_or_else(|| format!("{} '{}' tiles_data end overflow", buf_label, base_name))?;
    let after_tiles = tile_end
        .checked_add(2)
        .ok_or_else(|| format!("{} '{}' sentinel end overflow", buf_label, base_name))?;
    if after_tiles > words.len()
        || words[tile_end] != 0u32
        || words[tile_end + 1] != 0u32
        || words.last().copied() != Some(0u32)
    {
        return Err(format!(
            "{} '{}' missing required 0u sentinels after tiles_data (end={}, len={})",
            buf_label,
            base_name,
            tile_end,
            words.len()
        ));
    }
    Ok(after_tiles)
}

/// Validate `Buffer2Header` sentinels and `BitNest-1R` / `tail_csr` table bounds for
/// `FormatId::Bf16ChainedPopcount12OctSplitDraft`.
///
/// Used by: `decode_described_bf16`.
/// Calls: `Buffer2Header::from_words`, `ceil_div`.
fn validate_chained_popcount_buffer2(
    base_name: &str,
    hdr1: &Buffer1Header,
    words: &[u32],
    mismatches: &mut Vec<String>,
) -> Result<(), String> {
    let hdr2 = Buffer2Header::from_words(words)?;
    let total_tiles = hdr1.total_tiles as usize;
    let b2_tiles_base = hdr2.tiles_data_word_off as usize;
    let b2_off_base = hdr2.tile_off_word_off as usize;
    if b2_off_base + total_tiles < words.len() {
        let b2_data_words = words[b2_off_base + total_tiles] as usize;
        let sent_idx = b2_tiles_base + b2_data_words;
        let needs_double_sentinel = (hdr1.flags & BUF1_FLAG_BITNEST_1R) != 0;
        if sent_idx >= words.len() || words[sent_idx] != 0u32 {
            mismatches.push(format!(
                "Buffer2 '{}' missing 0u sentinel after tiles_data (idx={})",
                base_name, sent_idx
            ));
        } else if needs_double_sentinel
            && (sent_idx + 1 >= words.len() || words[sent_idx + 1] != 0u32)
        {
            mismatches.push(format!(
                "Buffer2 '{}' missing second 0u sentinel after tiles_data (idx={})",
                base_name,
                sent_idx + 1
            ));
        }
    }
    if words.last().copied() != Some(0u32) {
        mismatches.push(format!(
            "Buffer2 '{}' missing trailing 0u sentinel word",
            base_name
        ));
    }
    if hdr2.tail_csr_rowptr_word_off != u32::MAX || hdr2.tail_csr_entries_word_off != u32::MAX {
        let tail_rowptr_base = hdr2.tail_csr_rowptr_word_off as usize;
        let is_bitnest_1r = (hdr1.flags & BUF1_FLAG_BITNEST_1R) != 0;
        if is_bitnest_1r {
            let total_rows = (hdr1.num_experts as usize).saturating_mul(hdr1.orig_m as usize);
            let expected_rowptr_len = total_rows + 1;
            let blk_cnt_base = hdr2.tail_csr_entries_word_off as usize;
            let num_blk64 = ceil_div(hdr1.orig_k as usize, TILE_COLS);
            let blk_cnt_words = total_rows.saturating_mul(ceil_div(num_blk64, 8));
            if hdr2.tail_csr_rowptr_word_off == u32::MAX
                || hdr2.tail_csr_entries_word_off == u32::MAX
                || tail_rowptr_base + expected_rowptr_len > words.len()
                || blk_cnt_base + blk_cnt_words > words.len()
            {
                mismatches.push(format!(
                    "Buffer2 '{}' invalid BitNest-1R tail16 offsets ({}, {}) for total_rows={}",
                    base_name,
                    hdr2.tail_csr_rowptr_word_off,
                    hdr2.tail_csr_entries_word_off,
                    total_rows
                ));
            } else {
                let tail16_count = words[tail_rowptr_base + total_rows] as usize;
                let entries_words = ceil_div(tail16_count, 2);
                let entries_base = blk_cnt_base + blk_cnt_words;
                if entries_base + entries_words >= words.len() {
                    mismatches.push(format!(
                        "Buffer2 '{}' BitNest-1R tail16_entries out of bounds (base={}, words={}, len={})",
                        base_name,
                        entries_base,
                        entries_words,
                        words.len()
                    ));
                }
            }
        } else {
            let tail_entries_base = hdr2.tail_csr_entries_word_off as usize;
            let expected_rowptr_len = (hdr1.num_experts as usize)
                .saturating_mul(hdr1.orig_m as usize)
                .saturating_mul(hdr1.csr_chunk_count as usize)
                + 1;
            if hdr2.tail_csr_rowptr_word_off == u32::MAX
                || hdr2.tail_csr_entries_word_off == u32::MAX
                || tail_rowptr_base + expected_rowptr_len > words.len()
            {
                mismatches.push(format!(
                    "Buffer2 '{}' invalid tail_csr offsets ({}, {}) for rowptr_len={}",
                    base_name,
                    hdr2.tail_csr_rowptr_word_off,
                    hdr2.tail_csr_entries_word_off,
                    expected_rowptr_len
                ));
            } else {
                let tail_entry_count = words[tail_rowptr_base + expected_rowptr_len - 1] as usize;
                if tail_entries_base + tail_entry_count >= words.len() {
                    mismatches.push(format!(
                        "Buffer2 '{}' tail_csr_entries out of bounds (base={}, count={}, len={})",
                        base_name,
                        tail_entries_base,
                        tail_entry_count,
                        words.len()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Unpack per-column exponent shifts when `BUF1_FLAG_HAS_COLUMN_SHIFT` is set (supporting both
/// own and shared `.column_shift_u32` tensors).
///
/// Used by: `decode_described_bf16`.
/// Calls: `le_bytes_to_u32_vec`, `unpack_column_shift_i8`.
fn unpack_described_column_shifts(
    quant: &LoadedSafetensors,
    base_name: &str,
    desc: &TensorDescriptor,
    hdr1: &Buffer1Header,
    num_experts: usize,
    cols: usize,
) -> Result<Vec<i8>, String> {
    if (hdr1.flags & BUF1_FLAG_HAS_COLUMN_SHIFT) == 0 {
        return Ok(Vec::new());
    }
    let shift_key = match &desc.shared_column_shift_ref {
        Some(ref_base) => format!("{ref_base}.column_shift_u32"),
        None => format!("{base_name}.column_shift_u32"),
    };
    let shift_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&shift_key)?)?;
    let mut unpacked = Vec::with_capacity(num_experts * cols);
    let k_pad_words = (cols + 63) / 64 * 16; // ceil(K_pad / 4)
    let shared_1d = num_experts > 1 && shift_u32.len() == k_pad_words;
    for expert_idx in 0..num_experts {
        let base_word = if shared_1d { 0 } else { expert_idx * k_pad_words };
        for col in 0..cols {
            unpacked.push(unpack_column_shift_i8(&shift_u32[base_word..], col));
        }
    }
    Ok(unpacked)
}

/// Apply optional `verify_inv_perm_u16` (row/column paired channel co-permutation) and
/// `lm_head_fiber_perm_u32` (MatrixBlockFibers row scatter) inverse permutations to decoded `u16`
/// weights.
///
/// Used by: `decode_described_bf16`.
/// Calls: `le_bytes_to_u16_vec`, `le_bytes_to_u32_vec`, `permute_cols_bf16`, `permute_rows_bf16`.
#[allow(clippy::too_many_arguments)]
fn apply_inverse_permutations(
    quant: &LoadedSafetensors,
    base_name: &str,
    desc: &TensorDescriptor,
    num_experts: usize,
    rows: usize,
    cols: usize,
    mut decoded: Vec<u16>,
    mismatches: &mut Vec<String>,
) -> Result<Vec<u16>, String> {
    let inv_key = format!("{base_name}.verify_inv_perm_u16");
    if let Ok(inv_bytes) = quant.tensor_bytes(&inv_key) {
        let inv_perm = le_bytes_to_u16_vec(inv_bytes)?;
        let perm_by_col = desc
            .paired_perm_group
            .as_deref()
            .unwrap_or("")
            .starts_with("col:");
        let mut restored = Vec::with_capacity(decoded.len());
        for expert_idx in 0..num_experts {
            let slice = &decoded[expert_idx * rows * cols..(expert_idx + 1) * rows * cols];
            if perm_by_col {
                let perm = &inv_perm[expert_idx * cols..(expert_idx + 1) * cols];
                restored.extend_from_slice(&permute_cols_bf16(slice, rows, cols, perm));
            } else {
                let perm = &inv_perm[expert_idx * rows..(expert_idx + 1) * rows];
                restored.extend_from_slice(&permute_rows_bf16(slice, rows, cols, perm));
            }
        }
        decoded = restored;
    }

    let fiber_perm_key = format!("{base_name}.lm_head_fiber_perm_u32");
    if let Ok(fiber_perm_bytes) = quant.tensor_bytes(&fiber_perm_key) {
        let fiber_perm_u32 = le_bytes_to_u32_vec(fiber_perm_bytes)?;
        if fiber_perm_u32.len() != rows {
            mismatches.push(format!(
                "lm_head_fiber_perm_u32 '{}' len {} != M ({})",
                base_name,
                fiber_perm_u32.len(),
                rows
            ));
        } else {
            let mut restored = vec![0u16; decoded.len()];
            for (sorted_row_idx, &orig_row_u32) in fiber_perm_u32.iter().enumerate() {
                let orig_row_idx = orig_row_u32 as usize;
                if orig_row_idx < rows {
                    restored[orig_row_idx * cols..(orig_row_idx + 1) * cols]
                        .copy_from_slice(&decoded[sorted_row_idx * cols..(sorted_row_idx + 1) * cols]);
                }
            }
            decoded = restored;
        }
    }

    Ok(decoded)
}
