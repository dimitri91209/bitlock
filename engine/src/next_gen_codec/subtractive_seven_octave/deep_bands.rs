// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Arbitrary-depth `deep_bands` (`deep_band_index in [0..=38]`) peeling and binary serialization
//! for `FormatId::Bf16SubtractiveSevenOctave = 10` (`100%` exact integer arithmetic).
//!
//! Used by: `encoder.rs`.
//! Calls: `binary_format.rs`, `mod.rs`.

use super::{SuperblockCell, EMPTY_ROW_ANCHOR_EXP_U8};
use crate::next_gen_codec::binary_format::{ceil_div, TILE_ROWS};

/// Single entry inside a `deep_bands` `(group_idx, deep_band_index)` group.
#[derive(Debug, Clone, Copy)]
pub(super) struct DeepBandEntry {
    col_in_group: u8,
    row_local: u8,
    sign_bit: u8,
    sub_delta: u8,
    mantissa_code7: u8,
}

/// Complete serialized `deep_bands` group for one `(group_idx, deep_band_index)`.
#[derive(Debug, Clone)]
pub(super) struct DeepBandGroup {
    group_idx: u16,
    deep_band_index: u8,
    explicit_row_anchors: Option<[u8; TILE_ROWS]>,
    entries: Vec<DeepBandEntry>,
}

impl DeepBandGroup {
    /// Serialize this group into `u32` words matching `gemm_bf16_subtractive_seven_octave_deep_bands_core13`.
    pub(super) fn serialize_into_words(&self, out_words: &mut Vec<u32>) {
        if self.entries.is_empty() {
            return;
        }
        let mut sorted_entries = self.entries.clone();
        sorted_entries.sort_by_key(|entry| (entry.col_in_group, entry.row_local));

        let mut active_cols: Vec<u8> = Vec::new();
        for entry in &sorted_entries {
            if active_cols.last().copied() != Some(entry.col_in_group) {
                active_cols.push(entry.col_in_group);
            }
        }
        let active_col_count = active_cols.len();
        debug_assert!((1..=128).contains(&active_col_count));
        debug_assert!((1..=2048).contains(&sorted_entries.len()));

        let use_bitmap = active_col_count > 16;
        let group_header_word0 = (self.group_idx as u32 & 0xFFFF)
            | ((self.deep_band_index as u32 & 0x3F) << 16)
            | (u32::from(use_bitmap) << 22)
            | (((active_col_count as u32 - 1) & 0x7F) << 23);
        let group_entry_count = sorted_entries.len() as u32;
        out_words.push(group_header_word0);
        out_words.push(group_entry_count);

        if use_bitmap {
            let mut active_column_bitmap = [0u32; 4];
            for &col_in_group in &active_cols {
                let word_idx = (col_in_group >> 5) as usize;
                let bit_idx = (col_in_group & 31) as u32;
                active_column_bitmap[word_idx] |= 1u32 << bit_idx;
            }
            out_words.extend_from_slice(&active_column_bitmap);
        } else {
            let col_word_count = ceil_div(active_col_count, 4);
            let mut col_words = vec![0u32; col_word_count];
            for (slot_idx, &col_in_group) in active_cols.iter().enumerate() {
                col_words[slot_idx >> 2] |= (col_in_group as u32) << ((slot_idx & 3) * 8);
            }
            out_words.extend_from_slice(&col_words);
        }

        if self.deep_band_index == 0 {
            let anchors = self
                .explicit_row_anchors
                .unwrap_or([EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS]);
            for word_idx in 0..4 {
                let mut packed = 0u32;
                for byte_idx in 0..4 {
                    packed |= (anchors[word_idx * 4 + byte_idx] as u32) << (byte_idx * 8);
                }
                out_words.push(packed);
            }
        }

        let entry_word_count = ceil_div(sorted_entries.len(), 2);
        let mut entry_words = vec![0u32; entry_word_count];
        for (idx, entry) in sorted_entries.iter().enumerate() {
            let is_last_in_column = if idx + 1 == sorted_entries.len() {
                1u16
            } else {
                u16::from(sorted_entries[idx + 1].col_in_group != entry.col_in_group)
            };
            let packed_u16: u16 = (is_last_in_column << 15)
                | ((entry.row_local as u16 & 0xF) << 11)
                | ((entry.sign_bit as u16 & 1) << 10)
                | ((entry.sub_delta as u16 & 0x7) << 7)
                | (entry.mantissa_code7 as u16 & 0x7F);
            entry_words[idx >> 1] |= (packed_u16 as u32) << ((idx & 1) * 16);
        }
        out_words.extend_from_slice(&entry_words);
    }

    /// Exact serialized `u32` word count without allocating.
    pub(super) fn serialized_word_count(&self) -> usize {
        if self.entries.is_empty() {
            return 0;
        }
        let mut col_bitmap = [0u64; 2];
        for entry in &self.entries {
            let idx = entry.col_in_group as usize;
            col_bitmap[idx >> 6] |= 1u64 << (idx & 63);
        }
        let active_col_count =
            (col_bitmap[0].count_ones() + col_bitmap[1].count_ones()) as usize;
        let col_dir_words = if active_col_count > 16 {
            4
        } else {
            ceil_div(active_col_count, 4)
        };
        let modal_anchor_words = if self.deep_band_index == 0 { 4 } else { 0 };
        let entry_words = ceil_div(self.entries.len(), 2);
        2 + col_dir_words + modal_anchor_words + entry_words
    }
}

/// Peel arbitrary-depth `deep_bands` groups from remaining out-of-band elements of a super-block.
///
/// When `use_explicit_modal_anchors == false`, uses relative `deep_band_index in [1..=38]`
/// anchored at `primary_row_anchors[rl] - 7 * deep_band_index`.
/// When `use_explicit_modal_anchors == true`, emits self-contained `deep_band_index == 0` groups
/// carrying explicit `chunk_row_anchor_exp_u8[16]` (handles upper spikes, Mode 1/2 tails, and Mode 3).
pub(super) fn build_deep_band_groups(
    group_idx: u16,
    row_limit: usize,
    group_col_limit: usize,
    cells: &[SuperblockCell],
    remaining_mask: &mut [bool],
    primary_row_anchors: &[u8; TILE_ROWS],
    use_explicit_modal_anchors: bool,
    include_negative_zeros: bool,
) -> Vec<DeepBandGroup> {
    let mut groups: Vec<DeepBandGroup> = Vec::new();

    if !use_explicit_modal_anchors {
        // Peel relative bands deep_band_index >= 1 in ascending order.
        loop {
            let mut min_delta = i32::MAX;
            for row_local in 0..row_limit {
                let anchor_exp = primary_row_anchors[row_local] as i32;
                for col_in_group in 0..group_col_limit {
                    let idx = row_local * group_col_limit + col_in_group;
                    if !remaining_mask[idx] {
                        continue;
                    }
                    let delta = anchor_exp - cells[idx].shifted_effective_exp;
                    if delta < min_delta {
                        min_delta = delta;
                    }
                }
            }
            if min_delta == i32::MAX {
                break;
            }
            debug_assert!(min_delta >= 7);
            let deep_band_index = (min_delta / 7) as usize;
            debug_assert!((1..=39).contains(&deep_band_index));
            let band_base_delta = (deep_band_index * 7) as i32;
            let mut entries = Vec::new();
            for row_local in 0..row_limit {
                let anchor_exp = primary_row_anchors[row_local] as i32;
                for col_in_group in 0..group_col_limit {
                    let idx = row_local * group_col_limit + col_in_group;
                    if !remaining_mask[idx] {
                        continue;
                    }
                    let cell = cells[idx];
                    let delta = anchor_exp - cell.shifted_effective_exp;
                    let sub_delta_raw = delta - band_base_delta;
                    let full_sig = 128u32 + cell.normalized_mantissa7;
                    if (0..=6).contains(&sub_delta_raw) {
                        entries.push(DeepBandEntry {
                            col_in_group: col_in_group as u8,
                            row_local: row_local as u8,
                            sign_bit: cell.sign_bit as u8,
                            sub_delta: sub_delta_raw as u8,
                            mantissa_code7: cell.normalized_mantissa7 as u8,
                        });
                        remaining_mask[idx] = false;
                    } else if (7..=13).contains(&sub_delta_raw)
                        && (full_sig.trailing_zeros() as i32) >= (sub_delta_raw - 6)
                    {
                        let compressed_mag = full_sig >> (sub_delta_raw - 6) as u32;
                        debug_assert!((1..=127).contains(&compressed_mag));
                        entries.push(DeepBandEntry {
                            col_in_group: col_in_group as u8,
                            row_local: row_local as u8,
                            sign_bit: cell.sign_bit as u8,
                            sub_delta: 7,
                            mantissa_code7: compressed_mag as u8,
                        });
                        remaining_mask[idx] = false;
                    }
                }
            }
            if !entries.is_empty() {
                groups.push(DeepBandGroup {
                    group_idx,
                    deep_band_index: deep_band_index as u8,
                    explicit_row_anchors: None,
                    entries,
                });
            }
        }
    } else {
        // Explicit modal-anchor peeling (`deep_band_index == 0`, 16 B chunk_row_anchor_exp_u8[16]).
        loop {
            let mut chunk_anchors = [EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS];
            let mut any_remaining_nz = false;
            for row_local in 0..row_limit {
                let mut max_exp = i32::MIN;
                for col_in_group in 0..group_col_limit {
                    let idx = row_local * group_col_limit + col_in_group;
                    if remaining_mask[idx] && cells[idx].is_finite_nonzero {
                        let exp_v = cells[idx].shifted_effective_exp;
                        if exp_v > max_exp {
                            max_exp = exp_v;
                        }
                    }
                }
                if max_exp != i32::MIN {
                    any_remaining_nz = true;
                    chunk_anchors[row_local] = max_exp.clamp(0, 254) as u8;
                }
            }
            if !any_remaining_nz {
                break;
            }
            let mut entries = Vec::new();
            for row_local in 0..row_limit {
                let anchor_byte = chunk_anchors[row_local];
                if anchor_byte == EMPTY_ROW_ANCHOR_EXP_U8 {
                    continue;
                }
                let anchor_exp = anchor_byte as i32;
                for col_in_group in 0..group_col_limit {
                    let idx = row_local * group_col_limit + col_in_group;
                    if !remaining_mask[idx] || !cells[idx].is_finite_nonzero {
                        continue;
                    }
                    let cell = cells[idx];
                    let delta = anchor_exp - cell.shifted_effective_exp;
                    let full_sig = 128u32 + cell.normalized_mantissa7;
                    if (0..=6).contains(&delta) {
                        entries.push(DeepBandEntry {
                            col_in_group: col_in_group as u8,
                            row_local: row_local as u8,
                            sign_bit: cell.sign_bit as u8,
                            sub_delta: delta as u8,
                            mantissa_code7: cell.normalized_mantissa7 as u8,
                        });
                        remaining_mask[idx] = false;
                    } else if (7..=13).contains(&delta)
                        && (full_sig.trailing_zeros() as i32) >= (delta - 6)
                    {
                        let compressed_mag = full_sig >> (delta - 6) as u32;
                        debug_assert!((1..=127).contains(&compressed_mag));
                        entries.push(DeepBandEntry {
                            col_in_group: col_in_group as u8,
                            row_local: row_local as u8,
                            sign_bit: cell.sign_bit as u8,
                            sub_delta: 7,
                            mantissa_code7: compressed_mag as u8,
                        });
                        remaining_mask[idx] = false;
                    }
                }
            }
            assert!(
                !entries.is_empty(),
                "Explicit modal-anchor deep_bands peeling made 0 progress (shifted_effective_exp < -6)"
            );
            groups.push(DeepBandGroup {
                group_idx,
                deep_band_index: 0,
                explicit_row_anchors: Some(chunk_anchors),
                entries,
            });
        }
    }

    // For Mode 3 (`SparseOnly`), preserve exact `-0.0` bits via `(sub_delta = 7, mantissa_code7 = 0, sign_bit = 1)`.
    // On GPU `Pass 1B`, `(sub_delta == 7, mantissa == 0)` decodes to `mag = 0 -> w1 = 0, w0 = 0` (exact 0 dot).
    if include_negative_zeros {
        let mut neg_zero_entries = Vec::new();
        for row_local in 0..row_limit {
            for col_in_group in 0..group_col_limit {
                let idx = row_local * group_col_limit + col_in_group;
                let cell = cells[idx];
                if !cell.is_finite_nonzero && cell.sign_bit != 0 {
                    neg_zero_entries.push(DeepBandEntry {
                        col_in_group: col_in_group as u8,
                        row_local: row_local as u8,
                        sign_bit: 1,
                        sub_delta: 7,
                        mantissa_code7: 0,
                    });
                }
            }
        }
        if !neg_zero_entries.is_empty() {
            groups.push(DeepBandGroup {
                group_idx,
                deep_band_index: 0,
                explicit_row_anchors: Some([EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS]),
                entries: neg_zero_entries,
            });
        }
    }

    groups
}
