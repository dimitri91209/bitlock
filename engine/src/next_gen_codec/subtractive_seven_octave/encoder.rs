// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Offline strict `3`-pass Same-Sign Subtractive Radix-`128` (`7`-octave + `2`-adic trailing-zero)
//! `BF16` tensor encoder (`FormatId::Bf16SubtractiveSevenOctave = 10`).
//!
//! Used by: `mod.rs`, `anchor_and_pack.rs`.
//! Calls: `binary_format.rs`, `column_shift.rs`, `deep_bands.rs`, `mod.rs`.

use super::deep_bands::{build_deep_band_groups, DeepBandGroup};
use super::{
    normalize_bf16_bits, try_encode_seven_octave_magnitude, NormalizedBf16, SuperblockCell,
    SuperblockMode, DEFAULT_SUPERBLOCK_K_BLOCKS, EMPTY_ROW_ANCHOR_EXP_U8,
};
use crate::next_gen_codec::anchor_and_pack::{Bf16EncodeOptions, EncodedBf16Buffers};
use crate::next_gen_codec::binary_format::{
    ceil_div, encode_group_k_blocks_flag, BitWriter, Buffer1Header, FormatId,
    SubtractiveSevenOctaveBuffer1Header, SubtractiveSevenOctaveBuffer2Header, ABSENT_WORD_OFF,
    BUF1_FLAG_HAS_COLUMN_SHIFT, BUF1_FLAG_HAS_DEEP_BANDS, BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS,
    BUF1_FLAG_HAS_NONFINITE, BUF1_FLAG_IS_MOE_3D, BUF1_FLAG_RAGGED_ZERO_PAD,
    BUF1_FLAG_SUBTRACTIVE_SEVEN_OCTAVE, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32, HALF_ROW_COLS,
    TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::column_shift::clamp_column_shifts_for_unbiased_anchor;
use rayon::prelude::*;

/// Candidate encoded payload for one `[16 x (group_k_blocks * 64)]` super-block.
struct EncodedSuperblock {
    mode: SuperblockMode,
    tile_buf1_words: Vec<Vec<u32>>,
    tile_buf2_words: Vec<Vec<u32>>,
    deep_band_groups: Vec<DeepBandGroup>,
}

impl EncodedSuperblock {
    fn total_words(&self) -> usize {
        let buf1_word_count: usize = self.tile_buf1_words.iter().map(Vec::len).sum();
        let buf2_word_count: usize = self.tile_buf2_words.iter().map(Vec::len).sum();
        let deep_band_word_count: usize = self
            .deep_band_groups
            .iter()
            .map(DeepBandGroup::serialized_word_count)
            .sum();
        buf1_word_count + buf2_word_count + deep_band_word_count
    }
}

/// Encode dense `Buffer 1` and `Buffer 2` words for one `[16 x 64]` tile inside a super-block.
#[allow(clippy::too_many_arguments)]
fn pack_dense_subtile(
    mode: SuperblockMode,
    is_group_start: bool,
    is_ragged_tensor: bool,
    row_limit: usize,
    col_limit_tile: usize,
    tile_col_offset_in_group: usize,
    group_col_limit: usize,
    anchor_bands: &[[u8; TILE_ROWS]],
    dense_signs: &[u16],
    dense_magnitudes: &[u32],
    dense_band_ids: &[u8],
) -> (Vec<u32>, Vec<u32>) {
    let is_ragged_tile = is_ragged_tensor && (row_limit < TILE_ROWS || col_limit_tile < TILE_COLS);
    let eff_rows = if is_ragged_tile { row_limit } else { TILE_ROWS };
    let eff_cols = if is_ragged_tile {
        col_limit_tile
    } else {
        TILE_COLS
    };
    let valid_count = eff_rows * eff_cols;

    let mut buf1_words = Vec::new();
    let mut buf2_words = Vec::new();

    // 1. Group anchor header (emitted ONLY on blk64_idx % group_k_blocks == 0).
    if is_group_start {
        let anchor_words_per_band = if is_ragged_tile {
            ceil_div(eff_rows, 4)
        } else {
            4
        };
        for band_anchors in anchor_bands {
            for word_idx in 0..anchor_words_per_band {
                let mut packed = 0u32;
                for byte_idx in 0..4 {
                    let row_local = word_idx * 4 + byte_idx;
                    let anchor_u8 = if row_local < eff_rows {
                        band_anchors[row_local]
                    } else {
                        EMPTY_ROW_ANCHOR_EXP_U8
                    };
                    packed |= (anchor_u8 as u32) << (byte_idx * 8);
                }
                buf1_words.push(packed);
            }
        }
    }

    let nibble_word_count = ceil_div(valid_count, 8);
    let sign_word_count = ceil_div(valid_count, 32);
    let selector_bits = mode.selector_bits_per_element();
    let selector_word_count = if selector_bits == 0 {
        0
    } else {
        ceil_div(valid_count * selector_bits, 32)
    };

    let mut band_selector_words = vec![0u32; selector_word_count];
    let mut rounded_quotient_words = vec![0u32; nibble_word_count];
    let mut sign_plane_words = vec![0u32; sign_word_count];
    let mut escape_tail_5bit = BitWriter::new();

    let mut residual_nibble_words = vec![0u32; nibble_word_count];
    let mut residual_bit4_stream = BitWriter::new();
    let mut residual_bit3_stream = BitWriter::new();
    let mut residual_bit2_stream = BitWriter::new();
    let mut residual_low_pair_stream = BitWriter::new();

    let mut elem_idx = 0usize;
    for k_half in 0..2usize {
        let half_col_start = k_half * HALF_ROW_COLS;
        let col_limit_half = if k_half == 0 {
            eff_cols.min(HALF_ROW_COLS)
        } else {
            eff_cols.saturating_sub(HALF_ROW_COLS)
        };
        for row_local in 0..eff_rows {
            for col_in_half in 0..col_limit_half {
                let col_in_tile = half_col_start + col_in_half;
                let (sign_bit, magnitude, band_id) =
                    if row_local < row_limit && col_in_tile < col_limit_tile {
                        let col_in_group = tile_col_offset_in_group + col_in_tile;
                        let cell_idx = row_local * group_col_limit + col_in_group;
                        (
                            dense_signs[cell_idx],
                            dense_magnitudes[cell_idx],
                            dense_band_ids[cell_idx],
                        )
                    } else {
                        (0u16, 0u32, 0u8)
                    };

                // Exact Sign-Magnitude 512-step rounded quotient & 9-bit residual decomposition.
                let rounded_quotient = (magnitude + 256) >> 9;
                let residual_9bit = (magnitude as i32) - ((rounded_quotient as i32) << 9);
                let residual_low_nibble = ((residual_9bit >> 5) & 0xF) as u32;
                let residual_is_negative = (residual_low_nibble >> 3) & 1;
                let effective_quotient = (rounded_quotient << 1) - residual_is_negative;

                let quotient_nibble = if rounded_quotient >= 15 {
                    escape_tail_5bit.push_bits(rounded_quotient - 15, 5);
                    15u32
                } else {
                    rounded_quotient
                };

                let nibble_word_idx = elem_idx >> 3;
                let nibble_shift = ((elem_idx & 7) << 2) as u32;
                rounded_quotient_words[nibble_word_idx] |= quotient_nibble << nibble_shift;
                residual_nibble_words[nibble_word_idx] |= residual_low_nibble << nibble_shift;

                if sign_bit != 0 {
                    sign_plane_words[elem_idx >> 5] |= 1u32 << (elem_idx & 31);
                }
                if selector_bits == 1 {
                    if (band_id & 1) != 0 {
                        band_selector_words[elem_idx >> 5] |= 1u32 << (elem_idx & 31);
                    }
                } else if selector_bits == 2 {
                    band_selector_words[elem_idx >> 4] |=
                        ((band_id & 3) as u32) << ((elem_idx & 15) * 2);
                }

                if effective_quotient < 16 {
                    residual_bit4_stream.push_bits(((residual_9bit >> 4) & 1) as u32, 1);
                }
                if effective_quotient < 8 {
                    residual_bit3_stream.push_bits(((residual_9bit >> 3) & 1) as u32, 1);
                }
                if effective_quotient < 4 {
                    residual_bit2_stream.push_bits(((residual_9bit >> 2) & 1) as u32, 1);
                }
                if effective_quotient < 2 {
                    residual_low_pair_stream.push_bits((residual_9bit & 3) as u32, 2);
                }

                elem_idx += 1;
            }
        }
    }
    debug_assert_eq!(elem_idx, valid_count);

    // Buffer 1 tile body: [band_selector_plane] -> [rounded_quotient] -> [sign_plane] -> [escape_tail_5bit]
    buf1_words.extend_from_slice(&band_selector_words);
    buf1_words.extend_from_slice(&rounded_quotient_words);
    buf1_words.extend_from_slice(&sign_plane_words);
    buf1_words.extend_from_slice(&escape_tail_5bit.into_words());

    // Buffer 2 tile body: [micro_header] -> [residual_low_nibble] -> [4 zero-straddle sparse streams]
    let bit4_words = residual_bit4_stream.into_words();
    let bit3_words = residual_bit3_stream.into_words();
    let bit2_words = residual_bit2_stream.into_words();
    let low_pair_words = residual_low_pair_stream.into_words();
    debug_assert!(bit4_words.len() <= 255);
    debug_assert!(bit3_words.len() <= 255);
    debug_assert!(bit2_words.len() <= 255);
    debug_assert!(low_pair_words.len() <= 255);

    let micro_header = (bit4_words.len() as u32)
        | ((bit3_words.len() as u32) << 8)
        | ((bit2_words.len() as u32) << 16)
        | ((low_pair_words.len() as u32) << 24);
    buf2_words.push(micro_header);
    buf2_words.extend_from_slice(&residual_nibble_words);
    buf2_words.extend_from_slice(&bit4_words);
    buf2_words.extend_from_slice(&bit3_words);
    buf2_words.extend_from_slice(&bit2_words);
    buf2_words.extend_from_slice(&low_pair_words);

    (buf1_words, buf2_words)
}

/// Encode one `[16 x (group_k_blocks * 64)]` super-block under a specific `SuperblockMode`.
#[allow(clippy::too_many_arguments)]
fn encode_superblock_candidate(
    mode: SuperblockMode,
    group_idx: u16,
    tiles_in_group: usize,
    is_ragged_tensor: bool,
    row_limit: usize,
    group_col_limit: usize,
    cells: &[SuperblockCell],
    base_max_anchors: &[u8; TILE_ROWS],
    use_modal_primary_anchor: bool,
) -> EncodedSuperblock {
    let cell_count = row_limit * group_col_limit;

    if mode == SuperblockMode::SparseOnly {
        let mut remaining_mask = vec![false; cell_count];
        for (idx, cell) in cells.iter().enumerate() {
            remaining_mask[idx] = cell.is_finite_nonzero;
        }
        let deep_band_groups = build_deep_band_groups(
            group_idx,
            row_limit,
            group_col_limit,
            cells,
            &mut remaining_mask,
            base_max_anchors,
            true,
            true,
        );
        return EncodedSuperblock {
            mode,
            tile_buf1_words: vec![Vec::new(); tiles_in_group],
            tile_buf2_words: vec![Vec::new(); tiles_in_group],
            deep_band_groups,
        };
    }

    let num_bands = mode.anchor_band_count();
    let mut anchor_bands: Vec<[u8; TILE_ROWS]> =
        vec![[EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS]; num_bands];
    let mut dense_signs = vec![0u16; cell_count];
    let mut dense_magnitudes = vec![0u32; cell_count];
    let mut dense_band_ids = vec![0u8; cell_count];
    let mut remaining_mask = vec![false; cell_count];

    for (idx, cell) in cells.iter().enumerate() {
        if cell.is_finite_nonzero {
            remaining_mask[idx] = true;
        } else {
            // Preserve inline `-0.0` at 0.000 bpw via `(sign_bit = 1, magnitude = 0)`!
            dense_signs[idx] = cell.sign_bit;
            dense_magnitudes[idx] = 0;
            dense_band_ids[idx] = 0;
        }
    }

    // Choose anchors for each dense band (1 for PrimaryDense, 2 for DualDense, 4 for QuadDense).
    for band_idx in 0..num_bands {
        for row_local in 0..row_limit {
            let chosen_anchor = if band_idx == 0 {
                if use_modal_primary_anchor && mode == SuperblockMode::PrimaryDense {
                    // Modal Band-1 anchor: argmax over unique clamped shifted exponents in this row.
                    let mut best_anchor = base_max_anchors[row_local];
                    let mut best_count = 0usize;
                    let mut seen_anchors = [false; 255];
                    for col_in_group in 0..group_col_limit {
                        let idx = row_local * group_col_limit + col_in_group;
                        if !remaining_mask[idx] {
                            continue;
                        }
                        let cand = cells[idx].shifted_effective_exp.clamp(0, 254) as usize;
                        if seen_anchors[cand] {
                            continue;
                        }
                        seen_anchors[cand] = true;
                        let mut count = 0usize;
                        for scan_col in 0..group_col_limit {
                            let scan_idx = row_local * group_col_limit + scan_col;
                            if remaining_mask[scan_idx]
                                && try_encode_seven_octave_magnitude(
                                    cand as i32,
                                    cells[scan_idx].shifted_effective_exp,
                                    cells[scan_idx].normalized_mantissa7,
                                )
                                .is_some()
                            {
                                count += 1;
                            }
                        }
                        if count > best_count {
                            best_count = count;
                            best_anchor = cand as u8;
                        }
                    }
                    best_anchor
                } else {
                    base_max_anchors[row_local]
                }
            } else {
                let mut max_rem_exp = i32::MIN;
                for col_in_group in 0..group_col_limit {
                    let idx = row_local * group_col_limit + col_in_group;
                    if remaining_mask[idx] && cells[idx].shifted_effective_exp > max_rem_exp {
                        max_rem_exp = cells[idx].shifted_effective_exp;
                    }
                }
                if max_rem_exp == i32::MIN {
                    EMPTY_ROW_ANCHOR_EXP_U8
                } else {
                    max_rem_exp.clamp(0, 254) as u8
                }
            };

            anchor_bands[band_idx][row_local] = chosen_anchor;
            if chosen_anchor == EMPTY_ROW_ANCHOR_EXP_U8 {
                continue;
            }
            let anchor_i32 = chosen_anchor as i32;
            for col_in_group in 0..group_col_limit {
                let idx = row_local * group_col_limit + col_in_group;
                if !remaining_mask[idx] {
                    continue;
                }
                let cell = cells[idx];
                if let Some(magnitude) = try_encode_seven_octave_magnitude(
                    anchor_i32,
                    cell.shifted_effective_exp,
                    cell.normalized_mantissa7,
                ) {
                    dense_signs[idx] = cell.sign_bit;
                    dense_magnitudes[idx] = magnitude;
                    dense_band_ids[idx] = band_idx as u8;
                    remaining_mask[idx] = false;
                }
            }
        }
    }

    // Any remaining out-of-band finite non-zero elements are encoded as `+0.0` sentinel in dense
    // plane and routed into `deep_bands` (`Pass 1B`).
    let use_explicit_modal = use_modal_primary_anchor || mode != SuperblockMode::PrimaryDense;
    let deep_band_groups = build_deep_band_groups(
        group_idx,
        row_limit,
        group_col_limit,
        cells,
        &mut remaining_mask,
        &anchor_bands[0],
        use_explicit_modal,
        false,
    );

    let mut tile_buf1_words = Vec::with_capacity(tiles_in_group);
    let mut tile_buf2_words = Vec::with_capacity(tiles_in_group);
    for local_tile in 0..tiles_in_group {
        let tile_col_offset = local_tile * TILE_COLS;
        let col_limit_tile = group_col_limit.saturating_sub(tile_col_offset).min(TILE_COLS);
        let (subtile_buf1_words, subtile_buf2_words) = pack_dense_subtile(
            mode,
            local_tile == 0,
            is_ragged_tensor,
            row_limit,
            col_limit_tile,
            tile_col_offset,
            group_col_limit,
            &anchor_bands,
            &dense_signs,
            &dense_magnitudes,
            &dense_band_ids,
        );
        tile_buf1_words.push(subtile_buf1_words);
        tile_buf2_words.push(subtile_buf2_words);
    }

    EncodedSuperblock {
        mode,
        tile_buf1_words,
        tile_buf2_words,
        deep_band_groups,
    }
}

/// Encode any `2D [row_count, col_count]` (`num_experts == 1`) or `3D [num_experts, row_count, col_count]`
/// `BF16` tensor using strict `3`-pass Same-Sign Subtractive Radix-`128` (`FormatId::Bf16SubtractiveSevenOctave = 10`).
pub fn encode_bf16_subtractive_seven_octave_tensor(
    weights_bf16: &[u16],
    num_experts: usize,
    row_count: usize,
    col_count: usize,
    column_shifts_i8: &[i8],
    encode_options: Bf16EncodeOptions,
) -> Result<EncodedBf16Buffers, String> {
    if num_experts == 0 || row_count == 0 || col_count == 0 {
        return Err(format!(
            "Invalid zero dimension for SubtractiveSevenOctave: E={num_experts}, M={row_count}, K={col_count}"
        ));
    }
    if weights_bf16.len() != num_experts * row_count * col_count {
        return Err(format!(
            "SubtractiveSevenOctave weight length mismatch: got {}, expected {}",
            weights_bf16.len(),
            num_experts * row_count * col_count
        ));
    }
    let shared_shift_1d =
        encode_options.has_column_shift && num_experts > 1 && column_shifts_i8.len() == col_count;
    if encode_options.has_column_shift
        && !shared_shift_1d
        && column_shifts_i8.len() != num_experts * col_count
    {
        return Err(format!(
            "SubtractiveSevenOctave column_shifts_i8 len {} != E*K ({}) or shared K ({})",
            column_shifts_i8.len(),
            num_experts * col_count,
            col_count
        ));
    }

    // Safety-clamp shifts locally if caller passed unclamped shifts so `e_eff - col_shift <= 254` always holds.
    let mut safe_shifts_storage: Vec<i8> = if encode_options.has_column_shift {
        column_shifts_i8.to_vec()
    } else {
        Vec::new()
    };
    if encode_options.has_column_shift {
        if shared_shift_1d {
            clamp_column_shifts_for_unbiased_anchor(
                &[(weights_bf16, num_experts * row_count)],
                col_count,
                &mut safe_shifts_storage,
            );
        } else {
            for expert_idx in 0..num_experts {
                let expert_w = &weights_bf16
                    [expert_idx * row_count * col_count..(expert_idx + 1) * row_count * col_count];
                let expert_sh =
                    &mut safe_shifts_storage[expert_idx * col_count..(expert_idx + 1) * col_count];
                clamp_column_shifts_for_unbiased_anchor(
                    &[(expert_w, row_count)],
                    col_count,
                    expert_sh,
                );
            }
        }
    }

    let row_tiles = ceil_div(row_count, TILE_ROWS);
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let group_k_blocks = if num_blk64 >= DEFAULT_SUPERBLOCK_K_BLOCKS {
        DEFAULT_SUPERBLOCK_K_BLOCKS
    } else {
        1
    };
    let num_groups = ceil_div(num_blk64, group_k_blocks);
    let tiles_per_expert = row_tiles * num_blk64;
    let total_tiles = num_experts * tiles_per_expert;
    let is_ragged_tensor = (row_count % TILE_ROWS != 0) || (col_count % TILE_COLS != 0);

    struct EncodedRowTileStripe {
        superblock_modes: Vec<SuperblockMode>,
        has_non_primary_mode: bool,
        primary_total_words: usize,
        non_primary_saved_words: usize,
        primary_fallbacks: Vec<(usize, EncodedSuperblock)>,
        tile_buf1_words: Vec<Vec<u32>>,
        tile_buf2_words: Vec<Vec<u32>>,
        deep_band_groups_by_sb: Vec<Vec<DeepBandGroup>>,
        nonfinite_entries: Vec<(u32, u32, u16)>,
    }

    // Encode all `(expert_idx, row_tile_idx)` stripes in parallel (deterministic order preserved via `collect()`).
    let mut encoded_stripes: Vec<EncodedRowTileStripe> = (0..(num_experts * row_tiles))
        .into_par_iter()
        .map(|global_row_tile_idx| {
            let expert_idx = global_row_tile_idx / row_tiles;
            let row_tile_idx = global_row_tile_idx % row_tiles;
            let expert_weights = &weights_bf16
                [expert_idx * row_count * col_count..(expert_idx + 1) * row_count * col_count];
            let expert_shifts: &[i8] = if !encode_options.has_column_shift {
                &[]
            } else if shared_shift_1d {
                &safe_shifts_storage
            } else {
                &safe_shifts_storage[expert_idx * col_count..(expert_idx + 1) * col_count]
            };

            let row_base = row_tile_idx * TILE_ROWS;
            let row_limit = (row_count - row_base).min(TILE_ROWS);

            let mut stripe_modes = Vec::with_capacity(num_groups);
            let mut stripe_has_non_primary = false;
            let mut stripe_primary_total_words = 0usize;
            let mut stripe_non_primary_saved_words = 0usize;
            let mut stripe_primary_fallbacks: Vec<(usize, EncodedSuperblock)> = Vec::new();
            let mut stripe_tile_buf1 = Vec::with_capacity(num_blk64);
            let mut stripe_tile_buf2 = Vec::with_capacity(num_blk64);
            let mut stripe_deep_groups_by_sb = Vec::with_capacity(num_groups);
            let mut stripe_nonfinite = Vec::new();

            for group_idx in 0..num_groups {
                let first_blk64 = group_idx * group_k_blocks;
                let tiles_in_group = (num_blk64 - first_blk64).min(group_k_blocks);
                let group_col_start = first_blk64 * TILE_COLS;
                let group_col_limit = (col_count - group_col_start).min(tiles_in_group * TILE_COLS);
                let valid_cell_count = row_limit * group_col_limit;

                let mut cells = vec![SuperblockCell::ZERO_POS; valid_cell_count];
                let mut base_max_anchors = [EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS];
                let mut nonzero_count = 0usize;
                let mut band2_plus_count = 0usize;
                let mut fit_28_octave_count = 0usize;

                for row_local in 0..row_limit {
                    let global_row_in_expert = row_base + row_local;
                    let row_slice = &expert_weights
                        [global_row_in_expert * col_count..(global_row_in_expert + 1) * col_count];
                    let mut max_shifted_exp = i32::MIN;

                    for col_in_group in 0..group_col_limit {
                        let global_col = group_col_start + col_in_group;
                        let raw_bits = row_slice[global_col];
                        let cell_idx = row_local * group_col_limit + col_in_group;
                        match normalize_bf16_bits(raw_bits) {
                            NormalizedBf16::Zero { sign_bit } => {
                                cells[cell_idx] = SuperblockCell {
                                    sign_bit,
                                    shifted_effective_exp: i32::MIN,
                                    normalized_mantissa7: 0,
                                    is_finite_nonzero: false,
                                };
                            }
                            NormalizedBf16::FiniteNonZero {
                                sign_bit,
                                effective_exp,
                                normalized_mantissa7,
                            } => {
                                let col_shift = if expert_shifts.is_empty() {
                                    0i32
                                } else {
                                    expert_shifts[global_col] as i32
                                };
                                let shifted_exp = effective_exp - col_shift;
                                debug_assert!(
                                    shifted_exp <= 254,
                                    "shifted_effective_exp={shifted_exp} > 254 after shift clamp"
                                );
                                if shifted_exp > max_shifted_exp {
                                    max_shifted_exp = shifted_exp;
                                }
                                nonzero_count += 1;
                                cells[cell_idx] = SuperblockCell {
                                    sign_bit,
                                    shifted_effective_exp: shifted_exp,
                                    normalized_mantissa7,
                                    is_finite_nonzero: true,
                                };
                            }
                            NormalizedBf16::NonFinite { raw_bits } => {
                                stripe_nonfinite.push((
                                    (expert_idx * row_count + global_row_in_expert) as u32,
                                    global_col as u32,
                                    raw_bits,
                                ));
                                cells[cell_idx] = SuperblockCell::ZERO_POS;
                            }
                        }
                    }

                    if max_shifted_exp != i32::MIN {
                        let anchor_u8 = max_shifted_exp.clamp(0, 254) as u8;
                        base_max_anchors[row_local] = anchor_u8;
                        let anchor_i32 = anchor_u8 as i32;
                        for col_in_group in 0..group_col_limit {
                            let cell_idx = row_local * group_col_limit + col_in_group;
                            let cell = cells[cell_idx];
                            if !cell.is_finite_nonzero {
                                continue;
                            }
                            if try_encode_seven_octave_magnitude(
                                anchor_i32,
                                cell.shifted_effective_exp,
                                cell.normalized_mantissa7,
                            )
                            .is_none()
                            {
                                band2_plus_count += 1;
                            }
                            let delta = anchor_i32 - cell.shifted_effective_exp;
                            let full_sig = 128u32 + cell.normalized_mantissa7;
                            if (0..=27).contains(&delta)
                                || ((28..=34).contains(&delta)
                                    && (full_sig.trailing_zeros() as i32) >= (delta - 27))
                            {
                                fit_28_octave_count += 1;
                            }
                        }
                    }
                }

                // Pathological Upper-Spike Guard: use Modal Band-1 Anchor if < 80% fit inside 28 octaves.
                let use_modal_primary_anchor =
                    nonzero_count > 0 && fit_28_octave_count * 100 < nonzero_count * 80;

                let primary_cand = encode_superblock_candidate(
                    SuperblockMode::PrimaryDense,
                    group_idx as u16,
                    tiles_in_group,
                    is_ragged_tensor,
                    row_limit,
                    group_col_limit,
                    &cells,
                    &base_max_anchors,
                    use_modal_primary_anchor,
                );
                let primary_words = primary_cand.total_words();
                stripe_primary_total_words += primary_words;
                let mut best_non_primary: Option<EncodedSuperblock> = None;
                let mut best_words = primary_words;

                // Evaluate Mode 1 (DualDense) and Mode 2 (QuadDense) when > 20% Band-2+ density.
                if !use_modal_primary_anchor && band2_plus_count * 5 > valid_cell_count {
                    for cand_mode in [SuperblockMode::DualDense, SuperblockMode::QuadDense] {
                        let cand = encode_superblock_candidate(
                            cand_mode,
                            group_idx as u16,
                            tiles_in_group,
                            is_ragged_tensor,
                            row_limit,
                            group_col_limit,
                            &cells,
                            &base_max_anchors,
                            false,
                        );
                        let cand_words = cand.total_words();
                        if cand_words < best_words {
                            best_words = cand_words;
                            best_non_primary = Some(cand);
                        }
                    }
                }

                // Evaluate Mode 3 (SparseOnly) when <= 60% non-zero (including all-zero tiles!).
                if nonzero_count * 10 <= valid_cell_count * 6 {
                    let cand_sparse = encode_superblock_candidate(
                        SuperblockMode::SparseOnly,
                        group_idx as u16,
                        tiles_in_group,
                        is_ragged_tensor,
                        row_limit,
                        group_col_limit,
                        &cells,
                        &base_max_anchors,
                        false,
                    );
                    let cand_words = cand_sparse.total_words();
                    if cand_words < best_words {
                        best_words = cand_words;
                        best_non_primary = Some(cand_sparse);
                    }
                }

                let mut best = if let Some(non_primary) = best_non_primary {
                    stripe_has_non_primary = true;
                    stripe_non_primary_saved_words += primary_words - best_words;
                    stripe_primary_fallbacks.push((group_idx, primary_cand));
                    non_primary
                } else {
                    primary_cand
                };
                stripe_modes.push(best.mode);

                for local_tile in 0..tiles_in_group {
                    stripe_tile_buf1.push(std::mem::take(&mut best.tile_buf1_words[local_tile]));
                    stripe_tile_buf2.push(std::mem::take(&mut best.tile_buf2_words[local_tile]));
                }
                stripe_deep_groups_by_sb.push(best.deep_band_groups);
            }

            EncodedRowTileStripe {
                superblock_modes: stripe_modes,
                has_non_primary_mode: stripe_has_non_primary,
                primary_total_words: stripe_primary_total_words,
                non_primary_saved_words: stripe_non_primary_saved_words,
                primary_fallbacks: stripe_primary_fallbacks,
                tile_buf1_words: stripe_tile_buf1,
                tile_buf2_words: stripe_tile_buf2,
                deep_band_groups_by_sb: stripe_deep_groups_by_sb,
                nonfinite_entries: stripe_nonfinite,
            }
        })
        .collect();

    // Only emit tensor-wide `BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS` when total non-primary savings
    // strictly exceed `mode_dir_words_cost` AND either (a) save > 5% of total tensor words OR
    // (b) `PrimaryDense` alone would not strictly shrink below 16.0 bpw (`total_primary_words * 2 >= total_elems`).
    // Prevents tiny (< 2%) Mode-1 pockets (e.g., L1..L4 `gate_proj` saving <= 4.4 MiB total) from
    // disabling sibling `{gate,up}` row-stacking and adding double-band Pass 1A / Draft overhead,
    // while keeping Mode 1/2/3 100% active on genuinely bimodal, heavy-tail, and sparse tensors.
    let mode_dir_words_cost = ceil_div(num_experts * row_tiles * num_groups, 16);
    let total_primary_words: usize = encoded_stripes
        .iter()
        .map(|stripe| stripe.primary_total_words)
        .sum();
    let total_non_primary_saved_words: usize = encoded_stripes
        .iter()
        .map(|stripe| stripe.non_primary_saved_words)
        .sum();
    let total_elements = num_experts * row_count * col_count;
    let primary_needs_multimode_for_shrink = total_primary_words.saturating_mul(2) >= total_elements;
    let multimode_worth_runtime_cost = total_non_primary_saved_words > mode_dir_words_cost
        && (primary_needs_multimode_for_shrink
            || total_non_primary_saved_words.saturating_mul(20) > total_primary_words);
    if !multimode_worth_runtime_cost {
        for stripe in &mut encoded_stripes {
            if !stripe.has_non_primary_mode {
                continue;
            }
            for (group_idx, mut primary_sb) in stripe.primary_fallbacks.drain(..) {
                let first_blk64 = group_idx * group_k_blocks;
                let tiles_in_group = (num_blk64 - first_blk64).min(group_k_blocks);
                stripe.superblock_modes[group_idx] = SuperblockMode::PrimaryDense;
                for local_tile in 0..tiles_in_group {
                    stripe.tile_buf1_words[first_blk64 + local_tile] =
                        std::mem::take(&mut primary_sb.tile_buf1_words[local_tile]);
                    stripe.tile_buf2_words[first_blk64 + local_tile] =
                        std::mem::take(&mut primary_sb.tile_buf2_words[local_tile]);
                }
                stripe.deep_band_groups_by_sb[group_idx] = primary_sb.deep_band_groups;
            }
            stripe.has_non_primary_mode = false;
        }
    }

    let total_words1: usize = encoded_stripes
        .iter()
        .flat_map(|stripe| stripe.tile_buf1_words.iter())
        .map(Vec::len)
        .sum();
    let total_words2: usize = encoded_stripes
        .iter()
        .flat_map(|stripe| stripe.tile_buf2_words.iter())
        .map(Vec::len)
        .sum();
    let mut tile_off1: Vec<u32> = Vec::with_capacity(total_tiles + 1);
    let mut tiles_data1: Vec<u32> = Vec::with_capacity(total_words1);
    let mut tile_off2: Vec<u32> = Vec::with_capacity(total_tiles + 1);
    let mut tiles_data2: Vec<u32> = Vec::with_capacity(total_words2);
    let mut superblock_modes: Vec<SuperblockMode> =
        Vec::with_capacity(num_experts * row_tiles * num_groups);
    let mut has_non_primary_mode = false;
    let mut nonfinite_entries: Vec<(u32, u32, u16)> = Vec::new();
    let mut per_row_tile_deep_groups: Vec<Vec<DeepBandGroup>> =
        Vec::with_capacity(num_experts * row_tiles);
    let mut total_deep_band_groups = 0usize;

    for stripe in encoded_stripes {
        if stripe.has_non_primary_mode {
            has_non_primary_mode = true;
        }
        superblock_modes.extend(stripe.superblock_modes);
        for (buf1_words, buf2_words) in stripe
            .tile_buf1_words
            .into_iter()
            .zip(stripe.tile_buf2_words.into_iter())
        {
            tile_off1.push(tiles_data1.len() as u32);
            tiles_data1.extend_from_slice(&buf1_words);
            tile_off2.push(tiles_data2.len() as u32);
            tiles_data2.extend_from_slice(&buf2_words);
        }
        let mut flat_deep_groups = Vec::new();
        for sb_groups in stripe.deep_band_groups_by_sb {
            flat_deep_groups.extend(sb_groups);
        }
        total_deep_band_groups += flat_deep_groups.len();
        per_row_tile_deep_groups.push(flat_deep_groups);
        nonfinite_entries.extend(stripe.nonfinite_entries);
    }

    tile_off1.push(tiles_data1.len() as u32);
    tile_off2.push(tiles_data2.len() as u32);

    let has_deep_bands = total_deep_band_groups > 0;
    let has_nonfinite = !nonfinite_entries.is_empty();

    let mut flags = BUF1_FLAG_SUBTRACTIVE_SEVEN_OCTAVE
        | encode_group_k_blocks_flag(group_k_blocks as u32);
    if encode_options.has_column_shift {
        flags |= BUF1_FLAG_HAS_COLUMN_SHIFT;
    }
    if num_experts > 1 {
        flags |= BUF1_FLAG_IS_MOE_3D;
    }
    if has_non_primary_mode {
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

    // Assemble Buffer 1 (`weight_buf1_u32`).
    let tile_off1_word_off = SubtractiveSevenOctaveBuffer1Header::WORD_COUNT as u32;
    let tiles_data1_word_off = tile_off1_word_off + tile_off1.len() as u32;
    let mut cursor1 = tiles_data1_word_off + tiles_data1.len() as u32 + 2; // +2 trailing 0u sentinels

    let superblock_mode_dir_word_off = if has_non_primary_mode {
        let off = cursor1;
        cursor1 += ceil_div(superblock_modes.len(), 16) as u32;
        off
    } else {
        0u32
    };

    let expert_desc_word_off = if num_experts > 1 {
        let off = cursor1;
        cursor1 += (num_experts * 2) as u32;
        off
    } else {
        ABSENT_WORD_OFF
    };

    let nonfinite_table_word_off = if has_nonfinite {
        let off = cursor1;
        cursor1 += 1 + (nonfinite_entries.len() * 3) as u32;
        off
    } else {
        ABSENT_WORD_OFF
    };

    let header1 = SubtractiveSevenOctaveBuffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: FormatId::Bf16SubtractiveSevenOctave.as_u32(),
        flags,
        orig_m: row_count as u32,
        orig_k: col_count as u32,
        num_experts: num_experts as u32,
        tile_off_word_off: tile_off1_word_off,
        tiles_data_word_off: tiles_data1_word_off,
        unused_slot8_word_off: ABSENT_WORD_OFF,
        nonfinite_table_word_off,
        expert_desc_word_off,
        funnel_norms_word_off: ABSENT_WORD_OFF,
        nonfinite_entry_count: if has_nonfinite {
            nonfinite_entries.len() as u32
        } else {
            0u32
        },
        zero_finite_csr_sentinel: 0u32,
        total_tiles: total_tiles as u32,
        superblock_mode_dir_word_off,
    };
    let header1_words = header1.to_words();

    let mut buf1_u32 = Vec::with_capacity(cursor1 as usize + 1);
    buf1_u32.extend_from_slice(&header1_words);
    buf1_u32.extend_from_slice(&tile_off1);
    buf1_u32.extend_from_slice(&tiles_data1);
    buf1_u32.push(0u32);
    buf1_u32.push(0u32);

    if has_non_primary_mode {
        let mode_words_len = ceil_div(superblock_modes.len(), 16);
        let mut mode_words = vec![0u32; mode_words_len];
        for (idx, &mode) in superblock_modes.iter().enumerate() {
            mode_words[idx >> 4] |= (mode as u32) << ((idx & 15) * 2);
        }
        buf1_u32.extend_from_slice(&mode_words);
    }

    if num_experts > 1 {
        for expert_idx in 0..num_experts {
            buf1_u32.push((expert_idx * tiles_per_expert) as u32);
            buf1_u32.push((expert_idx * row_tiles) as u32);
        }
    }

    if has_nonfinite {
        buf1_u32.push(nonfinite_entries.len() as u32);
        for &(global_row, global_col, raw_bits) in &nonfinite_entries {
            buf1_u32.push(global_row);
            buf1_u32.push(global_col);
            buf1_u32.push(raw_bits as u32);
        }
    }

    buf1_u32.push(0u32); // Final trailing 0u sentinel word.

    // Assemble Buffer 2 (`weight_buf2_u32`).
    let tile_off2_word_off = SubtractiveSevenOctaveBuffer2Header::WORD_COUNT as u32;
    let tiles_data2_word_off = tile_off2_word_off + tile_off2.len() as u32;
    let after_tiles2 = tiles_data2_word_off + tiles_data2.len() as u32 + 2; // +2 trailing 0u sentinels

    let (deep_bands_dir_word_off, deep_bands_groups_word_off, deep_dir_words, deep_groups_words) =
        if has_deep_bands {
            let dir_off = after_tiles2;
            let dir_len = num_experts * row_tiles * 2;
            let groups_off = dir_off + dir_len as u32;
            let mut dir_words = Vec::with_capacity(dir_len);
            let mut groups_words = Vec::new();
            for row_tile_groups in &per_row_tile_deep_groups {
                let first_group_word_off = groups_off + groups_words.len() as u32;
                dir_words.push(first_group_word_off);
                dir_words.push(row_tile_groups.len() as u32);
                for group in row_tile_groups {
                    group.serialize_into_words(&mut groups_words);
                }
            }
            (dir_off, groups_off, dir_words, groups_words)
        } else {
            (ABSENT_WORD_OFF, ABSENT_WORD_OFF, Vec::new(), Vec::new())
        };

    let header2 = SubtractiveSevenOctaveBuffer2Header {
        magic_u32: BUFFER2_MAGIC_U32,
        format_id: FormatId::Bf16SubtractiveSevenOctave.as_u32(),
        tile_off_word_off: tile_off2_word_off,
        tiles_data_word_off: tiles_data2_word_off,
        deep_bands_dir_word_off,
        deep_bands_groups_word_off,
    };

    let mut buf2_u32 = Vec::with_capacity(
        after_tiles2 as usize + deep_dir_words.len() + deep_groups_words.len() + 1,
    );
    buf2_u32.extend_from_slice(&header2.to_words());
    buf2_u32.extend_from_slice(&tile_off2);
    buf2_u32.extend_from_slice(&tiles_data2);
    buf2_u32.push(0u32);
    buf2_u32.push(0u32);
    buf2_u32.extend_from_slice(&deep_dir_words);
    buf2_u32.extend_from_slice(&deep_groups_words);
    buf2_u32.push(0u32); // Final trailing 0u sentinel word.

    Ok(EncodedBf16Buffers {
        buf1_u32,
        buf2_u32: Some(buf2_u32),
        header1: Buffer1Header::from_words(&header1_words)?,
        n_csr_entries: 0,
    })
}
