// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Offline strict `3`-pass Same-Sign Subtractive Radix-`128` (`4`-octave + `2`-adic trailing-zero)
//! `FP16` tensor encoder (`FormatId::Fp16SubtractiveFourOctave = 11`).
//!
//! Used by: `mod.rs`, `anchor_and_pack.rs`, `quantize_model.rs`.
//! Calls: `binary_format.rs`, `deep_bands.rs`, `mod.rs`.

use super::deep_bands::{build_fp16_deep_band_groups, DeepBandGroupFp16};
use super::{
    decode_fp16_anchor_u8, encode_fp16_anchor_u8, normalize_fp16_bits,
    try_encode_four_octave_magnitude, Fp16SuperblockMode, NormalizedFp16, SuperblockCellFp16,
    DEFAULT_SUPERBLOCK_K_BLOCKS, FP16_ANCHOR_EXP_MAX, FP16_ANCHOR_EXP_MIN,
    FP16_EMPTY_ROW_ANCHOR_EXP_U8,
};
use crate::next_gen_codec::anchor_and_pack::{Bf16EncodeOptions, EncodedBf16Buffers};
use crate::next_gen_codec::binary_format::{
    ceil_div, encode_group_k_blocks_flag, BitWriter, Buffer1Header, FormatId,
    SubtractiveFourOctaveFp16Buffer1Header, SubtractiveFourOctaveFp16Buffer2Header,
    ABSENT_WORD_OFF, BUF1_FLAG_HAS_COLUMN_SHIFT, BUF1_FLAG_HAS_DEEP_BANDS,
    BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, BUF1_FLAG_HAS_NONFINITE, BUF1_FLAG_IS_MOE_3D,
    BUF1_FLAG_RAGGED_ZERO_PAD, BUF1_FLAG_SUBTRACTIVE_SEVEN_OCTAVE, BUFFER1_MAGIC_U32,
    BUFFER2_MAGIC_U32, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};
use rayon::prelude::*;

/// Candidate encoded payload for one `[16 x (group_k_blocks * 64)]` FP16 super-block.
struct EncodedSuperblockFp16 {
    mode: Fp16SuperblockMode,
    tile_buf1_words: Vec<Vec<u32>>,
    tile_buf2_words: Vec<Vec<u32>>,
    deep_band_groups: Vec<DeepBandGroupFp16>,
}

impl EncodedSuperblockFp16 {
    fn total_words(&self) -> usize {
        let buf1_word_count: usize = self.tile_buf1_words.iter().map(Vec::len).sum();
        let buf2_word_count: usize = self.tile_buf2_words.iter().map(Vec::len).sum();
        let deep_band_word_count: usize = self
            .deep_band_groups
            .iter()
            .map(DeepBandGroupFp16::serialized_word_count)
            .sum();
        buf1_word_count + buf2_word_count + deep_band_word_count
    }
}

/// Clamp `column_shifts_i8` so every finite non-zero FP16 weight keeps
/// `effective_exp - col_shift in [FP16_ANCHOR_EXP_MIN..=FP16_ANCHOR_EXP_MAX]`.
fn clamp_fp16_column_shifts(weights_fp16: &[u16], row_count: usize, col_count: usize, shifts: &mut [i8]) {
    for col_idx in 0..col_count {
        let mut sh = shifts[col_idx] as i32;
        for row_idx in 0..row_count {
            if let NormalizedFp16::FiniteNonZero { effective_exp, .. } =
                normalize_fp16_bits(weights_fp16[row_idx * col_count + col_idx])
            {
                let max_sh = effective_exp - FP16_ANCHOR_EXP_MIN;
                let min_sh = effective_exp - FP16_ANCHOR_EXP_MAX;
                if sh > max_sh {
                    sh = max_sh;
                }
                if sh < min_sh {
                    sh = min_sh;
                }
            }
        }
        shifts[col_idx] = sh.clamp(-127, 127) as i8;
    }
}

/// Encode dense `Buffer 1` and `Buffer 2` words for one `[16 x 64]` tile inside an FP16 super-block.
#[allow(clippy::too_many_arguments)]
fn pack_dense_subtile_fp16(
    mode: Fp16SuperblockMode,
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
                        FP16_EMPTY_ROW_ANCHOR_EXP_U8
                    };
                    packed |= (anchor_u8 as u32) << (byte_idx * 8);
                }
                buf1_words.push(packed);
            }
        }
    }

    let nibble_word_count = ceil_div(valid_count, 8);
    let pair43_word_count = ceil_div(valid_count, 16);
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

    // Buffer 2: dense residual_low_nibble (4b), dense residual_pair43 (2b), dense residual_bit2 (1b),
    // plus 2 escape-free sparse 1-bit streams: bit1 (eff_q < 16) and bit0 (eff_q < 8).
    let mut residual_nibble_words = vec![0u32; nibble_word_count];
    let mut residual_pair43_words = vec![0u32; pair43_word_count];
    let mut residual_bit2_words = vec![0u32; sign_word_count];
    let mut residual_bit1_stream = BitWriter::new();
    let mut residual_bit0_stream = BitWriter::new();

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

                let pair43_val = ((residual_9bit >> 3) & 0x3) as u32;
                residual_pair43_words[elem_idx >> 4] |= pair43_val << ((elem_idx & 15) * 2);

                let bit2_val = ((residual_9bit >> 2) & 1) as u32;
                if bit2_val != 0 {
                    residual_bit2_words[elem_idx >> 5] |= 1u32 << (elem_idx & 31);
                }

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
                    residual_bit1_stream.push_bits(((residual_9bit >> 1) & 1) as u32, 1);
                }
                if effective_quotient < 8 {
                    residual_bit0_stream.push_bits((residual_9bit & 1) as u32, 1);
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

    // Buffer 2 tile body: [micro_header] -> [residual_low_nibble] -> [residual_pair43] -> [residual_bit2]
    //                  -> [bit1_stream] -> [bit0_stream]
    let bit1_words = residual_bit1_stream.into_words();
    let bit0_words = residual_bit0_stream.into_words();
    debug_assert!(bit1_words.len() <= 255);
    debug_assert!(bit0_words.len() <= 255);

    let micro_header = (bit1_words.len() as u32) | ((bit0_words.len() as u32) << 8);
    buf2_words.push(micro_header);
    buf2_words.extend_from_slice(&residual_nibble_words);
    buf2_words.extend_from_slice(&residual_pair43_words);
    buf2_words.extend_from_slice(&residual_bit2_words);
    buf2_words.extend_from_slice(&bit1_words);
    buf2_words.extend_from_slice(&bit0_words);

    (buf1_words, buf2_words)
}

/// Exact variable-stream bit cost (`5 * escape + bit1 + bit0`) for a single `4`-octave magnitude.
#[inline]
fn four_octave_magnitude_var_bits(magnitude: u32) -> usize {
    let rounded_quotient = (magnitude + 256) >> 9;
    let residual_9bit = (magnitude as i32) - ((rounded_quotient as i32) << 9);
    let residual_low_nibble = ((residual_9bit >> 5) & 0xF) as u32;
    let residual_is_negative = (residual_low_nibble >> 3) & 1;
    let effective_quotient = (rounded_quotient << 1) - residual_is_negative;
    usize::from(rounded_quotient >= 15) * 5
        + usize::from(effective_quotient < 16)
        + usize::from(effective_quotient < 8)
}

/// Evaluate variable-stream bit cost (`5 * escape_count + bit1_count + bit0_count`) and remaining
/// out-of-band count for one super-block row encoded under `anchor_exp`.
fn evaluate_fp16_row_anchor_cost(
    cells: &[SuperblockCellFp16],
    remaining_mask: &[bool],
    row_local: usize,
    group_col_limit: usize,
    anchor_exp: i32,
) -> (usize, usize) {
    let mut var_bits = 0usize;
    let mut rem_count = 0usize;
    for col_in_group in 0..group_col_limit {
        let idx = row_local * group_col_limit + col_in_group;
        if !remaining_mask[idx] {
            continue;
        }
        let cell = cells[idx];
        if let Some(magnitude) = try_encode_four_octave_magnitude(
            anchor_exp,
            cell.shifted_effective_exp,
            cell.normalized_mantissa10,
        ) {
            var_bits += four_octave_magnitude_var_bits(magnitude);
        } else {
            rem_count += 1;
        }
    }
    (var_bits, rem_count)
}

/// Evaluate exact `2`-band (`DualDense`) variable-stream bit cost and remaining `deep_bands` count
/// for one super-block row with anchor offsets `(offset0, offset1)` in `{0, 1}`.
fn evaluate_fp16_row_dual_band_cost(
    cells: &[SuperblockCellFp16],
    remaining_mask: &[bool],
    row_local: usize,
    group_col_limit: usize,
    base_exp0: i32,
    offset0: i32,
    offset1: i32,
) -> Option<(usize, usize)> {
    let anchor_exp0 = base_exp0 + offset0;
    if anchor_exp0 > FP16_ANCHOR_EXP_MAX {
        return None;
    }
    let mut var_bits = 0usize;
    let mut max_rem_exp = i32::MIN;
    let mut rem_count = 0usize;
    for col_in_group in 0..group_col_limit {
        let idx = row_local * group_col_limit + col_in_group;
        if !remaining_mask[idx] {
            continue;
        }
        let cell = cells[idx];
        if let Some(magnitude) = try_encode_four_octave_magnitude(
            anchor_exp0,
            cell.shifted_effective_exp,
            cell.normalized_mantissa10,
        ) {
            var_bits += four_octave_magnitude_var_bits(magnitude);
        } else {
            rem_count += 1;
            if cell.shifted_effective_exp > max_rem_exp {
                max_rem_exp = cell.shifted_effective_exp;
            }
        }
    }
    if rem_count == 0 {
        return if offset1 == 0 { Some((var_bits, 0)) } else { None };
    }
    let anchor_exp1 = max_rem_exp + offset1;
    if anchor_exp1 > FP16_ANCHOR_EXP_MAX {
        return None;
    }
    let mut deep_count = 0usize;
    for col_in_group in 0..group_col_limit {
        let idx = row_local * group_col_limit + col_in_group;
        if !remaining_mask[idx] {
            continue;
        }
        let cell = cells[idx];
        if try_encode_four_octave_magnitude(
            anchor_exp0,
            cell.shifted_effective_exp,
            cell.normalized_mantissa10,
        )
        .is_some()
        {
            continue;
        }
        if let Some(magnitude) = try_encode_four_octave_magnitude(
            anchor_exp1,
            cell.shifted_effective_exp,
            cell.normalized_mantissa10,
        ) {
            var_bits += four_octave_magnitude_var_bits(magnitude);
        } else {
            deep_count += 1;
        }
    }
    Some((var_bits, deep_count))
}

/// Encode one `[16 x (group_k_blocks * 64)]` FP16 super-block under a specific `SuperblockMode`.
#[allow(clippy::too_many_arguments)]
fn encode_superblock_candidate_fp16(
    mode: Fp16SuperblockMode,
    group_idx: u16,
    tiles_in_group: usize,
    is_ragged_tensor: bool,
    row_limit: usize,
    group_col_limit: usize,
    cells: &[SuperblockCellFp16],
    base_max_anchors: &[u8; TILE_ROWS],
    use_modal_primary_anchor: bool,
) -> EncodedSuperblockFp16 {
    let cell_count = row_limit * group_col_limit;

    if mode == Fp16SuperblockMode::SparseOnly {
        let mut remaining_mask = vec![false; cell_count];
        for (idx, cell) in cells.iter().enumerate() {
            remaining_mask[idx] = cell.is_finite_nonzero;
        }
        let deep_band_groups = build_fp16_deep_band_groups(
            group_idx,
            row_limit,
            group_col_limit,
            cells,
            &mut remaining_mask,
            base_max_anchors,
            true,
            true,
        );
        return EncodedSuperblockFp16 {
            mode,
            tile_buf1_words: vec![Vec::new(); tiles_in_group],
            tile_buf2_words: vec![Vec::new(); tiles_in_group],
            deep_band_groups,
        };
    }

    let num_bands = mode.anchor_band_count();
    let mut anchor_bands: Vec<[u8; TILE_ROWS]> =
        vec![[FP16_EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS]; num_bands];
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

    let mut dual_band1_offsets = [0i32; TILE_ROWS];
    for band_idx in 0..num_bands {
        for row_local in 0..row_limit {
            let chosen_anchor = if band_idx == 0 {
                if use_modal_primary_anchor && mode == Fp16SuperblockMode::PrimaryDense {
                    let mut best_anchor = base_max_anchors[row_local];
                    let mut best_count = 0usize;
                    let mut seen_anchors = [false; 255];
                    for col_in_group in 0..group_col_limit {
                        let idx = row_local * group_col_limit + col_in_group;
                        if !remaining_mask[idx] {
                            continue;
                        }
                        let cand_u8 = encode_fp16_anchor_u8(cells[idx].shifted_effective_exp) as usize;
                        if seen_anchors[cand_u8] {
                            continue;
                        }
                        seen_anchors[cand_u8] = true;
                        let cand_exp = decode_fp16_anchor_u8(cand_u8 as u8);
                        let mut count = 0usize;
                        for scan_col in 0..group_col_limit {
                            let scan_idx = row_local * group_col_limit + scan_col;
                            if remaining_mask[scan_idx]
                                && try_encode_four_octave_magnitude(
                                    cand_exp,
                                    cells[scan_idx].shifted_effective_exp,
                                    cells[scan_idx].normalized_mantissa10,
                                )
                                .is_some()
                            {
                                count += 1;
                            }
                        }
                        if count > best_count {
                            best_count = count;
                            best_anchor = cand_u8 as u8;
                        }
                    }
                    best_anchor
                } else if base_max_anchors[row_local] == FP16_EMPTY_ROW_ANCHOR_EXP_U8 {
                    FP16_EMPTY_ROW_ANCHOR_EXP_U8
                } else if mode == Fp16SuperblockMode::DualDense {
                    // Escape-minimizing biased anchor search over `(offset0, offset1) in {0, 1}^2`,
                    // strictly never increasing `deep_bands` entry count (`deep_cand <= deep_base`).
                    let base_exp0 = decode_fp16_anchor_u8(base_max_anchors[row_local]);
                    let (mut best_bits, base_deep) = evaluate_fp16_row_dual_band_cost(
                        cells,
                        &remaining_mask,
                        row_local,
                        group_col_limit,
                        base_exp0,
                        0,
                        0,
                    )
                    .unwrap_or((usize::MAX, usize::MAX));
                    let mut best_off0 = 0i32;
                    let mut best_off1 = 0i32;
                    for off0 in [0i32, 1i32] {
                        for off1 in [0i32, 1i32] {
                            if off0 == 0 && off1 == 0 {
                                continue;
                            }
                            if let Some((cand_bits, cand_deep)) = evaluate_fp16_row_dual_band_cost(
                                cells,
                                &remaining_mask,
                                row_local,
                                group_col_limit,
                                base_exp0,
                                off0,
                                off1,
                            ) {
                                if cand_deep <= base_deep && cand_bits < best_bits {
                                    best_bits = cand_bits;
                                    best_off0 = off0;
                                    best_off1 = off1;
                                }
                            }
                        }
                    }
                    dual_band1_offsets[row_local] = best_off1;
                    encode_fp16_anchor_u8(base_exp0 + best_off0)
                } else if mode == Fp16SuperblockMode::PrimaryDense {
                    let base_exp0 = decode_fp16_anchor_u8(base_max_anchors[row_local]);
                    if base_exp0 < FP16_ANCHOR_EXP_MAX {
                        let (base_bits, base_rem) = evaluate_fp16_row_anchor_cost(
                            cells,
                            &remaining_mask,
                            row_local,
                            group_col_limit,
                            base_exp0,
                        );
                        let (cand_bits, cand_rem) = evaluate_fp16_row_anchor_cost(
                            cells,
                            &remaining_mask,
                            row_local,
                            group_col_limit,
                            base_exp0 + 1,
                        );
                        if cand_rem <= base_rem && cand_bits < base_bits {
                            encode_fp16_anchor_u8(base_exp0 + 1)
                        } else {
                            base_max_anchors[row_local]
                        }
                    } else {
                        base_max_anchors[row_local]
                    }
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
                    FP16_EMPTY_ROW_ANCHOR_EXP_U8
                } else if mode == Fp16SuperblockMode::DualDense && band_idx == 1 {
                    encode_fp16_anchor_u8(max_rem_exp + dual_band1_offsets[row_local])
                } else if band_idx + 1 == num_bands && max_rem_exp < FP16_ANCHOR_EXP_MAX {
                    let (base_bits, base_rem) = evaluate_fp16_row_anchor_cost(
                        cells,
                        &remaining_mask,
                        row_local,
                        group_col_limit,
                        max_rem_exp,
                    );
                    let (cand_bits, cand_rem) = evaluate_fp16_row_anchor_cost(
                        cells,
                        &remaining_mask,
                        row_local,
                        group_col_limit,
                        max_rem_exp + 1,
                    );
                    if cand_rem <= base_rem && cand_bits < base_bits {
                        encode_fp16_anchor_u8(max_rem_exp + 1)
                    } else {
                        encode_fp16_anchor_u8(max_rem_exp)
                    }
                } else {
                    encode_fp16_anchor_u8(max_rem_exp)
                }
            };

            anchor_bands[band_idx][row_local] = chosen_anchor;
            if chosen_anchor == FP16_EMPTY_ROW_ANCHOR_EXP_U8 {
                continue;
            }
            let anchor_exp = decode_fp16_anchor_u8(chosen_anchor);
            for col_in_group in 0..group_col_limit {
                let idx = row_local * group_col_limit + col_in_group;
                if !remaining_mask[idx] {
                    continue;
                }
                let cell = cells[idx];
                if let Some(magnitude) = try_encode_four_octave_magnitude(
                    anchor_exp,
                    cell.shifted_effective_exp,
                    cell.normalized_mantissa10,
                ) {
                    dense_signs[idx] = cell.sign_bit;
                    dense_magnitudes[idx] = magnitude;
                    dense_band_ids[idx] = band_idx as u8;
                    remaining_mask[idx] = false;
                }
            }
        }
    }

    let use_explicit_modal = use_modal_primary_anchor || mode != Fp16SuperblockMode::PrimaryDense;
    let deep_band_groups = build_fp16_deep_band_groups(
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
        let (subtile_buf1_words, subtile_buf2_words) = pack_dense_subtile_fp16(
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

    EncodedSuperblockFp16 {
        mode,
        tile_buf1_words,
        tile_buf2_words,
        deep_band_groups,
    }
}

/// Encode any `2D [row_count, col_count]` (`num_experts == 1`) or `3D [num_experts, row_count, col_count]`
/// `FP16` tensor using strict `3`-pass Same-Sign Subtractive Radix-`128` (`FormatId::Fp16SubtractiveFourOctave = 11`).
pub fn encode_fp16_subtractive_four_octave_tensor(
    weights_fp16: &[u16],
    num_experts: usize,
    row_count: usize,
    col_count: usize,
    column_shifts_i8: &[i8],
    encode_options: Bf16EncodeOptions,
) -> Result<EncodedBf16Buffers, String> {
    if num_experts == 0 || row_count == 0 || col_count == 0 {
        return Err(format!(
            "Invalid zero dimension for Fp16SubtractiveFourOctave: E={num_experts}, M={row_count}, K={col_count}"
        ));
    }
    if weights_fp16.len() != num_experts * row_count * col_count {
        return Err(format!(
            "Fp16SubtractiveFourOctave weight length mismatch: got {}, expected {}",
            weights_fp16.len(),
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
            "Fp16SubtractiveFourOctave column_shifts_i8 len {} != E*K ({}) or shared K ({})",
            column_shifts_i8.len(),
            num_experts * col_count,
            col_count
        ));
    }

    let mut safe_shifts_storage: Vec<i8> = if encode_options.has_column_shift {
        column_shifts_i8.to_vec()
    } else {
        Vec::new()
    };
    if encode_options.has_column_shift {
        if shared_shift_1d {
            clamp_fp16_column_shifts(
                weights_fp16,
                num_experts * row_count,
                col_count,
                &mut safe_shifts_storage,
            );
        } else {
            for expert_idx in 0..num_experts {
                let expert_w = &weights_fp16
                    [expert_idx * row_count * col_count..(expert_idx + 1) * row_count * col_count];
                let expert_sh =
                    &mut safe_shifts_storage[expert_idx * col_count..(expert_idx + 1) * col_count];
                clamp_fp16_column_shifts(expert_w, row_count, col_count, expert_sh);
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

    struct EncodedRowTileStripeFp16 {
        superblock_modes: Vec<Fp16SuperblockMode>,
        has_non_primary_mode: bool,
        primary_total_words: usize,
        non_primary_saved_words: usize,
        primary_fallbacks: Vec<(usize, EncodedSuperblockFp16)>,
        tile_buf1_words: Vec<Vec<u32>>,
        tile_buf2_words: Vec<Vec<u32>>,
        deep_band_groups_by_sb: Vec<Vec<DeepBandGroupFp16>>,
        nonfinite_entries: Vec<(u32, u32, u16)>,
    }

    let mut encoded_stripes: Vec<EncodedRowTileStripeFp16> = (0..(num_experts * row_tiles))
        .into_par_iter()
        .map(|global_row_tile_idx| {
            let expert_idx = global_row_tile_idx / row_tiles;
            let row_tile_idx = global_row_tile_idx % row_tiles;
            let expert_weights = &weights_fp16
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
            let mut stripe_primary_fallbacks: Vec<(usize, EncodedSuperblockFp16)> = Vec::new();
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

                let mut cells = vec![SuperblockCellFp16::ZERO_POS; valid_cell_count];
                let mut base_max_anchors = [FP16_EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS];
                let mut nonzero_count = 0usize;
                let mut band2_plus_count = 0usize;
                let mut fit_16_octave_count = 0usize;

                for row_local in 0..row_limit {
                    let global_row_in_expert = row_base + row_local;
                    let row_slice = &expert_weights
                        [global_row_in_expert * col_count..(global_row_in_expert + 1) * col_count];
                    let mut max_shifted_exp = i32::MIN;

                    for col_in_group in 0..group_col_limit {
                        let global_col = group_col_start + col_in_group;
                        let raw_bits = row_slice[global_col];
                        let cell_idx = row_local * group_col_limit + col_in_group;
                        match normalize_fp16_bits(raw_bits) {
                            NormalizedFp16::Zero { sign_bit } => {
                                cells[cell_idx] = SuperblockCellFp16 {
                                    sign_bit,
                                    shifted_effective_exp: i32::MIN,
                                    normalized_mantissa10: 0,
                                    is_finite_nonzero: false,
                                };
                            }
                            NormalizedFp16::FiniteNonZero {
                                sign_bit,
                                effective_exp,
                                normalized_mantissa10,
                            } => {
                                let col_shift = if expert_shifts.is_empty() {
                                    0i32
                                } else {
                                    expert_shifts[global_col] as i32
                                };
                                let shifted_exp = effective_exp - col_shift;
                                debug_assert!(
                                    (FP16_ANCHOR_EXP_MIN..=FP16_ANCHOR_EXP_MAX).contains(&shifted_exp),
                                    "shifted_effective_exp={shifted_exp} out of FP16 anchor range"
                                );
                                if shifted_exp > max_shifted_exp {
                                    max_shifted_exp = shifted_exp;
                                }
                                nonzero_count += 1;
                                cells[cell_idx] = SuperblockCellFp16 {
                                    sign_bit,
                                    shifted_effective_exp: shifted_exp,
                                    normalized_mantissa10,
                                    is_finite_nonzero: true,
                                };
                            }
                            NormalizedFp16::NonFinite { raw_bits } => {
                                stripe_nonfinite.push((
                                    (expert_idx * row_count + global_row_in_expert) as u32,
                                    global_col as u32,
                                    raw_bits,
                                ));
                                cells[cell_idx] = SuperblockCellFp16::ZERO_POS;
                            }
                        }
                    }

                    if max_shifted_exp != i32::MIN {
                        let anchor_u8 = encode_fp16_anchor_u8(max_shifted_exp);
                        base_max_anchors[row_local] = anchor_u8;
                        let anchor_exp = decode_fp16_anchor_u8(anchor_u8);
                        for col_in_group in 0..group_col_limit {
                            let cell_idx = row_local * group_col_limit + col_in_group;
                            let cell = cells[cell_idx];
                            if !cell.is_finite_nonzero {
                                continue;
                            }
                            if try_encode_four_octave_magnitude(
                                anchor_exp,
                                cell.shifted_effective_exp,
                                cell.normalized_mantissa10,
                            )
                            .is_none()
                            {
                                band2_plus_count += 1;
                            }
                            let delta = anchor_exp - cell.shifted_effective_exp;
                            if (0..=15).contains(&delta) {
                                fit_16_octave_count += 1;
                            }
                        }
                    }
                }

                // Pathological Upper-Spike Guard: use Modal Band-1 Anchor if < 80% fit inside 16 octaves.
                let use_modal_primary_anchor =
                    nonzero_count > 0 && fit_16_octave_count * 100 < nonzero_count * 80;

                let primary_cand = encode_superblock_candidate_fp16(
                    Fp16SuperblockMode::PrimaryDense,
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
                let mut best_non_primary: Option<EncodedSuperblockFp16> = None;
                let mut best_words = primary_words;

                // Evaluate Mode 1 (DualDense, 8 octaves) and Mode 2 (QuadDense, 16 octaves)
                // whenever > 5% of elements fall outside Band 0 (typical for 4-octave FP16).
                if !use_modal_primary_anchor && band2_plus_count * 20 > valid_cell_count {
                    for cand_mode in [Fp16SuperblockMode::DualDense, Fp16SuperblockMode::QuadDense] {
                        let cand = encode_superblock_candidate_fp16(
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

                // Evaluate Mode 3 (SparseOnly) when <= 60% non-zero (including all-zero tiles).
                if nonzero_count * 10 <= valid_cell_count * 6 {
                    let cand_sparse = encode_superblock_candidate_fp16(
                        Fp16SuperblockMode::SparseOnly,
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

            EncodedRowTileStripeFp16 {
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
            || total_non_primary_saved_words.saturating_mul(100) > total_primary_words);
    if !multimode_worth_runtime_cost {
        for stripe in &mut encoded_stripes {
            if !stripe.has_non_primary_mode {
                continue;
            }
            for (group_idx, mut primary_sb) in stripe.primary_fallbacks.drain(..) {
                let first_blk64 = group_idx * group_k_blocks;
                let tiles_in_group = (num_blk64 - first_blk64).min(group_k_blocks);
                stripe.superblock_modes[group_idx] = Fp16SuperblockMode::PrimaryDense;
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
    let mut superblock_modes: Vec<Fp16SuperblockMode> =
        Vec::with_capacity(num_experts * row_tiles * num_groups);
    let mut has_non_primary_mode = false;
    let mut nonfinite_entries: Vec<(u32, u32, u16)> = Vec::new();
    let mut per_row_tile_deep_groups: Vec<Vec<DeepBandGroupFp16>> =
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
    let tile_off1_word_off = SubtractiveFourOctaveFp16Buffer1Header::WORD_COUNT as u32;
    let tiles_data1_word_off = tile_off1_word_off + tile_off1.len() as u32;
    let mut cursor1 = tiles_data1_word_off + tiles_data1.len() as u32 + 2;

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

    let header1 = SubtractiveFourOctaveFp16Buffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: FormatId::Fp16SubtractiveFourOctave.as_u32(),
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

    buf1_u32.push(0u32);

    // Assemble Buffer 2 (`weight_buf2_u32`).
    let tile_off2_word_off = SubtractiveFourOctaveFp16Buffer2Header::WORD_COUNT as u32;
    let tiles_data2_word_off = tile_off2_word_off + tile_off2.len() as u32;
    let after_tiles2 = tiles_data2_word_off + tiles_data2.len() as u32 + 2;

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

    let header2 = SubtractiveFourOctaveFp16Buffer2Header {
        magic_u32: BUFFER2_MAGIC_U32,
        format_id: FormatId::Fp16SubtractiveFourOctave.as_u32(),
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
    buf2_u32.push(0u32);

    Ok(EncodedBf16Buffers {
        buf1_u32,
        buf2_u32: Some(buf2_u32),
        header1: Buffer1Header::from_words(&header1_words)?,
        n_csr_entries: 0,
    })
}
