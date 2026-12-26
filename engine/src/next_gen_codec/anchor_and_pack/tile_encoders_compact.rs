// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Compact 4-lane SWAR `[16 x 64]` BF16 tile encoders: `Format 4` single-buffer Direct
//! (`Bf16Swar4Lane12OctDirect`) and Mode-A `Format 1` 4-lane SWAR Split-Draft, plus
//! minimum-bit Mode-A anchor selection.
//!
//! Used by: `anchor_and_pack/tensor_encoder.rs`.
//! Calls: `binary_format`.

use super::EncodedTile;
use crate::next_gen_codec::binary_format::{
    bf16_unpack, BitWriter, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};

/// Encode one `[16 x 64]` tile in `Format 4` (`Bf16Swar4Lane12OctDirect`):
/// - `word[0..7]`: `32 B` Mode-B header (`row_anchor_biased_u8[16]`, `zero_esc_mask32`,
///   `has_shifted_tail_mask`, `has_six_octave_tail_mask`, `use_delta4_mask16`)
/// - `word[8..263]`: SoA `ms_plane[8][32]` (`g in 0..8`, `lane in 0..32`), `byte_j = (sign_j << 7) | mant7_j`
/// - `word[264..327]`: SoA `sh_plane[2][32]` (`ew0` for `g=0..3`, `ew1` for `g=4..7`), `sh_code2` at
///   bits `[8*j + 2*(g&3) + 1 : 8*j + 2*(g&3)]` (`3 - delta` for `delta in {1,2,3}`, `3` for escape)
/// - `word[328..]`: `[submask]` across `lane = 0..31` in `esc_ew0` LSB->MSB then `esc_ew1` LSB->MSB order,
///   word-aligned to `u32`, followed by `3`-bit `[ext3]` in the exact same order.
///
/// Backed formally by `BitLock.NextGenLosslessOperational.format4_swar_4lane_bijection_and_tile_bytes_exact`.
pub(super) fn encode_single_bf16_tile_format4(
    weights: &[u16],
    m: usize,
    k: usize,
    base_row: usize,
    base_col: usize,
    col_shifts: &[i8],
) -> EncodedTile {
    const BIAS_OFFSET: i32 = 8;
    const MAX_DELTA: i32 = 10;
    const EXT_BITS: u32 = 3;

    let mut row_anchors_biased = [135u8; TILE_ROWS];
    let mut use_delta4_mask16: u32 = 0;
    let mut zero_escape_mask32: u32 = 0;
    let mut has_shifted_tail_mask: u32 = 0;
    let mut has_six_octave_tail_mask: u32 = 0;

    let mut ms_plane = [0u32; 8 * 32];
    let mut sh_plane = [0u32; 2 * 32];
    let mut submask_bw = BitWriter::new();
    let mut ext_bw = BitWriter::new();
    let mut csr_entries: Vec<(usize, usize, u16)> = Vec::new();

    for r in 0..TILE_ROWS {
        let global_r = base_row + r;
        if global_r >= m {
            // Ragged M padding row: ms=0, ew0=ew1=0 -> esc_ew0=esc_ew1=0, zero_escape bit=1, 0 tail/CSR.
            row_anchors_biased[r] = 135;
            zero_escape_mask32 |= 1u32 << (2 * r);
            zero_escape_mask32 |= 1u32 << (2 * r + 1);
            continue;
        }

        let row_slice = &weights[global_r * k..(global_r + 1) * k];

        let mut e_max_adj: Option<i32> = None;
        for c in 0..TILE_COLS {
            let global_c = base_col + c;
            if global_c >= k {
                break;
            }
            let raw = row_slice[global_c];
            let (_, exp, _) = bf16_unpack(raw);
            if (1..=254).contains(&exp) {
                let sh = if col_shifts.is_empty() {
                    0i32
                } else {
                    col_shifts[global_c] as i32
                };
                let adj = (exp as i32) - sh;
                e_max_adj = Some(match e_max_adj {
                    Some(prev) => prev.max(adj),
                    None => adj,
                });
            }
        }

        let (e_anchor, use_d4) = match e_max_adj {
            None => (127i32, false),
            Some(emax) => {
                let mut best_cost: Option<u32> = None;
                let mut best_cfg = ((emax + 1).clamp(-8, 247), false);
                let mut seen = [i32::MIN; 6];
                let mut seen_len = 0usize;

                for raw_cand in (emax - 4)..=(emax + 1) {
                    let cand = raw_cand.clamp(-8, 247);
                    if seen[..seen_len].contains(&cand) {
                        continue;
                    }
                    seen[seen_len] = cand;
                    seen_len += 1;

                    let mut c_base: u32 = 0;
                    let mut cnt0: u32 = 0;
                    let mut cnt4: u32 = 0;
                    let ext_cost = 1 + EXT_BITS;

                    for c in 0..TILE_COLS {
                        let global_c = base_col + c;
                        if global_c >= k {
                            break;
                        }
                        let raw = row_slice[global_c];
                        if raw == 0 {
                            c_base += ext_cost;
                            continue;
                        }
                        let (_, exp, _) = bf16_unpack(raw);
                        let sh = if col_shifts.is_empty() {
                            0i32
                        } else {
                            col_shifts[global_c] as i32
                        };
                        let de = cand - ((exp as i32) - sh);
                        if (1..=254).contains(&exp) && (0..=MAX_DELTA).contains(&de) {
                            if (1..=3).contains(&de) {
                                // Modal inline: 0 tail bits.
                            } else if de == 0 {
                                cnt0 += 1;
                            } else if de == 4 {
                                cnt4 += 1;
                            } else {
                                c_base += ext_cost;
                            }
                        } else {
                            c_base += ext_cost + 32;
                        }
                    }

                    let (sel_d4, c_tot) = if cnt4 > cnt0 {
                        (true, c_base + cnt4 + cnt0 * ext_cost)
                    } else {
                        (false, c_base + cnt0 + cnt4 * ext_cost)
                    };

                    if best_cost.is_none() || c_tot < best_cost.unwrap() {
                        best_cost = Some(c_tot);
                        best_cfg = (cand, sel_d4);
                    }
                }
                best_cfg
            }
        };

        debug_assert!((-8..=247).contains(&e_anchor));
        row_anchors_biased[r] = (e_anchor + BIAS_OFFSET) as u8;
        if use_d4 {
            use_delta4_mask16 |= 1u32 << r;
        }
        let prim_delta = if use_d4 { 4 } else { 0 };
        let sec_delta = if use_d4 { 0 } else { 4 };

        for h in 0..2usize {
            let lane = 2 * r + h;
            let mut ew = [0u32; 2];
            let mut any_esc = false;
            let mut half_row_has_shifted_tail = false;
            let mut half_row_has_six_octave_tail = false;

            // Emit submask & ext3 in strict `esc_ew0` LSB->MSB then `esc_ew1` LSB->MSB order:
            // bit position = 8*j + 2*g_lo for half_ew in 0..2, j in 0..4, g_lo in 0..4.
            for half_ew in 0..2usize {
                for j in 0..4usize {
                    for g_lo in 0..4usize {
                        let g = half_ew * 4 + g_lo;
                        let c_in_half = g * 4 + j;
                        let global_c = base_col + h * HALF_ROW_COLS + c_in_half;
                        if global_c >= k {
                            // Ragged K padding col: ms_byte=0, sh_code2=0 (zeroed by Stage-A k>=K).
                            continue;
                        }
                        let raw = row_slice[global_c];
                        let bit_pos = 8 * j + 2 * g_lo;
                        if raw == 0 {
                            ew[half_ew] |= 3u32 << bit_pos;
                            any_esc = true;
                            submask_bw.push_bits(1, 1);
                            ext_bw.push_bits(0, EXT_BITS);
                            continue;
                        }
                        let (s, exp, mant) = bf16_unpack(raw);
                        let sh = if col_shifts.is_empty() {
                            0i32
                        } else {
                            col_shifts[global_c] as i32
                        };
                        let de = e_anchor - ((exp as i32) - sh);

                        if (1..=254).contains(&exp) && (0..=MAX_DELTA).contains(&de) {
                            if de >= 8 {
                                half_row_has_shifted_tail = true;
                            }
                            if de >= 6 {
                                half_row_has_six_octave_tail = true;
                            }
                            let ms_byte = (((s as u32) & 1) << 7) | ((mant as u32) & 0x7F);
                            ms_plane[g * 32 + lane] |= ms_byte << (j * 8);

                            if (1..=3).contains(&de) {
                                let sh_code2 = (3 - de) as u32;
                                ew[half_ew] |= sh_code2 << bit_pos;
                            } else {
                                ew[half_ew] |= 3u32 << bit_pos;
                                any_esc = true;
                                if de == prim_delta {
                                    submask_bw.push_bits(0, 1);
                                } else {
                                    submask_bw.push_bits(1, 1);
                                    if de == sec_delta {
                                        ext_bw.push_bits(1, EXT_BITS);
                                    } else {
                                        debug_assert!((5..=MAX_DELTA).contains(&de));
                                        ext_bw.push_bits((de - 3) as u32, EXT_BITS);
                                    }
                                }
                            }
                        } else {
                            // Out-of-window, -0.0, subnormal, Inf, NaN -> inline +0.0 slot + Row-CSR.
                            ew[half_ew] |= 3u32 << bit_pos;
                            any_esc = true;
                            submask_bw.push_bits(1, 1);
                            ext_bw.push_bits(0, EXT_BITS);
                            csr_entries.push((r, global_c, raw));
                        }
                    }
                }
            }

            sh_plane[lane] = ew[0];
            sh_plane[32 + lane] = ew[1];
            if !any_esc {
                zero_escape_mask32 |= 1u32 << lane;
            }
            if half_row_has_shifted_tail {
                has_shifted_tail_mask |= 1u32 << lane;
            }
            if half_row_has_six_octave_tail {
                has_six_octave_tail_mask |= 1u32 << lane;
            }
        }
    }

    let mut hdr_anchors = [0u32; 4];
    for r in 0..TILE_ROWS {
        hdr_anchors[r >> 2] |= (row_anchors_biased[r] as u32) << ((r & 3) * 8);
    }

    let sub_w = submask_bw.into_words();
    let ext_w = ext_bw.into_words();
    let mut b1 = Vec::with_capacity(8 + 256 + 64 + sub_w.len() + ext_w.len());
    b1.extend_from_slice(&hdr_anchors);
    b1.push(zero_escape_mask32);
    b1.push(has_shifted_tail_mask);
    b1.push(has_six_octave_tail_mask);
    b1.push(use_delta4_mask16 & 0xFFFF);
    b1.extend_from_slice(&ms_plane);
    b1.extend_from_slice(&sh_plane);
    b1.extend_from_slice(&sub_w);
    b1.extend_from_slice(&ext_w);

    EncodedTile {
        buf1_words: b1,
        buf2_words: Vec::new(),
        csr_entries,
        tail_csr_entries: Vec::new(),
    }
}

/// Select the minimum-bit individually-clamped `[-8..247]` Mode-A anchor exponent
/// (`primary_delta = 0`, `MAX_INLINE_DELTA = 10`) over `row_slice[col_start..col_end]`.
pub(super) fn select_optimal_mode_a_anchor(
    row_slice: &[u16],
    col_shifts: &[i8],
    col_start: usize,
    col_end: usize,
) -> i32 {
    const MAX_INLINE_DELTA: i32 = 10;
    const EXTENSION_COST_BITS: u32 = 4; // 1 submask bit + 3 extension bits

    let mut max_adjusted_exp: Option<i32> = None;
    for col_idx in col_start..col_end {
        let (_, exponent, _) = bf16_unpack(row_slice[col_idx]);
        if (1..=254).contains(&exponent) {
            let col_shift = if col_shifts.is_empty() {
                0i32
            } else {
                col_shifts[col_idx] as i32
            };
            let adjusted_exp = (exponent as i32) - col_shift;
            max_adjusted_exp = Some(match max_adjusted_exp {
                Some(prev_max) => prev_max.max(adjusted_exp),
                None => adjusted_exp,
            });
        }
    }

    match max_adjusted_exp {
        None => 127i32,
        Some(peak_exp) => {
            let mut best_cost: Option<u32> = None;
            let mut best_anchor = (peak_exp + 1).clamp(-8, 247);
            let mut tested_candidates = [i32::MIN; 6];
            let mut tested_count = 0usize;

            for raw_candidate in (peak_exp - 4)..=(peak_exp + 1) {
                let candidate = raw_candidate.clamp(-8, 247);
                if tested_candidates[..tested_count].contains(&candidate) {
                    continue;
                }
                tested_candidates[tested_count] = candidate;
                tested_count += 1;

                let mut base_cost: u32 = 0;
                let mut delta_zero_count: u32 = 0;
                let mut delta_four_count: u32 = 0;

                for col_idx in col_start..col_end {
                    let raw_bits = row_slice[col_idx];
                    if raw_bits == 0 {
                        base_cost += EXTENSION_COST_BITS;
                        continue;
                    }
                    let (_, exponent, _) = bf16_unpack(raw_bits);
                    let col_shift = if col_shifts.is_empty() {
                        0i32
                    } else {
                        col_shifts[col_idx] as i32
                    };
                    let delta = candidate - ((exponent as i32) - col_shift);
                    if (1..=254).contains(&exponent) && (0..=MAX_INLINE_DELTA).contains(&delta) {
                        if (1..=3).contains(&delta) {
                            // Modal inline: 0 tail bits.
                        } else if delta == 0 {
                            delta_zero_count += 1;
                        } else if delta == 4 {
                            delta_four_count += 1;
                        } else {
                            base_cost += EXTENSION_COST_BITS;
                        }
                    } else {
                        base_cost += EXTENSION_COST_BITS + 32;
                    }
                }

                // Mode-A pins primary_delta = 0.
                let total_cost =
                    base_cost + delta_zero_count + delta_four_count * EXTENSION_COST_BITS;
                if best_cost.is_none() || total_cost < best_cost.unwrap() {
                    best_cost = Some(total_cost);
                    best_anchor = candidate;
                }
            }
            best_anchor
        }
    }
}

/// Encode one `[16 x 64]` tile in Mode-A `Format 1` 4-lane SWAR (`0` extra bytes vs bit-planar):
/// - `Buf1`: `word[0..6]` (`28 B` Mode-A header), `word[7..70]` (`sh_plane[2][32]` identical to Format 4),
///   `word[71..198]` (`pa_dual[4][32]`: byte `j` packs even `g=2p` `(sign<<3)|(mant>>4)` in `[7:4]` and odd
///   `g=2p+1` in `[3:0]`), `word[199..]` (`[submask]` in `esc_ew0`/`esc_ew1` LSB->MSB order).
/// - `Buf2`: `word[0..127]` (`pb_dual[4][32]`: byte `j` packs even `g=2p` `(mant&0xF)` in `[3:0]` and odd
///   `g=2p+1` in `[7:4]`), `word[128..]` (`[ext3]` in exact same `esc_ew0`/`esc_ew1` order).
///
/// Backed formally by `BitLock.NextGenLosslessOperational.wave110_format1_swar_shifted_tail_coopmat_horner_and_wg256_4pair_exact`.
pub(super) fn encode_single_bf16_tile_format1_swar(
    weights: &[u16],
    m: usize,
    k: usize,
    base_row: usize,
    base_col: usize,
    col_shifts: &[i8],
    group_anchor_lookup: Option<(&[i32], usize, usize)>,
) -> EncodedTile {
    const BIAS_OFFSET: i32 = 8;
    const MAX_DELTA: i32 = 10;
    const EXT_BITS: u32 = 3;

    let mut row_anchors_biased = [135u8; TILE_ROWS];
    let mut zero_escape_mask32: u32 = 0;
    let mut has_shifted_tail_mask: u32 = 0;
    let mut has_six_octave_tail_mask: u32 = 0;

    let mut sh_plane = [0u32; 2 * 32];
    let mut pa_dual = [0u32; 4 * 32];
    let mut pb_dual = [0u32; 4 * 32];
    let mut submask_bw = BitWriter::new();
    let mut ext_bw = BitWriter::new();
    let mut csr_entries: Vec<(usize, usize, u16)> = Vec::new();
    let mut tail_csr_entries: Vec<(usize, usize, u16)> = Vec::new();

    for r in 0..TILE_ROWS {
        let global_r = base_row + r;
        if global_r >= m {
            row_anchors_biased[r] = 135;
            zero_escape_mask32 |= 1u32 << (2 * r);
            zero_escape_mask32 |= 1u32 << (2 * r + 1);
            continue;
        }

        let row_slice = &weights[global_r * k..(global_r + 1) * k];
        let e_anchor = match group_anchor_lookup {
            Some((anchors, group_stride, group_idx)) => {
                anchors[global_r * group_stride + group_idx]
            }
            None => select_optimal_mode_a_anchor(
                row_slice,
                col_shifts,
                base_col,
                (base_col + TILE_COLS).min(k),
            ),
        };

        debug_assert!((-8..=247).contains(&e_anchor));
        row_anchors_biased[r] = (e_anchor + BIAS_OFFSET) as u8;

        for h in 0..2usize {
            let lane = 2 * r + h;
            let mut ew = [0u32; 2];
            let mut any_esc = false;
            let mut half_row_has_shifted_tail = false;
            let mut half_row_has_six_octave_tail = false;

            for half_ew in 0..2usize {
                for j in 0..4usize {
                    for g_lo in 0..4usize {
                        let g = half_ew * 4 + g_lo;
                        let c_in_half = g * 4 + j;
                        let global_c = base_col + h * HALF_ROW_COLS + c_in_half;
                        if global_c >= k {
                            continue;
                        }
                        let raw = row_slice[global_c];
                        let bit_pos = 8 * j + 2 * g_lo;
                        if raw == 0 {
                            ew[half_ew] |= 3u32 << bit_pos;
                            any_esc = true;
                            submask_bw.push_bits(1, 1);
                            ext_bw.push_bits(0, EXT_BITS);
                            continue;
                        }
                        let (s, exp, mant) = bf16_unpack(raw);
                        let sh = if col_shifts.is_empty() { 0i32 } else { col_shifts[global_c] as i32 };
                        let de = e_anchor - ((exp as i32) - sh);

                        if (1..=254).contains(&exp) && (0..=MAX_DELTA).contains(&de) {
                            if de >= 8 {
                                half_row_has_shifted_tail = true;
                                tail_csr_entries.push((r, global_c, raw));
                            }
                            if de >= 6 {
                                half_row_has_six_octave_tail = true;
                            }
                            let p_nib = g >> 1;
                            let is_odd = g & 1;
                            let pa_nib = (((s as u32) & 1) << 3) | (((mant as u32) >> 4) & 0x7);
                            let pb_nib = (mant as u32) & 0xF;
                            let sh_a = (j * 8) + if is_odd == 0 { 4 } else { 0 };
                            let sh_b = (j * 8) + if is_odd == 0 { 0 } else { 4 };
                            pa_dual[p_nib * 32 + lane] |= pa_nib << sh_a;
                            pb_dual[p_nib * 32 + lane] |= pb_nib << sh_b;

                            if (1..=3).contains(&de) {
                                let sh_code2 = (3 - de) as u32;
                                ew[half_ew] |= sh_code2 << bit_pos;
                            } else {
                                ew[half_ew] |= 3u32 << bit_pos;
                                any_esc = true;
                                if de == 0 {
                                    submask_bw.push_bits(0, 1);
                                } else {
                                    submask_bw.push_bits(1, 1);
                                    if de == 4 {
                                        ext_bw.push_bits(1, EXT_BITS);
                                    } else {
                                        debug_assert!((5..=MAX_DELTA).contains(&de));
                                        ext_bw.push_bits((de - 3) as u32, EXT_BITS);
                                    }
                                }
                            }
                        } else {
                            ew[half_ew] |= 3u32 << bit_pos;
                            any_esc = true;
                            submask_bw.push_bits(1, 1);
                            ext_bw.push_bits(0, EXT_BITS);
                            csr_entries.push((r, global_c, raw));
                        }
                    }
                }
            }

            sh_plane[lane] = ew[0];
            sh_plane[32 + lane] = ew[1];
            if !any_esc {
                zero_escape_mask32 |= 1u32 << lane;
            }
            if half_row_has_shifted_tail {
                has_shifted_tail_mask |= 1u32 << lane;
            }
            if half_row_has_six_octave_tail {
                has_six_octave_tail_mask |= 1u32 << lane;
            }
        }
    }

    let mut hdr_anchors = [0u32; 4];
    for r in 0..TILE_ROWS {
        hdr_anchors[r >> 2] |= (row_anchors_biased[r] as u32) << ((r & 3) * 8);
    }

    let sub_w = submask_bw.into_words();
    let ext_w = ext_bw.into_words();
    let mut b1 = Vec::with_capacity(7 + 64 + 128 + sub_w.len());
    b1.extend_from_slice(&hdr_anchors);
    b1.push(zero_escape_mask32);
    b1.push(has_shifted_tail_mask);
    b1.push(has_six_octave_tail_mask);
    b1.extend_from_slice(&sh_plane);
    b1.extend_from_slice(&pa_dual);
    b1.extend_from_slice(&sub_w);

    let mut b2 = Vec::with_capacity(128 + ext_w.len());
    b2.extend_from_slice(&pb_dual);
    b2.extend_from_slice(&ext_w);

    EncodedTile {
        buf1_words: b1,
        buf2_words: b2,
        csr_entries,
        tail_csr_entries,
    }
}
