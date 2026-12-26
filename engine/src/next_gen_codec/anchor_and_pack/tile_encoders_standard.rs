// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Standard `[16 x 64]` BF16 tile encoders: coalesced `SINT8` `Plane-A` funnel tiles
//! and bit-planar chained-popcount Mode-A (`Format 1`) / Mode-B (`Formats 2 & 3`) tiles.
//!
//! Used by: `anchor_and_pack/tensor_encoder.rs`.
//! Calls: `binary_format`.

use super::EncodedTile;
use crate::next_gen_codec::binary_format::{
    bf16_unpack, BitWriter, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};

#[allow(clippy::too_many_arguments)]
/// Encode one `[16 x 64]` tile into coalesced `1`-byte `SINT8` `Plane-A` (`256 u32 = 1,024 B`)
/// + variable-width `Plane-B` (`rem_bits = 7 - findMSB(|q_s8|) = d + 1`) with `O(1)` `u16` per-row
/// bit offsets (`word[6..13]`), backed by `wave19_s8_plane_a_funnel_bijection_and_residual_exact`.
pub(super) fn encode_single_bf16_tile_s8_plane_a(
    weights: &[u16],
    m: usize,
    k: usize,
    base_row: usize,
    base_col: usize,
    col_shifts: &[i8],
) -> EncodedTile {
    const BIAS_OFFSET: i32 = 8;
    let mut row_anchors_biased = [135u8; TILE_ROWS];
    let mut row_pb_offs = [0u16; TILE_ROWS];
    let mut plane_a = vec![0u32; 256];
    let mut pb_bw = BitWriter::new();
    let mut csr_entries: Vec<(usize, usize, u16)> = Vec::new();

    for r in 0..TILE_ROWS {
        row_pb_offs[r] = pb_bw.bit_len() as u16;
        let global_r = base_row + r;
        if global_r >= m {
            row_anchors_biased[r] = 135;
            continue;
        }
        let row_slice = &weights[global_r * k..(global_r + 1) * k];
        let mut e_max_adj: Option<i32> = None;
        for c in 0..TILE_COLS {
            let global_c = base_col + c;
            if global_c >= k {
                break;
            }
            let (_, exp, _) = bf16_unpack(row_slice[global_c]);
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
        let anchor = e_max_adj.map_or(127i32, |em| em.clamp(-8, 247));
        row_anchors_biased[r] = (anchor + BIAS_OFFSET) as u8;

        for c in 0..TILE_COLS {
            let global_c = base_col + c;
            if global_c >= k {
                break;
            }
            let raw = row_slice[global_c];
            if raw == 0 {
                // +0.0 -> q_s8 = 0, 0 Plane-B bits, 0 Row-CSR
                continue;
            }
            let (sign, exp, mant7) = bf16_unpack(raw);
            let sh = if col_shifts.is_empty() {
                0i32
            } else {
                col_shifts[global_c] as i32
            };
            let d = anchor - ((exp as i32) - sh);
            if (1..=254).contains(&exp) && (0..=6).contains(&d) {
                let rem_bits = (d + 1) as u32;
                let q_mag = (128u32 + (mant7 as u32)) >> rem_bits;
                let q_s8: i8 = if sign != 0 {
                    -(q_mag as i8)
                } else {
                    q_mag as i8
                };
                plane_a[r * 16 + (c >> 2)] |= ((q_s8 as u8) as u32) << ((c & 3) * 8);
                let rem = (mant7 as u32) & ((1u32 << rem_bits) - 1);
                pb_bw.push_bits(rem, rem_bits);
            } else {
                // -0.0, subnormal, +-Inf, NaN, d < 0, or d >= 7 -> q_s8 = 0, Row-CSR
                csr_entries.push((r, global_c, raw));
            }
        }
    }

    let pb_words = pb_bw.into_words();
    let mut buf1_words = Vec::with_capacity(14 + 256 + pb_words.len());
    for g in 0..4 {
        let w = (row_anchors_biased[g * 4] as u32)
            | ((row_anchors_biased[g * 4 + 1] as u32) << 8)
            | ((row_anchors_biased[g * 4 + 2] as u32) << 16)
            | ((row_anchors_biased[g * 4 + 3] as u32) << 24);
        buf1_words.push(w);
    }
    buf1_words.push(0u32); // word[4] reserved
    buf1_words.push(0u32); // word[5] reserved
    for g in 0..8 {
        let w = (row_pb_offs[g * 2] as u32) | ((row_pb_offs[g * 2 + 1] as u32) << 16);
        buf1_words.push(w);
    }
    buf1_words.extend_from_slice(&plane_a);
    buf1_words.extend_from_slice(&pb_words);

    EncodedTile {
        buf1_words,
        buf2_words: Vec::new(),
        csr_entries,
        tail_csr_entries: Vec::new(),
    }
}

pub(super) fn encode_single_bf16_tile(
    weights: &[u16],
    m: usize,
    k: usize,
    base_row: usize,
    base_col: usize,
    col_shifts: &[i8],
    max_delta: i32,
    ext_bits: u32,
    mode_a_split: bool,
    has_o1_row_offsets: bool,
    plane_a_is_8bit: bool,
) -> EncodedTile {
    const BIAS_OFFSET: i32 = 8;
    let plane_a_words_per_hr = if plane_a_is_8bit { 8 } else { 6 };
    let plane_b_words_per_hr = if plane_a_is_8bit { 2 } else { 4 };

    let mut row_anchors_biased = [135u8; TILE_ROWS];
    let mut use_delta4_mask16: u32 = 0;
    let mut zero_escape_mask32: u32 = 0;
    let mut has_shifted_tail_mask: u32 = 0;
    let mut has_six_octave_tail_mask: u32 = 0;

    let mut plane_a_words = Vec::with_capacity(32 * plane_a_words_per_hr);
    let mut plane_b_words = Vec::with_capacity(32 * plane_b_words_per_hr);

    let mut submask_bw = BitWriter::new();
    let mut ext_bw = BitWriter::new();
    let mut combined_bw = BitWriter::new();

    let mut row_submask_offs = [0usize; TILE_ROWS];
    let mut row_ext_cnt_offs = [0usize; TILE_ROWS];
    let mut row_comb_offs = [0usize; TILE_ROWS];
    let mut csr_entries: Vec<(usize, usize, u16)> = Vec::new();

    for r in 0..TILE_ROWS {
        let global_r = base_row + r;
        if global_r >= m {
            // Ragged M padding row: Plane-A = 0 -> delta=1, escaped_mask=0, 0 tail bits, 0 CSR.
            row_anchors_biased[r] = 135;
            for h in 0..2 {
                zero_escape_mask32 |= 1u32 << (2 * r + h);
                plane_a_words.extend(std::iter::repeat(0u32).take(plane_a_words_per_hr));
                plane_b_words.extend(std::iter::repeat(0u32).take(plane_b_words_per_hr));
            }
            row_submask_offs[r] = submask_bw.bit_len();
            row_ext_cnt_offs[r] = ext_bw.bit_len() / (ext_bits as usize);
            row_comb_offs[r] = combined_bw.bit_len();
            continue;
        }

        let row_slice = &weights[global_r * k..(global_r + 1) * k];

        // Collect adjusted exponents over valid normal non-zero columns.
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
                // Individually clamp each candidate in [emax - 4 ..= emax + 1] to [-8, 247].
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
                    let ext_cost = 1 + ext_bits;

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
                        if (1..=254).contains(&exp) && (0..=max_delta).contains(&de) {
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
                            // Row-CSR: ext_cost tail bits + 32-bit CSR entry.
                            c_base += ext_cost + 32;
                        }
                    }

                    let (sel_d4, c_tot) = if mode_a_split {
                        (false, c_base + cnt0 + cnt4 * ext_cost)
                    } else if cnt4 > cnt0 {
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

        row_submask_offs[r] = submask_bw.bit_len();
        row_ext_cnt_offs[r] = ext_bw.bit_len() / (ext_bits as usize);
        row_comb_offs[r] = combined_bw.bit_len();

        let mut row_sub_bits: Vec<u32> = Vec::with_capacity(TILE_COLS);
        let mut row_ext_codes: Vec<u32> = Vec::with_capacity(TILE_COLS);

        for h in 0..2usize {
            let mut sign_p: u32 = 0;
            let mut ep0: u32 = 0;
            let mut ep1: u32 = 0;
            let mut mb_top = [0u32; 5]; // uses [0..3] for 6+4, [0..5] for 8+2
            let mut pb_lanes = [0u32; HALF_ROW_COLS];
            let mut esc_mask: u32 = 0;
            let mut half_row_has_shifted_tail = false;
            let mut half_row_has_six_octave_tail = false;

            for lane in 0..HALF_ROW_COLS {
                let c = h * HALF_ROW_COLS + lane;
                let global_c = base_col + c;
                if global_c >= k {
                    // Ragged K padding lane: Plane-A = 0 -> delta=1, 0 tail bits, 0 CSR.
                    continue;
                }
                let raw = row_slice[global_c];
                if raw == 0 {
                    ep0 |= 1u32 << lane;
                    ep1 |= 1u32 << lane;
                    esc_mask |= 1u32 << lane;
                    row_sub_bits.push(1);
                    row_ext_codes.push(0);
                    continue;
                }
                let (s, exp, mant) = bf16_unpack(raw);
                let sh = if col_shifts.is_empty() {
                    0i32
                } else {
                    col_shifts[global_c] as i32
                };
                let de = e_anchor - ((exp as i32) - sh);

                if (1..=254).contains(&exp) && (0..=max_delta).contains(&de) {
                    if de >= 8 {
                        half_row_has_shifted_tail = true;
                    }
                    if de >= 6 {
                        half_row_has_six_octave_tail = true;
                    }
                    if s != 0 {
                        sign_p |= 1u32 << lane;
                    }
                    if plane_a_is_8bit {
                        let top5 = (mant >> 2) & 0x1F;
                        for b in 0..5 {
                            if ((top5 >> (4 - b)) & 1) != 0 {
                                mb_top[b] |= 1u32 << lane;
                            }
                        }
                        pb_lanes[lane] = (mant & 0x03) as u32;
                    } else {
                        let top3 = (mant >> 4) & 0x07;
                        if ((top3 >> 2) & 1) != 0 {
                            mb_top[0] |= 1u32 << lane;
                        }
                        if ((top3 >> 1) & 1) != 0 {
                            mb_top[1] |= 1u32 << lane;
                        }
                        if (top3 & 1) != 0 {
                            mb_top[2] |= 1u32 << lane;
                        }
                        pb_lanes[lane] = (mant & 0x0F) as u32;
                    }

                    if (1..=3).contains(&de) {
                        let ec = (de - 1) as u32;
                        if (ec & 1) != 0 {
                            ep0 |= 1u32 << lane;
                        }
                        if ((ec >> 1) & 1) != 0 {
                            ep1 |= 1u32 << lane;
                        }
                    } else {
                        ep0 |= 1u32 << lane;
                        ep1 |= 1u32 << lane;
                        esc_mask |= 1u32 << lane;
                        if de == prim_delta {
                            row_sub_bits.push(0);
                        } else {
                            row_sub_bits.push(1);
                            if de == sec_delta {
                                row_ext_codes.push(1);
                            } else {
                                debug_assert!((5..=max_delta).contains(&de));
                                row_ext_codes.push((de - 3) as u32);
                            }
                        }
                    }
                } else {
                    // Out-of-window, -0.0, subnormal, Inf, NaN -> inline +0.0 slot + Row-CSR.
                    ep0 |= 1u32 << lane;
                    ep1 |= 1u32 << lane;
                    esc_mask |= 1u32 << lane;
                    row_sub_bits.push(1);
                    row_ext_codes.push(0);
                    csr_entries.push((r, global_c, raw));
                }
            }

            if esc_mask == 0 {
                zero_escape_mask32 |= 1u32 << (2 * r + h);
            }
            if half_row_has_shifted_tail {
                has_shifted_tail_mask |= 1u32 << (2 * r + h);
            }
            if half_row_has_six_octave_tail {
                has_six_octave_tail_mask |= 1u32 << (2 * r + h);
            }

            plane_a_words.push(sign_p);
            plane_a_words.push(ep0);
            plane_a_words.push(ep1);
            if plane_a_is_8bit {
                plane_a_words.extend_from_slice(&mb_top[0..5]);
                // 2 x u32: 16 x 2-bit lanes per u32.
                for w_i in 0..2 {
                    let mut word = 0u32;
                    for k_i in 0..16 {
                        word |= (pb_lanes[w_i * 16 + k_i] & 0x03) << (k_i * 2);
                    }
                    plane_b_words.push(word);
                }
            } else {
                plane_a_words.extend_from_slice(&mb_top[0..3]);
                // 4 x u32: 8 x 4-bit nibbles per u32.
                for w_i in 0..4 {
                    let mut word = 0u32;
                    for k_i in 0..8 {
                        word |= (pb_lanes[w_i * 8 + k_i] & 0x0F) << (k_i * 4);
                    }
                    plane_b_words.push(word);
                }
            }
        }

        for &b in &row_sub_bits {
            submask_bw.push_bits(b, 1);
            combined_bw.push_bits(b, 1);
        }
        for &code in &row_ext_codes {
            ext_bw.push_bits(code, ext_bits);
            combined_bw.push_bits(code, ext_bits);
        }
    }

    let mut hdr_anchors = [0u32; 4];
    for r in 0..TILE_ROWS {
        hdr_anchors[r >> 2] |= (row_anchors_biased[r] as u32) << ((r & 3) * 8);
    }

    if mode_a_split {
        let mut b1 = Vec::with_capacity(7 + 5 + plane_a_words.len() + 32);
        b1.extend_from_slice(&hdr_anchors);
        b1.push(zero_escape_mask32);
        b1.push(has_shifted_tail_mask);
        b1.push(has_six_octave_tail_mask);
        if has_o1_row_offsets {
            let mut off_w = [0u32; 5];
            for r in 1..TILE_ROWS {
                let off = row_submask_offs[r] as u32;
                debug_assert!(off < 1024);
                let idx = r - 1;
                off_w[idx / 3] |= (off & 0x3FF) << ((idx % 3) * 10);
            }
            b1.extend_from_slice(&off_w);
        }
        b1.extend_from_slice(&plane_a_words);
        b1.extend_from_slice(&submask_bw.into_words());

        let mut b2 = Vec::with_capacity(5 + plane_b_words.len() + 64);
        if has_o1_row_offsets {
            let mut off_w2 = [0u32; 5];
            for r in 1..TILE_ROWS {
                let cnt = row_ext_cnt_offs[r] as u32;
                debug_assert!(cnt < 1024);
                let idx = r - 1;
                off_w2[idx / 3] |= (cnt & 0x3FF) << ((idx % 3) * 10);
            }
            b2.extend_from_slice(&off_w2);
        }
        b2.extend_from_slice(&plane_b_words);
        b2.extend_from_slice(&ext_bw.into_words());

        EncodedTile {
            buf1_words: b1,
            buf2_words: b2,
            csr_entries,
            tail_csr_entries: Vec::new(),
        }
    } else {
        let mut b1 = Vec::with_capacity(8 + 8 + plane_a_words.len() + plane_b_words.len() + 96);
        b1.extend_from_slice(&hdr_anchors);
        b1.push(zero_escape_mask32);
        b1.push(has_shifted_tail_mask);
        b1.push(has_six_octave_tail_mask);
        b1.push(use_delta4_mask16 & 0xFFFF);

        if has_o1_row_offsets {
            if ext_bits == 3 {
                let mut off_bw = BitWriter::new();
                for r in 1..TILE_ROWS {
                    let off = row_comb_offs[r] as u32;
                    debug_assert!(off < 4096);
                    off_bw.push_bits(off, 12);
                }
                let ow = off_bw.into_words();
                debug_assert_eq!(ow.len(), 6);
                b1.extend_from_slice(&ow);
            } else {
                // Format 3 (20-octave): 16 x u16 = 8 x u32.
                for pair in 0..8 {
                    let lo = row_comb_offs[2 * pair] as u32;
                    let hi = row_comb_offs[2 * pair + 1] as u32;
                    b1.push((lo & 0xFFFF) | ((hi & 0xFFFF) << 16));
                }
            }
            b1.extend_from_slice(&plane_a_words);
            b1.extend_from_slice(&plane_b_words);
            b1.extend_from_slice(&combined_bw.into_words());
        } else {
            // Compact tile-stream: [all 16 rows' submask][all 16 rows' ext] (2 subgroupExclusiveAdd).
            b1.extend_from_slice(&plane_a_words);
            b1.extend_from_slice(&plane_b_words);
            let sub_w = submask_bw.into_words();
            let ext_w = ext_bw.into_words();
            b1.extend_from_slice(&sub_w);
            b1.extend_from_slice(&ext_w);
        }

        EncodedTile {
            buf1_words: b1,
            buf2_words: Vec::new(),
            csr_entries,
            tail_csr_entries: Vec::new(),
        }
    }
}
