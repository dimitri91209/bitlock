// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact decoder for all BF16 anchor-and-pack formats (`Formats 1, 2, 3, 4` and
//! delegated `BitNest-1R` / subtractive-octave formats).
//!
//! Used by: `anchor_and_pack/mod.rs`.
//! Calls: `binary_format`, `bitnest_1r`, `subtractive_seven_octave`, `subtractive_four_octave_fp16`.

use crate::next_gen_codec::binary_format::{
    bf16_pack, ceil_div, read_bits_u32, Buffer1Header, Buffer2Header, FormatId,
    BUF1_FLAG_BITNEST_1R, BUF1_FLAG_HAS_COLUMN_SHIFT, BUF1_FLAG_HAS_O1_ROW_OFFSETS,
    BUF1_FLAG_HAS_ROW_CSR, BUF1_FLAG_PLANE_A_IS_8BIT, BUF1_FLAG_PLANE_A_IS_S8,
    BUF1_FLAG_USE_SWAR_4LANE, CSR_CHUNK_COLS, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::bitnest_1r::decode_bf16_bitnest_1r_tensor;
use crate::next_gen_codec::subtractive_four_octave_fp16::decode_fp16_subtractive_four_octave_tensor;
use crate::next_gen_codec::subtractive_seven_octave::decode_bf16_subtractive_seven_octave_tensor;

/// Bit-exact decoder for any BF16 tensor encoded by `encode_bf16_tensor`.
/// Reconstructs the exact `[E, M, K]` raw `u16` BF16 bit array (`100%` lossless).
pub fn decode_bf16_tensor(
    buf1_u32: &[u32],
    buf2_u32: Option<&[u32]>,
    column_shifts_i8: &[i8],
) -> Result<Vec<u16>, String> {
    let hdr1 = Buffer1Header::from_words(buf1_u32)?;
    if hdr1.format_id == FormatId::Bf16SubtractiveSevenOctave.as_u32() {
        let b2 = buf2_u32.ok_or_else(|| {
            "SubtractiveSevenOctave format_id 10 requires companion weight_buf2_u32".to_string()
        })?;
        return decode_bf16_subtractive_seven_octave_tensor(buf1_u32, b2, column_shifts_i8);
    }
    if hdr1.format_id == FormatId::Fp16SubtractiveFourOctave.as_u32() {
        let b2 = buf2_u32.ok_or_else(|| {
            "Fp16SubtractiveFourOctave format_id 11 requires companion weight_buf2_u32".to_string()
        })?;
        return decode_fp16_subtractive_four_octave_tensor(buf1_u32, b2, column_shifts_i8);
    }
    if (hdr1.flags & BUF1_FLAG_BITNEST_1R) != 0 {
        return decode_bf16_bitnest_1r_tensor(buf1_u32, buf2_u32, column_shifts_i8);
    }
    let fmt = FormatId::from_u32(hdr1.format_id)
        .ok_or_else(|| format!("Unknown format_id {}", hdr1.format_id))?;
    let mode_a_split = fmt == FormatId::Bf16ChainedPopcount12OctSplitDraft;
    let is_swar_4lane = fmt == FormatId::Bf16Swar4Lane12OctDirect;
    let is_mode_a_swar = mode_a_split && (hdr1.flags & BUF1_FLAG_USE_SWAR_4LANE) != 0;
    let ext_bits: u32 = match fmt {
        FormatId::Bf16ChainedPopcount12OctSplitDraft
        | FormatId::Bf16ChainedPopcount12OctDirect
        | FormatId::Bf16Swar4Lane12OctDirect => 3,
        FormatId::Bf16ChainedPopcount20OctDirect => 4,
        other => return Err(format!("decode_bf16_tensor cannot decode {:?}", other)),
    };
    let has_o1 = (hdr1.flags & BUF1_FLAG_HAS_O1_ROW_OFFSETS) != 0;
    let plane_a_is_8bit = (hdr1.flags & BUF1_FLAG_PLANE_A_IS_8BIT) != 0;
    let is_s8_plane_a = (hdr1.flags & BUF1_FLAG_PLANE_A_IS_S8) != 0;
    let has_csr = (hdr1.flags & BUF1_FLAG_HAS_ROW_CSR) != 0;
    let has_shift = (hdr1.flags & BUF1_FLAG_HAS_COLUMN_SHIFT) != 0;

    let num_experts = hdr1.num_experts as usize;
    let m = hdr1.orig_m as usize;
    let k = hdr1.orig_k as usize;
    let m_tiles = ceil_div(m, TILE_ROWS);
    let k_tiles = ceil_div(k, TILE_COLS);
    let tiles_per_expert = m_tiles * k_tiles;
    let csr_chunk_count = hdr1.csr_chunk_count as usize;

    let plane_a_words_per_hr = if plane_a_is_8bit { 8 } else { 6 };
    let plane_b_words_per_hr = if plane_a_is_8bit { 2 } else { 4 };

    let tile_off1_base = hdr1.tile_off_word_off as usize;
    let tiles_data1_base = hdr1.tiles_data_word_off as usize;

    let (b2_tile_off_base, b2_tiles_data_base) = if mode_a_split {
        let b2 = buf2_u32.ok_or_else(|| "Mode-A decode requires weight_buf2_u32".to_string())?;
        let hdr2 = Buffer2Header::from_words(b2)?;
        (hdr2.tile_off_word_off as usize, hdr2.tiles_data_word_off as usize)
    } else {
        (0, 0)
    };

    let mut out = vec![0u16; num_experts * m * k];

    for e in 0..num_experts {
        let expert_sh = if has_shift {
            &column_shifts_i8[e * k..(e + 1) * k]
        } else {
            &[]
        };

        for mt in 0..m_tiles {
            let base_row = mt * TILE_ROWS;
            for kt in 0..k_tiles {
                let base_col = kt * TILE_COLS;
                let tile_idx = e * tiles_per_expert + mt * k_tiles + kt;
                let t1_start = tiles_data1_base + buf1_u32[tile_off1_base + tile_idx] as usize;
                let t1_end = tiles_data1_base + buf1_u32[tile_off1_base + tile_idx + 1] as usize;
                // Include trailing sentinel word (+1) for safe cross-word read_bits_u32.
                let t1 = &buf1_u32[t1_start..(t1_end + 1).min(buf1_u32.len())];

                let mut anchors = [0i32; TILE_ROWS];
                for r in 0..TILE_ROWS {
                    let b = ((t1[r >> 2] >> ((r & 3) * 8)) & 0xFF) as i32;
                    anchors[r] = b - 8;
                }
                let use_d4_mask16 = if mode_a_split { 0u32 } else { t1[7] & 0xFFFF };

                if is_s8_plane_a {
                    // Coalesced 1-byte SINT8 Plane-A (`t1[14..270]`) + variable-width Plane-B (`t1[270..]`)
                    // with O(1) u16 per-row bit offsets in `t1[6..14]` (`wave19_s8_plane_a_funnel_bijection_and_residual_exact`).
                    for r in 0..TILE_ROWS {
                        let global_r = base_row + r;
                        if global_r >= m {
                            continue;
                        }
                        let anchor = anchors[r];
                        let row_pb_off =
                            ((t1[6 + (r >> 1)] >> ((r & 1) * 16)) & 0xFFFF) as usize;
                        let mut bit_cur = row_pb_off;
                        let pa_row = 14 + r * 16;
                        for c in 0..TILE_COLS {
                            let global_c = base_col + c;
                            if global_c >= k {
                                break;
                            }
                            let q_s8 = ((t1[pa_row + (c >> 2)] >> ((c & 3) * 8)) as u8) as i8;
                            if q_s8 == 0 {
                                out[e * m * k + global_r * k + global_c] = 0u16;
                            } else {
                                let sign: u16 = if q_s8 < 0 { 1 } else { 0 };
                                let q_mag = q_s8.unsigned_abs() as u32;
                                let msb = 31 - q_mag.leading_zeros();
                                let d = (6 - msb) as i32;
                                let rem_bits = 7 - msb;
                                let rem = read_bits_u32(&t1[270..], bit_cur, rem_bits);
                                bit_cur += rem_bits as usize;
                                let m7 = (((q_mag << rem_bits) | rem) & 0x7F) as u16;
                                let sh = if expert_sh.is_empty() {
                                    0
                                } else {
                                    expert_sh[global_c] as i32
                                };
                                let exp_orig = (anchor - d + sh) as u16;
                                out[e * m * k + global_r * k + global_c] =
                                    bf16_pack(sign, exp_orig, m7);
                            }
                        }
                    }
                    continue;
                }

                if is_mode_a_swar {
                    let b2 = buf2_u32.unwrap();
                    let t2_start = b2_tiles_data_base + b2[b2_tile_off_base + tile_idx] as usize;
                    let t2_end = b2_tiles_data_base + b2[b2_tile_off_base + tile_idx + 1] as usize;
                    let t2 = &b2[t2_start..(t2_end + 1).min(b2.len())];
                    let tail_base = 199usize;
                    let ext_word_base = 128usize;
                    let mut running_esc_bit = 0usize;
                    let mut running_t2_cnt = 0usize;

                    for lane in 0..32usize {
                        let r = lane >> 1;
                        let h = lane & 1;
                        let global_r = base_row + r;
                        let ew = [t1[7 + lane], t1[39 + lane]];

                        for half_ew in 0..2usize {
                            for j in 0..4usize {
                                for g_lo in 0..4usize {
                                    let g = half_ew * 4 + g_lo;
                                    let c_in_half = g * 4 + j;
                                    let global_c = base_col + h * HALF_ROW_COLS + c_in_half;
                                    let sh_code2 = (ew[half_ew] >> (8 * j + 2 * g_lo)) & 3;
                                    let delta_opt: Option<i32> = if sh_code2 < 3 {
                                        Some(3 - (sh_code2 as i32))
                                    } else {
                                        let sub_bit =
                                            read_bits_u32(&t1[tail_base..], running_esc_bit, 1);
                                        running_esc_bit += 1;
                                        if sub_bit == 0 {
                                            Some(0)
                                        } else {
                                            let code = read_bits_u32(
                                                &t2[ext_word_base..],
                                                running_t2_cnt * (ext_bits as usize),
                                                ext_bits,
                                            );
                                            running_t2_cnt += 1;
                                            if code == 0 {
                                                None
                                            } else if code == 1 {
                                                Some(4)
                                            } else {
                                                Some((code as i32) + 3)
                                            }
                                        }
                                    };
                                    if global_r >= m || global_c >= k {
                                        continue;
                                    }
                                    let raw16 = match delta_opt {
                                        None => 0u16,
                                        Some(de) => {
                                            let p_nib = g >> 1;
                                            let is_odd = g & 1;
                                            let pa_w = t1[71 + p_nib * 32 + lane];
                                            let pb_w = t2[p_nib * 32 + lane];
                                            let sh_a = (j * 8) + if is_odd == 0 { 4 } else { 0 };
                                            let sh_b = (j * 8) + if is_odd == 0 { 0 } else { 4 };
                                            let pa_nib = (pa_w >> sh_a) & 0xF;
                                            let pb_nib = (pb_w >> sh_b) & 0xF;
                                            let ms_byte = (pa_nib << 4) | pb_nib;
                                            let s = ((ms_byte >> 7) & 1) as u16;
                                            let mant = (ms_byte & 0x7F) as u16;
                                            let sh = if has_shift {
                                                expert_sh[global_c] as i32
                                            } else {
                                                0i32
                                            };
                                            let exp = (anchors[r] - de + sh) as u16;
                                            bf16_pack(s, exp, mant)
                                        }
                                    };
                                    out[(e * m + global_r) * k + global_c] = raw16;
                                }
                            }
                        }
                    }
                    continue;
                }

                if is_swar_4lane {
                    let mut total_esc_bits = 0usize;
                    for lane in 0..32usize {
                        let ew0 = t1[264 + lane];
                        let ew1 = t1[296 + lane];
                        let esc0 = (ew0 >> 1) & ew0 & 0x5555_5555;
                        let esc1 = (ew1 >> 1) & ew1 & 0x5555_5555;
                        total_esc_bits += (esc0.count_ones() + esc1.count_ones()) as usize;
                    }
                    let tail_base = 328usize;
                    let ext_word_base = tail_base + ceil_div(total_esc_bits, 32);
                    let mut running_esc_bit = 0usize;
                    let mut running_t2_cnt = 0usize;

                    for lane in 0..32usize {
                        let r = lane >> 1;
                        let h = lane & 1;
                        let global_r = base_row + r;
                        let use_d4 = ((use_d4_mask16 >> r) & 1) != 0;
                        let prim_delta = if use_d4 { 4 } else { 0 };
                        let sec_delta = if use_d4 { 0 } else { 4 };
                        let ew = [t1[264 + lane], t1[296 + lane]];

                        for half_ew in 0..2usize {
                            for j in 0..4usize {
                                for g_lo in 0..4usize {
                                    let g = half_ew * 4 + g_lo;
                                    let c_in_half = g * 4 + j;
                                    let global_c = base_col + h * HALF_ROW_COLS + c_in_half;
                                    let sh_code2 = (ew[half_ew] >> (8 * j + 2 * g_lo)) & 3;
                                    let delta_opt: Option<i32> = if sh_code2 < 3 {
                                        Some(3 - (sh_code2 as i32))
                                    } else {
                                        let sub_bit =
                                            read_bits_u32(&t1[tail_base..], running_esc_bit, 1);
                                        running_esc_bit += 1;
                                        if sub_bit == 0 {
                                            Some(prim_delta)
                                        } else {
                                            let code = read_bits_u32(
                                                &t1[ext_word_base..],
                                                running_t2_cnt * (ext_bits as usize),
                                                ext_bits,
                                            );
                                            running_t2_cnt += 1;
                                            if code == 0 {
                                                None
                                            } else if code == 1 {
                                                Some(sec_delta)
                                            } else {
                                                Some((code as i32) + 3)
                                            }
                                        }
                                    };
                                    if global_r >= m || global_c >= k {
                                        continue;
                                    }
                                    let raw16 = match delta_opt {
                                        None => 0u16,
                                        Some(de) => {
                                            let ms_word = t1[8 + g * 32 + lane];
                                            let ms_byte = (ms_word >> (j * 8)) & 0xFF;
                                            let s = ((ms_byte >> 7) & 1) as u16;
                                            let mant = (ms_byte & 0x7F) as u16;
                                            let sh = if has_shift {
                                                expert_sh[global_c] as i32
                                            } else {
                                                0i32
                                            };
                                            let exp = (anchors[r] - de + sh) as u16;
                                            bf16_pack(s, exp, mant)
                                        }
                                    };
                                    out[(e * m + global_r) * k + global_c] = raw16;
                                }
                            }
                        }
                    }
                    continue;
                }

                let (pa_base, pb_base, tail1_base, row_offs1) = if mode_a_split {
                    let mut ro = [0usize; TILE_ROWS];
                    let pa = if has_o1 {
                        for r in 1..TILE_ROWS {
                            let idx = r - 1;
                            ro[r] = ((t1[7 + idx / 3] >> ((idx % 3) * 10)) & 0x3FF) as usize;
                        }
                        7 + 5
                    } else {
                        7
                    };
                    let tail = pa + 32 * plane_a_words_per_hr;
                    (pa, 0usize, tail, ro)
                } else {
                    let mut ro = [0usize; TILE_ROWS];
                    let pa = if has_o1 {
                        if ext_bits == 3 {
                            let off_slice = &t1[8..15]; // 6 words + 1 guard
                            for r in 1..TILE_ROWS {
                                ro[r] = read_bits_u32(off_slice, (r - 1) * 12, 12) as usize;
                            }
                            8 + 6
                        } else {
                            for pair in 0..8 {
                                let w = t1[8 + pair];
                                ro[2 * pair] = (w & 0xFFFF) as usize;
                                ro[2 * pair + 1] = ((w >> 16) & 0xFFFF) as usize;
                            }
                            8 + 8
                        }
                    } else {
                        8
                    };
                    let pb = pa + 32 * plane_a_words_per_hr;
                    let tail = pb + 32 * plane_b_words_per_hr;
                    (pa, pb, tail, ro)
                };

                let (t2_slice, b2_pb_base, b2_ext_base, b2_row_cnt_offs) = if mode_a_split {
                    let b2 = buf2_u32.unwrap();
                    let t2_start = b2_tiles_data_base + b2[b2_tile_off_base + tile_idx] as usize;
                    let t2_end = b2_tiles_data_base + b2[b2_tile_off_base + tile_idx + 1] as usize;
                    let t2 = &b2[t2_start..(t2_end + 1).min(b2.len())];
                    let mut ro2 = [0usize; TILE_ROWS];
                    let pb = if has_o1 {
                        for r in 1..TILE_ROWS {
                            let idx = r - 1;
                            ro2[r] = ((t2[idx / 3] >> ((idx % 3) * 10)) & 0x3FF) as usize;
                        }
                        5
                    } else {
                        0
                    };
                    let ext = pb + 32 * plane_b_words_per_hr;
                    (Some(t2), pb, ext, ro2)
                } else {
                    (None, 0, 0, [0usize; TILE_ROWS])
                };

                // For compact tile-stream (`!has_o1`), compute row submask/ext offsets via prefix sum.
                let mut total_esc_bits = 0usize;
                let mut row_esc_offs = [0usize; TILE_ROWS];
                if !has_o1 {
                    for r in 0..TILE_ROWS {
                        row_esc_offs[r] = total_esc_bits;
                        for h in 0..2 {
                            let hr_pa = pa_base + (2 * r + h) * plane_a_words_per_hr;
                            let esc = t1[hr_pa + 1] & t1[hr_pa + 2];
                            total_esc_bits += esc.count_ones() as usize;
                        }
                    }
                }
                let submask_words_len = ceil_div(total_esc_bits, 32);

                // In Mode B `!has_o1`, ext bitstream starts right after `submask_words_len` words.
                let mode_b_ext_word_base = tail1_base + submask_words_len;
                let mut running_tier2_cnt = 0usize;

                for r in 0..TILE_ROWS {
                    let global_r = base_row + r;
                    let use_d4 = ((use_d4_mask16 >> r) & 1) != 0;
                    let prim_delta = if use_d4 { 4 } else { 0 };
                    let sec_delta = if use_d4 { 0 } else { 4 };

                    // Count total escaped lanes in this row (needed for Mode B O(1) interleaved tail).
                    let hr0_pa = pa_base + (2 * r) * plane_a_words_per_hr;
                    let hr1_pa = pa_base + (2 * r + 1) * plane_a_words_per_hr;
                    let row_esc_hr0 = (t1[hr0_pa + 1] & t1[hr0_pa + 2]).count_ones() as usize;
                    let row_esc_hr1 = (t1[hr1_pa + 1] & t1[hr1_pa + 2]).count_ones() as usize;
                    let row_esc_total = row_esc_hr0 + row_esc_hr1;

                    let (row_sub_base_bit, row_ext_base_bit, ext_words_ref) = if mode_a_split {
                        let sub_b = if has_o1 { row_offs1[r] } else { row_esc_offs[r] };
                        let ext_b = if has_o1 {
                            b2_row_cnt_offs[r] * (ext_bits as usize)
                        } else {
                            running_tier2_cnt * (ext_bits as usize)
                        };
                        (sub_b, ext_b, &t2_slice.unwrap()[b2_ext_base..])
                    } else if has_o1 {
                        let sub_b = row_offs1[r];
                        let ext_b = sub_b + row_esc_total;
                        (sub_b, ext_b, &t1[tail1_base..])
                    } else {
                        let sub_b = row_esc_offs[r];
                        let ext_b = running_tier2_cnt * (ext_bits as usize);
                        (sub_b, ext_b, &t1[mode_b_ext_word_base..])
                    };

                    let mut row_tier2_seen = 0usize;
                    let mut row_esc_seen = 0usize;

                    for h in 0..2usize {
                        let hr_idx = 2 * r + h;
                        let hr_pa = pa_base + hr_idx * plane_a_words_per_hr;
                        let sign_p = t1[hr_pa];
                        let ep0 = t1[hr_pa + 1];
                        let ep1 = t1[hr_pa + 2];
                        let esc_mask = ep0 & ep1;

                        let pb_words_slice = if mode_a_split {
                            let t2 = t2_slice.unwrap();
                            &t2[b2_pb_base + hr_idx * plane_b_words_per_hr..]
                        } else {
                            &t1[pb_base + hr_idx * plane_b_words_per_hr..]
                        };

                        for lane in 0..HALF_ROW_COLS {
                            let global_c = base_col + h * HALF_ROW_COLS + lane;
                            let is_esc = ((esc_mask >> lane) & 1) != 0;

                            let delta_opt: Option<i32> = if !is_esc {
                                let ec = (((ep0 >> lane) & 1) | (((ep1 >> lane) & 1) << 1)) as i32;
                                Some(ec + 1)
                            } else {
                                let sub_bit = read_bits_u32(
                                    &t1[tail1_base..],
                                    row_sub_base_bit + row_esc_seen,
                                    1,
                                );
                                row_esc_seen += 1;
                                if sub_bit == 0 {
                                    Some(prim_delta)
                                } else {
                                    let code = read_bits_u32(
                                        ext_words_ref,
                                        row_ext_base_bit + row_tier2_seen * (ext_bits as usize),
                                        ext_bits,
                                    );
                                    row_tier2_seen += 1;
                                    if code == 0 {
                                        None // inline +0.0 (or Row-CSR patched below)
                                    } else if code == 1 {
                                        Some(sec_delta)
                                    } else {
                                        Some((code as i32) + 3)
                                    }
                                }
                            };

                            if global_r >= m || global_c >= k {
                                continue;
                            }

                            let raw16 = match delta_opt {
                                None => 0u16,
                                Some(de) => {
                                    let s = ((sign_p >> lane) & 1) as u16;
                                    let sh = if has_shift {
                                        expert_sh[global_c] as i32
                                    } else {
                                        0i32
                                    };
                                    let exp = (anchors[r] - de + sh) as u16;
                                    let mant: u16 = if plane_a_is_8bit {
                                        let mut top5 = 0u16;
                                        for b in 0..5 {
                                            top5 |= (((t1[hr_pa + 3 + b] >> lane) & 1) as u16)
                                                << (4 - b);
                                        }
                                        let lo2 = ((pb_words_slice[lane >> 4]
                                            >> ((lane & 15) * 2))
                                            & 0x03)
                                            as u16;
                                        (top5 << 2) | lo2
                                    } else {
                                        let top3 = ((((t1[hr_pa + 3] >> lane) & 1) as u16) << 2)
                                            | ((((t1[hr_pa + 4] >> lane) & 1) as u16) << 1)
                                            | (((t1[hr_pa + 5] >> lane) & 1) as u16);
                                        let lo4 = ((pb_words_slice[lane >> 3]
                                            >> ((lane & 7) * 4))
                                            & 0x0F)
                                            as u16;
                                        (top3 << 4) | lo4
                                    };
                                    bf16_pack(s, exp, mant)
                                }
                            };

                            out[(e * m + global_r) * k + global_c] = raw16;
                        }
                    }

                    running_tier2_cnt += row_tier2_seen;
                }
            }
        }
    }

    // Apply sparse Row-CSR patches (100% bit-exact for -0.0, subnormals, outliers, Inf, NaN).
    if has_csr {
        let rp_base = hdr1.csr_rowptr_word_off as usize;
        let ent_base = hdr1.csr_entries_word_off as usize;
        for e in 0..num_experts {
            for r in 0..m {
                for ch in 0..csr_chunk_count {
                    let idx = (e * m + r) * csr_chunk_count + ch;
                    let start = buf1_u32[rp_base + idx] as usize;
                    let end = buf1_u32[rp_base + idx + 1] as usize;
                    for p in start..end {
                        let entry = buf1_u32[ent_base + p];
                        let raw16 = (entry >> 16) as u16;
                        let col = ch * CSR_CHUNK_COLS + (entry & 0xFFFF) as usize;
                        out[(e * m + r) * k + col] = raw16;
                    }
                }
            }
        }
    }

    Ok(out)
}
