// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact decoder for active BF16/FP16 anchor-and-pack formats (`Format 2` `lm_head` /
//! `embed_bf16_chained_popcount_gather_core13` and delegated subtractive-octave formats `10, 11`).
//!
//! Used by: `anchor_and_pack/mod.rs`.
//! Calls: `binary_format`, `subtractive_seven_octave`, `subtractive_four_octave_fp16`.

use crate::next_gen_codec::binary_format::{
    bf16_pack, ceil_div, read_bits_u32, Buffer1Header, FormatId, BUF1_FLAG_HAS_COLUMN_SHIFT,
    BUF1_FLAG_HAS_O1_ROW_OFFSETS, BUF1_FLAG_HAS_ROW_CSR, BUF1_FLAG_PLANE_A_IS_8BIT,
    BUF1_FLAG_PLANE_A_IS_S8, CSR_CHUNK_COLS, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};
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
    let fmt = FormatId::from_u32(hdr1.format_id)
        .ok_or_else(|| format!("Unknown format_id {}", hdr1.format_id))?;
    if fmt != FormatId::Bf16ChainedPopcount12OctDirect {
        return Err(format!("decode_bf16_tensor cannot decode {:?}", fmt));
    }
    let ext_bits: u32 = 3;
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
                let use_d4_mask16 = t1[7] & 0xFFFF;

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

                let mut row_offs1 = [0usize; TILE_ROWS];
                let pa_base = if has_o1 {
                    let off_slice = &t1[8..15]; // 6 words + 1 guard
                    for r in 1..TILE_ROWS {
                        row_offs1[r] = read_bits_u32(off_slice, (r - 1) * 12, 12) as usize;
                    }
                    8 + 6
                } else {
                    8
                };
                let pb_base = pa_base + 32 * plane_a_words_per_hr;
                let tail1_base = pb_base + 32 * plane_b_words_per_hr;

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

                    let (row_sub_base_bit, row_ext_base_bit, ext_words_ref) = if has_o1 {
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

                        let pb_words_slice = &t1[pb_base + hr_idx * plane_b_words_per_hr..];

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
