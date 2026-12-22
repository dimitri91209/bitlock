// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `BitNest-1R` zero-shift direct-to-3-pass-Karatsuba `BF16` encoder and bit-exact decoder
//! (`proofs/LosslessSparseInt4/NextGenBitNest1RKaratsuba.lean`).
//!
//! Layout contract (all `u32` words, `0` floats, `0` runtime octave shifts):
//! - `Buffer 1` (`weight_buf1_u32`): `Buffer1Header` (`64 B`), `tile_off_u32[total_tiles + 1]`,
//!   `tiles_data1[]` (`4 × u32` `row_anchor_biased_u8` on `blk64_idx % group_k_blocks == 0`,
//!   `160 × u32` dense `0`-straddle `5`-bitplane `draft_q6` indexed by
//!   `bit_plane * 32 + half_row_idx` where `half_row_idx = (k_half << 4) | row_local`,
//!   LSB-first `6b` escape tail in `k_half` outer / `row_local` inner / `lane_idx` innermost order),
//!   `+2` `0u` sentinels, optional chunked `32b` `Row-CSR`, optional `expert_desc_u32`, trailing `0u`.
//! - `Buffer 2` (`weight_buf2_u32`): `Buffer2Header` (`24 B`, `word[4] = tail16_row_ptr_word_off`,
//!   `word[5] = tail16_blk_cnt_word_off`), `tile_off_u32[total_tiles + 1]`, `tiles_data2[]`
//!   (`32 × u32` flat `high_limb_lsb` + `32 × u32` flat `low_limb_neg` indexed by
//!   `half_row_idx = (k_half << 4) | row_local`, single `w0_b6`-tightened `findMSB` `w0[5:0]`
//!   bitstream in `k_half` outer / `row_local` inner order), `+2` `0u` sentinels,
//!   optional `16b` `Tail-CSR` (`tail16_row_ptr_u32`, `tail16_blk_cnt_u4`, packed `tail16_entries_u16`
//!   with `+1` trailing `0u` sentinel).
//!
//! Used by: `engine/src/next_gen_codec/anchor_and_pack.rs`, `engine/src/next_gen_codec/verify_lossless.rs`.
//! Calls: `engine/src/next_gen_codec/binary_format.rs`, `engine/src/next_gen_codec/funnel_norms.rs`
//! (`isqrt_ceil_u128`).

use crate::next_gen_codec::anchor_and_pack::{Bf16EncodeOptions, EncodedBf16Buffers};
use crate::next_gen_codec::binary_format::{
    ceil_div, decode_group_k_blocks_flag, encode_group_k_blocks_flag,
    resolve_codec_group_k_blocks, Buffer1Header, Buffer2Header, FormatId, ABSENT_WORD_OFF,
    BUF1_FLAG_BITNEST_1R, BUF1_FLAG_BUF2_HAS_TAIL_CSR, BUF1_FLAG_HAS_COLUMN_SHIFT,
    BUF1_FLAG_HAS_ROW_CSR, BUF1_FLAG_IS_MOE_3D, BUF1_FLAG_W0_B6_TIGHT, BUFFER1_MAGIC_U32,
    BUFFER2_MAGIC_U32, CSR_CHUNK_COLS, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::funnel_norms::isqrt_ceil_u128;

/// Maximum `16`-bit `Tail-CSR` entries stored per `(expert, row, blk64)` block (`4`-bit nibble).
const MAX_TAIL16_PER_BLOCK: usize = 15;
/// Anchor bias stored in `row_anchor_biased_u8 = row_anchor_exp + 8` (`[-8..+247] -> [0..255]`).
const ANCHOR_EXP_BIAS: i32 = 8;
/// Default biased anchor for empty / padding rows (`127 + 8 = 135`).
const EMPTY_ROW_ANCHOR_BIASED: u8 = 135;

/// LSB-first `u32` bitstream writer (`0` cross-word overflow, `0` floats).
struct LsbBitWriter {
    words: Vec<u32>,
    bit_cursor: usize,
}

impl LsbBitWriter {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            bit_cursor: 0,
        }
    }

    #[inline]
    fn push_bits(&mut self, value_bits: u32, bit_width: u32) {
        if bit_width == 0 {
            return;
        }
        let mask = if bit_width == 32 {
            u32::MAX
        } else {
            (1u32 << bit_width) - 1u32
        };
        let masked_value = value_bits & mask;
        let word_idx = self.bit_cursor >> 5;
        let bit_shift = (self.bit_cursor & 31) as u32;
        if self.words.len() <= word_idx {
            self.words.resize(word_idx + 1, 0u32);
        }
        self.words[word_idx] |= masked_value << bit_shift;
        if bit_shift + bit_width > 32 {
            if self.words.len() <= word_idx + 1 {
                self.words.resize(word_idx + 2, 0u32);
            }
            self.words[word_idx + 1] |= masked_value >> (32u32 - bit_shift);
        }
        self.bit_cursor += bit_width as usize;
    }

    fn into_words(self) -> Vec<u32> {
        self.words
    }
}

/// Read `bit_width` (`0..=16`) LSB-first bits from `slice` at `bit_offset` (`0` shift-UB).
#[inline]
fn read_lsb_bits(slice: &[u32], base_word: usize, bit_offset: usize, bit_width: u32) -> u32 {
    if bit_width == 0 {
        return 0u32;
    }
    let word_idx = base_word + (bit_offset >> 5);
    let bit_shift = (bit_offset & 31) as u32;
    let low_word = slice.get(word_idx).copied().unwrap_or(0u32);
    let combined = if bit_shift + bit_width <= 32 {
        low_word >> bit_shift
    } else {
        let high_word = slice.get(word_idx + 1).copied().unwrap_or(0u32);
        (low_word >> bit_shift) | (high_word << (32u32 - bit_shift))
    };
    combined & ((1u32 << bit_width) - 1u32)
}

/// Compute `w0_b6`-tightened `w0[5:0]` bit-width (`0..=6`) from `(radix128_high, low_limb_neg)`.
#[inline]
pub fn bitnest_1r_low_limb_nbits(
    radix128_high: i32,
    low_limb_neg: u32,
    use_w0_b6_tight: bool,
) -> u32 {
    let abs_high = radix128_high.unsigned_abs();
    if abs_high == 0 {
        return 0u32;
    }
    let same_sign_flag = if use_w0_b6_tight {
        u32::from(low_limb_neg == u32::from(radix128_high < 0))
    } else {
        0u32
    };
    let shifted_key = abs_high - 1u32 + same_sign_flag;
    let msb_position = if shifted_key == 0 {
        0u32
    } else {
        31u32 - shifted_key.leading_zeros()
    };
    6u32 - msb_position
}

/// Encode a `2D [row_count, col_count]` or `3D [num_experts, row_count, col_count]` `BF16` tensor
/// using `BitNest-1R` (`Spec 04` §§1–2) with `w0_b6`-tightened `1`-stream `findMSB` `W0` and
/// `16`-bit tile-local `Tail-CSR`.
pub fn encode_bf16_bitnest_1r_tensor(
    weights_bf16: &[u16],
    num_experts: usize,
    row_count: usize,
    col_count: usize,
    column_shifts_i8: &[i8],
    encode_options: Bf16EncodeOptions,
) -> Result<EncodedBf16Buffers, String> {
    if num_experts == 0 || row_count == 0 || col_count == 0 {
        return Err(format!(
            "Invalid zero dimension for BitNest-1R: E={num_experts}, M={row_count}, K={col_count}"
        ));
    }
    if weights_bf16.len() != num_experts * row_count * col_count {
        return Err(format!(
            "BitNest-1R weight length mismatch: got {}, expected {}",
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
            "BitNest-1R column_shifts_i8 len {} != E*K ({}) or shared K ({})",
            column_shifts_i8.len(),
            num_experts * col_count,
            col_count
        ));
    }

    let row_tiles = ceil_div(row_count, TILE_ROWS);
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let tiles_per_expert = row_tiles * num_blk64;
    let total_tiles = num_experts * tiles_per_expert;
    let group_k_blocks = resolve_codec_group_k_blocks(num_blk64 as u32) as usize;
    let csr_chunk_count = ceil_div(col_count, CSR_CHUNK_COLS);
    let total_rows = num_experts * row_count;
    let blk_cnt_words_per_row = ceil_div(num_blk64, 8);

    let mut tile_off1: Vec<u32> = Vec::with_capacity(total_tiles + 1);
    let mut tiles_data1: Vec<u32> = Vec::new();
    let mut tile_off2: Vec<u32> = Vec::with_capacity(total_tiles + 1);
    let mut tiles_data2: Vec<u32> = Vec::new();

    let mut row_csr_buckets: Vec<Vec<u32>> = vec![Vec::new(); total_rows * csr_chunk_count];
    let mut total_row_csr_entries: usize = 0;

    let mut tail16_per_row: Vec<Vec<u16>> = vec![Vec::new(); total_rows];
    let mut tail16_blk_cnt_u4: Vec<u32> = vec![0u32; total_rows * blk_cnt_words_per_row];
    let mut total_tail16_entries: usize = 0;

    for expert_idx in 0..num_experts {
        let expert_weights =
            &weights_bf16[expert_idx * row_count * col_count..(expert_idx + 1) * row_count * col_count];
        let expert_shifts: &[i8] = if !encode_options.has_column_shift {
            &[]
        } else if shared_shift_1d {
            column_shifts_i8
        } else {
            &column_shifts_i8[expert_idx * col_count..(expert_idx + 1) * col_count]
        };

        for row_tile_idx in 0..row_tiles {
            let row_base = row_tile_idx * TILE_ROWS;
            let mut group_anchor_exps = [127i32; TILE_ROWS];

            for blk64_idx in 0..num_blk64 {
                let is_group_start = (blk64_idx % group_k_blocks) == 0;
                if is_group_start {
                    let group_col_start = blk64_idx * TILE_COLS;
                    let group_col_end =
                        ((blk64_idx + group_k_blocks) * TILE_COLS).min(col_count);
                    for row_local in 0..TILE_ROWS {
                        let global_row = row_base + row_local;
                        if global_row >= row_count {
                            group_anchor_exps[row_local] = 127;
                            continue;
                        }
                        let row_slice =
                            &expert_weights[global_row * col_count..(global_row + 1) * col_count];
                        let mut max_shifted_exp = i32::MIN;
                        for col_idx in group_col_start..group_col_end {
                            let raw_bits = row_slice[col_idx];
                            let raw_exp = ((raw_bits >> 7) & 0xFF) as i32;
                            if (1..=254).contains(&raw_exp) {
                                let col_shift = if expert_shifts.is_empty() {
                                    0i32
                                } else {
                                    expert_shifts[col_idx] as i32
                                };
                                let shifted_exp = raw_exp - col_shift;
                                if shifted_exp > max_shifted_exp {
                                    max_shifted_exp = shifted_exp;
                                }
                            }
                        }
                        group_anchor_exps[row_local] = if max_shifted_exp == i32::MIN {
                            127
                        } else {
                            max_shifted_exp.clamp(-8, 247)
                        };
                    }
                }

                tile_off1.push(tiles_data1.len() as u32);
                tile_off2.push(tiles_data2.len() as u32);

                if is_group_start {
                    for word_idx in 0..4 {
                        let mut packed_anchors = 0u32;
                        for byte_idx in 0..4 {
                            let row_local = word_idx * 4 + byte_idx;
                            let global_row = row_base + row_local;
                            let biased_anchor = if global_row >= row_count {
                                EMPTY_ROW_ANCHOR_BIASED
                            } else {
                                (group_anchor_exps[row_local] + ANCHOR_EXP_BIAS) as u8
                            };
                            packed_anchors |= (biased_anchor as u32) << (byte_idx * 8);
                        }
                        tiles_data1.push(packed_anchors);
                    }
                }

                let mut dense_q6_words = [0u32; 160];
                let mut escape_writer = LsbBitWriter::new();
                let mut flat_lsb_words = [0u32; 32];
                let mut flat_neg_words = [0u32; 32];
                let mut w0_stream_writer = LsbBitWriter::new();
                let mut block_tail16_counts = [0usize; TILE_ROWS];

                // Strictly k_half outer (0..1), row_local inner (0..15), lane_idx innermost (0..31)
                // matching verified Verify shader stream consumption order.
                for k_half in 0..2usize {
                    for row_local in 0..TILE_ROWS {
                        let global_row = row_base + row_local;
                        let half_row_idx = (k_half << 4) | row_local;
                        let flat_row_idx = expert_idx * row_count + global_row;

                        for lane_idx in 0..HALF_ROW_COLS {
                            let col_in_blk64 = k_half * HALF_ROW_COLS + lane_idx;
                            let col_idx = blk64_idx * TILE_COLS + col_in_blk64;

                            let mut draft_q6: i32 = 0;
                            let mut high_limb_lsb: u32 = 0;
                            let mut low_limb_neg: u32 = 0;
                            let mut radix128_high: i32 = 0;
                            let mut radix128_low: i32 = 0;

                            if global_row < row_count && col_idx < col_count {
                                let raw_bits = expert_weights[global_row * col_count + col_idx];
                                if raw_bits != 0u16 {
                                    let sign_bit = ((raw_bits >> 15) & 1) as u32;
                                    let raw_exp = ((raw_bits >> 7) & 0xFF) as i32;
                                    let mantissa7 = (raw_bits & 0x7F) as u32;
                                    if (1..=254).contains(&raw_exp) {
                                        let col_shift = if expert_shifts.is_empty() {
                                            0i32
                                        } else {
                                            expert_shifts[col_idx] as i32
                                        };
                                        let delta =
                                            group_anchor_exps[row_local] - (raw_exp - col_shift);
                                        if (0..=5).contains(&delta) {
                                            let shifted_mag =
                                                ((128u32 + mantissa7) << (5 - delta) as u32) as i32;
                                            let weight_signed = if sign_bit != 0 {
                                                -shifted_mag
                                            } else {
                                                shifted_mag
                                            };
                                            radix128_high = (weight_signed + 64) >> 7;
                                            radix128_low = weight_signed - (radix128_high << 7);
                                            draft_q6 = (weight_signed + 128) >> 8;
                                            high_limb_lsb = (radix128_high & 1) as u32;
                                            low_limb_neg = u32::from(radix128_low < 0);
                                        } else if (6..=9).contains(&delta)
                                            && block_tail16_counts[row_local] < MAX_TAIL16_PER_BLOCK
                                        {
                                            let entry16: u16 = ((col_in_blk64 as u16) << 10)
                                                | ((sign_bit as u16) << 9)
                                                | (((delta - 6) as u16) << 7)
                                                | (mantissa7 as u16);
                                            tail16_per_row[flat_row_idx].push(entry16);
                                            block_tail16_counts[row_local] += 1;
                                            total_tail16_entries += 1;
                                        } else {
                                            let chunk_idx = col_idx / CSR_CHUNK_COLS;
                                            let col_in_chunk = (col_idx % CSR_CHUNK_COLS) as u32;
                                            let csr_entry =
                                                ((raw_bits as u32) << 16) | col_in_chunk;
                                            row_csr_buckets
                                                [flat_row_idx * csr_chunk_count + chunk_idx]
                                                .push(csr_entry);
                                            total_row_csr_entries += 1;
                                        }
                                    } else {
                                        // -0.0, subnormals, +/-Inf, NaN -> 32-bit Row-CSR
                                        let chunk_idx = col_idx / CSR_CHUNK_COLS;
                                        let col_in_chunk = (col_idx % CSR_CHUNK_COLS) as u32;
                                        let csr_entry =
                                            ((raw_bits as u32) << 16) | col_in_chunk;
                                        row_csr_buckets
                                            [flat_row_idx * csr_chunk_count + chunk_idx]
                                            .push(csr_entry);
                                        total_row_csr_entries += 1;
                                    }
                                }
                            }

                            let code5: u32 = if (-15..=15).contains(&draft_q6) {
                                (draft_q6 as u32) & 0x1Fu32
                            } else {
                                let escape_sign = u32::from(draft_q6 < 0);
                                let abs_minus_16 = draft_q6.unsigned_abs() - 16u32;
                                debug_assert!(abs_minus_16 <= 16);
                                let escape_code6 = (escape_sign << 5) | abs_minus_16;
                                escape_writer.push_bits(escape_code6, 6u32);
                                0x10u32
                            };

                            let lane_shift = lane_idx as u32;
                            dense_q6_words[half_row_idx] |= (code5 & 1u32) << lane_shift;
                            dense_q6_words[32 + half_row_idx] |=
                                ((code5 >> 1) & 1u32) << lane_shift;
                            dense_q6_words[64 + half_row_idx] |=
                                ((code5 >> 2) & 1u32) << lane_shift;
                            dense_q6_words[96 + half_row_idx] |=
                                ((code5 >> 3) & 1u32) << lane_shift;
                            dense_q6_words[128 + half_row_idx] |=
                                ((code5 >> 4) & 1u32) << lane_shift;

                            flat_lsb_words[half_row_idx] |= high_limb_lsb << lane_shift;
                            flat_neg_words[half_row_idx] |= low_limb_neg << lane_shift;

                            let low_limb_nbits =
                                bitnest_1r_low_limb_nbits(radix128_high, low_limb_neg, true);
                            if low_limb_nbits > 0 {
                                let shift_amount = 6u32 - low_limb_nbits;
                                let top_bits = ((radix128_low as u32) & 0x3Fu32) >> shift_amount;
                                w0_stream_writer.push_bits(top_bits, low_limb_nbits);
                            }
                        }
                    }
                }

                // Record per-(row, blk64) 4-bit Tail-CSR counts for this tile.
                for row_local in 0..TILE_ROWS {
                    let global_row = row_base + row_local;
                    if global_row < row_count && block_tail16_counts[row_local] > 0 {
                        let flat_row_idx = expert_idx * row_count + global_row;
                        let cnt_word_idx = flat_row_idx * blk_cnt_words_per_row + (blk64_idx >> 3);
                        let nibble_shift = ((blk64_idx & 7) * 4) as u32;
                        tail16_blk_cnt_u4[cnt_word_idx] |=
                            (block_tail16_counts[row_local] as u32) << nibble_shift;
                    }
                }

                tiles_data1.extend_from_slice(&dense_q6_words);
                tiles_data1.extend_from_slice(&escape_writer.into_words());

                tiles_data2.extend_from_slice(&flat_lsb_words);
                tiles_data2.extend_from_slice(&flat_neg_words);
                tiles_data2.extend_from_slice(&w0_stream_writer.into_words());
            }
        }
    }

    tile_off1.push(tiles_data1.len() as u32);
    tile_off2.push(tiles_data2.len() as u32);

    // Assemble weight_buf1_u32
    let tile_off1_word_off = Buffer1Header::WORD_COUNT as u32;
    let tiles_data1_word_off = tile_off1_word_off + tile_off1.len() as u32;
    let mut buf1_u32: Vec<u32> = Vec::with_capacity(
        tiles_data1_word_off as usize + tiles_data1.len() + 2 + total_row_csr_entries + 64,
    );
    buf1_u32.resize(Buffer1Header::WORD_COUNT, 0u32);
    buf1_u32.extend_from_slice(&tile_off1);
    buf1_u32.extend_from_slice(&tiles_data1);
    buf1_u32.push(0u32);
    buf1_u32.push(0u32);

    let (csr_rowptr_word_off, csr_entries_word_off) = if total_row_csr_entries > 0 {
        let rowptr_off = buf1_u32.len() as u32;
        let mut cursor = 0u32;
        for bucket in &row_csr_buckets {
            buf1_u32.push(cursor);
            cursor += bucket.len() as u32;
        }
        buf1_u32.push(cursor);
        let entries_off = buf1_u32.len() as u32;
        for bucket in &row_csr_buckets {
            buf1_u32.extend_from_slice(bucket);
        }
        (rowptr_off, entries_off)
    } else {
        (ABSENT_WORD_OFF, ABSENT_WORD_OFF)
    };

    let expert_desc_word_off = if num_experts > 1 {
        let desc_off = buf1_u32.len() as u32;
        for expert_idx in 0..num_experts {
            buf1_u32.push((expert_idx * tiles_per_expert) as u32);
            buf1_u32.push((expert_idx * row_count * csr_chunk_count) as u32);
        }
        desc_off
    } else {
        ABSENT_WORD_OFF
    };
    buf1_u32.push(0u32); // final trailing 0u sentinel

    let mut flags = BUF1_FLAG_BITNEST_1R
        | BUF1_FLAG_W0_B6_TIGHT
        | encode_group_k_blocks_flag(group_k_blocks as u32);
    if total_row_csr_entries > 0 {
        flags |= BUF1_FLAG_HAS_ROW_CSR;
    }
    if total_tail16_entries > 0 {
        flags |= BUF1_FLAG_BUF2_HAS_TAIL_CSR;
    }
    if encode_options.has_column_shift {
        flags |= BUF1_FLAG_HAS_COLUMN_SHIFT;
    }
    if num_experts > 1 {
        flags |= BUF1_FLAG_IS_MOE_3D;
    }

    let header1 = Buffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft.as_u32(),
        flags,
        orig_m: row_count as u32,
        orig_k: col_count as u32,
        num_experts: num_experts as u32,
        tile_off_word_off: tile_off1_word_off,
        tiles_data_word_off: tiles_data1_word_off,
        csr_rowptr_word_off,
        csr_entries_word_off,
        expert_desc_word_off,
        funnel_norms_word_off: ABSENT_WORD_OFF,
        csr_chunk_count: csr_chunk_count as u32,
        n_csr_entries: total_row_csr_entries as u32,
        total_tiles: total_tiles as u32,
        reserved_zero: 0u32,
    };
    buf1_u32[0..Buffer1Header::WORD_COUNT].copy_from_slice(&header1.to_words());

    // Assemble weight_buf2_u32
    let tile_off2_word_off = Buffer2Header::WORD_COUNT as u32;
    let tiles_data2_word_off = tile_off2_word_off + tile_off2.len() as u32;
    let mut buf2_u32: Vec<u32> = Vec::with_capacity(
        tiles_data2_word_off as usize
            + tiles_data2.len()
            + 2
            + total_rows
            + 1
            + tail16_blk_cnt_u4.len()
            + ceil_div(total_tail16_entries, 2)
            + 2,
    );
    buf2_u32.resize(Buffer2Header::WORD_COUNT, 0u32);
    buf2_u32.extend_from_slice(&tile_off2);
    buf2_u32.extend_from_slice(&tiles_data2);
    buf2_u32.push(0u32);
    buf2_u32.push(0u32);

    let (tail16_row_ptr_word_off, tail16_blk_cnt_word_off) = if total_tail16_entries > 0 {
        let row_ptr_off = buf2_u32.len() as u32;
        let mut u16_cursor = 0u32;
        for row_entries in &tail16_per_row {
            buf2_u32.push(u16_cursor);
            u16_cursor += row_entries.len() as u32;
        }
        buf2_u32.push(u16_cursor);

        let blk_cnt_off = buf2_u32.len() as u32;
        buf2_u32.extend_from_slice(&tail16_blk_cnt_u4);

        let mut flat_u16_entries: Vec<u16> = Vec::with_capacity(total_tail16_entries);
        for row_entries in &tail16_per_row {
            flat_u16_entries.extend_from_slice(row_entries);
        }
        for pair in flat_u16_entries.chunks(2) {
            let low_half = pair[0] as u32;
            let high_half = if pair.len() > 1 { pair[1] as u32 } else { 0u32 };
            buf2_u32.push(low_half | (high_half << 16));
        }
        buf2_u32.push(0u32); // +1 trailing 0u sentinel after tail16_entries_u16
        (row_ptr_off, blk_cnt_off)
    } else {
        buf2_u32.push(0u32); // trailing 0u sentinel
        (ABSENT_WORD_OFF, ABSENT_WORD_OFF)
    };

    let header2 = Buffer2Header {
        magic_u32: BUFFER2_MAGIC_U32,
        format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft.as_u32(),
        tile_off_word_off: tile_off2_word_off,
        tiles_data_word_off: tiles_data2_word_off,
        tail_csr_rowptr_word_off: tail16_row_ptr_word_off,
        tail_csr_entries_word_off: tail16_blk_cnt_word_off,
    };
    buf2_u32[0..Buffer2Header::WORD_COUNT].copy_from_slice(&header2.to_words());

    Ok(EncodedBf16Buffers {
        buf1_u32,
        buf2_u32: Some(buf2_u32),
        header1,
        n_csr_entries: total_row_csr_entries,
    })
}

/// Bit-exact `BitNest-1R` decoder reconstructing `[E, M, K]` raw `u16` `BF16` weights (`0` floats).
pub fn decode_bf16_bitnest_1r_tensor(
    buf1_u32: &[u32],
    buf2_u32: Option<&[u32]>,
    column_shifts_i8: &[i8],
) -> Result<Vec<u16>, String> {
    let header1 = Buffer1Header::from_words(buf1_u32)?;
    if (header1.flags & BUF1_FLAG_BITNEST_1R) == 0 {
        return Err("decode_bf16_bitnest_1r_tensor called without BUF1_FLAG_BITNEST_1R".to_string());
    }
    let buf2 = buf2_u32.ok_or_else(|| "BitNest-1R decode requires weight_buf2_u32".to_string())?;
    let header2 = Buffer2Header::from_words(buf2)?;

    let num_experts = header1.num_experts as usize;
    let row_count = header1.orig_m as usize;
    let col_count = header1.orig_k as usize;
    let row_tiles = ceil_div(row_count, TILE_ROWS);
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let tiles_per_expert = row_tiles * num_blk64;
    let group_k_blocks = decode_group_k_blocks_flag(header1.flags) as usize;
    let use_w0_b6_tight = (header1.flags & BUF1_FLAG_W0_B6_TIGHT) != 0;
    let has_column_shift = (header1.flags & BUF1_FLAG_HAS_COLUMN_SHIFT) != 0;
    let has_row_csr = (header1.flags & BUF1_FLAG_HAS_ROW_CSR) != 0;
    let has_tail16 = (header1.flags & BUF1_FLAG_BUF2_HAS_TAIL_CSR) != 0
        && header2.tail_csr_rowptr_word_off != ABSENT_WORD_OFF
        && header2.tail_csr_entries_word_off != ABSENT_WORD_OFF;
    let shared_shift_1d =
        has_column_shift && num_experts > 1 && column_shifts_i8.len() == col_count;

    let tile_off1_base = header1.tile_off_word_off as usize;
    let tiles_data1_base = header1.tiles_data_word_off as usize;
    let tile_off2_base = header2.tile_off_word_off as usize;
    let tiles_data2_base = header2.tiles_data_word_off as usize;

    let mut output_bf16 = vec![0u16; num_experts * row_count * col_count];

    for expert_idx in 0..num_experts {
        let expert_shifts: &[i8] = if !has_column_shift {
            &[]
        } else if shared_shift_1d {
            column_shifts_i8
        } else {
            &column_shifts_i8[expert_idx * col_count..(expert_idx + 1) * col_count]
        };

        for row_tile_idx in 0..row_tiles {
            let row_base = row_tile_idx * TILE_ROWS;
            let mut group_anchor_exps = [127i32; TILE_ROWS];

            for blk64_idx in 0..num_blk64 {
                let tile_idx = expert_idx * tiles_per_expert + row_tile_idx * num_blk64 + blk64_idx;
                let tile_word_base1 =
                    tiles_data1_base + buf1_u32[tile_off1_base + tile_idx] as usize;
                let is_group_start = (blk64_idx % group_k_blocks) == 0;
                if is_group_start {
                    for word_idx in 0..4 {
                        let packed = buf1_u32[tile_word_base1 + word_idx];
                        for byte_idx in 0..4 {
                            let biased = ((packed >> (byte_idx * 8)) & 0xFF) as i32;
                            group_anchor_exps[word_idx * 4 + byte_idx] = biased - ANCHOR_EXP_BIAS;
                        }
                    }
                }
                let buf1_body_base = tile_word_base1 + if is_group_start { 4 } else { 0 };
                let buf1_esc_base = buf1_body_base + 160;
                let buf2_tile_base =
                    tiles_data2_base + buf2[tile_off2_base + tile_idx] as usize;
                let buf2_w0_base = buf2_tile_base + 64;

                let mut esc_bit_cursor: usize = 0;
                let mut w0_bit_cursor: usize = 0;

                for k_half in 0..2usize {
                    for row_local in 0..TILE_ROWS {
                        let global_row = row_base + row_local;
                        let half_row_idx = (k_half << 4) | row_local;
                        let plane0_word = buf1_u32[buf1_body_base + half_row_idx];
                        let plane1_word = buf1_u32[buf1_body_base + 32 + half_row_idx];
                        let plane2_word = buf1_u32[buf1_body_base + 64 + half_row_idx];
                        let plane3_word = buf1_u32[buf1_body_base + 96 + half_row_idx];
                        let plane4_word = buf1_u32[buf1_body_base + 128 + half_row_idx];
                        let lsb_word = buf2[buf2_tile_base + half_row_idx];
                        let neg_word = buf2[buf2_tile_base + 32 + half_row_idx];

                        for lane_idx in 0..HALF_ROW_COLS {
                            let lane_shift = lane_idx as u32;
                            let code5 = ((plane0_word >> lane_shift) & 1u32)
                                | (((plane1_word >> lane_shift) & 1u32) << 1)
                                | (((plane2_word >> lane_shift) & 1u32) << 2)
                                | (((plane3_word >> lane_shift) & 1u32) << 3)
                                | (((plane4_word >> lane_shift) & 1u32) << 4);
                            let mut draft_q6 = ((code5 << 27) as i32) >> 27;
                            if draft_q6 == -16 {
                                let escape_code6 =
                                    read_lsb_bits(buf1_u32, buf1_esc_base, esc_bit_cursor, 6);
                                esc_bit_cursor += 6;
                                let abs_escaped = ((escape_code6 & 0x1Fu32) + 16u32) as i32;
                                let sign_mask = -((escape_code6 >> 5) as i32);
                                draft_q6 = (abs_escaped ^ sign_mask) - sign_mask;
                            }

                            let high_limb_lsb = (lsb_word >> (lane_idx as u32)) & 1u32;
                            let low_limb_neg = (neg_word >> (lane_idx as u32)) & 1u32;
                            let radix128_high = (draft_q6 << 1)
                                + (high_limb_lsb as i32) * (((low_limb_neg as i32) << 1) - 1);

                            let low_limb_nbits = bitnest_1r_low_limb_nbits(
                                radix128_high,
                                low_limb_neg,
                                use_w0_b6_tight,
                            );
                            let low_limb_u6 = if low_limb_nbits == 0 {
                                0u32
                            } else {
                                let raw_bits = read_lsb_bits(
                                    buf2,
                                    buf2_w0_base,
                                    w0_bit_cursor,
                                    low_limb_nbits,
                                );
                                w0_bit_cursor += low_limb_nbits as usize;
                                (raw_bits << (6u32 - low_limb_nbits)) & 0x3Fu32
                            };
                            let radix128_low = (low_limb_u6 as i32) - ((low_limb_neg << 6) as i32);

                            let col_idx = blk64_idx * TILE_COLS + k_half * HALF_ROW_COLS + lane_idx;
                            if global_row < row_count && col_idx < col_count {
                                let weight_signed = (radix128_high << 7) + radix128_low;
                                if weight_signed != 0 {
                                    let sign_bit = u16::from(weight_signed < 0);
                                    let magnitude = weight_signed.unsigned_abs();
                                    let msb_pos = 31u32 - magnitude.leading_zeros();
                                    let delta = 12i32 - (msb_pos as i32);
                                    let col_shift = if expert_shifts.is_empty() {
                                        0i32
                                    } else {
                                        expert_shifts[col_idx] as i32
                                    };
                                    let exponent =
                                        (group_anchor_exps[row_local] - delta + col_shift) as u16;
                                    let mantissa7 =
                                        ((magnitude >> (msb_pos - 7u32)) & 0x7Fu32) as u16;
                                    let raw_bf16 = (sign_bit << 15) | (exponent << 7) | mantissa7;
                                    output_bf16
                                        [(expert_idx * row_count + global_row) * col_count + col_idx] =
                                        raw_bf16;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply 16-bit Tail-CSR (`delta in {6..9}`)
    if has_tail16 {
        let total_rows = num_experts * row_count;
        let blk_cnt_words_per_row = ceil_div(num_blk64, 8);
        let row_ptr_base = header2.tail_csr_rowptr_word_off as usize;
        let blk_cnt_base = header2.tail_csr_entries_word_off as usize;
        let entries_word_base = blk_cnt_base + total_rows * blk_cnt_words_per_row;

        for expert_idx in 0..num_experts {
            let expert_shifts: &[i8] = if !has_column_shift {
                &[]
            } else if shared_shift_1d {
                column_shifts_i8
            } else {
                &column_shifts_i8[expert_idx * col_count..(expert_idx + 1) * col_count]
            };

            for global_row in 0..row_count {
                let flat_row_idx = expert_idx * row_count + global_row;
                let mut u16_idx = buf2[row_ptr_base + flat_row_idx] as usize;
                let row_end = buf2[row_ptr_base + flat_row_idx + 1] as usize;
                if u16_idx == row_end {
                    continue;
                }
                let row_tile_idx = global_row / TILE_ROWS;
                let row_local = global_row % TILE_ROWS;

                for blk64_idx in 0..num_blk64 {
                    let cnt_word = buf2
                        [blk_cnt_base + flat_row_idx * blk_cnt_words_per_row + (blk64_idx >> 3)];
                    let count_in_blk = ((cnt_word >> ((blk64_idx & 7) * 4)) & 0xFu32) as usize;
                    if count_in_blk == 0 {
                        continue;
                    }
                    let group_start_blk = blk64_idx - (blk64_idx % group_k_blocks);
                    let group_tile_idx =
                        expert_idx * tiles_per_expert + row_tile_idx * num_blk64 + group_start_blk;
                    let anchor_word = buf1_u32
                        [tiles_data1_base + buf1_u32[tile_off1_base + group_tile_idx] as usize + (row_local >> 2)];
                    let anchor_exp =
                        (((anchor_word >> ((row_local & 3) * 8)) & 0xFF) as i32) - ANCHOR_EXP_BIAS;

                    for _entry_idx in 0..count_in_blk {
                        let packed_word = buf2[entries_word_base + (u16_idx >> 1)];
                        let entry16 = ((packed_word >> ((u16_idx & 1) * 16)) & 0xFFFFu32) as u16;
                        u16_idx += 1;
                        let col_in_blk64 = ((entry16 >> 10) & 0x3Fu16) as usize;
                        let sign_bit = (entry16 >> 9) & 1u16;
                        let delta = (((entry16 >> 7) & 0x3u16) as i32) + 6;
                        let mantissa7 = entry16 & 0x7Fu16;
                        let col_idx = blk64_idx * TILE_COLS + col_in_blk64;
                        let col_shift = if expert_shifts.is_empty() {
                            0i32
                        } else {
                            expert_shifts[col_idx] as i32
                        };
                        let exponent = (anchor_exp - delta + col_shift) as u16;
                        output_bf16[flat_row_idx * col_count + col_idx] =
                            (sign_bit << 15) | (exponent << 7) | mantissa7;
                    }
                }
            }
        }
    }

    // Apply 32-bit Row-CSR (`delta >= 10`, `> 15` Tail-CSR overflow, `-0.0`, subnormals, specials)
    if has_row_csr
        && header1.csr_rowptr_word_off != ABSENT_WORD_OFF
        && header1.csr_entries_word_off != ABSENT_WORD_OFF
    {
        let csr_chunk_count = header1.csr_chunk_count as usize;
        let rowptr_base = header1.csr_rowptr_word_off as usize;
        let entries_base = header1.csr_entries_word_off as usize;
        let total_rows = num_experts * row_count;
        for flat_row_idx in 0..total_rows {
            for chunk_idx in 0..csr_chunk_count {
                let bucket_idx = flat_row_idx * csr_chunk_count + chunk_idx;
                let start = buf1_u32[rowptr_base + bucket_idx] as usize;
                let end = buf1_u32[rowptr_base + bucket_idx + 1] as usize;
                for entry_idx in start..end {
                    let csr_entry = buf1_u32[entries_base + entry_idx];
                    let raw_bf16 = (csr_entry >> 16) as u16;
                    let col_in_chunk = (csr_entry & 0xFFFFu32) as usize;
                    let col_idx = chunk_idx * CSR_CHUNK_COLS + col_in_chunk;
                    output_bf16[flat_row_idx * col_count + col_idx] = raw_bf16;
                }
            }
        }
    }

    Ok(output_bf16)
}

/// Compute `FlashProve` Ball-and-Box exact pure-integer per-row residual norms for `BitNest-1R`
/// `lm_head` (`Spec 04 §1.4`, backed by `flashprove_ball_box_common_exp_zero_flip_exact`, `0` floats).
///
/// Returns `(row_residual_norm_ceil_u16, row_max_anchor_exp_u8)` where:
/// - `row_max_anchor_exp_u8[row] = (row_max_anchor_exp + 8) as u8` (`row_max_anchor_exp in [-8..247]`),
/// - `row_residual_norm_ceil_u16[row] = ceil(sqrt(sum_k ceil(|R_scaled[row, k]|)^2))` in dyadic
///   units of `2^(row_max_anchor_exp - 12)`, saturating to `u16::MAX` on non-finite rows.
pub fn compute_bitnest1r_flashprove_row_norms(
    weights_bf16: &[u16],
    row_count: usize,
    col_count: usize,
    column_shifts_i8: &[i8],
) -> Result<(Vec<u16>, Vec<u8>), String> {
    if row_count == 0 || col_count == 0 {
        return Err(format!(
            "Invalid zero dimension for FlashProve norms: M={row_count}, K={col_count}"
        ));
    }
    if weights_bf16.len() != row_count * col_count {
        return Err(format!(
            "FlashProve weight length mismatch: got {}, expected {}",
            weights_bf16.len(),
            row_count * col_count
        ));
    }
    if !column_shifts_i8.is_empty() && column_shifts_i8.len() != col_count {
        return Err(format!(
            "FlashProve column_shifts_i8 len {} != K ({col_count})",
            column_shifts_i8.len()
        ));
    }

    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let group_k_blocks = resolve_codec_group_k_blocks(num_blk64 as u32) as usize;
    let num_groups = ceil_div(num_blk64, group_k_blocks);

    let mut row_residual_norm_ceil_u16 = vec![0u16; row_count];
    let mut row_max_anchor_exp_u8 = vec![EMPTY_ROW_ANCHOR_BIASED; row_count];
    let mut group_anchors = vec![127i32; num_groups];

    for row_idx in 0..row_count {
        let row_slice = &weights_bf16[row_idx * col_count..(row_idx + 1) * col_count];
        let mut row_max_anchor = i32::MIN;
        let mut force_unprunable_row = false;

        for group_idx in 0..num_groups {
            let group_col_start = group_idx * group_k_blocks * TILE_COLS;
            let group_col_end = ((group_idx + 1) * group_k_blocks * TILE_COLS).min(col_count);
            let mut max_shifted_exp = i32::MIN;
            for col_idx in group_col_start..group_col_end {
                let raw_bits = row_slice[col_idx];
                let raw_exp = ((raw_bits >> 7) & 0xFF) as i32;
                if raw_exp == 255 {
                    force_unprunable_row = true;
                } else if (1..=254).contains(&raw_exp) {
                    let col_shift = if column_shifts_i8.is_empty() {
                        0i32
                    } else {
                        column_shifts_i8[col_idx] as i32
                    };
                    let shifted_exp = raw_exp - col_shift;
                    if shifted_exp > 247 {
                        // Anchor clamps at 247 (|w| >= 2^121 -> delta < 0): never prune this row
                        // (required by `flashprove_ceiling_norm_wrapper_exact`).
                        force_unprunable_row = true;
                    }
                    if shifted_exp > max_shifted_exp {
                        max_shifted_exp = shifted_exp;
                    }
                }
            }
            let anchor_exp = if max_shifted_exp == i32::MIN {
                127i32
            } else {
                max_shifted_exp.clamp(-8, 247)
            };
            group_anchors[group_idx] = anchor_exp;
            if anchor_exp > row_max_anchor {
                row_max_anchor = anchor_exp;
            }
        }

        if row_max_anchor == i32::MIN {
            row_max_anchor = 127;
        }
        row_max_anchor_exp_u8[row_idx] = (row_max_anchor + ANCHOR_EXP_BIAS) as u8;

        if force_unprunable_row {
            row_residual_norm_ceil_u16[row_idx] = u16::MAX;
            continue;
        }

        // Accumulate squared residuals with `FRAC_BITS = 8` exact fractional bits in `u128`
        // (`sum_sq_q16 <= K * (128 * 256)^2 << 2^128`), eliminating per-element `ceil` inflation
        // across `exp_gap <= 8` before a single final ceiling right-shift by 8 (`0` false prunings).
        const NORM_FRAC_BITS: u32 = 8;
        let mut sum_sq_q16: u128 = 0;
        for group_idx in 0..num_groups {
            let group_anchor = group_anchors[group_idx];
            let exp_gap = (row_max_anchor - group_anchor) as u32;
            let group_col_start = group_idx * group_k_blocks * TILE_COLS;
            let group_col_end = ((group_idx + 1) * group_k_blocks * TILE_COLS).min(col_count);

            for col_idx in group_col_start..group_col_end {
                let raw_bits = row_slice[col_idx];
                if (raw_bits & 0x7FFF) == 0 {
                    continue; // exact +0.0 or -0.0 has 0 residual
                }
                let sign_bit = ((raw_bits >> 15) & 1) as u32;
                let raw_exp = ((raw_bits >> 7) & 0xFF) as i32;
                let mantissa7 = (raw_bits & 0x7F) as u32;

                let res_q8_ceil: u128 = if (1..=254).contains(&raw_exp) {
                    let col_shift = if column_shifts_i8.is_empty() {
                        0i32
                    } else {
                        column_shifts_i8[col_idx] as i32
                    };
                    let delta = group_anchor - (raw_exp - col_shift);
                    if (0..=5).contains(&delta) {
                        let shifted_mag = ((128u32 + mantissa7) << (5 - delta) as u32) as i32;
                        let weight_signed = if sign_bit != 0 {
                            -shifted_mag
                        } else {
                            shifted_mag
                        };
                        let draft_q6 = (weight_signed + 128) >> 8;
                        let local_abs_res = (weight_signed - (draft_q6 << 8)).unsigned_abs() as u128;
                        if local_abs_res == 0 {
                            0u128
                        } else if exp_gap <= NORM_FRAC_BITS {
                            local_abs_res << (NORM_FRAC_BITS - exp_gap)
                        } else {
                            let net_rshift = exp_gap - NORM_FRAC_BITS;
                            if net_rshift >= 64 {
                                1u128
                            } else {
                                (local_abs_res + ((1u128 << net_rshift) - 1u128)) >> net_rshift
                            }
                        }
                    } else {
                        // Tail-CSR (6..=9) or Row-CSR (>= 10): draft_q6 == 0, exact magnitude
                        // in common frame is (128 + mantissa7) / 2^(exp_gap + delta - 5).
                        let total_rshift = exp_gap.saturating_add((delta - 5).max(0) as u32);
                        let exact_sig = (128u32 + mantissa7) as u128;
                        if total_rshift <= NORM_FRAC_BITS {
                            exact_sig << (NORM_FRAC_BITS - total_rshift)
                        } else {
                            let net_rshift = total_rshift - NORM_FRAC_BITS;
                            if net_rshift >= 64 {
                                1u128
                            } else {
                                (exact_sig + ((1u128 << net_rshift) - 1u128)) >> net_rshift
                            }
                        }
                    }
                } else {
                    // Subnormal (raw_exp == 0, mantissa7 != 0): exact magnitude in q8 units is
                    // mantissa7 * 2^(14 - col_shift - row_max_anchor), bounded by 1 q8 unit
                    // iff `row_max_anchor + col_shift >= 21` (`flashprove_ceiling_norm_wrapper_exact`).
                    let col_shift = if column_shifts_i8.is_empty() {
                        0i32
                    } else {
                        column_shifts_i8[col_idx] as i32
                    };
                    if row_max_anchor + col_shift < 21 {
                        force_unprunable_row = true;
                        break;
                    }
                    1u128
                };

                sum_sq_q16 = sum_sq_q16.saturating_add(res_q8_ceil.saturating_mul(res_q8_ceil));
            }
            if force_unprunable_row {
                break;
            }
        }

        if force_unprunable_row {
            row_residual_norm_ceil_u16[row_idx] = u16::MAX;
            continue;
        }

        let norm_q8_ceil = isqrt_ceil_u128(sum_sq_q16);
        let norm_ceil = (norm_q8_ceil + ((1u128 << NORM_FRAC_BITS) - 1u128)) >> NORM_FRAC_BITS;
        row_residual_norm_ceil_u16[row_idx] = norm_ceil.min(u16::MAX as u128) as u16;
    }

    Ok((row_residual_norm_ceil_u16, row_max_anchor_exp_u8))
}

/// Compute `MatrixBlockFibers` offline `lm_head` vocab-row fiber sorting (`Spec 04 §1.4`,
/// `matrix_block_fibers_lm_head_argmax_permutation_exact`, `0` floats):
/// sorts vocab rows by exact integer `(row_anchor_exp_sum, tail16_count, orig_row_idx)`.
///
/// Returns `(lm_head_fiber_perm_u32, sorted_weights_bf16)` where
/// `lm_head_fiber_perm_u32[sorted_row] = orig_row_idx as u32`.
pub fn compute_lm_head_fiber_permutation(
    weights_bf16: &[u16],
    row_count: usize,
    col_count: usize,
    column_shifts_i8: &[i8],
) -> Result<(Vec<u32>, Vec<u16>), String> {
    if row_count == 0 || col_count == 0 {
        return Err(format!(
            "Invalid zero dimension for lm_head fiber sort: M={row_count}, K={col_count}"
        ));
    }
    if weights_bf16.len() != row_count * col_count {
        return Err(format!(
            "lm_head fiber sort weight length mismatch: got {}, expected {}",
            weights_bf16.len(),
            row_count * col_count
        ));
    }
    if !column_shifts_i8.is_empty() && column_shifts_i8.len() != col_count {
        return Err(format!(
            "lm_head fiber sort column_shifts_i8 len {} != K ({col_count})",
            column_shifts_i8.len()
        ));
    }

    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let group_k_blocks = resolve_codec_group_k_blocks(num_blk64 as u32) as usize;
    let num_groups = ceil_div(num_blk64, group_k_blocks);

    let mut row_sort_keys: Vec<(i64, u32, u32)> = Vec::with_capacity(row_count);
    for row_idx in 0..row_count {
        let row_slice = &weights_bf16[row_idx * col_count..(row_idx + 1) * col_count];
        let mut anchor_exp_sum: i64 = 0;
        let mut tail16_count: u32 = 0;

        for group_idx in 0..num_groups {
            let group_col_start = group_idx * group_k_blocks * TILE_COLS;
            let group_col_end = ((group_idx + 1) * group_k_blocks * TILE_COLS).min(col_count);
            let mut max_shifted_exp = i32::MIN;
            for col_idx in group_col_start..group_col_end {
                let raw_bits = row_slice[col_idx];
                let raw_exp = ((raw_bits >> 7) & 0xFF) as i32;
                if (1..=254).contains(&raw_exp) {
                    let col_shift = if column_shifts_i8.is_empty() {
                        0i32
                    } else {
                        column_shifts_i8[col_idx] as i32
                    };
                    let shifted_exp = raw_exp - col_shift;
                    if shifted_exp > max_shifted_exp {
                        max_shifted_exp = shifted_exp;
                    }
                }
            }
            let anchor_exp = if max_shifted_exp == i32::MIN {
                127i32
            } else {
                max_shifted_exp.clamp(-8, 247)
            };
            anchor_exp_sum += anchor_exp as i64;
            for col_idx in group_col_start..group_col_end {
                let raw_bits = row_slice[col_idx];
                let raw_exp = ((raw_bits >> 7) & 0xFF) as i32;
                if (1..=254).contains(&raw_exp) {
                    let col_shift = if column_shifts_i8.is_empty() {
                        0i32
                    } else {
                        column_shifts_i8[col_idx] as i32
                    };
                    let delta = anchor_exp - (raw_exp - col_shift);
                    if (6..=9).contains(&delta) {
                        tail16_count += 1;
                    }
                }
            }
        }
        row_sort_keys.push((anchor_exp_sum, tail16_count, row_idx as u32));
    }

    row_sort_keys.sort_unstable();
    let mut lm_head_fiber_perm_u32 = Vec::with_capacity(row_count);
    let mut sorted_weights_bf16 = vec![0u16; row_count * col_count];
    for (sorted_row_idx, &(_, _, orig_row_u32)) in row_sort_keys.iter().enumerate() {
        let orig_row_idx = orig_row_u32 as usize;
        lm_head_fiber_perm_u32.push(orig_row_u32);
        sorted_weights_bf16[sorted_row_idx * col_count..(sorted_row_idx + 1) * col_count]
            .copy_from_slice(&weights_bf16[orig_row_idx * col_count..(orig_row_idx + 1) * col_count]);
    }
    Ok((lm_head_fiber_perm_u32, sorted_weights_bf16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bitnest_1r_exhaustive_1537_states_and_peak_8160() {
        // Construct all 1,537 6-octave BF16 states + z=0 inside a [16 x 128] (2,048-elem) matrix
        // with constant anchor_exp = 130 so every single state exercises delta in 0..=5, mant7 in 0..=127,
        // both signs, including peak ±8160 (draft_q6 = ±32, radix128_high = ±64) and all power-of-2 |w1|.
        let row_count = 16usize;
        let col_count = 128usize;
        let mut weights = vec![0u16; row_count * col_count];
        let anchor_exp = 130u16;
        // Anchor column 0 in every row to exp=130 so anchor_exp == 130 everywhere.
        for row_idx in 0..row_count {
            weights[row_idx * col_count] = (anchor_exp << 7) | 0x7Fu16; // +8160
        }
        let mut write_idx = 1usize;
        for sign_bit in 0u16..=1u16 {
            for delta in 0u16..=5u16 {
                for mantissa7 in 0u16..=127u16 {
                    let row_idx = write_idx / (col_count - 1);
                    let col_idx = 1 + (write_idx % (col_count - 1));
                    if row_idx < row_count {
                        let exp = anchor_exp - delta;
                        weights[row_idx * col_count + col_idx] =
                            (sign_bit << 15) | (exp << 7) | mantissa7;
                    }
                    write_idx += 1;
                }
            }
        }
        let opts = Bf16EncodeOptions {
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let encoded = encode_bf16_bitnest_1r_tensor(&weights, 1, row_count, col_count, &[], opts)
            .expect("BitNest-1R encode failed");
        assert_ne!(encoded.header1.flags & BUF1_FLAG_BITNEST_1R, 0);
        assert_ne!(encoded.header1.flags & BUF1_FLAG_W0_B6_TIGHT, 0);
        assert_eq!(encoded.n_csr_entries, 0);

        let decoded = decode_bf16_bitnest_1r_tensor(
            &encoded.buf1_u32,
            encoded.buf2_u32.as_deref(),
            &[],
        )
        .expect("BitNest-1R decode failed");
        assert_eq!(decoded, weights);
    }

    #[test]
    fn test_bitnest_1r_tail16_overflow_ragged_col_shift_and_specials() {
        // Ragged [19 x 131] with column_shift_i8 in [-2..+8], >15 delta=6..9 entries in one blk64
        // (triggering overflow to 32b Row-CSR), delta >= 10, -0.0, subnormals, +/-Inf, NaN.
        let row_count = 19usize;
        let col_count = 131usize;
        let mut weights = vec![0u16; row_count * col_count];
        let mut shifts = vec![0i8; col_count];
        for (col_idx, slot) in shifts.iter_mut().enumerate() {
            *slot = ((col_idx % 11) as i8) - 2; // [-2..+8]
        }
        for row_idx in 0..row_count {
            let base = row_idx * col_count;
            weights[base] = (140u16 << 7) | 0x55u16;
            // Put 20 entries with delta in 6..=9 in blk64=0 -> 15 in Tail-CSR, 5 overflow to Row-CSR
            for offset in 1..=20usize {
                let delta = 6 + (offset % 4) as i32;
                let exp = (140 - delta + shifts[offset] as i32) as u16;
                let sign = ((offset & 1) as u16) << 15;
                weights[base + offset] = sign | (exp << 7) | ((offset * 5) as u16 & 0x7F);
            }
            // Specials & delta >= 10
            weights[base + 25] = 0x8000u16; // -0.0
            weights[base + 26] = 0x0001u16; // subnormal
            weights[base + 27] = 0x7F80u16; // +Inf
            weights[base + 28] = 0xFF80u16; // -Inf
            weights[base + 29] = 0x7FC1u16; // NaN
            weights[base + 30] = ((125 + shifts[30] as i32) as u16) << 7; // delta >= 10
            weights[base + 130] = ((139 + shifts[130] as i32) as u16) << 7 | 0x33u16; // ragged tail col
        }
        let opts = Bf16EncodeOptions {
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: true,
        };
        let encoded =
            encode_bf16_bitnest_1r_tensor(&weights, 1, row_count, col_count, &shifts, opts)
                .expect("BitNest-1R ragged encode failed");
        assert_ne!(encoded.header1.flags & BUF1_FLAG_BUF2_HAS_TAIL_CSR, 0);
        assert_ne!(encoded.header1.flags & BUF1_FLAG_HAS_ROW_CSR, 0);
        assert_ne!(encoded.header1.flags & BUF1_FLAG_HAS_COLUMN_SHIFT, 0);

        let decoded = decode_bf16_bitnest_1r_tensor(
            &encoded.buf1_u32,
            encoded.buf2_u32.as_deref(),
            &shifts,
        )
        .expect("BitNest-1R ragged decode failed");
        assert_eq!(decoded, weights);
    }

    #[test]
    fn test_bitnest_1r_flashprove_norms_zero_false_pruning() {
        let row_count = 6usize;
        let col_count = 256usize;
        let mut weights = vec![0u16; row_count * col_count];
        // Row 0: pure inline 6-oct weights (max residual per elem <= 128 -> norm <= 16*128 = 2048)
        for col in 0..col_count {
            let delta = (col % 6) as u16;
            let exp = 130u16 - delta;
            let mant = ((col * 17) & 0x7F) as u16;
            let sign = ((col & 1) as u16) << 15;
            weights[col] = sign | (exp << 7) | mant;
        }
        // Row 1: mixed super-block exponents + Tail-CSR (delta=7) + Row-CSR (delta=12) + subnormal
        weights[col_count] = (134u16 << 7) | 0x7Fu16; // group 0 anchor = 134
        weights[col_count + 1] = ((134u16 - 7) << 7) | 0x55u16; // Tail-CSR
        weights[col_count + 2] = ((134u16 - 12) << 7) | 0x33u16; // Row-CSR
        weights[col_count + 3] = 0x0001u16; // subnormal
        weights[col_count + 128] = (128u16 << 7) | 0x40u16; // group 1 anchor = 128 (exp_gap = 6)
        // Row 2: exact multiples of 256 (z = 256*k -> 0 residual!)
        for col in 0..col_count {
            weights[2 * col_count + col] = (130u16 << 7) | 0x00u16; // z = 128 << 5 = 4096 = 256 * 16
        }
        // Row 3: non-finite (+Inf) -> must saturate to u16::MAX (never pruned)
        weights[3 * col_count] = 0x7F80u16;
        // Row 4: subnormal with row_max_anchor + col_shift < 21 -> must saturate to u16::MAX
        // (populate every 64-col block so empty groups do not default to anchor 127).
        for blk_start in (0..col_count).step_by(TILE_COLS) {
            weights[4 * col_count + blk_start] = (10u16 << 7) | 0x01u16; // anchor = 10 < 21
        }
        weights[4 * col_count + 1] = 0x007Fu16; // nonzero subnormal
        // Row 5: normal with raw_exp - col_shift > 247 (anchor clamp) -> must saturate to u16::MAX
        weights[5 * col_count] = (250u16 << 7) | 0x01u16;

        let (norms, max_exps) =
            compute_bitnest1r_flashprove_row_norms(&weights, row_count, col_count, &[])
                .expect("FlashProve norm computation failed");
        assert_eq!(norms.len(), row_count);
        assert_eq!(max_exps.len(), row_count);
        assert_eq!(max_exps[0], (130 + ANCHOR_EXP_BIAS) as u8);
        assert!(norms[0] > 0 && norms[0] <= 2048);
        assert_eq!(max_exps[1], (134 + ANCHOR_EXP_BIAS) as u8);
        assert!(norms[1] > 0);
        assert_eq!(norms[2], 0, "exact 256*k weights must have zero residual norm");
        assert_eq!(norms[3], u16::MAX, "non-finite rows must saturate to u16::MAX");
        assert_eq!(
            norms[4],
            u16::MAX,
            "low-anchor subnormal rows (row_max_anchor + col_shift < 21) must saturate to u16::MAX"
        );
        assert_eq!(
            norms[5],
            u16::MAX,
            "clamped-anchor rows (shifted_exp > 247) must saturate to u16::MAX"
        );
    }
}
