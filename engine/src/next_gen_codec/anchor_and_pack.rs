// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-planar & 4-lane SWAR chained-popcount BF16 encoder & bit-exact decoder (`Formats 1, 2, 3, 4`),
//! supporting:
//! - Mode A (`Format 1`: two-buffer Split-Draft `weight_buf1_u32` + `weight_buf2_u32`)
//! - Mode B (`Format 2` 12-state / `Format 3` 20-state / `Format 4` 4-lane SoA SWAR: single-buffer Direct & `3D` MoE slabs)
//! - Standard `6+4` (`PLANE_A_IS_8BIT == 0`) and `lm_head`/tied `8+2` (`PLANE_A_IS_8BIT == 1`)
//! - `O(1)` per-row offsets (`HAS_O1_ROW_OFFSETS == 1`, `embed_tokens`/`lm_head`) vs.
//!   compact tile-stream (`HAS_O1_ROW_OFFSETS == 0`, dense & MoE `Split-K`)
//! - Individually clamped `[-8..247]` `6`-candidate anchor search (`row_anchor_biased_u8`)
//! - Ragged `M % 16 != 0` and `K % 64 != 0` padding + `64K`-chunked `Row-CSR`
//! - `3D [E, M, K]` MoE slab packing with `8 B/expert` `expert_desc[E]`
//! - Optional `20 B/row` `lm_head` `16`-sub-block `funnel_norms_u32`
//! - Trailing `+4 B` (`1 x u32`) `0u` sentinel word on every bitstream buffer
//!
//! 100% pure integer / bit-exact (`0` hardware float math).
//! Backed formally by `LosslessSparseInt4.NextGenLosslessOperational`.
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`, `column_shift.rs`, L1 tests.
//! Calls: `binary_format`, `funnel_norms`.

use crate::next_gen_codec::binary_format::{
    bf16_pack, bf16_unpack, bitnest_1r_env_enabled, ceil_div, encode_group_k_blocks_flag,
    read_bits_u32, resolve_codec_group_k_blocks, BitWriter, Buffer1Header, Buffer2Header,
    ExpertDescriptor, FormatId, ABSENT_WORD_OFF, BUF1_FLAG_BITNEST_1R,
    BUF1_FLAG_BUF2_HAS_TAIL_CSR, BUF1_FLAG_FITS_STICKY_I32, BUF1_FLAG_HAS_COLUMN_SHIFT,
    BUF1_FLAG_HAS_FUNNEL_NORMS, BUF1_FLAG_HAS_O1_ROW_OFFSETS, BUF1_FLAG_HAS_ROW_CSR,
    BUF1_FLAG_IS_MOE_3D, BUF1_FLAG_PLANE_A_IS_8BIT, BUF1_FLAG_PLANE_A_IS_S8,
    BUF1_FLAG_USE_SWAR_4LANE, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32, CSR_CHUNK_COLS, HALF_ROW_COLS,
    TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::bitnest_1r::{
    decode_bf16_bitnest_1r_tensor, encode_bf16_bitnest_1r_tensor,
};
use crate::next_gen_codec::subtractive_seven_octave::{
    decode_bf16_subtractive_seven_octave_tensor, encode_bf16_subtractive_seven_octave_tensor,
};
use crate::next_gen_codec::funnel_norms::{
    compute_bf16_lm_head_funnel_norms_u32, compute_bf16_lm_head_s8_funnel_norms_u32,
};
use rayon::prelude::*;

/// Encoding options for a BF16 2D matrix (`E = 1`) or `3D [E, M, K]` MoE slab.
#[derive(Debug, Clone, Copy)]
pub struct Bf16EncodeOptions {
    pub format_id: FormatId,
    pub has_o1_row_offsets: bool,
    pub plane_a_is_8bit: bool,
    pub emit_funnel_norms: bool,
    pub has_column_shift: bool,
}

/// Encoded BF16 single-packed-SSBO result (plus optional `weight_buf2_u32` for Mode A).
#[derive(Debug, Clone)]
pub struct EncodedBf16Buffers {
    pub buf1_u32: Vec<u32>,
    pub buf2_u32: Option<Vec<u32>>,
    pub header1: Buffer1Header,
    pub n_csr_entries: usize,
}

struct EncodedTile {
    buf1_words: Vec<u32>,
    buf2_words: Vec<u32>,
    /// `(local_row_in_tile, global_col, raw_bf16_bits)` for `Buffer 1` `Row-CSR` (`delta >= 11`, subnormals, specials).
    csr_entries: Vec<(usize, usize, u16)>,
    /// `(local_row_in_tile, global_col, raw_bf16_bits)` for `Buffer 2` `Tail-CSR` (`delta in {8, 9, 10}`).
    tail_csr_entries: Vec<(usize, usize, u16)>,
}

/// Flatten per-`(expert, row, chunk)` CSR buckets into contiguous `(rowptr_words, entry_words)`.
fn flatten_chunked_csr_buckets(buckets: &[Vec<u32>], total_entries: usize) -> (Vec<u32>, Vec<u32>) {
    if total_entries == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut rowptr_words: Vec<u32> = Vec::with_capacity(buckets.len() + 1);
    let mut entry_words: Vec<u32> = Vec::with_capacity(total_entries);
    let mut entry_cursor = 0u32;
    for bucket in buckets {
        rowptr_words.push(entry_cursor);
        entry_words.extend_from_slice(bucket);
        entry_cursor += bucket.len() as u32;
    }
    rowptr_words.push(entry_cursor);
    (rowptr_words, entry_words)
}

/// Encode a `2D [M, K]` (`num_experts == 1`) or `3D [E, M, K]` BF16 weight tensor
/// into `weight_buf1_u32` (and `weight_buf2_u32` when `format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft`).
///
/// `column_shifts_i8` has length `num_experts * k` if `opts.has_column_shift` is true, or empty otherwise.
pub fn encode_bf16_tensor(
    weights_bf16: &[u16],
    num_experts: usize,
    m: usize,
    k: usize,
    column_shifts_i8: &[i8],
    opts: Bf16EncodeOptions,
) -> Result<EncodedBf16Buffers, String> {
    if num_experts == 0 || m == 0 || k == 0 {
        return Err(format!("Invalid zero dimension: E={num_experts}, M={m}, K={k}"));
    }
    if weights_bf16.len() != num_experts * m * k {
        return Err(format!(
            "Weight length mismatch: got {}, expected {}",
            weights_bf16.len(),
            num_experts * m * k
        ));
    }
    if opts.format_id == FormatId::Bf16SubtractiveSevenOctave {
        return encode_bf16_subtractive_seven_octave_tensor(
            weights_bf16,
            num_experts,
            m,
            k,
            column_shifts_i8,
            opts,
        );
    }
    let mode_a_split = opts.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft;
    let is_swar_4lane = opts.format_id == FormatId::Bf16Swar4Lane12OctDirect;
    let is_mode_a_swar = mode_a_split && !opts.has_o1_row_offsets && !opts.plane_a_is_8bit;
    if is_mode_a_swar && bitnest_1r_env_enabled() {
        return encode_bf16_bitnest_1r_tensor(
            weights_bf16,
            num_experts,
            m,
            k,
            column_shifts_i8,
            opts,
        );
    }
    let is_s8_plane_a = opts.format_id == FormatId::Bf16ChainedPopcount12OctDirect
        && opts.plane_a_is_8bit
        && opts.has_o1_row_offsets
        && opts.emit_funnel_norms;
    let ext_bits: u32 = match opts.format_id {
        FormatId::Bf16ChainedPopcount12OctSplitDraft
        | FormatId::Bf16ChainedPopcount12OctDirect
        | FormatId::Bf16Swar4Lane12OctDirect => 3,
        FormatId::Bf16ChainedPopcount20OctDirect => 4,
        other => {
            return Err(format!(
                "encode_bf16_tensor does not handle format {:?}",
                other
            ))
        }
    };
    if is_swar_4lane && (opts.has_o1_row_offsets || opts.plane_a_is_8bit) {
        return Err(
            "Format 4 (Bf16Swar4Lane12OctDirect) does not support O(1) row offsets or 8+2 Plane-A"
                .to_string(),
        );
    }
    let max_delta = opts.format_id.max_inline_delta();
    let shared_1d_shift = opts.has_column_shift && num_experts > 1 && column_shifts_i8.len() == k;
    if opts.has_column_shift && !shared_1d_shift && column_shifts_i8.len() != num_experts * k {
        return Err(format!(
            "column_shifts_i8 len {} != E*K ({}) or shared K ({})",
            column_shifts_i8.len(),
            num_experts * k,
            k
        ));
    }
    if opts.emit_funnel_norms && num_experts != 1 {
        return Err("emit_funnel_norms is only valid for 2D lm_head (E == 1)".to_string());
    }

    let m_tiles = ceil_div(m, TILE_ROWS);
    let k_tiles = ceil_div(k, TILE_COLS);
    let tiles_per_expert = m_tiles * k_tiles;
    let total_tiles = num_experts * tiles_per_expert;
    let csr_chunk_count = ceil_div(k, CSR_CHUNK_COLS);

    let mut tile_off1: Vec<u32> = Vec::with_capacity(total_tiles + 1);
    let mut tiles_data1: Vec<u32> = Vec::new();
    let mut tile_off2: Vec<u32> = if mode_a_split {
        Vec::with_capacity(total_tiles + 1)
    } else {
        Vec::new()
    };
    let mut tiles_data2: Vec<u32> = Vec::new();

    // Per-(expert, row, chunk) CSR buckets (`Buffer 1` `Row-CSR` and `Buffer 2` `Tail-CSR`).
    let total_csr_rows = num_experts * m * csr_chunk_count;
    let mut csr_buckets: Vec<Vec<u32>> = vec![Vec::new(); total_csr_rows];
    let mut tail_csr_buckets: Vec<Vec<u32>> = if is_mode_a_swar {
        vec![Vec::new(); total_csr_rows]
    } else {
        Vec::new()
    };
    let mut csr_mask_per_elem: Vec<bool> = if opts.emit_funnel_norms {
        vec![false; m * k]
    } else {
        Vec::new()
    };
    let mut expert_descs: Vec<ExpertDescriptor> = Vec::with_capacity(num_experts);
    let mut total_csr_entries: usize = 0;
    let mut total_tail_csr_entries: usize = 0;

    let mode_a_group_k_blocks: u32 = if is_mode_a_swar {
        resolve_codec_group_k_blocks(k_tiles as u32)
    } else {
        1
    };
    let anchor_group_count = if mode_a_group_k_blocks > 1 {
        ceil_div(k_tiles, mode_a_group_k_blocks as usize)
    } else {
        0
    };
    let shared_group_anchors: Vec<i32> = if mode_a_group_k_blocks > 1 {
        let group_cols = (mode_a_group_k_blocks as usize) * TILE_COLS;
        (0..(num_experts * m * anchor_group_count))
            .into_par_iter()
            .map(|flat_group_idx| {
                let expert_row_idx = flat_group_idx / anchor_group_count;
                let group_idx = flat_group_idx % anchor_group_count;
                let expert_idx = expert_row_idx / m;
                let row_slice = &weights_bf16[expert_row_idx * k..(expert_row_idx + 1) * k];
                let expert_shifts: &[i8] = if opts.has_column_shift {
                    if shared_1d_shift {
                        column_shifts_i8
                    } else {
                        &column_shifts_i8[expert_idx * k..(expert_idx + 1) * k]
                    }
                } else {
                    &[]
                };
                let col_start = group_idx * group_cols;
                let col_end = (col_start + group_cols).min(k);
                select_optimal_mode_a_anchor(row_slice, expert_shifts, col_start, col_end)
            })
            .collect()
    } else {
        Vec::new()
    };

    // Encode all tiles in parallel (deterministic order preserved via collect()).
    let encoded_tiles: Vec<EncodedTile> = (0..total_tiles)
        .into_par_iter()
        .map(|tile_idx| {
            let e = tile_idx / tiles_per_expert;
            let rem = tile_idx % tiles_per_expert;
            let mt = rem / k_tiles;
            let kt = rem % k_tiles;
            let expert_w = &weights_bf16[e * m * k..(e + 1) * m * k];
            let expert_sh: &[i8] = if opts.has_column_shift {
                if shared_1d_shift {
                    column_shifts_i8
                } else {
                    &column_shifts_i8[e * k..(e + 1) * k]
                }
            } else {
                &[]
            };
            if is_swar_4lane {
                encode_single_bf16_tile_format4(
                    expert_w,
                    m,
                    k,
                    mt * TILE_ROWS,
                    kt * TILE_COLS,
                    expert_sh,
                )
            } else if is_mode_a_swar {
                let group_anchor_lookup = if mode_a_group_k_blocks > 1 {
                    let group_idx = kt / (mode_a_group_k_blocks as usize);
                    Some((
                        &shared_group_anchors
                            [e * m * anchor_group_count..(e + 1) * m * anchor_group_count],
                        anchor_group_count,
                        group_idx,
                    ))
                } else {
                    None
                };
                encode_single_bf16_tile_format1_swar(
                    expert_w,
                    m,
                    k,
                    mt * TILE_ROWS,
                    kt * TILE_COLS,
                    expert_sh,
                    group_anchor_lookup,
                )
            } else if is_s8_plane_a {
                encode_single_bf16_tile_s8_plane_a(
                    expert_w,
                    m,
                    k,
                    mt * TILE_ROWS,
                    kt * TILE_COLS,
                    expert_sh,
                )
            } else {
                encode_single_bf16_tile(
                    expert_w,
                    m,
                    k,
                    mt * TILE_ROWS,
                    kt * TILE_COLS,
                    expert_sh,
                    max_delta,
                    ext_bits,
                    mode_a_split,
                    opts.has_o1_row_offsets,
                    opts.plane_a_is_8bit,
                )
            }
        })
        .collect();

    for e in 0..num_experts {
        expert_descs.push(ExpertDescriptor {
            tile_off_base_idx: (e * tiles_per_expert) as u32,
            csr_rowptr_base_idx: (e * m * csr_chunk_count) as u32,
        });
    }

    for (tile_idx, tile) in encoded_tiles.into_iter().enumerate() {
        let e = tile_idx / tiles_per_expert;
        let rem = tile_idx % tiles_per_expert;
        let mt = rem / k_tiles;
        let base_row = mt * TILE_ROWS;

        tile_off1.push(tiles_data1.len() as u32);
        tiles_data1.extend_from_slice(&tile.buf1_words);
        if mode_a_split {
            tile_off2.push(tiles_data2.len() as u32);
            tiles_data2.extend_from_slice(&tile.buf2_words);
        }

        for (local_r, global_c, raw16) in tile.csr_entries {
            let global_r = base_row + local_r;
            let chunk = global_c / CSR_CHUNK_COLS;
            let col_in_chunk = (global_c % CSR_CHUNK_COLS) as u32;
            let packed = ((raw16 as u32) << 16) | col_in_chunk;
            let bucket_idx = (e * m + global_r) * csr_chunk_count + chunk;
            csr_buckets[bucket_idx].push(packed);
            total_csr_entries += 1;
            if opts.emit_funnel_norms {
                csr_mask_per_elem[global_r * k + global_c] = true;
            }
        }
        if is_mode_a_swar {
            for (local_row, global_col, raw_bf16) in tile.tail_csr_entries {
                let global_row = base_row + local_row;
                let chunk_idx = global_col / CSR_CHUNK_COLS;
                let col_in_chunk = (global_col % CSR_CHUNK_COLS) as u32;
                let packed_entry = ((raw_bf16 as u32) << 16) | col_in_chunk;
                let bucket_idx = (e * m + global_row) * csr_chunk_count + chunk_idx;
                tail_csr_buckets[bucket_idx].push(packed_entry);
                total_tail_csr_entries += 1;
            }
        }
    }

    tile_off1.push(tiles_data1.len() as u32);
    // Mandatory trailing +4 B (1 x u32) sentinel word on tiles_data1.
    tiles_data1.push(0u32);

    if mode_a_split {
        tile_off2.push(tiles_data2.len() as u32);
        // Mandatory trailing +4 B sentinel word on tiles_data2.
        tiles_data2.push(0u32);
    }

    // Build flat Row-CSR (`Buffer 1`) and Tail-CSR (`Buffer 2`) arrays via single canonical helper.
    let (csr_rowptr_u32, csr_entries_u32) =
        flatten_chunked_csr_buckets(&csr_buckets, total_csr_entries);
    let (tail_csr_rowptr_words, tail_csr_entry_words) = if is_mode_a_swar {
        flatten_chunked_csr_buckets(&tail_csr_buckets, total_tail_csr_entries)
    } else {
        (Vec::new(), Vec::new())
    };

    // Optional lm_head 16-sub-block funnel norms (20 B/row = 5 x u32).
    let funnel_norms_u32: Vec<u32> = if opts.emit_funnel_norms {
        if is_s8_plane_a {
            let sh_arg: &[i8] = if opts.has_column_shift {
                &column_shifts_i8[..k]
            } else {
                &[]
            };
            compute_bf16_lm_head_s8_funnel_norms_u32(weights_bf16, m, k, sh_arg)
        } else {
            compute_bf16_lm_head_funnel_norms_u32(
                weights_bf16,
                m,
                k,
                opts.plane_a_is_8bit,
                &csr_mask_per_elem,
            )
        }
    } else {
        Vec::new()
    };

    // Exact pure-integer worst-case dyadic sum `< 2^29` gate (`D-15`,
    // `ACCUMULATOR_WIDTH_REFERENCE.md` §3.1): multi-tile (`k > 64`) cross-tile merges
    // span independent activation `block_max_exp` values and must use `StickyAccI64`, while
    // single-tile (`k <= 64`, `0` CSR) tensors fit `StickyAccI32` iff every row's exact
    // worst-case shifted dyadic product sum `sum_c ((128 + mant_c) << (e_c - e_min)) * 255 < 2^29`.
    let fits_sticky_i32 = if k <= TILE_COLS && total_csr_entries == 0 {
        let mut all_rows_fit = true;
        'sticky_check: for e in 0..num_experts {
            let expert_w = &weights_bf16[e * m * k..(e + 1) * m * k];
            let expert_sh: &[i8] = if opts.has_column_shift {
                if shared_1d_shift {
                    column_shifts_i8
                } else {
                    &column_shifts_i8[e * k..(e + 1) * k]
                }
            } else {
                &[]
            };
            for r in 0..m {
                let row = &expert_w[r * k..(r + 1) * k];
                let mut e_min = i32::MAX;
                let mut e_max = i32::MIN;
                for (c, &raw) in row.iter().enumerate() {
                    let (_, exp, _) = bf16_unpack(raw);
                    if (1..=254).contains(&exp) {
                        let sh = if expert_sh.is_empty() { 0 } else { expert_sh[c] as i32 };
                        let eff_e = (exp as i32) - sh;
                        if eff_e < e_min {
                            e_min = eff_e;
                        }
                        if eff_e > e_max {
                            e_max = eff_e;
                        }
                    }
                }
                if e_min == i32::MAX {
                    continue;
                }
                if e_max - e_min > 20 {
                    all_rows_fit = false;
                    break 'sticky_check;
                }
                let mut dyadic_sum: u128 = 0;
                for (c, &raw) in row.iter().enumerate() {
                    let (_, exp, mant) = bf16_unpack(raw);
                    if (1..=254).contains(&exp) {
                        let sh = if expert_sh.is_empty() { 0 } else { expert_sh[c] as i32 };
                        let eff_e = (exp as i32) - sh;
                        let sig = (128u128) + (mant as u128);
                        dyadic_sum = dyadic_sum
                            .saturating_add((sig << ((eff_e - e_min) as u32)).saturating_mul(255));
                        if dyadic_sum >= (1u128 << 29) {
                            all_rows_fit = false;
                            break 'sticky_check;
                        }
                    }
                }
            }
        }
        all_rows_fit
    } else {
        false
    };

    let mut flags = 0u32;
    if opts.has_o1_row_offsets {
        flags |= BUF1_FLAG_HAS_O1_ROW_OFFSETS;
    }
    if fits_sticky_i32 {
        flags |= BUF1_FLAG_FITS_STICKY_I32;
    }
    if total_csr_entries > 0 {
        flags |= BUF1_FLAG_HAS_ROW_CSR;
    }
    if opts.emit_funnel_norms {
        flags |= BUF1_FLAG_HAS_FUNNEL_NORMS;
    }
    if num_experts > 1 {
        flags |= BUF1_FLAG_IS_MOE_3D;
    }
    if opts.has_column_shift {
        flags |= BUF1_FLAG_HAS_COLUMN_SHIFT;
    }
    if is_swar_4lane || is_mode_a_swar {
        flags |= BUF1_FLAG_USE_SWAR_4LANE;
    }
    if opts.plane_a_is_8bit {
        flags |= BUF1_FLAG_PLANE_A_IS_8BIT;
    }
    if is_s8_plane_a {
        flags |= BUF1_FLAG_PLANE_A_IS_S8;
    }
    if is_mode_a_swar {
        flags |= BUF1_FLAG_BUF2_HAS_TAIL_CSR;
        if mode_a_group_k_blocks > 1 {
            flags |= encode_group_k_blocks_flag(mode_a_group_k_blocks);
        }
    }

    // Assemble weight_buf1_u32 contiguously.
    let tile_off_word_off = Buffer1Header::WORD_COUNT as u32;
    let tiles_data_word_off = tile_off_word_off + tile_off1.len() as u32;
    let mut cursor_words = tiles_data_word_off + tiles_data1.len() as u32;

    let (csr_rowptr_word_off, csr_entries_word_off) = if total_csr_entries > 0 {
        let rp_off = cursor_words;
        cursor_words += csr_rowptr_u32.len() as u32;
        let ent_off = cursor_words;
        cursor_words += csr_entries_u32.len() as u32;
        (rp_off, ent_off)
    } else {
        (ABSENT_WORD_OFF, ABSENT_WORD_OFF)
    };

    let expert_desc_word_off = if num_experts > 1 {
        let off = cursor_words;
        cursor_words += (expert_descs.len() * 2) as u32;
        off
    } else {
        ABSENT_WORD_OFF
    };

    let funnel_norms_word_off = if opts.emit_funnel_norms {
        let off = cursor_words;
        cursor_words += funnel_norms_u32.len() as u32;
        off
    } else {
        ABSENT_WORD_OFF
    };

    let header1 = Buffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: opts.format_id.as_u32(),
        flags,
        orig_m: m as u32,
        orig_k: k as u32,
        num_experts: num_experts as u32,
        tile_off_word_off,
        tiles_data_word_off,
        csr_rowptr_word_off,
        csr_entries_word_off,
        expert_desc_word_off,
        funnel_norms_word_off,
        csr_chunk_count: csr_chunk_count as u32,
        n_csr_entries: total_csr_entries as u32,
        total_tiles: total_tiles as u32,
        reserved_zero: 0,
    };

    let mut buf1_u32 = Vec::with_capacity(cursor_words as usize + 1);
    buf1_u32.extend_from_slice(&header1.to_words());
    buf1_u32.extend_from_slice(&tile_off1);
    buf1_u32.extend_from_slice(&tiles_data1);
    buf1_u32.extend_from_slice(&csr_rowptr_u32);
    buf1_u32.extend_from_slice(&csr_entries_u32);
    if num_experts > 1 {
        for desc in &expert_descs {
            buf1_u32.push(desc.tile_off_base_idx);
            buf1_u32.push(desc.csr_rowptr_base_idx);
        }
    }
    buf1_u32.extend_from_slice(&funnel_norms_u32);
    // Final buffer-end sentinel word (+4 B).
    buf1_u32.push(0u32);

    let buf2_u32 = if mode_a_split {
        let buf2_tile_off_word_off = Buffer2Header::WORD_COUNT as u32;
        let buf2_tiles_data_word_off = buf2_tile_off_word_off + tile_off2.len() as u32;
        let mut buf2_cursor_words = buf2_tiles_data_word_off + tiles_data2.len() as u32;
        let (tail_csr_rowptr_word_off, tail_csr_entries_word_off) =
            if is_mode_a_swar && total_tail_csr_entries > 0 {
                let rowptr_off = buf2_cursor_words;
                buf2_cursor_words += tail_csr_rowptr_words.len() as u32;
                let entries_off = buf2_cursor_words;
                buf2_cursor_words += tail_csr_entry_words.len() as u32;
                (rowptr_off, entries_off)
            } else {
                (ABSENT_WORD_OFF, ABSENT_WORD_OFF)
            };
        let header2 = Buffer2Header {
            magic_u32: BUFFER2_MAGIC_U32,
            format_id: opts.format_id.as_u32(),
            tile_off_word_off: buf2_tile_off_word_off,
            tiles_data_word_off: buf2_tiles_data_word_off,
            tail_csr_rowptr_word_off,
            tail_csr_entries_word_off,
        };
        let mut buf2_words = Vec::with_capacity(buf2_cursor_words as usize + 1);
        buf2_words.extend_from_slice(&header2.to_words());
        buf2_words.extend_from_slice(&tile_off2);
        buf2_words.extend_from_slice(&tiles_data2);
        buf2_words.extend_from_slice(&tail_csr_rowptr_words);
        buf2_words.extend_from_slice(&tail_csr_entry_words);
        buf2_words.push(0u32);
        Some(buf2_words)
    } else {
        None
    };

    Ok(EncodedBf16Buffers {
        buf1_u32,
        buf2_u32,
        header1,
        n_csr_entries: total_csr_entries,
    })
}

#[allow(clippy::too_many_arguments)]
/// Encode one `[16 x 64]` tile into coalesced `1`-byte `SINT8` `Plane-A` (`256 u32 = 1,024 B`)
/// + variable-width `Plane-B` (`rem_bits = 7 - findMSB(|q_s8|) = d + 1`) with `O(1)` `u16` per-row
/// bit offsets (`word[6..13]`), backed by `wave19_s8_plane_a_funnel_bijection_and_residual_exact`.
fn encode_single_bf16_tile_s8_plane_a(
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

fn encode_single_bf16_tile(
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

/// Encode one `[16 x 64]` tile in `Format 4` (`Bf16Swar4Lane12OctDirect`):
/// - `word[0..7]`: `32 B` Mode-B header (`row_anchor_biased_u8[16]`, `zero_esc_mask32`,
///   `has_shifted_tail_mask`, `has_six_octave_tail_mask`, `use_delta4_mask16`)
/// - `word[8..263]`: SoA `ms_plane[8][32]` (`g in 0..8`, `lane in 0..32`), `byte_j = (sign_j << 7) | mant7_j`
/// - `word[264..327]`: SoA `sh_plane[2][32]` (`ew0` for `g=0..3`, `ew1` for `g=4..7`), `sh_code2` at
///   bits `[8*j + 2*(g&3) + 1 : 8*j + 2*(g&3)]` (`3 - delta` for `delta in {1,2,3}`, `3` for escape)
/// - `word[328..]`: `[submask]` across `lane = 0..31` in `esc_ew0` LSB->MSB then `esc_ew1` LSB->MSB order,
///   word-aligned to `u32`, followed by `3`-bit `[ext3]` in the exact same order.
///
/// Backed formally by `LosslessSparseInt4.NextGenLosslessOperational.format4_swar_4lane_bijection_and_tile_bytes_exact`.
fn encode_single_bf16_tile_format4(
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
fn select_optimal_mode_a_anchor(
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
/// Backed formally by `LosslessSparseInt4.NextGenLosslessOperational.wave110_format1_swar_shifted_tail_coopmat_horner_and_wg256_4pair_exact`.
fn encode_single_bf16_tile_format1_swar(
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
