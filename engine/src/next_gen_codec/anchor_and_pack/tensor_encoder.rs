// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Top-level BF16 tensor encoding orchestrator across 2D and 3D MoE slabs,
//! routing tile encoders, chunked CSR assembly, expert descriptors, and funnel norms.
//!
//! Used by: `anchor_and_pack/mod.rs`.
//! Calls: `tile_encoders_standard`, `subtractive_seven_octave`, `subtractive_four_octave_fp16`, `funnel_norms`, `binary_format`.

use super::tile_encoders_standard::{encode_single_bf16_tile, encode_single_bf16_tile_s8_plane_a};
use super::{flatten_chunked_csr_buckets, Bf16EncodeOptions, EncodedBf16Buffers, EncodedTile};
use crate::next_gen_codec::binary_format::{
    bf16_unpack, ceil_div, Buffer1Header, ExpertDescriptor, FormatId, ABSENT_WORD_OFF,
    BUF1_FLAG_FITS_STICKY_I32, BUF1_FLAG_HAS_COLUMN_SHIFT, BUF1_FLAG_HAS_FUNNEL_NORMS,
    BUF1_FLAG_HAS_O1_ROW_OFFSETS, BUF1_FLAG_HAS_ROW_CSR, BUF1_FLAG_IS_MOE_3D,
    BUF1_FLAG_PLANE_A_IS_8BIT, BUF1_FLAG_PLANE_A_IS_S8, BUFFER1_MAGIC_U32, CSR_CHUNK_COLS,
    TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::funnel_norms::{
    compute_bf16_lm_head_funnel_norms_u32, compute_bf16_lm_head_s8_funnel_norms_u32,
};
use crate::next_gen_codec::subtractive_four_octave_fp16::encode_fp16_subtractive_four_octave_tensor;
use crate::next_gen_codec::subtractive_seven_octave::encode_bf16_subtractive_seven_octave_tensor;
use rayon::prelude::*;

/// Encode a `2D [M, K]` (`num_experts == 1`) or `3D [E, M, K]` BF16/FP16 weight tensor
/// into `weight_buf1_u32` (and `weight_buf2_u32` for delegated subtractive-octave formats).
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
    if opts.format_id == FormatId::Fp16SubtractiveFourOctave {
        return encode_fp16_subtractive_four_octave_tensor(
            weights_bf16,
            num_experts,
            m,
            k,
            column_shifts_i8,
            opts,
        );
    }
    if opts.format_id != FormatId::Bf16ChainedPopcount12OctDirect {
        return Err(format!(
            "encode_bf16_tensor does not handle format {:?}",
            opts.format_id
        ));
    }
    let is_s8_plane_a = opts.plane_a_is_8bit && opts.has_o1_row_offsets && opts.emit_funnel_norms;
    let ext_bits: u32 = 3;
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

    // Per-(expert, row, chunk) CSR buckets (`Buffer 1` `Row-CSR`).
    let total_csr_rows = num_experts * m * csr_chunk_count;
    let mut csr_buckets: Vec<Vec<u32>> = vec![Vec::new(); total_csr_rows];
    let mut csr_mask_per_elem: Vec<bool> = if opts.emit_funnel_norms {
        vec![false; m * k]
    } else {
        Vec::new()
    };
    let mut expert_descs: Vec<ExpertDescriptor> = Vec::with_capacity(num_experts);
    let mut total_csr_entries: usize = 0;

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
            if is_s8_plane_a {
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
                    false,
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
    }

    tile_off1.push(tiles_data1.len() as u32);
    // Mandatory trailing +4 B (1 x u32) sentinel word on tiles_data1.
    tiles_data1.push(0u32);

    // Build flat Row-CSR (`Buffer 1`) arrays via single canonical helper.
    let (csr_rowptr_u32, csr_entries_u32) =
        flatten_chunked_csr_buckets(&csr_buckets, total_csr_entries);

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
    if opts.plane_a_is_8bit {
        flags |= BUF1_FLAG_PLANE_A_IS_8BIT;
    }
    if is_s8_plane_a {
        flags |= BUF1_FLAG_PLANE_A_IS_S8;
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

    Ok(EncodedBf16Buffers {
        buf1_u32,
        buf2_u32: None,
        header1,
        n_csr_entries: total_csr_entries,
    })
}
