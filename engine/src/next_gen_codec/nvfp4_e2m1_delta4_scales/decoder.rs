// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact lossless decoder for `FormatId::Nvfp4E2M1Delta4Scales = 9`.
//!
//! Restores original `weight_packed` (`U8 [M, K/2]`), `weight_scale` (`F8_E4M3 [M, K/16]`),
//! and optional `weight_global_scale` (`F32 [1]`) bit-for-bit for `bitlock verify`.
//!
//! Used by: `verify_lossless.rs`, unit tests.
//! Calls: `nvfp4_e2m1_delta4_scales/mod.rs`, `binary_format.rs`.

use rayon::prelude::*;

use crate::next_gen_codec::binary_format::{ceil_div, TILE_COLS, TILE_ROWS};
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
    unpack_delta4_scales_24, unpack_three_u32_to_four_rows24, Nvfp4Delta4Buffer1Header,
    Nvfp4Delta4Buffer2Header, Nvfp4Moe3dSubheader, NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE,
    NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS, NVFP4_FLAG_IS_MOE_3D,
};

/// Bit-exact decoded `NVFP4` tensors restored from `FormatId::Nvfp4E2M1Delta4Scales = 9`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedNvfp4Tensor {
    pub m_rows: usize,
    pub k_cols: usize,
    pub weight_packed_u8: Vec<u8>,
    pub weight_scale_u8: Vec<u8>,
    pub weight_global_scale_raw_f32_bits: Option<u32>,
}

/// Lookup `(tile_idx << 4) | row_local` in the sorted `wide_scale_table` via binary search.
#[inline]
fn lookup_wide_scale_row(buf1: &[u32], table_off: usize, count: usize, key: u32) -> Option<[u8; 4]> {
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let entry_key = buf1[table_off + mid * 2];
        if entry_key == key {
            return Some(buf1[table_off + mid * 2 + 1].to_le_bytes());
        } else if entry_key < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

/// Bit-exact decoder for one `[m_rows, k_cols]` expert window inside Buffer 1 / Buffer 2.
///
/// When `parallel_row_tiles` is true and `num_m_tiles >= 4`, disjoint `row_tile` output slices
/// are decoded in parallel via `rayon` (bit-for-bit identical to single-threaded execution).
#[allow(clippy::too_many_arguments)]
fn decode_nvfp4_expert_window(
    weight_buf1_u32: &[u32],
    weight_buf2_u32: &[u32],
    b1_tiles_base: usize,
    b2_tiles_base: usize,
    b1_stride: usize,
    b2_stride: usize,
    m_rows: usize,
    k_cols: usize,
    global_tile_offset: usize,
    has_wide: bool,
    wide_bmp_off: usize,
    wide_tbl_off: usize,
    wide_count: usize,
    global_scale_raw_bits: Option<u32>,
    parallel_row_tiles: bool,
) -> DecodedNvfp4Tensor {
    let num_m_tiles = ceil_div(m_rows, TILE_ROWS);
    let num_blk64 = ceil_div(k_cols, TILE_COLS);
    let packed_row_stride = k_cols / 2;
    let scale_row_stride = k_cols / 16;

    let mut weight_packed_u8 = vec![0u8; m_rows * packed_row_stride];
    let mut weight_scale_u8 = vec![0u8; m_rows * scale_row_stride];

    let decode_row_tile = |row_tile: usize, packed_tile_dst: &mut [u8], scale_tile_dst: &mut [u8]| {
        let rows_in_tile = (m_rows - row_tile * TILE_ROWS).min(TILE_ROWS);
        for blk64 in 0..num_blk64 {
            let global_tile_idx = global_tile_offset + row_tile * num_blk64 + blk64;
            let b1_base = b1_tiles_base + global_tile_idx * b1_stride;
            let b2_base = b2_tiles_base + global_tile_idx * b2_stride;

            let tile_has_wide = has_wide
                && ((weight_buf1_u32[wide_bmp_off + (global_tile_idx >> 5)] >> (global_tile_idx & 31))
                    & 1)
                    != 0;

            let mut row_scale24 = [0u32; TILE_ROWS];
            for quad in 0..4usize {
                let src = b1_base + 96 + quad * 3;
                let unpacked = unpack_three_u32_to_four_rows24([
                    weight_buf1_u32[src],
                    weight_buf1_u32[src + 1],
                    weight_buf1_u32[src + 2],
                ]);
                row_scale24[quad * 4] = unpacked[0];
                row_scale24[quad * 4 + 1] = unpacked[1];
                row_scale24[quad * 4 + 2] = unpacked[2];
                row_scale24[quad * 4 + 3] = unpacked[3];
            }

            for row_local in 0..rows_in_tile {
                let packed_row = &mut packed_tile_dst[row_local * packed_row_stride..];
                let scale_row = &mut scale_tile_dst[row_local * scale_row_stride..];

                for k_half in 0..2usize {
                    let half_row_off = k_half * TILE_ROWS + row_local;
                    let p1b_e0_word = weight_buf1_u32[b1_base + 64 + half_row_off];
                    let p2_m0_word = weight_buf2_u32[b2_base + half_row_off];

                    for grp_in_half in 0..2usize {
                        let p1a_off = (k_half * TILE_ROWS + row_local) * 2 + grp_in_half;
                        let p1a_word = weight_buf1_u32[b1_base + p1a_off];
                        let col_grp_base = blk64 * 64 + k_half * 32 + grp_in_half * 16;
                        for elem in 0..16usize {
                            let col = col_grp_base + elem;
                            if col >= k_cols {
                                break;
                            }
                            let bit_in_half = grp_in_half * 16 + elem;
                            let p1a = (p1a_word >> (elem * 2)) & 3;
                            let p1b = (p1b_e0_word >> bit_in_half) & 1;
                            let p2 = (p2_m0_word >> bit_in_half) & 1;
                            let nib = ((p1a << 2) | (p1b << 1) | p2) as u8;
                            packed_row[col >> 1] |= nib << ((col & 1) * 4);
                        }
                    }
                }

                let raw4 = if tile_has_wide {
                    let key = ((global_tile_idx as u32) << 4) | (row_local as u32);
                    lookup_wide_scale_row(weight_buf1_u32, wide_tbl_off, wide_count, key)
                        .unwrap_or_else(|| unpack_delta4_scales_24(row_scale24[row_local]))
                } else {
                    unpack_delta4_scales_24(row_scale24[row_local])
                };
                for grp in 0..4usize {
                    let scale_col = blk64 * 4 + grp;
                    if scale_col < scale_row_stride {
                        scale_row[scale_col] = raw4[grp];
                    }
                }
            }
        }
    };

    let packed_tile_bytes = TILE_ROWS * packed_row_stride;
    let scale_tile_bytes = TILE_ROWS * scale_row_stride;
    if parallel_row_tiles && num_m_tiles >= 4 {
        weight_packed_u8
            .par_chunks_mut(packed_tile_bytes)
            .zip(weight_scale_u8.par_chunks_mut(scale_tile_bytes))
            .enumerate()
            .for_each(|(row_tile, (p_dst, s_dst))| decode_row_tile(row_tile, p_dst, s_dst));
    } else {
        for (row_tile, (p_dst, s_dst)) in weight_packed_u8
            .chunks_mut(packed_tile_bytes)
            .zip(weight_scale_u8.chunks_mut(scale_tile_bytes))
            .enumerate()
        {
            decode_row_tile(row_tile, p_dst, s_dst);
        }
    }

    DecodedNvfp4Tensor {
        m_rows,
        k_cols,
        weight_packed_u8,
        weight_scale_u8,
        weight_global_scale_raw_f32_bits: global_scale_raw_bits,
    }
}

/// Bit-exact decoder for `2D` `FormatId::Nvfp4E2M1Delta4Scales = 9`.
pub fn decode_nvfp4_e2m1_delta4_tensor(
    weight_buf1_u32: &[u32],
    weight_buf2_u32: &[u32],
) -> Result<DecodedNvfp4Tensor, String> {
    let h1 = Nvfp4Delta4Buffer1Header::from_words(weight_buf1_u32)?;
    let h2 = Nvfp4Delta4Buffer2Header::from_words(weight_buf2_u32)?;
    if h1.m_rows != h2.m_rows || h1.k_cols != h2.k_cols {
        return Err(format!(
            "NVFP4 Buf1/Buf2 shape mismatch: [{}, {}] vs [{}, {}]",
            h1.m_rows, h1.k_cols, h2.m_rows, h2.k_cols
        ));
    }

    let m_rows = h1.m_rows as usize;
    let k_cols = h1.k_cols as usize;
    let total_tiles = ceil_div(m_rows, TILE_ROWS) * ceil_div(k_cols, TILE_COLS);
    let b1_tiles_base = h1.tiles_data_word_off as usize;
    let b2_tiles_base = h2.tiles_data_word_off as usize;
    let b1_stride = h1.tile_stride_u32 as usize;
    let b2_stride = h2.tile_stride_u32 as usize;

    if b1_tiles_base + total_tiles * b1_stride > weight_buf1_u32.len()
        || b2_tiles_base + total_tiles * b2_stride > weight_buf2_u32.len()
    {
        return Err("NVFP4 weight buffers truncated in tiles_data".to_string());
    }
    let has_wide = (h1.flags & NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS) != 0;
    let wide_bmp_off = h1.wide_scale_bitmap_word_off as usize;
    let wide_tbl_off = h1.wide_scale_table_word_off as usize;
    let wide_count = h1.wide_scale_exception_count as usize;
    if has_wide
        && (wide_bmp_off + ceil_div(total_tiles, 32) > weight_buf1_u32.len()
            || wide_tbl_off + wide_count * 2 > weight_buf1_u32.len())
    {
        return Err("NVFP4 weight_buf1_u32 truncated in wide_scale section".to_string());
    }

    let global_scale = if (h1.flags & NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE) != 0 {
        Some(h1.weight_global_scale_raw_f32_bits)
    } else {
        None
    };

    Ok(decode_nvfp4_expert_window(
        weight_buf1_u32,
        weight_buf2_u32,
        b1_tiles_base,
        b2_tiles_base,
        b1_stride,
        b2_stride,
        m_rows,
        k_cols,
        0,
        has_wide,
        wide_bmp_off,
        wide_tbl_off,
        wide_count,
        global_scale,
        true,
    ))
}

/// Bit-exact decoder for a `3D [E, M, K]` `FormatId::Nvfp4E2M1Delta4Scales` MoE slab.
pub fn decode_nvfp4_e2m1_delta4_moe_3d_slab(
    weight_buf1_u32: &[u32],
    weight_buf2_u32: &[u32],
) -> Result<Vec<DecodedNvfp4Tensor>, String> {
    let h1 = Nvfp4Delta4Buffer1Header::from_words(weight_buf1_u32)?;
    let h2 = Nvfp4Delta4Buffer2Header::from_words(weight_buf2_u32)?;
    if (h1.flags & NVFP4_FLAG_IS_MOE_3D) == 0 {
        return Err("decode_nvfp4_e2m1_delta4_moe_3d_slab: missing NVFP4_FLAG_IS_MOE_3D".to_string());
    }
    if h1.m_rows != h2.m_rows || h1.k_cols != h2.k_cols {
        return Err("NVFP4 3D MoE Buf1/Buf2 shape mismatch".to_string());
    }
    let subhdr = Nvfp4Moe3dSubheader::from_buf1_words(weight_buf1_u32)?;
    let num_experts = subhdr.num_experts as usize;
    let tiles_per_expert = subhdr.tiles_per_expert as usize;
    let total_tiles = num_experts * tiles_per_expert;
    let b1_tiles_base = h1.tiles_data_word_off as usize;
    let b2_tiles_base = h2.tiles_data_word_off as usize;
    let b1_stride = h1.tile_stride_u32 as usize;
    let b2_stride = h2.tile_stride_u32 as usize;
    let raw_scale_off = subhdr.expert_raw_global_scale_word_off as usize;

    if b1_tiles_base + total_tiles * b1_stride > weight_buf1_u32.len()
        || b2_tiles_base + total_tiles * b2_stride > weight_buf2_u32.len()
        || raw_scale_off + num_experts > weight_buf1_u32.len()
    {
        return Err("NVFP4 3D MoE slab truncated".to_string());
    }

    let has_wide = (h1.flags & NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS) != 0;
    let wide_bmp_off = h1.wide_scale_bitmap_word_off as usize;
    let wide_tbl_off = h1.wide_scale_table_word_off as usize;
    let wide_count = h1.wide_scale_exception_count as usize;
    let has_gs = (h1.flags & NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE) != 0;

    let out: Vec<DecodedNvfp4Tensor> = (0..num_experts)
        .into_par_iter()
        .map(|exp_idx| {
            let gs = if has_gs {
                Some(weight_buf1_u32[raw_scale_off + exp_idx])
            } else {
                None
            };
            decode_nvfp4_expert_window(
                weight_buf1_u32,
                weight_buf2_u32,
                b1_tiles_base,
                b2_tiles_base,
                b1_stride,
                b2_stride,
                h1.m_rows as usize,
                h1.k_cols as usize,
                exp_idx * tiles_per_expert,
                has_wide,
                wide_bmp_off,
                wide_tbl_off,
                wide_count,
                gs,
                false,
            )
        })
        .collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::encode_nvfp4_e2m1_delta4_tensor;

    #[test]
    fn roundtrip_nvfp4_aligned_and_ragged_with_wide_scales() {
        for &(m, k) in &[(32usize, 128usize), (19usize, 80usize)] {
            let mut wp = vec![0u8; m * (k / 2)];
            let mut ws = vec![0u8; m * (k / 16)];
            for (i, b) in wp.iter_mut().enumerate() {
                *b = ((i * 37 + 13) & 0xFF) as u8;
            }
            for (i, b) in ws.iter_mut().enumerate() {
                // Mostly span <= 3, plus a few wide-span and sign-bit=1 exceptions.
                *b = if i == 5 {
                    0x09 // exp=1
                } else if i == 6 {
                    0x75 // exp=14 -> span=13
                } else if i == 11 {
                    0x9A // sign=1 exception
                } else {
                    (11 << 3) | ((i as u8) & 7)
                };
            }
            let raw_s2 = 5152.0f32.to_bits();
            let enc = encode_nvfp4_e2m1_delta4_tensor(&wp, &ws, m, k, Some(raw_s2)).unwrap();
            assert!(enc.wide_scale_exception_count >= 2);
            let dec =
                decode_nvfp4_e2m1_delta4_tensor(&enc.weight_buf1_u32, &enc.weight_buf2_u32)
                    .unwrap();
            assert_eq!(dec.m_rows, m);
            assert_eq!(dec.k_cols, k);
            assert_eq!(dec.weight_packed_u8, wp);
            assert_eq!(dec.weight_scale_u8, ws);
            assert_eq!(dec.weight_global_scale_raw_f32_bits, Some(raw_s2));
        }
    }

    #[test]
    fn ragged_k_cols_80_no_spurious_wide_scale_exceptions() {
        let m = 19usize;
        let k = 80usize;
        let wp: Vec<u8> = (0..(m * (k / 2))).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        let ws = vec![0x38u8; m * (k / 16)]; // exp=7 uniform scale across all real columns
        let raw_s2 = 2.0f32.to_bits();
        let enc = encode_nvfp4_e2m1_delta4_tensor(&wp, &ws, m, k, Some(raw_s2)).unwrap();
        assert_eq!(
            enc.wide_scale_exception_count, 0,
            "ragged tail slot padding must eliminate spurious exp-0 wide-scale exceptions"
        );
        let dec =
            decode_nvfp4_e2m1_delta4_tensor(&enc.weight_buf1_u32, &enc.weight_buf2_u32).unwrap();
        assert_eq!(dec.weight_packed_u8, wp);
        assert_eq!(dec.weight_scale_u8, ws);
        assert_eq!(dec.weight_global_scale_raw_f32_bits, Some(raw_s2));
    }

    #[test]
    fn roundtrip_nvfp4_parallel_moe_3d_slab_and_large_2d() {
        use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
            encode_nvfp4_e2m1_delta4_moe_3d_slab, Nvfp4ExpertRawInput,
        };
        let num_experts = 16usize;
        let m = 80usize; // 5 row tiles -> exercises parallel_row_tiles >= 4
        let k = 128usize;
        let mut packed_all = Vec::with_capacity(num_experts);
        let mut scales_all = Vec::with_capacity(num_experts);
        let mut global_all = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let wp: Vec<u8> = (0..(m * (k / 2)))
                .map(|i| ((i * 31 + e * 17 + 5) & 0xFF) as u8)
                .collect();
            let mut ws = vec![(10u8 << 3) | 3; m * (k / 16)];
            // Force deterministic wide-scale exceptions on alternating experts.
            if e % 2 == 0 {
                ws[0] = 0x09;
                ws[1] = 0x75;
            }
            packed_all.push(wp);
            scales_all.push(ws);
            global_all.push(Some(0x3F80_0000u32 + (e as u32) * 0x0010_0000u32));
        }
        let inputs: Vec<Nvfp4ExpertRawInput<'_>> = (0..num_experts)
            .map(|e| Nvfp4ExpertRawInput {
                weight_packed_u8: &packed_all[e],
                weight_scale_u8: &scales_all[e],
                global_scale_raw_f32_bits: global_all[e],
            })
            .collect();
        let enc_moe = encode_nvfp4_e2m1_delta4_moe_3d_slab(&inputs, m, k, true).unwrap();
        assert_eq!(enc_moe.wide_scale_exception_count, num_experts / 2);
        let dec_moe =
            decode_nvfp4_e2m1_delta4_moe_3d_slab(&enc_moe.weight_buf1_u32, &enc_moe.weight_buf2_u32)
                .unwrap();
        assert_eq!(dec_moe.len(), num_experts);
        for e in 0..num_experts {
            assert_eq!(dec_moe[e].weight_packed_u8, packed_all[e]);
            assert_eq!(dec_moe[e].weight_scale_u8, scales_all[e]);
            assert_eq!(dec_moe[e].weight_global_scale_raw_f32_bits, global_all[e]);
        }
        // Also exercise parallel 2D row-tile path directly (`num_m_tiles = 5 >= 4`).
        let enc_2d =
            encode_nvfp4_e2m1_delta4_tensor(&packed_all[0], &scales_all[0], m, k, global_all[0])
                .unwrap();
        let dec_2d =
            decode_nvfp4_e2m1_delta4_tensor(&enc_2d.weight_buf1_u32, &enc_2d.weight_buf2_u32)
                .unwrap();
        assert_eq!(dec_2d.weight_packed_u8, packed_all[0]);
        assert_eq!(dec_2d.weight_scale_u8, scales_all[0]);
    }
}
