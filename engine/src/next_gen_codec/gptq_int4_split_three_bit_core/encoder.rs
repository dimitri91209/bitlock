// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer lossless encoder for `FormatId::GptqInt4SplitThreeBitCore = 13`.
//!
//! 100% pure integer (`0` hardware float math).
//!
//! Used by: `crate::next_gen_codec::gptq_int4_split_three_bit_core`, `quantize_model`.
//! Calls: `super::{encode_nibble_core3_esc3, GptqInt4SplitCoreBuffer1Header, GptqInt4SplitCoreBuffer2Header}`.

use rayon::prelude::*;

use crate::next_gen_codec::binary_format::{
    ceil_div, ABSENT_WORD_OFF, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32,
};
use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
    encode_nibble_core3_esc3, GptqInt4SplitCoreBuffer1Header, GptqInt4SplitCoreBuffer2Header,
    GptqMoe3dSubheader, GPTQ_BUF1_FLAG_HAS_GIDX_PERM, GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS,
    GPTQ_BUF1_FLAG_IS_MOE_3D, GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE, GPTQ_BUF1_FLAG_SHARED_COL_PERM,
    GPTQ_BUF1_FLAG_UNIFORM_QZEROS, GPTQ_BUF1_HEADER_WORDS_U32, GPTQ_BUF2_HEADER_WORDS_U32,
    GPTQ_CORE3_TILE_WORDS_U32, GPTQ_INT4_SPLIT_CORE_FORMAT_ID, GPTQ_MOE_SUBHEADER_WORDS_U32,
    GPTQ_QZERO_GROUP_TILE_WORDS_U32, GPTQ_SCALE_GROUP_TILE_WORDS_U32,
};

/// Borrowed raw GPTQ INT4 tensors for one linear projection.
pub struct GptqInt4RawInput<'a> {
    pub num_rows: usize,
    pub num_cols: usize,
    pub group_size: usize,
    /// `[K / 8, M]` little-endian `u32` words (8 packed 4-bit nibbles along `K` per word).
    pub qweight_u32: &'a [u32],
    /// `[num_groups, M]` raw `FP16` bit patterns.
    pub scales_fp16: &'a [u16],
    /// `[num_groups, M / 8]` little-endian `u32` words (8 packed 4-bit nibbles along `M` per word).
    pub qzeros_u32: &'a [u32],
    /// `[K]` group index per input column (`0..num_groups`).
    pub g_idx_i32: &'a [i32],
    /// Optional `[M]` raw `FP16` bias bit patterns.
    pub bias_fp16: Option<&'a [u16]>,
    /// True for GPTQ v1 (`zp = nibble + 1`).
    pub qzeros_plus_one: bool,
    /// When true, `col_perm_u16` is stored in a shared sibling tensor (`{Q,K,V}` / `{Gate,Up}`)
    /// rather than duplicated inside this tensor's Buffer 1.
    pub omit_inline_col_perm: bool,
}

/// Encoded Buffer 1 (`Draft + Scales`) and Buffer 2 (`Verify Escapes`) for one GPTQ projection.
pub struct GptqInt4EncodedBuffers {
    pub buf1_header: GptqInt4SplitCoreBuffer1Header,
    pub buf2_header: GptqInt4SplitCoreBuffer2Header,
    pub buf1_u32: Vec<u32>,
    pub buf2_u32: Vec<u32>,
    pub col_perm_u16: Vec<u16>,
    pub is_identity_gidx: bool,
}

/// Compute the canonical stable column permutation `col_perm_u16[0..K]` sorting columns by `g_idx`.
/// Every group `g in 0..num_groups` must have exactly `group_size` columns (`K == num_groups * group_size`).
pub fn compute_gidx_column_permutation(
    g_idx_i32: &[i32],
    group_size: usize,
) -> Result<(Vec<u16>, bool), String> {
    let num_cols = g_idx_i32.len();
    if num_cols == 0 || group_size == 0 || num_cols % group_size != 0 {
        return Err(format!(
            "Invalid GPTQ g_idx length {} for group_size {}",
            num_cols, group_size
        ));
    }
    if num_cols > u16::MAX as usize + 1 {
        return Err(format!(
            "GPTQ num_cols {} exceeds u16 col_perm limit 65536",
            num_cols
        ));
    }
    let num_groups = num_cols / group_size;
    let mut group_counts = vec![0usize; num_groups];
    for &g in g_idx_i32 {
        if g < 0 || (g as usize) >= num_groups {
            return Err(format!(
                "GPTQ g_idx entry {} out of range 0..{}",
                g, num_groups
            ));
        }
        group_counts[g as usize] += 1;
    }
    for (g, &cnt) in group_counts.iter().enumerate() {
        if cnt != group_size {
            return Err(format!(
                "GPTQ group {} has {} columns, expected uniform group_size {}",
                g, cnt, group_size
            ));
        }
    }
    let mut group_cursors: Vec<usize> = (0..num_groups).map(|g| g * group_size).collect();
    let mut col_perm = vec![0u16; num_cols];
    let mut is_identity = true;
    for (orig_col, &g) in g_idx_i32.iter().enumerate() {
        let dst = group_cursors[g as usize];
        group_cursors[g as usize] += 1;
        col_perm[dst] = orig_col as u16;
        if dst != orig_col {
            is_identity = false;
        }
    }
    Ok((col_perm, is_identity))
}

/// Check if all `qzeros` nibbles across `[num_groups, num_rows]` equal a single uniform nibble.
fn detect_uniform_qzero_nibble(
    qzeros_u32: &[u32],
    num_groups: usize,
    num_rows: usize,
) -> Option<u8> {
    let m8 = ceil_div(num_rows, 8);
    if qzeros_u32.len() < num_groups * m8 || num_groups == 0 || num_rows == 0 {
        return None;
    }
    let first = (qzeros_u32[0] & 0xF) as u8;
    let broadcast_u32 = (first as u32) * 0x1111_1111u32;
    for g in 0..num_groups {
        let row_base = g * m8;
        for w_idx in 0..m8 {
            let word = qzeros_u32[row_base + w_idx];
            if w_idx * 8 + 8 <= num_rows {
                if word != broadcast_u32 {
                    return None;
                }
            } else {
                let valid = num_rows - w_idx * 8;
                for sub in 0..valid {
                    if ((word >> (sub * 4)) & 0xF) as u8 != first {
                        return None;
                    }
                }
            }
        }
    }
    Some(first)
}

/// Encode one GPTQ INT4 linear projection into `FormatId::GptqInt4SplitThreeBitCore` Buffer 1 + Buffer 2.
pub fn encode_gptq_int4_split_core(
    input: &GptqInt4RawInput<'_>,
) -> Result<GptqInt4EncodedBuffers, String> {
    let num_rows = input.num_rows;
    let num_cols = input.num_cols;
    let group_size = input.group_size;
    if num_rows == 0 || num_cols == 0 || num_cols % 8 != 0 {
        return Err(format!(
            "Invalid GPTQ dimensions M={}, K={} (K must be non-zero multiple of 8)",
            num_rows, num_cols
        ));
    }
    if group_size == 0 || group_size % 64 != 0 || num_cols % group_size != 0 {
        return Err(format!(
            "Invalid GPTQ group_size={} for K={} (must be multiple of 64 dividing K)",
            group_size, num_cols
        ));
    }
    let num_groups = num_cols / group_size;
    let num_m_tiles = ceil_div(num_rows, 16);
    let num_blk64 = ceil_div(num_cols, 64);
    let m8 = ceil_div(num_rows, 8);

    if input.qweight_u32.len() != (num_cols / 8) * num_rows {
        return Err(format!(
            "qweight_u32 len {} != expected {}",
            input.qweight_u32.len(),
            (num_cols / 8) * num_rows
        ));
    }
    if input.scales_fp16.len() != num_groups * num_rows {
        return Err(format!(
            "scales_fp16 len {} != expected {}",
            input.scales_fp16.len(),
            num_groups * num_rows
        ));
    }
    if input.qzeros_u32.len() != num_groups * m8 {
        return Err(format!(
            "qzeros_u32 len {} != expected {}",
            input.qzeros_u32.len(),
            num_groups * m8
        ));
    }
    if input.g_idx_i32.len() != num_cols {
        return Err(format!(
            "g_idx_i32 len {} != expected {}",
            input.g_idx_i32.len(),
            num_cols
        ));
    }

    let (col_perm_u16, is_identity_gidx) =
        compute_gidx_column_permutation(input.g_idx_i32, group_size)?;
    let uniform_qzero = detect_uniform_qzero_nibble(input.qzeros_u32, num_groups, num_rows);
    let has_nonzero_bias = input
        .bias_fp16
        .is_some_and(|b| b.iter().any(|&v| v != 0));

    let mut flags = 0u32;
    if uniform_qzero.is_some() {
        flags |= GPTQ_BUF1_FLAG_UNIFORM_QZEROS;
    }
    if has_nonzero_bias {
        flags |= GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS;
    }
    if !is_identity_gidx {
        flags |= GPTQ_BUF1_FLAG_HAS_GIDX_PERM;
    }
    if input.qzeros_plus_one {
        flags |= GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE;
    }
    if !is_identity_gidx && input.omit_inline_col_perm {
        flags |= GPTQ_BUF1_FLAG_SHARED_COL_PERM;
    }

    // Encode [num_m_tiles, num_blk64] core3 tiles (Buffer 1) and 3-bit escape stream (Buffer 2)
    let total_tiles = num_m_tiles * num_blk64;
    let encode_tile = |tile_idx: usize| -> ([u32; GPTQ_CORE3_TILE_WORDS_U32], Vec<u32>) {
        let m_tile = tile_idx / num_blk64;
        let blk = tile_idx % num_blk64;
        let mut core3_tile = [0u32; GPTQ_CORE3_TILE_WORDS_U32];

        // Collect 3-bit escapes for this tile in exact GPU logical lane order:
        // L = 0..31 (row_local = L & 15, half_idx = L >> 4), q = 0..7, b = 0..3
        let mut tile_esc_bits: Vec<u8> = Vec::with_capacity(280);

        for lane32 in 0..32usize {
            let row_local = lane32 & 15;
            let half_idx = lane32 >> 4;
            let global_row = m_tile * 16 + row_local;

            let mut w0 = 0u32;
            let mut w1 = 0u32;
            let mut w2 = 0u32;

            for q in 0..8usize {
                let s = q & 3;
                for b in 0..4usize {
                    let perm_col = blk * 64 + half_idx * 32 + q * 4 + b;
                    let nib = if global_row < num_rows && perm_col < num_cols {
                        let orig_col = col_perm_u16[perm_col] as usize;
                        let qw_word = input.qweight_u32[(orig_col >> 3) * num_rows + global_row];
                        ((qw_word >> ((orig_col & 7) * 4)) & 0xF) as u8
                    } else {
                        // Pad out-of-bounds rows/cols with nibble 8 (core3 = 4, 0 escapes)
                        8u8
                    };
                    let (c3, esc_opt) = encode_nibble_core3_esc3(nib);
                    let lo2 = (c3 & 3) as u32;
                    let hi1 = ((c3 >> 2) & 1) as u32;
                    if q < 4 {
                        w0 |= lo2 << (b * 8 + s * 2);
                    } else {
                        w1 |= lo2 << (b * 8 + s * 2);
                    }
                    w2 |= hi1 << (b * 8 + q);
                    if let Some(esc3) = esc_opt {
                        tile_esc_bits.push(esc3);
                    }
                }
            }

            core3_tile[lane32] = w0;
            core3_tile[32 + lane32] = w1;
            core3_tile[64 + lane32] = w2;
        }

        // Pack tile_esc_bits LSB-first into u32 words (3 bits per escape)
        let tile_bits = tile_esc_bits.len() * 3;
        let tile_words = ceil_div(tile_bits, 32);
        let mut tile_esc_stream = vec![0u32; tile_words];
        for (i, &esc3) in tile_esc_bits.iter().enumerate() {
            let bit_pos = i * 3;
            let w_idx = bit_pos >> 5;
            let bit_in_w = bit_pos & 31;
            tile_esc_stream[w_idx] |= (esc3 as u32) << bit_in_w;
            if bit_in_w > 29 {
                tile_esc_stream[w_idx + 1] |= (esc3 as u32) >> (32 - bit_in_w);
            }
        }
        (core3_tile, tile_esc_stream)
    };

    let per_tile: Vec<_> = if total_tiles >= 16 {
        (0..total_tiles).into_par_iter().map(encode_tile).collect()
    } else {
        (0..total_tiles).map(encode_tile).collect()
    };

    let mut core3_tiles = vec![0u32; total_tiles * GPTQ_CORE3_TILE_WORDS_U32];
    let mut tile_esc_dir = vec![0u32; total_tiles];
    let total_esc_words: usize = per_tile.iter().map(|(_, e)| e.len()).sum();
    let mut esc_stream: Vec<u32> = Vec::with_capacity(total_esc_words);
    for (tile_idx, (core3_tile, tile_esc_stream)) in per_tile.into_iter().enumerate() {
        let tile_word_base = tile_idx * GPTQ_CORE3_TILE_WORDS_U32;
        core3_tiles[tile_word_base..tile_word_base + GPTQ_CORE3_TILE_WORDS_U32]
            .copy_from_slice(&core3_tile);
        tile_esc_dir[tile_idx] = esc_stream.len() as u32;
        esc_stream.extend_from_slice(&tile_esc_stream);
    }

    // Pack scales_fp16 in [num_m_tiles, num_groups, 8] u32 order (16 FP16 per (m_tile, grp))
    let mut scales_packed = vec![0u32; num_m_tiles * num_groups * GPTQ_SCALE_GROUP_TILE_WORDS_U32];
    for m_tile in 0..num_m_tiles {
        for g in 0..num_groups {
            let dst_base = (m_tile * num_groups + g) * GPTQ_SCALE_GROUP_TILE_WORDS_U32;
            for pair in 0..8usize {
                let r0 = m_tile * 16 + pair * 2;
                let r1 = r0 + 1;
                let s0 = if r0 < num_rows {
                    input.scales_fp16[g * num_rows + r0] as u32
                } else {
                    0u32
                };
                let s1 = if r1 < num_rows {
                    input.scales_fp16[g * num_rows + r1] as u32
                } else {
                    0u32
                };
                scales_packed[dst_base + pair] = s0 | (s1 << 16);
            }
        }
    }

    // Pack non-uniform qzeros in [num_m_tiles, num_groups, 2] u32 order (only if non-uniform)
    let qzeros_packed: Vec<u32> = if uniform_qzero.is_some() {
        Vec::new()
    } else {
        let mut qz = vec![0u32; num_m_tiles * num_groups * GPTQ_QZERO_GROUP_TILE_WORDS_U32];
        for m_tile in 0..num_m_tiles {
            for g in 0..num_groups {
                let dst_base = (m_tile * num_groups + g) * GPTQ_QZERO_GROUP_TILE_WORDS_U32;
                for half in 0..2usize {
                    let mut word = 0u32;
                    for sub in 0..8usize {
                        let r = m_tile * 16 + half * 8 + sub;
                        if r < num_rows {
                            let src_w = input.qzeros_u32[g * m8 + (r >> 3)];
                            let nib = (src_w >> ((r & 7) * 4)) & 0xF;
                            word |= nib << (sub * 4);
                        }
                    }
                    qz[dst_base + half] = word;
                }
            }
        }
        qz
    };

    // Pack col_perm_u16 into u32 words (only if non-identity and not omitted for sibling sharing)
    let col_perm_packed: Vec<u32> = if !is_identity_gidx && !input.omit_inline_col_perm {
        let words = ceil_div(num_cols, 2);
        let mut out = vec![0u32; words];
        for i in 0..words {
            let lo = col_perm_u16[i * 2] as u32;
            let hi = if i * 2 + 1 < num_cols {
                col_perm_u16[i * 2 + 1] as u32
            } else {
                0u32
            };
            out[i] = lo | (hi << 16);
        }
        out
    } else {
        Vec::new()
    };

    // Pack non-zero bias into u32 words
    let bias_packed: Vec<u32> = if has_nonzero_bias {
        let b = input.bias_fp16.unwrap();
        let words = ceil_div(num_rows, 2);
        let mut out = vec![0u32; words];
        for i in 0..words {
            let lo = b[i * 2] as u32;
            let hi = if i * 2 + 1 < num_rows {
                b[i * 2 + 1] as u32
            } else {
                0u32
            };
            out[i] = lo | (hi << 16);
        }
        out
    } else {
        Vec::new()
    };

    // Assemble Buffer 1
    let core3_tiles_word_off = GPTQ_BUF1_HEADER_WORDS_U32 as u32;
    let scales_fp16_word_off = core3_tiles_word_off + core3_tiles.len() as u32;
    let mut cursor = scales_fp16_word_off + scales_packed.len() as u32;
    let qzeros_word_off = if qzeros_packed.is_empty() {
        ABSENT_WORD_OFF
    } else {
        let off = cursor;
        cursor += qzeros_packed.len() as u32;
        off
    };
    let col_perm_u16_word_off = if col_perm_packed.is_empty() {
        ABSENT_WORD_OFF
    } else {
        let off = cursor;
        cursor += col_perm_packed.len() as u32;
        off
    };
    let bias_fp16_word_off = if bias_packed.is_empty() {
        ABSENT_WORD_OFF
    } else {
        let off = cursor;
        cursor += bias_packed.len() as u32;
        off
    };
    let buf1_total_words = cursor;

    let buf1_header = GptqInt4SplitCoreBuffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: GPTQ_INT4_SPLIT_CORE_FORMAT_ID,
        flags,
        num_rows: num_rows as u32,
        num_cols: num_cols as u32,
        group_size: group_size as u32,
        num_groups: num_groups as u32,
        num_m_tiles: num_m_tiles as u32,
        num_blk64: num_blk64 as u32,
        uniform_qzero_nibble: uniform_qzero.unwrap_or(0) as u32,
        core3_tiles_word_off,
        scales_fp16_word_off,
        qzeros_word_off,
        col_perm_u16_word_off,
        bias_fp16_word_off,
        buf1_total_words,
    };

    let mut buf1_u32 = Vec::with_capacity(buf1_total_words as usize);
    buf1_u32.extend_from_slice(&buf1_header.to_words());
    buf1_u32.extend_from_slice(&core3_tiles);
    buf1_u32.extend_from_slice(&scales_packed);
    buf1_u32.extend_from_slice(&qzeros_packed);
    buf1_u32.extend_from_slice(&col_perm_packed);
    buf1_u32.extend_from_slice(&bias_packed);

    // Assemble Buffer 2
    let tile_esc_dir_word_off = GPTQ_BUF2_HEADER_WORDS_U32 as u32;
    let esc_stream_word_off = tile_esc_dir_word_off + tile_esc_dir.len() as u32;
    let esc_stream_total_words = esc_stream.len() as u32;
    let buf2_total_words = esc_stream_word_off + esc_stream_total_words;

    let buf2_header = GptqInt4SplitCoreBuffer2Header {
        magic_u32: BUFFER2_MAGIC_U32,
        format_id: GPTQ_INT4_SPLIT_CORE_FORMAT_ID,
        num_m_tiles: num_m_tiles as u32,
        num_blk64: num_blk64 as u32,
        tile_esc_dir_word_off,
        esc_stream_word_off,
        esc_stream_total_words,
        buf2_total_words,
    };

    let mut buf2_u32 = Vec::with_capacity(buf2_total_words as usize);
    buf2_u32.extend_from_slice(&buf2_header.to_words());
    buf2_u32.extend_from_slice(&tile_esc_dir);
    buf2_u32.extend_from_slice(&esc_stream);

    Ok(GptqInt4EncodedBuffers {
        buf1_header,
        buf2_header,
        buf1_u32,
        buf2_u32,
        col_perm_u16,
        is_identity_gidx,
    })
}

/// Encode `E` GPTQ INT4 experts sharing `(num_rows, num_cols, group_size, qzeros_plus_one)`
/// into one contiguous `3D [E, M, K]` slab (Buffer 1 + Buffer 2).
/// Reuses `encode_gptq_int4_split_core` per expert (Core Rule 2); omits `qzeros` when uniform
/// across all experts and requires identity `g_idx` (or zero-bias) on the compact fast slab.
pub fn encode_gptq_int4_moe_3d_slab(
    experts: &[GptqInt4RawInput<'_>],
) -> Result<GptqInt4EncodedBuffers, String> {
    let num_experts = experts.len();
    if num_experts == 0 {
        return Err("encode_gptq_int4_moe_3d_slab requires >= 1 expert".to_string());
    }
    let first = &experts[0];
    let num_rows = first.num_rows;
    let num_cols = first.num_cols;
    let group_size = first.group_size;
    let qzeros_plus_one = first.qzeros_plus_one;
    let num_groups = num_cols / group_size;
    let num_m_tiles = ceil_div(num_rows, 16);
    let num_blk64 = ceil_div(num_cols, 64);
    let tiles_per_expert = num_m_tiles * num_blk64;
    let scales_per_expert_u32 = num_m_tiles * num_groups * GPTQ_SCALE_GROUP_TILE_WORDS_U32;
    let qzeros_per_expert_u32 = num_m_tiles * num_groups * GPTQ_QZERO_GROUP_TILE_WORDS_U32;

    let encode_expert = |(exp_idx, exp): (usize, &GptqInt4RawInput<'_>)| -> Result<GptqInt4EncodedBuffers, String> {
        if exp.num_rows != num_rows
            || exp.num_cols != num_cols
            || exp.group_size != group_size
            || exp.qzeros_plus_one != qzeros_plus_one
        {
            return Err(format!("GPTQ 3D MoE expert {exp_idx} shape/group mismatch"));
        }
        let enc = encode_gptq_int4_split_core(exp)?;
        if !enc.is_identity_gidx {
            return Err(format!(
                "GPTQ 3D MoE expert {exp_idx} has non-identity g_idx (not yet supported in 3D slab)"
            ));
        }
        if (enc.buf1_header.flags & GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS) != 0 {
            return Err(format!(
                "GPTQ 3D MoE expert {exp_idx} has non-zero bias (not yet supported in 3D slab)"
            ));
        }
        Ok(enc)
    };
    let per_expert: Vec<GptqInt4EncodedBuffers> = if num_experts >= 4 {
        experts
            .par_iter()
            .enumerate()
            .map(encode_expert)
            .collect::<Result<Vec<_>, String>>()?
    } else {
        experts
            .iter()
            .enumerate()
            .map(encode_expert)
            .collect::<Result<Vec<_>, String>>()?
    };

    let mut all_uniform_qz: Option<u32> = None;
    let mut qz_is_uniform_across_all = true;
    for enc in &per_expert {
        if (enc.buf1_header.flags & GPTQ_BUF1_FLAG_UNIFORM_QZEROS) != 0 {
            match all_uniform_qz {
                None => all_uniform_qz = Some(enc.buf1_header.uniform_qzero_nibble),
                Some(prev) if prev == enc.buf1_header.uniform_qzero_nibble => {}
                Some(_) => qz_is_uniform_across_all = false,
            }
        } else {
            qz_is_uniform_across_all = false;
        }
    }

    let core3_words_per_exp = tiles_per_expert * GPTQ_CORE3_TILE_WORDS_U32;
    let mut all_core3 = Vec::with_capacity(num_experts * core3_words_per_exp);
    let mut all_scales = Vec::with_capacity(num_experts * scales_per_expert_u32);
    let mut all_qzeros = if qz_is_uniform_across_all {
        Vec::new()
    } else {
        Vec::with_capacity(num_experts * qzeros_per_expert_u32)
    };
    let mut all_esc_dir = Vec::with_capacity(num_experts * tiles_per_expert);
    let mut all_esc_stream = Vec::new();

    for enc in &per_expert {
        let h1 = &enc.buf1_header;
        let h2 = &enc.buf2_header;
        let c_start = h1.core3_tiles_word_off as usize;
        all_core3.extend_from_slice(&enc.buf1_u32[c_start..c_start + core3_words_per_exp]);
        let s_start = h1.scales_fp16_word_off as usize;
        all_scales.extend_from_slice(&enc.buf1_u32[s_start..s_start + scales_per_expert_u32]);
        if !qz_is_uniform_across_all {
            if (h1.flags & GPTQ_BUF1_FLAG_UNIFORM_QZEROS) != 0 {
                let bcast = (h1.uniform_qzero_nibble & 0xF) * 0x1111_1111u32;
                all_qzeros.resize(all_qzeros.len() + qzeros_per_expert_u32, bcast);
            } else {
                let q_start = h1.qzeros_word_off as usize;
                all_qzeros.extend_from_slice(&enc.buf1_u32[q_start..q_start + qzeros_per_expert_u32]);
            }
        }
        let esc_base_delta = all_esc_stream.len() as u32;
        let d_start = h2.tile_esc_dir_word_off as usize;
        for &rel_off in &enc.buf2_u32[d_start..d_start + tiles_per_expert] {
            all_esc_dir.push(rel_off + esc_base_delta);
        }
        let e_start = h2.esc_stream_word_off as usize;
        let e_len = h2.esc_stream_total_words as usize;
        all_esc_stream.extend_from_slice(&enc.buf2_u32[e_start..e_start + e_len]);
    }

    let mut flags = GPTQ_BUF1_FLAG_IS_MOE_3D;
    if qz_is_uniform_across_all {
        flags |= GPTQ_BUF1_FLAG_UNIFORM_QZEROS;
    }
    if qzeros_plus_one {
        flags |= GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE;
    }

    let core3_tiles_word_off = (GPTQ_BUF1_HEADER_WORDS_U32 + GPTQ_MOE_SUBHEADER_WORDS_U32) as u32;
    let scales_fp16_word_off = core3_tiles_word_off + all_core3.len() as u32;
    let mut cursor = scales_fp16_word_off + all_scales.len() as u32;
    let qzeros_word_off = if all_qzeros.is_empty() {
        ABSENT_WORD_OFF
    } else {
        let off = cursor;
        cursor += all_qzeros.len() as u32;
        off
    };
    let buf1_total_words = cursor;

    let buf1_header = GptqInt4SplitCoreBuffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: GPTQ_INT4_SPLIT_CORE_FORMAT_ID,
        flags,
        num_rows: num_rows as u32,
        num_cols: num_cols as u32,
        group_size: group_size as u32,
        num_groups: num_groups as u32,
        num_m_tiles: num_m_tiles as u32,
        num_blk64: num_blk64 as u32,
        uniform_qzero_nibble: if qz_is_uniform_across_all {
            all_uniform_qz.unwrap_or(0)
        } else {
            0
        },
        core3_tiles_word_off,
        scales_fp16_word_off,
        qzeros_word_off,
        col_perm_u16_word_off: ABSENT_WORD_OFF,
        bias_fp16_word_off: ABSENT_WORD_OFF,
        buf1_total_words,
    };
    let subhdr = GptqMoe3dSubheader {
        num_experts: num_experts as u32,
        tiles_per_expert: tiles_per_expert as u32,
        scales_per_expert_u32: scales_per_expert_u32 as u32,
        qzeros_per_expert_u32: if qz_is_uniform_across_all {
            0
        } else {
            qzeros_per_expert_u32 as u32
        },
    };
    let mut buf1_u32 = Vec::with_capacity(buf1_total_words as usize);
    buf1_u32.extend_from_slice(&buf1_header.to_words());
    buf1_u32.extend_from_slice(&subhdr.to_words());
    buf1_u32.extend_from_slice(&all_core3);
    buf1_u32.extend_from_slice(&all_scales);
    buf1_u32.extend_from_slice(&all_qzeros);

    let tile_esc_dir_word_off = GPTQ_BUF2_HEADER_WORDS_U32 as u32;
    let esc_stream_word_off = tile_esc_dir_word_off + all_esc_dir.len() as u32;
    let esc_stream_total_words = all_esc_stream.len() as u32;
    let buf2_total_words = esc_stream_word_off + esc_stream_total_words;
    let buf2_header = GptqInt4SplitCoreBuffer2Header {
        magic_u32: BUFFER2_MAGIC_U32,
        format_id: GPTQ_INT4_SPLIT_CORE_FORMAT_ID,
        num_m_tiles: num_m_tiles as u32,
        num_blk64: num_blk64 as u32,
        tile_esc_dir_word_off,
        esc_stream_word_off,
        esc_stream_total_words,
        buf2_total_words,
    };
    let mut buf2_u32 = Vec::with_capacity(buf2_total_words as usize);
    buf2_u32.extend_from_slice(&buf2_header.to_words());
    buf2_u32.extend_from_slice(&all_esc_dir);
    buf2_u32.extend_from_slice(&all_esc_stream);

    Ok(GptqInt4EncodedBuffers {
        buf1_header,
        buf2_header,
        buf1_u32,
        buf2_u32,
        col_perm_u16: Vec::new(),
        is_identity_gidx: true,
    })
}
