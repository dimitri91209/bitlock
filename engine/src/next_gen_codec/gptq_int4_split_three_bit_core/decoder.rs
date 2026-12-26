// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer bit-exact decoder for `FormatId::GptqInt4SplitThreeBitCore = 13`.
//!
//! Reconstructs original `(qweight, scales, qzeros, g_idx, bias)` bit-for-bit identically
//! for `bitlock verify` (`outcome_lossless_match == true`, `Rule #1`).
//!
//! 100% pure integer (`0` hardware float math).
//!
//! Used by: `crate::next_gen_codec::{gptq_int4_split_three_bit_core, verify_lossless}`.
//! Calls: `super::{decode_nibble_core3_esc3, GptqInt4SplitCoreBuffer1Header, GptqInt4SplitCoreBuffer2Header}`.

use rayon::prelude::*;

use crate::next_gen_codec::binary_format::{ceil_div, ABSENT_WORD_OFF};
use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
    decode_nibble_core3_esc3, GptqInt4SplitCoreBuffer1Header, GptqInt4SplitCoreBuffer2Header,
    GptqMoe3dSubheader, GPTQ_BUF1_FLAG_HAS_GIDX_PERM, GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS,
    GPTQ_BUF1_FLAG_IS_MOE_3D, GPTQ_BUF1_FLAG_UNIFORM_QZEROS, GPTQ_CORE3_TILE_WORDS_U32,
    GPTQ_QZERO_GROUP_TILE_WORDS_U32, GPTQ_SCALE_GROUP_TILE_WORDS_U32,
};

/// Reconstructed original GPTQ INT4 tensors for one linear projection.
pub struct DecodedGptqInt4Tensors {
    pub qweight_u32: Vec<u32>,
    pub scales_fp16: Vec<u16>,
    pub qzeros_u32: Vec<u32>,
    pub g_idx_i32: Vec<i32>,
    pub bias_fp16: Vec<u16>,
}

/// Read a 3-bit unsigned escape payload from an LSB-first `u32` stream (0 shift >= 32 UB).
#[inline]
fn read_3bits(stream: &[u32], base_word: usize, bit_cursor: usize) -> Result<u8, String> {
    let w_idx = base_word + (bit_cursor >> 5);
    let bit_in_w = bit_cursor & 31;
    let w_lo = *stream
        .get(w_idx)
        .ok_or_else(|| format!("GPTQ esc_stream OOB at word {}", w_idx))?;
    let mut val = w_lo >> bit_in_w;
    if bit_in_w > 29 {
        let w_hi = *stream
            .get(w_idx + 1)
            .ok_or_else(|| format!("GPTQ esc_stream hi OOB at word {}", w_idx + 1))?;
        val |= w_hi << (32 - bit_in_w);
    }
    Ok((val & 7) as u8)
}

/// Bit-exact decode of `FormatId::GptqInt4SplitThreeBitCore` Buffer 1 + Buffer 2 (+ optional shared `col_perm_u16`).
pub fn decode_gptq_int4_split_core(
    buf1_u32: &[u32],
    buf2_u32: &[u32],
    external_col_perm_u16: Option<&[u16]>,
) -> Result<DecodedGptqInt4Tensors, String> {
    let h1 = GptqInt4SplitCoreBuffer1Header::from_words(buf1_u32)?;
    let h2 = GptqInt4SplitCoreBuffer2Header::from_words(buf2_u32)?;

    let num_rows = h1.num_rows as usize;
    let num_cols = h1.num_cols as usize;
    let group_size = h1.group_size as usize;
    let num_groups = h1.num_groups as usize;
    let num_m_tiles = h1.num_m_tiles as usize;
    let num_blk64 = h1.num_blk64 as usize;

    if h2.num_m_tiles as usize != num_m_tiles || h2.num_blk64 as usize != num_blk64 {
        return Err("GPTQ Buffer 1 / Buffer 2 tile dimensions mismatch".to_string());
    }

    // Reconstruct col_perm_u16[0..K] and original g_idx_i32[0..K]
    let col_perm: Vec<u16> = if (h1.flags & GPTQ_BUF1_FLAG_HAS_GIDX_PERM) == 0 {
        (0..num_cols).map(|k| k as u16).collect()
    } else if h1.col_perm_u16_word_off != ABSENT_WORD_OFF {
        let base = h1.col_perm_u16_word_off as usize;
        let mut perm = Vec::with_capacity(num_cols);
        for k in 0..num_cols {
            let w = *buf1_u32
                .get(base + (k >> 1))
                .ok_or_else(|| "GPTQ inline col_perm OOB".to_string())?;
            perm.push(((w >> ((k & 1) * 16)) & 0xFFFF) as u16);
        }
        perm
    } else if let Some(ext) = external_col_perm_u16 {
        if ext.len() != num_cols {
            return Err(format!(
                "GPTQ external col_perm len {} != K {}",
                ext.len(),
                num_cols
            ));
        }
        ext.to_vec()
    } else {
        return Err("GPTQ HAS_GIDX_PERM set but no inline or external col_perm provided".to_string());
    };

    let mut g_idx_i32 = vec![0i32; num_cols];
    for (perm_col, &orig_col) in col_perm.iter().enumerate() {
        let orig = orig_col as usize;
        if orig >= num_cols {
            return Err(format!("GPTQ col_perm entry {} >= K {}", orig, num_cols));
        }
        g_idx_i32[orig] = (perm_col / group_size) as i32;
    }

    // Reconstruct qweight_u32 [K/8, M]
    let k8 = num_cols / 8;
    let mut qweight_u32 = vec![0u32; k8 * num_rows];
    let core3_base = h1.core3_tiles_word_off as usize;
    let dir_base = h2.tile_esc_dir_word_off as usize;
    let esc_base = h2.esc_stream_word_off as usize;

    let decode_mtile = |m_tile: usize| -> Result<Vec<u32>, String> {
        let mut local_qw = vec![0u32; k8 * 16];
        for blk in 0..num_blk64 {
            let tile_idx = m_tile * num_blk64 + blk;
            let tile_word_base = core3_base + tile_idx * GPTQ_CORE3_TILE_WORDS_U32;
            let tile_esc_off = *buf2_u32
                .get(dir_base + tile_idx)
                .ok_or_else(|| "GPTQ tile_esc_dir OOB".to_string())? as usize;
            let mut bit_cursor = 0usize;

            for lane32 in 0..32usize {
                let row_local = lane32 & 15;
                let half_idx = lane32 >> 4;
                let global_row = m_tile * 16 + row_local;

                let w0 = buf1_u32[tile_word_base + lane32];
                let w1 = buf1_u32[tile_word_base + 32 + lane32];
                let w2 = buf1_u32[tile_word_base + 64 + lane32];

                for q in 0..8usize {
                    let s = q & 3;
                    let src_w = if q < 4 { w0 } else { w1 };
                    for b in 0..4usize {
                        let lo2 = ((src_w >> (b * 8 + s * 2)) & 3) as u8;
                        let hi1 = ((w2 >> (b * 8 + q)) & 1) as u8;
                        let c3 = lo2 | (hi1 << 2);
                        let nib = if c3 == 0 || c3 == 7 {
                            let esc3 = read_3bits(buf2_u32, esc_base + tile_esc_off, bit_cursor)?;
                            bit_cursor += 3;
                            decode_nibble_core3_esc3(c3, esc3)
                        } else {
                            decode_nibble_core3_esc3(c3, 0)
                        };
                        let perm_col = blk * 64 + half_idx * 32 + q * 4 + b;
                        if global_row < num_rows && perm_col < num_cols {
                            let orig_col = col_perm[perm_col] as usize;
                            local_qw[(orig_col >> 3) * 16 + row_local] |=
                                (nib as u32) << ((orig_col & 7) * 4);
                        }
                    }
                }
            }
        }
        Ok(local_qw)
    };

    if num_m_tiles >= 16 {
        let mtile_bufs: Vec<Vec<u32>> = (0..num_m_tiles)
            .into_par_iter()
            .map(decode_mtile)
            .collect::<Result<Vec<_>, String>>()?;
        for (m_tile, local_qw) in mtile_bufs.into_iter().enumerate() {
            let r_base = m_tile * 16;
            let valid_rows = num_rows.saturating_sub(r_base).min(16);
            for k_idx in 0..k8 {
                let dst = k_idx * num_rows + r_base;
                let src = k_idx * 16;
                qweight_u32[dst..dst + valid_rows]
                    .copy_from_slice(&local_qw[src..src + valid_rows]);
            }
        }
    } else {
        for m_tile in 0..num_m_tiles {
            let local_qw = decode_mtile(m_tile)?;
            let r_base = m_tile * 16;
            let valid_rows = num_rows.saturating_sub(r_base).min(16);
            for k_idx in 0..k8 {
                let dst = k_idx * num_rows + r_base;
                let src = k_idx * 16;
                qweight_u32[dst..dst + valid_rows]
                    .copy_from_slice(&local_qw[src..src + valid_rows]);
            }
        }
    }

    // Reconstruct scales_fp16 [num_groups, M]
    let mut scales_fp16 = vec![0u16; num_groups * num_rows];
    let scales_base = h1.scales_fp16_word_off as usize;
    for m_tile in 0..num_m_tiles {
        for g in 0..num_groups {
            let src_base = scales_base + (m_tile * num_groups + g) * GPTQ_SCALE_GROUP_TILE_WORDS_U32;
            for pair in 0..8usize {
                let w = buf1_u32[src_base + pair];
                let r0 = m_tile * 16 + pair * 2;
                let r1 = r0 + 1;
                if r0 < num_rows {
                    scales_fp16[g * num_rows + r0] = (w & 0xFFFF) as u16;
                }
                if r1 < num_rows {
                    scales_fp16[g * num_rows + r1] = (w >> 16) as u16;
                }
            }
        }
    }

    // Reconstruct qzeros_u32 [num_groups, M/8]
    let m8 = ceil_div(num_rows, 8);
    let mut qzeros_u32 = vec![0u32; num_groups * m8];
    if (h1.flags & GPTQ_BUF1_FLAG_UNIFORM_QZEROS) != 0 {
        let nib = h1.uniform_qzero_nibble & 0xF;
        let broadcast = nib * 0x1111_1111u32;
        for g in 0..num_groups {
            for w_idx in 0..m8 {
                if w_idx * 8 + 8 <= num_rows {
                    qzeros_u32[g * m8 + w_idx] = broadcast;
                } else {
                    let valid = num_rows - w_idx * 8;
                    let mut word = 0u32;
                    for sub in 0..valid {
                        word |= nib << (sub * 4);
                    }
                    qzeros_u32[g * m8 + w_idx] = word;
                }
            }
        }
    } else {
        let qz_base = h1.qzeros_word_off as usize;
        for m_tile in 0..num_m_tiles {
            for g in 0..num_groups {
                let src_base = qz_base + (m_tile * num_groups + g) * GPTQ_QZERO_GROUP_TILE_WORDS_U32;
                for half in 0..2usize {
                    let w = buf1_u32[src_base + half];
                    for sub in 0..8usize {
                        let r = m_tile * 16 + half * 8 + sub;
                        if r < num_rows {
                            let nib = (w >> (sub * 4)) & 0xF;
                            qzeros_u32[g * m8 + (r >> 3)] |= nib << ((r & 7) * 4);
                        }
                    }
                }
            }
        }
    }

    // Reconstruct bias_fp16 [M]
    let mut bias_fp16 = vec![0u16; num_rows];
    if (h1.flags & GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS) != 0 && h1.bias_fp16_word_off != ABSENT_WORD_OFF {
        let b_base = h1.bias_fp16_word_off as usize;
        for r in 0..num_rows {
            let w = buf1_u32[b_base + (r >> 1)];
            bias_fp16[r] = ((w >> ((r & 1) * 16)) & 0xFFFF) as u16;
        }
    }

    Ok(DecodedGptqInt4Tensors {
        qweight_u32,
        scales_fp16,
        qzeros_u32,
        g_idx_i32,
        bias_fp16,
    })
}

/// Bit-exact decoder for a `3D [E, M, K]` `FormatId::GptqInt4SplitThreeBitCore` MoE slab.
pub fn decode_gptq_int4_moe_3d_slab(
    buf1_u32: &[u32],
    buf2_u32: &[u32],
) -> Result<Vec<DecodedGptqInt4Tensors>, String> {
    let h1 = GptqInt4SplitCoreBuffer1Header::from_words(buf1_u32)?;
    let h2 = GptqInt4SplitCoreBuffer2Header::from_words(buf2_u32)?;
    if (h1.flags & GPTQ_BUF1_FLAG_IS_MOE_3D) == 0 {
        return Err("decode_gptq_int4_moe_3d_slab: missing GPTQ_BUF1_FLAG_IS_MOE_3D".to_string());
    }
    let subhdr = GptqMoe3dSubheader::from_buf1_words(buf1_u32)?;
    let num_experts = subhdr.num_experts as usize;
    let tiles_per_expert = subhdr.tiles_per_expert as usize;
    let scales_per_exp = subhdr.scales_per_expert_u32 as usize;
    let qz_per_exp = subhdr.qzeros_per_expert_u32 as usize;

    let num_rows = h1.num_rows as usize;
    let num_cols = h1.num_cols as usize;
    let group_size = h1.group_size as usize;
    let num_groups = h1.num_groups as usize;
    let num_m_tiles = h1.num_m_tiles as usize;
    let num_blk64 = h1.num_blk64 as usize;
    let m8 = ceil_div(num_rows, 8);
    let uniform_qz = (h1.flags & GPTQ_BUF1_FLAG_UNIFORM_QZEROS) != 0;

    let core3_base = h1.core3_tiles_word_off as usize;
    let scales_base = h1.scales_fp16_word_off as usize;
    let qz_base = h1.qzeros_word_off as usize;
    let dir_base = h2.tile_esc_dir_word_off as usize;
    let esc_base = h2.esc_stream_word_off as usize;

    let decode_expert = |exp_idx: usize| -> Result<DecodedGptqInt4Tensors, String> {
        let mut qweight_u32 = vec![0u32; (num_cols / 8) * num_rows];
        let exp_core_base = core3_base + exp_idx * tiles_per_expert * GPTQ_CORE3_TILE_WORDS_U32;
        let exp_dir_base = dir_base + exp_idx * tiles_per_expert;

        for m_tile in 0..num_m_tiles {
            for blk in 0..num_blk64 {
                let tile_idx = m_tile * num_blk64 + blk;
                let tile_word_base = exp_core_base + tile_idx * GPTQ_CORE3_TILE_WORDS_U32;
                let tile_esc_off = *buf2_u32
                    .get(exp_dir_base + tile_idx)
                    .ok_or_else(|| format!("GPTQ MoE expert {exp_idx} tile_esc_dir OOB"))?
                    as usize;
                let mut bit_cursor = 0usize;

                for lane32 in 0..32usize {
                    let row_local = lane32 & 15;
                    let half_idx = lane32 >> 4;
                    let global_row = m_tile * 16 + row_local;
                    let w0 = buf1_u32[tile_word_base + lane32];
                    let w1 = buf1_u32[tile_word_base + 32 + lane32];
                    let w2 = buf1_u32[tile_word_base + 64 + lane32];

                    for q in 0..8usize {
                        let s = q & 3;
                        let src_w = if q < 4 { w0 } else { w1 };
                        for b in 0..4usize {
                            let lo2 = ((src_w >> (b * 8 + s * 2)) & 3) as u8;
                            let hi1 = ((w2 >> (b * 8 + q)) & 1) as u8;
                            let c3 = lo2 | (hi1 << 2);
                            let nib = if c3 == 0 || c3 == 7 {
                                let esc3 = read_3bits(buf2_u32, esc_base + tile_esc_off, bit_cursor)?;
                                bit_cursor += 3;
                                decode_nibble_core3_esc3(c3, esc3)
                            } else {
                                decode_nibble_core3_esc3(c3, 0)
                            };
                            let col = blk * 64 + half_idx * 32 + q * 4 + b;
                            if global_row < num_rows && col < num_cols {
                                qweight_u32[(col >> 3) * num_rows + global_row] |=
                                    (nib as u32) << ((col & 7) * 4);
                            }
                        }
                    }
                }
            }
        }

        let mut scales_fp16 = vec![0u16; num_groups * num_rows];
        let exp_scales_base = scales_base + exp_idx * scales_per_exp;
        for m_tile in 0..num_m_tiles {
            for g in 0..num_groups {
                let src_base =
                    exp_scales_base + (m_tile * num_groups + g) * GPTQ_SCALE_GROUP_TILE_WORDS_U32;
                for pair in 0..8usize {
                    let w = buf1_u32[src_base + pair];
                    let r0 = m_tile * 16 + pair * 2;
                    let r1 = r0 + 1;
                    if r0 < num_rows {
                        scales_fp16[g * num_rows + r0] = (w & 0xFFFF) as u16;
                    }
                    if r1 < num_rows {
                        scales_fp16[g * num_rows + r1] = (w >> 16) as u16;
                    }
                }
            }
        }

        let mut qzeros_u32 = vec![0u32; num_groups * m8];
        if uniform_qz {
            let nib = h1.uniform_qzero_nibble & 0xF;
            let broadcast = nib * 0x1111_1111u32;
            for g in 0..num_groups {
                for w_idx in 0..m8 {
                    if w_idx * 8 + 8 <= num_rows {
                        qzeros_u32[g * m8 + w_idx] = broadcast;
                    } else {
                        let mut word = 0u32;
                        for sub in 0..(num_rows - w_idx * 8) {
                            word |= nib << (sub * 4);
                        }
                        qzeros_u32[g * m8 + w_idx] = word;
                    }
                }
            }
        } else {
            let exp_qz_base = qz_base + exp_idx * qz_per_exp;
            for m_tile in 0..num_m_tiles {
                for g in 0..num_groups {
                    let src_base =
                        exp_qz_base + (m_tile * num_groups + g) * GPTQ_QZERO_GROUP_TILE_WORDS_U32;
                    for half in 0..2usize {
                        let w = buf1_u32[src_base + half];
                        for sub in 0..8usize {
                            let r = m_tile * 16 + half * 8 + sub;
                            if r < num_rows {
                                let nib = (w >> (sub * 4)) & 0xF;
                                qzeros_u32[g * m8 + (r >> 3)] |= nib << ((r & 7) * 4);
                            }
                        }
                    }
                }
            }
        }

        let g_idx_i32: Vec<i32> = (0..num_cols).map(|k| (k / group_size) as i32).collect();
        Ok(DecodedGptqInt4Tensors {
            qweight_u32,
            scales_fp16,
            qzeros_u32,
            g_idx_i32,
            bias_fp16: vec![0u16; num_rows],
        })
    };

    if num_experts >= 4 {
        (0..num_experts)
            .into_par_iter()
            .map(decode_expert)
            .collect()
    } else {
        (0..num_experts).map(decode_expert).collect()
    }
}
