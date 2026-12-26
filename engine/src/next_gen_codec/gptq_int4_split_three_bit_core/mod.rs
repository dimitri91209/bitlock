// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dedicated lossless binary layout, headers, and encoder/decoder entrypoints for
//! `FormatId::GptqInt4SplitThreeBitCore = 13` (`Core Rules 1, 2, 4, 13, 14`).
//!
//! Formally verified in `proofs/BitLock/NextGenGptqInt4SplitThreeBitCore.lean`
//! (`0` `sorry`, `0` `admit`, `0` `native_decide`):
//! - Splits each 4-bit unsigned GPTQ nibble `q in [0..15]` into:
//!   * Buffer 1 (`3.0 bpw` fixed-width): `core3 = clamp(q - 4, 0, 7)` in `[0..7]`
//!     (`86.11%` of `tinyllama_1_1b_gptq_int4` weights are 100% bit-exact in Draft!).
//!   * Buffer 2 (`~0.78 bpw` sparse escapes): `3`-bit `esc3 in [0..4]` emitted strictly when
//!     `core3 == 0` (`q = 4 - esc3`) or `core3 == 7` (`q = 11 + esc3`).
//! - Permutes input columns offline by `g_idx` into contiguous `group_size`-column groups
//!   (typically `128`), storing compact `col_perm_u16[K]` (`50%` smaller than `I32` `g_idx`),
//!   compressing uniform `qzeros` (`0x77777777`) to `0 B` payload, and omitting all-zero `bias`.
//!
//! 100% pure integer (`0` hardware float math).
//!
//! Used by: `crate::next_gen_codec::{quantize_model, verify_lossless}`,
//!          `crate::next_gen_runtime::gptq_int4_split_three_bit_core`.
//! Calls: `encoder`, `decoder`, `crate::next_gen_codec::binary_format`.

pub mod checkpoint;
pub mod decoder;
pub mod encoder;

pub use checkpoint::{
    is_gptq_int4_checkpoint, quantize_gptq_int4_checkpoint_dir,
    quantize_gptq_int4_safetensors_file, verify_gptq_int4_descriptor_lossless,
};

pub use decoder::{
    decode_gptq_int4_moe_3d_slab, decode_gptq_int4_split_core, DecodedGptqInt4Tensors,
};
pub use encoder::{
    compute_gidx_column_permutation, encode_gptq_int4_moe_3d_slab, encode_gptq_int4_split_core,
    GptqInt4EncodedBuffers, GptqInt4RawInput,
};

use crate::next_gen_codec::binary_format::{
    ABSENT_WORD_OFF, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32,
};

/// `GptqInt4SplitCoreBuffer1Header.flags` bit positions.
pub const GPTQ_BUF1_FLAG_UNIFORM_QZEROS: u32 = 1 << 0;
pub const GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS: u32 = 1 << 1;
pub const GPTQ_BUF1_FLAG_HAS_GIDX_PERM: u32 = 1 << 2;
pub const GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE: u32 = 1 << 3;
pub const GPTQ_BUF1_FLAG_SHARED_COL_PERM: u32 = 1 << 4;
/// Set on `3D [E, M, K]` MoE slabs (words `[16..20]` hold `GptqMoe3dSubheader`).
pub const GPTQ_BUF1_FLAG_IS_MOE_3D: u32 = 1 << 5;

/// Word count of the optional `3D` MoE subheader at `buf1[16..20]` when `GPTQ_BUF1_FLAG_IS_MOE_3D`.
pub const GPTQ_MOE_SUBHEADER_WORDS_U32: usize = 4;

/// Explicit `16 B` (`4 x u32`) subheader at `buf1[16..20]` for `3D [E, M, K]` GPTQ INT4 MoE slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GptqMoe3dSubheader {
    pub num_experts: u32,
    pub tiles_per_expert: u32,
    pub scales_per_expert_u32: u32,
    pub qzeros_per_expert_u32: u32,
}

impl GptqMoe3dSubheader {
    pub fn to_words(&self) -> [u32; GPTQ_MOE_SUBHEADER_WORDS_U32] {
        [
            self.num_experts,
            self.tiles_per_expert,
            self.scales_per_expert_u32,
            self.qzeros_per_expert_u32,
        ]
    }

    pub fn from_buf1_words(words: &[u32]) -> Result<Self, String> {
        let end = GPTQ_BUF1_HEADER_WORDS_U32 + GPTQ_MOE_SUBHEADER_WORDS_U32;
        if words.len() < end {
            return Err(format!(
                "GptqMoe3dSubheader truncated: got {} words, need {}",
                words.len(),
                end
            ));
        }
        Ok(Self {
            num_experts: words[GPTQ_BUF1_HEADER_WORDS_U32],
            tiles_per_expert: words[GPTQ_BUF1_HEADER_WORDS_U32 + 1],
            scales_per_expert_u32: words[GPTQ_BUF1_HEADER_WORDS_U32 + 2],
            qzeros_per_expert_u32: words[GPTQ_BUF1_HEADER_WORDS_U32 + 3],
        })
    }
}

/// Format ID for `GptqInt4SplitThreeBitCore` (`FormatId::GptqInt4SplitThreeBitCore = 13`).
pub const GPTQ_INT4_SPLIT_CORE_FORMAT_ID: u32 = 13;

/// Fixed word count of `GptqInt4SplitCoreBuffer1Header` (`16 x u32 = 64 B`).
pub const GPTQ_BUF1_HEADER_WORDS_U32: usize = 16;
/// Fixed word count of `GptqInt4SplitCoreBuffer2Header` (`8 x u32 = 32 B`).
pub const GPTQ_BUF2_HEADER_WORDS_U32: usize = 8;

/// Fixed word count per `[16 x 64]` `core3` tile in Buffer 1 (`96 x u32 = 384 B = 3.0 bpw`).
pub const GPTQ_CORE3_TILE_WORDS_U32: usize = 96;
/// Fixed word count per `(m_tile, group)` `FP16` scale block (`16 x u16 = 8 x u32 = 32 B`).
pub const GPTQ_SCALE_GROUP_TILE_WORDS_U32: usize = 8;
/// Fixed word count per `(m_tile, group)` packed `4`-bit `qzeros` block (`16 x 4b = 2 x u32 = 8 B`).
pub const GPTQ_QZERO_GROUP_TILE_WORDS_U32: usize = 2;

/// Dedicated `64 B` (`16 x u32`) Buffer 1 header for `FormatId::GptqInt4SplitThreeBitCore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GptqInt4SplitCoreBuffer1Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub flags: u32,
    pub num_rows: u32,
    pub num_cols: u32,
    pub group_size: u32,
    pub num_groups: u32,
    pub num_m_tiles: u32,
    pub num_blk64: u32,
    pub uniform_qzero_nibble: u32,
    pub core3_tiles_word_off: u32,
    pub scales_fp16_word_off: u32,
    pub qzeros_word_off: u32,
    pub col_perm_u16_word_off: u32,
    pub bias_fp16_word_off: u32,
    pub buf1_total_words: u32,
}

impl GptqInt4SplitCoreBuffer1Header {
    pub fn to_words(&self) -> [u32; GPTQ_BUF1_HEADER_WORDS_U32] {
        [
            self.magic_u32,
            self.format_id,
            self.flags,
            self.num_rows,
            self.num_cols,
            self.group_size,
            self.num_groups,
            self.num_m_tiles,
            self.num_blk64,
            self.uniform_qzero_nibble,
            self.core3_tiles_word_off,
            self.scales_fp16_word_off,
            self.qzeros_word_off,
            self.col_perm_u16_word_off,
            self.bias_fp16_word_off,
            self.buf1_total_words,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < GPTQ_BUF1_HEADER_WORDS_U32 {
            return Err(format!(
                "GPTQ Buffer 1 header truncated: {} < {} words",
                words.len(),
                GPTQ_BUF1_HEADER_WORDS_U32
            ));
        }
        if words[0] != BUFFER1_MAGIC_U32 {
            return Err(format!(
                "GPTQ Buffer 1 bad magic: 0x{:08X} != 0x{:08X}",
                words[0], BUFFER1_MAGIC_U32
            ));
        }
        if words[1] != GPTQ_INT4_SPLIT_CORE_FORMAT_ID {
            return Err(format!(
                "GPTQ Buffer 1 unexpected format_id {} != {}",
                words[1], GPTQ_INT4_SPLIT_CORE_FORMAT_ID
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            flags: words[2],
            num_rows: words[3],
            num_cols: words[4],
            group_size: words[5],
            num_groups: words[6],
            num_m_tiles: words[7],
            num_blk64: words[8],
            uniform_qzero_nibble: words[9],
            core3_tiles_word_off: words[10],
            scales_fp16_word_off: words[11],
            qzeros_word_off: words[12],
            col_perm_u16_word_off: words[13],
            bias_fp16_word_off: words[14],
            buf1_total_words: words[15],
        })
    }

    /// Return the effective uniform zero-point (`nibble + 1` when `GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE`).
    #[inline]
    pub const fn effective_uniform_zero_point(&self) -> u32 {
        let plus_one = if (self.flags & GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE) != 0 {
            1
        } else {
            0
        };
        (self.uniform_qzero_nibble & 0xF) + plus_one
    }

    #[inline]
    pub const fn has_inline_col_perm(&self) -> bool {
        self.col_perm_u16_word_off != ABSENT_WORD_OFF
    }
}

/// Dedicated `32 B` (`8 x u32`) Buffer 2 header for `FormatId::GptqInt4SplitThreeBitCore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GptqInt4SplitCoreBuffer2Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub num_m_tiles: u32,
    pub num_blk64: u32,
    pub tile_esc_dir_word_off: u32,
    pub esc_stream_word_off: u32,
    pub esc_stream_total_words: u32,
    pub buf2_total_words: u32,
}

impl GptqInt4SplitCoreBuffer2Header {
    pub fn to_words(&self) -> [u32; GPTQ_BUF2_HEADER_WORDS_U32] {
        [
            self.magic_u32,
            self.format_id,
            self.num_m_tiles,
            self.num_blk64,
            self.tile_esc_dir_word_off,
            self.esc_stream_word_off,
            self.esc_stream_total_words,
            self.buf2_total_words,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < GPTQ_BUF2_HEADER_WORDS_U32 {
            return Err(format!(
                "GPTQ Buffer 2 header truncated: {} < {} words",
                words.len(),
                GPTQ_BUF2_HEADER_WORDS_U32
            ));
        }
        if words[0] != BUFFER2_MAGIC_U32 {
            return Err(format!(
                "GPTQ Buffer 2 bad magic: 0x{:08X} != 0x{:08X}",
                words[0], BUFFER2_MAGIC_U32
            ));
        }
        if words[1] != GPTQ_INT4_SPLIT_CORE_FORMAT_ID {
            return Err(format!(
                "GPTQ Buffer 2 unexpected format_id {} != {}",
                words[1], GPTQ_INT4_SPLIT_CORE_FORMAT_ID
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            num_m_tiles: words[2],
            num_blk64: words[3],
            tile_esc_dir_word_off: words[4],
            esc_stream_word_off: words[5],
            esc_stream_total_words: words[6],
            buf2_total_words: words[7],
        })
    }
}

/// Encode raw 4-bit unsigned GPTQ nibble `q in [0..15]` into `(core3 in [0..7], Option<esc3 in [0..4]>)`.
#[inline]
pub const fn encode_nibble_core3_esc3(nibble: u8) -> (u8, Option<u8>) {
    let q = nibble & 0xF;
    if q <= 4 {
        (0, Some(4 - q))
    } else if q >= 11 {
        (7, Some(q - 11))
    } else {
        (q - 4, None)
    }
}

/// Reconstruct exact 4-bit unsigned GPTQ nibble `q in [0..15]` from `core3` and optional `esc3`.
#[inline]
pub const fn decode_nibble_core3_esc3(core3: u8, esc3: u8) -> u8 {
    let c = core3 & 0x7;
    if c == 0 {
        4 - (esc3 & 0x7)
    } else if c == 7 {
        11 + (esc3 & 0x7)
    } else {
        c + 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibble_bijection_exhaustive() {
        for q in 0u8..16u8 {
            let (c3, esc) = encode_nibble_core3_esc3(q);
            assert!(c3 < 8);
            let dec = match esc {
                Some(e) => {
                    assert!(c3 == 0 || c3 == 7);
                    assert!(e <= 4);
                    decode_nibble_core3_esc3(c3, e)
                }
                None => {
                    assert!(c3 >= 1 && c3 <= 6);
                    decode_nibble_core3_esc3(c3, 0)
                }
            };
            assert_eq!(dec, q, "mismatch for q={q}");
        }
    }

    #[test]
    fn roundtrip_synthetic_gptq_projection_with_gidx_and_asym_qzeros() {
        let num_rows = 32usize;
        let num_cols = 256usize;
        let group_size = 128usize;
        let num_groups = num_cols / group_size;

        // Non-monotonic g_idx (interleaved 0, 1, 0, 1, ...)
        let g_idx: Vec<i32> = (0..num_cols).map(|k| (k % num_groups) as i32).collect();
        // qweight [K/8, M]
        let mut qweight = vec![0u32; (num_cols / 8) * num_rows];
        for k_word in 0..(num_cols / 8) {
            for r in 0..num_rows {
                let mut packed = 0u32;
                for sub in 0..8 {
                    let k = k_word * 8 + sub;
                    let nib = ((r * 7 + k * 3 + 5) & 0xF) as u32;
                    packed |= nib << (sub * 4);
                }
                qweight[k_word * num_rows + r] = packed;
            }
        }
        // scales [num_groups, M] F16
        let scales: Vec<u16> = (0..(num_groups * num_rows))
            .map(|i| 0x3C00u16.wrapping_add((i as u16) & 0xFF))
            .collect();
        // qzeros [num_groups, M/8] I32 (uniform 0x77777777)
        let qzeros = vec![0x7777_7777u32; num_groups * (num_rows / 8)];
        // all-zero bias
        let bias = vec![0u16; num_rows];

        let input = GptqInt4RawInput {
            num_rows,
            num_cols,
            group_size,
            qweight_u32: &qweight,
            scales_fp16: &scales,
            qzeros_u32: &qzeros,
            g_idx_i32: &g_idx,
            bias_fp16: Some(&bias),
            qzeros_plus_one: true,
            omit_inline_col_perm: false,
        };
        let encoded = encode_gptq_int4_split_core(&input).expect("encode ok");
        assert_ne!(encoded.buf1_header.flags & GPTQ_BUF1_FLAG_UNIFORM_QZEROS, 0);
        assert_eq!(encoded.buf1_header.flags & GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS, 0);

        let decoded = decode_gptq_int4_split_core(&encoded.buf1_u32, &encoded.buf2_u32, None)
            .expect("decode ok");
        assert_eq!(decoded.qweight_u32, qweight);
        assert_eq!(decoded.scales_fp16, scales);
        assert_eq!(decoded.qzeros_u32, qzeros);
        assert_eq!(decoded.g_idx_i32, g_idx);
        assert_eq!(decoded.bias_fp16, bias);
    }
}
