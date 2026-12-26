// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Lossless Split-Draft `W8A8 INT8` codec (`FormatId::Int8Centered7BitSwarTile = 7`).
//!
//! Splits every signed `int8` weight `w in [-128, 127]` into:
//! - **Buffer 1 (`weight_buf1_u32`, `4.0` bpw fixed-stride `[16 x 64]` tiles):**
//!   `4`-bit Draft code `code4 in [0..15]`:
//!   - `code4 in [1..14]`: in-range `q = code4 - 8 in [-7, +6]` (`w in [-56, +55]`, `92.9%` of weights)
//!   - `code4 == 0`: negative escape sentinel (`w in [-128, -57]`)
//!   - `code4 == 15`: positive escape sentinel (`w in [+56, +127]`)
//! - **Buffer 2 (`weight_buf2_u32`, `3.0` bpw + `4.0 * p_esc` bpw):**
//!   - Per-tile escape nibble offset table (`u32[num_tiles + 1]`)
//!   - Fixed-stride `3`-bit low planes (`r3 = w & 7`, `96 u32 = 384 B` per `[16 x 64]` tile)
//!   - Packed `4`-bit escape nibbles (`esc4 in [0..8]`) in `(k_half, chunk16, row_local, col_in_16)` order.
//!
//! Backed formally by `BitLock.NextGenInt8SplitDraftSpec` (`Core Rule 13`).
//! All arithmetic is 100% exact integer / bit-exact (`0` hardware float math).
//!
//! Used by: `crate::next_gen_codec::{quantize_model, verify_lossless}`, `crate::next_gen_runtime`.
//! Calls: `crate::next_gen_codec::binary_format`.

pub mod decoder;
pub mod encoder;

pub use decoder::decode_int8_split_draft_tensor;
pub use encoder::{
    encode_int8_split_draft_3d_tensor, encode_int8_split_draft_tensor,
    EncodedInt8SplitDraftTensor,
};

use crate::next_gen_codec::binary_format::{
    FormatId, ABSENT_WORD_OFF, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32,
};

/// Header word counts (`64 B` Buffer 1, `24 B` Buffer 2).
pub const INT8_BUF1_HEADER_WORDS: usize = 16;
pub const INT8_BUF2_HEADER_WORDS: usize = 6;

/// Fixed per-tile word strides matching `gpu_vulkan/next_gen/int8/include/int8_split_draft_abi.glsl`.
pub const INT8_BUF1_TILE_STRIDE_U32: usize = 128; // 16 x 64 x 4 bits = 512 B
pub const INT8_BUF1_HALF_STRIDE_U32: usize = 64;  // 16 x 32 x 4 bits = 256 B
pub const INT8_BUF2_LOW3_STRIDE_U32: usize = 96;  // 16 x 64 x 3 bits = 384 B
pub const INT8_BUF2_LOW3_HALF_U32: usize = 48;    // 16 x 32 x 3 bits = 192 B

/// Dedicated `64 B` (`16 x u32`) `Buffer 1` header for `FormatId::Int8Centered7BitSwarTile = 7`,
/// slot-aligned with `Buffer1Header` words `0..7` and `14` for zero-special-case arena loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Int8SplitDraftBuffer1Header {
    pub magic: u32,
    pub format_id: u32,
    pub flags: u32,
    pub row_count: u32,
    pub col_count: u32,
    pub num_experts: u32,
    pub tile_offsets_word_off: u32,
    pub tiles_data_word_off: u32,
    pub num_m_tiles: u32,
    pub num_blk64: u32,
    pub total_escape_nibbles: u32,
    pub group_k_blocks: u32,
    pub orig_byte_len: u32,
    pub header_version: u32,
    pub total_tiles: u32,
    pub header_checksum: u32,
}

impl Int8SplitDraftBuffer1Header {
    pub fn to_words(&self) -> [u32; INT8_BUF1_HEADER_WORDS] {
        [
            self.magic,
            self.format_id,
            self.flags,
            self.row_count,
            self.col_count,
            self.num_experts,
            self.tile_offsets_word_off,
            self.tiles_data_word_off,
            self.num_m_tiles,
            self.num_blk64,
            self.total_escape_nibbles,
            self.group_k_blocks,
            self.orig_byte_len,
            self.header_version,
            self.total_tiles,
            self.header_checksum,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < INT8_BUF1_HEADER_WORDS {
            return Err(format!(
                "Int8SplitDraftBuffer1Header truncated: {} < {}",
                words.len(),
                INT8_BUF1_HEADER_WORDS
            ));
        }
        if words[0] != BUFFER1_MAGIC_U32 {
            return Err(format!(
                "Int8SplitDraftBuffer1Header bad magic: 0x{:08X}",
                words[0]
            ));
        }
        let expected_fmt = FormatId::Int8Centered7BitSwarTile.as_u32();
        if words[1] != expected_fmt {
            return Err(format!(
                "Int8SplitDraftBuffer1Header bad format_id: {} != {}",
                words[1], expected_fmt
            ));
        }
        Ok(Self {
            magic: words[0],
            format_id: words[1],
            flags: words[2],
            row_count: words[3],
            col_count: words[4],
            num_experts: words[5],
            tile_offsets_word_off: words[6],
            tiles_data_word_off: words[7],
            num_m_tiles: words[8],
            num_blk64: words[9],
            total_escape_nibbles: words[10],
            group_k_blocks: words[11],
            orig_byte_len: words[12],
            header_version: words[13],
            total_tiles: words[14],
            header_checksum: words[15],
        })
    }
}

/// Dedicated `24 B` (`6 x u32`) `Buffer 2` header for `FormatId::Int8Centered7BitSwarTile = 7`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Int8SplitDraftBuffer2Header {
    pub magic: u32,
    pub format_id: u32,
    pub esc_tile_off_word_off: u32,
    pub low3_data_word_off: u32,
    pub esc_data_word_off: u32,
    pub total_escape_nibbles: u32,
}

impl Int8SplitDraftBuffer2Header {
    pub fn to_words(&self) -> [u32; INT8_BUF2_HEADER_WORDS] {
        [
            self.magic,
            self.format_id,
            self.esc_tile_off_word_off,
            self.low3_data_word_off,
            self.esc_data_word_off,
            self.total_escape_nibbles,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < INT8_BUF2_HEADER_WORDS {
            return Err(format!(
                "Int8SplitDraftBuffer2Header truncated: {} < {}",
                words.len(),
                INT8_BUF2_HEADER_WORDS
            ));
        }
        if words[0] != BUFFER2_MAGIC_U32 {
            return Err(format!(
                "Int8SplitDraftBuffer2Header bad magic: 0x{:08X}",
                words[0]
            ));
        }
        let expected_fmt = FormatId::Int8Centered7BitSwarTile.as_u32();
        if words[1] != expected_fmt {
            return Err(format!(
                "Int8SplitDraftBuffer2Header bad format_id: {} != {}",
                words[1], expected_fmt
            ));
        }
        Ok(Self {
            magic: words[0],
            format_id: words[1],
            esc_tile_off_word_off: words[2],
            low3_data_word_off: words[3],
            esc_data_word_off: words[4],
            total_escape_nibbles: words[5],
        })
    }
}

/// Default absent tile-offset sentinel re-export for header construction.
pub const INT8_TILE_OFF_ABSENT: u32 = ABSENT_WORD_OFF;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_all_256_int8_values_roundtrip() {
        let mut weights = vec![0i8; 16 * 64];
        for idx in 0..weights.len() {
            weights[idx] = ((idx % 256) as i32 - 128) as i8;
        }
        let encoded = encode_int8_split_draft_tensor(&weights, 16, 64, 2).expect("encode");
        let decoded = decode_int8_split_draft_tensor(&encoded.buf1_words, &encoded.buf2_words)
            .expect("decode");
        assert_eq!(decoded, weights);
    }

    #[test]
    fn ragged_dimensions_roundtrip_exact() {
        let m = 23usize;
        let k = 79usize;
        let mut weights = vec![0i8; m * k];
        for idx in 0..weights.len() {
            // Mix in-range [-56, 55] and outliers [-128, -57], [56, 127]
            weights[idx] = ((((idx * 37 + 13) % 256) as i32) - 128) as i8;
        }
        let encoded = encode_int8_split_draft_tensor(&weights, m, k, 2).expect("encode");
        let decoded = decode_int8_split_draft_tensor(&encoded.buf1_words, &encoded.buf2_words)
            .expect("decode");
        assert_eq!(decoded, weights);
    }

    #[test]
    fn roundtrip_3d_int8_moe_ragged() {
        let e_cnt = 4usize;
        let m = 19usize;
        let k = 73usize;
        let mut weights = Vec::with_capacity(e_cnt * m * k);
        for e in 0..e_cnt {
            for idx in 0..(m * k) {
                weights.push(((((e * 71 + idx * 37 + 13) % 256) as i32) - 128) as i8);
            }
        }
        let encoded = encode_int8_split_draft_3d_tensor(&weights, e_cnt, m, k, 2).expect("encode");
        let decoded = decode_int8_split_draft_tensor(&encoded.buf1_words, &encoded.buf2_words)
            .expect("decode");
        assert_eq!(decoded, weights);
    }
}
