// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Lossless `FP8 E4M3` Seven-Octave Split-Draft offline encoder, bit-exact decoder,
//! and checkpoint quantization pipeline (`FormatId::Fp8E4M3SevenOctaveSplitDraft = 14`).
//!
//! Container contract (`100%` exact integer arithmetic, `0` hardware float math):
//! - **Buffer 1 (`weight_buf1_u32`, fixed `162 u32 = 648 B` per `[16 x 64]` tile, `5.0625 bpw`):**
//!   `Fp8SevenOctaveBuffer1Header` (`64 B`), followed directly by `total_tiles` fixed-stride tiles:
//!   - `[0..1]`:     `row_anchor_exp_packed` (`16` rows × `4`-bit `row_anchor_exp in 0..=15`)
//!   - `[2..129]`:   `draft_nib4_plane` (`32` half-rows × `4 u32`, nibble = `(exp_code << 1) | m2`)
//!   - `[130..161]`: `sign_plane` (`32` half-rows × `1 u32`)
//!   plus `+2` trailing `0u` sentinel words (`0` `tile_off1` indirection, `0` escapes in Draft).
//! - **Buffer 2 (`weight_buf2_u32`, Verify-only):**
//!   `Fp8SevenOctaveBuffer2Header` (`24 B`), `tile_off2[total_tiles + 1]`, and per-tile payloads:
//!   - `[0..63]`:    `mantissa_low_plane` (`32` half-rows × `2 u32`, `2`-bit `m10` per weight)
//!   - `[64..]`:     `escape_exp_nibbles` (`ceil(n_esc / 8)` `u32`, `4`-bit raw `exp` per `exp_code==7`)
//!   plus `+2` trailing `0u` sentinel words.
//! - Bit-exact across all `256` `F8_E4M3` byte patterns (`±0.0`, all `14` subnormals, all `238`
//!   finite normals, and `±NaN` `0x7F`/`0xFF`).
//!
//! Backed formally by `BitLock.NextGenFp8SevenOctaveSpec` (`Core Rule 13`).
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`, `next_gen_runtime/fp8_seven_octave/`.
//! Calls: `encoder`, `decoder`, `checkpoint`, `binary_format`.

mod checkpoint;
mod decoder;
mod encoder;
#[cfg(test)]
mod tests;

pub use checkpoint::{
    is_fp8_e4m3_checkpoint, quantize_fp8_checkpoint_dir, quantize_fp8_safetensors_file,
};
pub use decoder::{decode_fp8_expert_scales_bf16, decode_fp8_seven_octave_tensor};
pub use encoder::{encode_fp8_seven_octave_3d_tensor, encode_fp8_seven_octave_tensor};

use crate::next_gen_codec::binary_format::{BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32};

/// Minimum `[16 x 64]` tile count before engaging `rayon` worker threads in `FP8` encode/decode.
pub(super) const FP8_PAR_TILE_THRESHOLD: usize = 64;

/// Canonical Format ID for `Fp8E4M3SevenOctaveSplitDraft`.
pub const FP8_SEVEN_OCTAVE_FORMAT_ID: u32 = 14;

/// Fixed `Buffer 1` per-`[16 x 64]` tile word stride (`2` anchors + `128` nib4 + `32` sign = `162 u32 = 648 B`).
pub const FP8_BUF1_TILE_STRIDE_U32: usize = 162;
pub const FP8_BUF1_OFF_ANCHORS_U32: usize = 0;
pub const FP8_BUF1_OFF_NIB4_U32: usize = 2;
pub const FP8_BUF1_OFF_SIGN_U32: usize = 130;

/// Fixed `Buffer 2` dense `mantissa_low` (`m10`) words per `[16 x 64]` tile (`64 u32 = 256 B`).
pub const FP8_BUF2_M10_WORDS_U32: usize = 64;

/// Dedicated `Buffer 1` header (`16 x u32 = 64 B`) for `FormatId::Fp8E4M3SevenOctaveSplitDraft = 14`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Fp8SevenOctaveBuffer1Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub flags: u32,
    pub orig_m: u32,
    pub orig_k: u32,
    pub num_experts: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    pub weight_scale_bf16_u32: u32,
    pub aux_meta_word_off: u32,
    pub expert_desc_word_off: u32,
    pub funnel_norms_word_off: u32,
    pub total_escape_count: u32,
    pub zero_finite_csr_sentinel: u32,
    pub total_tiles: u32,
    pub tile_stride_words_buf1: u32,
}

impl Fp8SevenOctaveBuffer1Header {
    pub const WORD_COUNT: usize = 16;

    pub fn to_words(self) -> [u32; Self::WORD_COUNT] {
        [
            self.magic_u32,
            self.format_id,
            self.flags,
            self.orig_m,
            self.orig_k,
            self.num_experts,
            self.tile_off_word_off,
            self.tiles_data_word_off,
            self.weight_scale_bf16_u32,
            self.aux_meta_word_off,
            self.expert_desc_word_off,
            self.funnel_norms_word_off,
            self.total_escape_count,
            self.zero_finite_csr_sentinel,
            self.total_tiles,
            self.tile_stride_words_buf1,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < Self::WORD_COUNT {
            return Err(format!(
                "Fp8SevenOctaveBuffer1Header truncated: got {} words, need {}",
                words.len(),
                Self::WORD_COUNT
            ));
        }
        if words[0] != BUFFER1_MAGIC_U32 {
            return Err(format!(
                "Fp8SevenOctaveBuffer1Header invalid magic: 0x{:08X}",
                words[0]
            ));
        }
        if words[1] != FP8_SEVEN_OCTAVE_FORMAT_ID {
            return Err(format!(
                "Fp8SevenOctaveBuffer1Header invalid format_id: {} (expected {})",
                words[1], FP8_SEVEN_OCTAVE_FORMAT_ID
            ));
        }
        if words[15] as usize != FP8_BUF1_TILE_STRIDE_U32 {
            return Err(format!(
                "Fp8SevenOctaveBuffer1Header invalid tile_stride_words_buf1: {} (expected {})",
                words[15], FP8_BUF1_TILE_STRIDE_U32
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            flags: words[2],
            orig_m: words[3],
            orig_k: words[4],
            num_experts: words[5],
            tile_off_word_off: words[6],
            tiles_data_word_off: words[7],
            weight_scale_bf16_u32: words[8],
            aux_meta_word_off: words[9],
            expert_desc_word_off: words[10],
            funnel_norms_word_off: words[11],
            total_escape_count: words[12],
            zero_finite_csr_sentinel: words[13],
            total_tiles: words[14],
            tile_stride_words_buf1: words[15],
        })
    }
}

/// Dedicated `Buffer 2` header (`6 x u32 = 24 B`) for `FormatId::Fp8E4M3SevenOctaveSplitDraft = 14`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Fp8SevenOctaveBuffer2Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    pub total_escape_count: u32,
    pub format_flags: u32,
}

impl Fp8SevenOctaveBuffer2Header {
    pub const WORD_COUNT: usize = 6;

    pub fn to_words(self) -> [u32; Self::WORD_COUNT] {
        [
            self.magic_u32,
            self.format_id,
            self.tile_off_word_off,
            self.tiles_data_word_off,
            self.total_escape_count,
            self.format_flags,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < Self::WORD_COUNT {
            return Err(format!(
                "Fp8SevenOctaveBuffer2Header truncated: got {} words, need {}",
                words.len(),
                Self::WORD_COUNT
            ));
        }
        if words[0] != BUFFER2_MAGIC_U32 {
            return Err(format!(
                "Fp8SevenOctaveBuffer2Header invalid magic: 0x{:08X}",
                words[0]
            ));
        }
        if words[1] != FP8_SEVEN_OCTAVE_FORMAT_ID {
            return Err(format!(
                "Fp8SevenOctaveBuffer2Header invalid format_id: {} (expected {})",
                words[1], FP8_SEVEN_OCTAVE_FORMAT_ID
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            tile_off_word_off: words[2],
            tiles_data_word_off: words[3],
            total_escape_count: words[4],
            format_flags: words[5],
        })
    }
}

/// Encoded `FormatId::Fp8E4M3SevenOctaveSplitDraft` tensor payload.
#[derive(Debug, Clone)]
pub struct EncodedFp8SevenOctaveTensor {
    pub buf1_words: Vec<u32>,
    pub buf2_words: Vec<u32>,
    pub flags: u32,
    pub total_tiles: u32,
    pub total_escapes: u32,
}
