// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Lossless `NVFP4` (`E2M1` + `Delta-4` `F8_E4M3` scales) two-buffer split-plane codec
//! (`FormatId::Nvfp4E2M1Delta4Scales = 9`).
//!
//! Container contract (`100%` exact integer / bit-level bijections, `0` hardware float math
//! except one-time offline `weight_global_scale` reciprocal precomputation stored alongside the
//! raw `f32` bits for lossless round-trip):
//! - Fixed-stride `[16 x 64]` tiles (`O(1)` indexing, `0` tile offset tables).
//! - `Buffer 1` (`weight_buf1_u32`): `Nvfp4Delta4Buffer1Header` (`16 x u32 = 64 B`), followed by
//!   `total_tiles` tiles of `108 u32` (`432 B`):
//!   - Words `[0..63]`  Plane 1A: `2`-bit `(sign, e1)` (`[k_half][row_local][grp_in_half]`).
//!   - Words `[64..95]` Plane 1B: `1`-bit `e0` (`[k_half][row_local]`).
//!   - Words `[96..107]` Plane 1C: `16 x 24`-bit compact `Delta-4` `F8_E4M3` scales (`4` rows -> `3 u32`).
//!   - Optional `wide_scale_bitmap` (`ceil_div(total_tiles, 32)` `u32`) + sorted
//!     `wide_scale_table` (`(key = (tile_idx << 4) | row_local, raw_four_scales_u32)`) for the
//!     `< 0.03%` of rows with `max_exp - min_exp > 3` or `sign == 1`.
//! - `Buffer 2` (`weight_buf2_u32`): `Nvfp4Delta4Buffer2Header` (`6 x u32 = 24 B`), followed by
//!   `total_tiles` tiles of `32 u32` (`128 B`):
//!   - Words `[0..31]` Plane 2: `1`-bit `m0` (`[k_half][row_local]`).
//! - Total per `[16 x 64]` tile = `560 B` vs `576 B` raw (`-2.78%` per NVFP4 tensor, `0` byte
//!   duplication between Draft `Buffer 1` and Verify `Buffer 1 + Buffer 2`).
//!
//! Backed formally by `BitLock.NextGenNvfp4E2M1Delta4ScalesSpec` (`Core Rule 13`).
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`, `next_gen_runtime`.
//! Calls: `encoder.rs`, `decoder.rs`, `binary_format.rs`.

pub mod checkpoint;
pub mod decoder;
pub mod encoder;
pub mod streaming_ingest;

pub use checkpoint::{
    is_nvfp4_checkpoint, quantize_nvfp4_checkpoint_dir, quantize_nvfp4_safetensors_file,
    verify_nvfp4_descriptor_entry,
};
pub use streaming_ingest::quantize_nvfp4_checkpoint_streaming;
pub use decoder::{
    decode_nvfp4_e2m1_delta4_moe_3d_slab, decode_nvfp4_e2m1_delta4_tensor, DecodedNvfp4Tensor,
};
pub use encoder::{
    encode_nvfp4_e2m1_delta4_moe_3d_slab, encode_nvfp4_e2m1_delta4_tensor,
    encode_nvfp4_e2m1_delta4_tensor_with_scale_mode, EncodedNvfp4Tensor, Nvfp4ExpertRawInput,
};

use crate::next_gen_codec::binary_format::{
    FormatId, ABSENT_WORD_OFF, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32,
};

/// `Buffer 1` fixed tile stride in `u32` words (`64` Plane 1A + `32` Plane 1B + `12` Plane 1C = `432 B`).
pub const NVFP4_BUF1_TILE_STRIDE_U32: u32 = 108;

/// `Buffer 2` fixed tile stride in `u32` words (`32` Plane 2 `m0` = `128 B`).
pub const NVFP4_BUF2_TILE_STRIDE_U32: u32 = 32;

/// `Nvfp4Delta4Buffer1Header` word count (`16 x u32 = 64 B`).
pub const NVFP4_BUF1_HEADER_WORDS: usize = 16;

/// `Nvfp4Delta4Buffer2Header` word count (`6 x u32 = 24 B`).
pub const NVFP4_BUF2_HEADER_WORDS: usize = 6;

/// `Nvfp4Delta4Buffer1Header.flags` bit positions.
pub const NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS: u32 = 1 << 0;
pub const NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE: u32 = 1 << 1;
pub const NVFP4_FLAG_IS_RAGGED_SHAPE: u32 = 1 << 2;
/// Set on `3D [E, M, K]` MoE slabs (words `[16..20]` hold `Nvfp4Moe3dSubheader`).
pub const NVFP4_FLAG_IS_MOE_3D: u32 = 1 << 3;
/// Set when source checkpoint stores direct global scale (`modelopt` `weight_scale_2`)
/// rather than inverse global scale (`compressed-tensors` `weight_global_scale`).
pub const NVFP4_FLAG_GLOBAL_SCALE_IS_DIRECT: u32 = 1 << 4;

/// Word count of the optional `3D` MoE subheader appended at words `[16..20]` when `NVFP4_FLAG_IS_MOE_3D`.
pub const NVFP4_MOE_SUBHEADER_WORDS: usize = 4;

/// Explicit `16 B` (`4 x u32`) subheader at `buf1[16..20]` for `3D [E, M, K]` MoE slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4Moe3dSubheader {
    pub num_experts: u32,
    pub tiles_per_expert: u32,
    pub expert_effective_global_scale_word_off: u32,
    pub expert_raw_global_scale_word_off: u32,
}

impl Nvfp4Moe3dSubheader {
    pub fn to_words(&self) -> [u32; NVFP4_MOE_SUBHEADER_WORDS] {
        [
            self.num_experts,
            self.tiles_per_expert,
            self.expert_effective_global_scale_word_off,
            self.expert_raw_global_scale_word_off,
        ]
    }

    pub fn from_buf1_words(words: &[u32]) -> Result<Self, String> {
        let end = NVFP4_BUF1_HEADER_WORDS + NVFP4_MOE_SUBHEADER_WORDS;
        if words.len() < end {
            return Err(format!(
                "Nvfp4Moe3dSubheader truncated: got {} words, need {}",
                words.len(),
                end
            ));
        }
        Ok(Self {
            num_experts: words[NVFP4_BUF1_HEADER_WORDS],
            tiles_per_expert: words[NVFP4_BUF1_HEADER_WORDS + 1],
            expert_effective_global_scale_word_off: words[NVFP4_BUF1_HEADER_WORDS + 2],
            expert_raw_global_scale_word_off: words[NVFP4_BUF1_HEADER_WORDS + 3],
        })
    }
}

/// Dedicated `Buffer 1` header (`16 x u32 = 64 B`) for `FormatId::Nvfp4E2M1Delta4Scales = 9`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4Delta4Buffer1Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub m_rows: u32,
    pub k_cols: u32,
    pub num_blk64: u32,
    pub flags: u32,
    pub tiles_data_word_off: u32,
    pub wide_scale_bitmap_word_off: u32,
    pub wide_scale_table_word_off: u32,
    pub wide_scale_exception_count: u32,
    pub weight_global_scale_raw_f32_bits: u32,
    pub weight_global_scale_inv_f32_bits: u32,
    pub tile_stride_u32: u32,
    pub num_m_tiles: u32,
    pub scale_dtype_code: u32,
    pub total_buf1_words: u32,
}

impl Nvfp4Delta4Buffer1Header {
    pub fn to_words(&self) -> [u32; NVFP4_BUF1_HEADER_WORDS] {
        [
            self.magic_u32,
            self.format_id,
            self.m_rows,
            self.k_cols,
            self.num_blk64,
            self.flags,
            self.tiles_data_word_off,
            self.wide_scale_bitmap_word_off,
            self.wide_scale_table_word_off,
            self.wide_scale_exception_count,
            self.weight_global_scale_raw_f32_bits,
            self.weight_global_scale_inv_f32_bits,
            self.tile_stride_u32,
            self.num_m_tiles,
            self.scale_dtype_code,
            self.total_buf1_words,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < NVFP4_BUF1_HEADER_WORDS {
            return Err(format!(
                "Nvfp4Delta4Buffer1Header truncated: got {} words, need {}",
                words.len(),
                NVFP4_BUF1_HEADER_WORDS
            ));
        }
        if words[0] != BUFFER1_MAGIC_U32 {
            return Err(format!(
                "Nvfp4Delta4Buffer1Header invalid magic: 0x{:08X}",
                words[0]
            ));
        }
        let expected_fmt = FormatId::Nvfp4E2M1Delta4Scales.as_u32();
        if words[1] != expected_fmt {
            return Err(format!(
                "Nvfp4Delta4Buffer1Header invalid format_id: {} (expected {})",
                words[1], expected_fmt
            ));
        }
        if words[12] != NVFP4_BUF1_TILE_STRIDE_U32 {
            return Err(format!(
                "Nvfp4Delta4Buffer1Header invalid tile_stride_u32: {} (expected {})",
                words[12], NVFP4_BUF1_TILE_STRIDE_U32
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            m_rows: words[2],
            k_cols: words[3],
            num_blk64: words[4],
            flags: words[5],
            tiles_data_word_off: words[6],
            wide_scale_bitmap_word_off: words[7],
            wide_scale_table_word_off: words[8],
            wide_scale_exception_count: words[9],
            weight_global_scale_raw_f32_bits: words[10],
            weight_global_scale_inv_f32_bits: words[11],
            tile_stride_u32: words[12],
            num_m_tiles: words[13],
            scale_dtype_code: words[14],
            total_buf1_words: words[15],
        })
    }
}

/// Dedicated `Buffer 2` header (`6 x u32 = 24 B`) for `FormatId::Nvfp4E2M1Delta4Scales = 9`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4Delta4Buffer2Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub m_rows: u32,
    pub k_cols: u32,
    pub tiles_data_word_off: u32,
    pub tile_stride_u32: u32,
}

impl Nvfp4Delta4Buffer2Header {
    pub fn to_words(&self) -> [u32; NVFP4_BUF2_HEADER_WORDS] {
        [
            self.magic_u32,
            self.format_id,
            self.m_rows,
            self.k_cols,
            self.tiles_data_word_off,
            self.tile_stride_u32,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < NVFP4_BUF2_HEADER_WORDS {
            return Err(format!(
                "Nvfp4Delta4Buffer2Header truncated: got {} words, need {}",
                words.len(),
                NVFP4_BUF2_HEADER_WORDS
            ));
        }
        if words[0] != BUFFER2_MAGIC_U32 {
            return Err(format!(
                "Nvfp4Delta4Buffer2Header invalid magic: 0x{:08X}",
                words[0]
            ));
        }
        let expected_fmt = FormatId::Nvfp4E2M1Delta4Scales.as_u32();
        if words[1] != expected_fmt {
            return Err(format!(
                "Nvfp4Delta4Buffer2Header invalid format_id: {} (expected {})",
                words[1], expected_fmt
            ));
        }
        if words[5] != NVFP4_BUF2_TILE_STRIDE_U32 {
            return Err(format!(
                "Nvfp4Delta4Buffer2Header invalid tile_stride_u32: {} (expected {})",
                words[5], NVFP4_BUF2_TILE_STRIDE_U32
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            m_rows: words[2],
            k_cols: words[3],
            tiles_data_word_off: words[4],
            tile_stride_u32: words[5],
        })
    }
}

/// Pack `4` non-negative `F8_E4M3` scales into a `24`-bit Delta-4 word if all `4` have `sign == 0`
/// and `max_exp - min_exp <= 3`. Returns `None` if a wide-scale exception entry is required.
#[inline]
pub fn try_pack_delta4_scales_24(scales: [u8; 4]) -> Option<u32> {
    if (scales[0] | scales[1] | scales[2] | scales[3]) & 0x80 != 0 {
        return None;
    }
    let e0 = (scales[0] >> 3) & 0xF;
    let e1 = (scales[1] >> 3) & 0xF;
    let e2 = (scales[2] >> 3) & 0xF;
    let e3 = (scales[3] >> 3) & 0xF;
    let anchor_exp = e0.max(e1).max(e2).max(e3);
    let min_exp = e0.min(e1).min(e2).min(e3);
    if anchor_exp - min_exp > 3 {
        return None;
    }
    let c0 = (((anchor_exp - e0) << 3) | (scales[0] & 7)) as u32;
    let c1 = (((anchor_exp - e1) << 3) | (scales[1] & 7)) as u32;
    let c2 = (((anchor_exp - e2) << 3) | (scales[2] & 7)) as u32;
    let c3 = (((anchor_exp - e3) << 3) | (scales[3] & 7)) as u32;
    Some((anchor_exp as u32) | (c0 << 4) | (c1 << 9) | (c2 << 14) | (c3 << 19))
}

/// Exact inverse of `try_pack_delta4_scales_24`.
#[inline]
pub fn unpack_delta4_scales_24(word24: u32) -> [u8; 4] {
    let anchor_exp = (word24 & 0xF) as u8;
    let mut out = [0u8; 4];
    for grp in 0..4usize {
        let code = ((word24 >> (4 + grp * 5)) & 0x1F) as u8;
        let delta = code >> 3;
        let mant = code & 7;
        out[grp] = ((anchor_exp - delta) << 3) | mant;
    }
    out
}

/// Pack `4` `24`-bit row scale words into `3` `u32` words (`96` bits).
#[inline]
pub fn pack_four_rows24_to_three_u32(rows: [u32; 4]) -> [u32; 3] {
    let r0 = rows[0] & 0x00FF_FFFF;
    let r1 = rows[1] & 0x00FF_FFFF;
    let r2 = rows[2] & 0x00FF_FFFF;
    let r3 = rows[3] & 0x00FF_FFFF;
    [
        r0 | ((r1 & 0xFF) << 24),
        (r1 >> 8) | ((r2 & 0xFFFF) << 16),
        (r2 >> 16) | (r3 << 8),
    ]
}

/// Exact inverse of `pack_four_rows24_to_three_u32`.
#[inline]
pub fn unpack_three_u32_to_four_rows24(words: [u32; 3]) -> [u32; 4] {
    [
        words[0] & 0x00FF_FFFF,
        (words[0] >> 24) | ((words[1] & 0xFFFF) << 8),
        (words[1] >> 16) | ((words[2] & 0xFF) << 16),
        words[2] >> 8,
    ]
}

/// Compute offline reciprocal `weight_global_scale` (`1.0 / raw_s2`) matching `model_runner.rs:758`.
#[inline]
pub fn compute_weight_global_scale_inv_bits(raw_f32_bits: u32) -> u32 {
    let raw_f32 = f32::from_bits(raw_f32_bits);
    if raw_f32 == 0.0 || !raw_f32.is_finite() {
        raw_f32_bits
    } else {
        ((1.0f64 / (raw_f32 as f64)) as f32).to_bits()
    }
}

/// Absent sentinel re-export for header helpers.
pub const NVFP4_WORD_OFF_ABSENT: u32 = ABSENT_WORD_OFF;
