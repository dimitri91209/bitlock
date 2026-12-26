// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Next-generation lossless Vulkan `1.3+` binary ABI, specialization constants, push constants,
//! `SpecControlState`, and `0`-division `umulHi` reciprocal helpers
//! (`engine/src/next_gen_runtime/abi.rs`).
//!
//! Matches `NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` §2.1, §3.1–§3.3 and `ZERO_TO_ONE_SPEC.md`
//! Pieces #1, #4, #6 bit-for-bit across Rust host, `.safetensors` on disk, and GLSL shaders.
//!
//! Used by: `crate::next_gen_runtime::{splitk_planner, vulkan_context, buffer_arena, dispatch_matrix,
//!          embed_and_lm_head, speculative_burst, transformer_runner}`.
//! Calls: `crate::backends::vulkan::device_caps::VulkanExecProfile`, `bytemuck`.

use crate::backends::vulkan::device_caps::{VulkanExecProfile, VulkanTier};
use crate::backends::vulkan::pipeline_cache::VulkanSpecConstants;
use bytemuck::{Pod, Zeroable};

/// Required `.safetensors` tensor start alignment in bytes (satisfies worst-case Vulkan
/// `minStorageBufferOffsetAlignment <= 256` for zero-copy `mmap -> VkBuffer` binding).
pub const NEXTGEN_TENSOR_ALIGN_BYTES: usize = 256;

/// Magic word for `Buffer1Header`: ASCII `"BLK1"` (`0x424C4B31`).
pub const BUFFER1_MAGIC_U32: u32 = 0x424C_4B31;

/// Magic word for `Buffer2Header`: ASCII `"BLK2"` (`0x424C4B32`).
pub const BUFFER2_MAGIC_U32: u32 = 0x424C_4B32;

/// Sentinel word offset indicating an optional sub-buffer section is absent.
pub const WORD_OFFSET_ABSENT: u32 = 0xFFFF_FFFF;

/// Plain-English format IDs (`0..=10`) stored in `Buffer1Header.format_id` and
/// `MatrixPushConstants.flags[11:8]`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FormatId {
    Passthrough = 0,
    Bf16ChainedPopcount12OctSplitDraft = 1,
    Bf16ChainedPopcount12OctDirect = 2,
    Bf16ChainedPopcount20OctDirect = 3,
    Bf16Swar4Lane12OctDirect = 4,
    Fp16ChainedPopcount10OctDirect = 5,
    Fp32ChainedPopcount11OctDirect = 6,
    Int8Centered7BitSwarTile = 7,
    Fp8E4M3Modal2BitTile = 8,
    Nvfp4E2M1Delta4Scales = 9,
    Bf16SubtractiveSevenOctave = 10,
    Fp16SubtractiveFourOctave = 11,
    Fp32SevenOctaveSplitDraft = 12,
    GptqInt4SplitThreeBitCore = 13,
    Fp8E4M3SevenOctaveSplitDraft = 14,
}

impl FormatId {
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Passthrough),
            1 => Some(Self::Bf16ChainedPopcount12OctSplitDraft),
            2 => Some(Self::Bf16ChainedPopcount12OctDirect),
            3 => Some(Self::Bf16ChainedPopcount20OctDirect),
            4 => Some(Self::Bf16Swar4Lane12OctDirect),
            5 => Some(Self::Fp16ChainedPopcount10OctDirect),
            6 => Some(Self::Fp32ChainedPopcount11OctDirect),
            7 => Some(Self::Int8Centered7BitSwarTile),
            8 => Some(Self::Fp8E4M3Modal2BitTile),
            9 => Some(Self::Nvfp4E2M1Delta4Scales),
            10 => Some(Self::Bf16SubtractiveSevenOctave),
            11 => Some(Self::Fp16SubtractiveFourOctave),
            12 => Some(Self::Fp32SevenOctaveSplitDraft),
            13 => Some(Self::GptqInt4SplitThreeBitCore),
            14 => Some(Self::Fp8E4M3SevenOctaveSplitDraft),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// True if this format uses a second weight SSBO (`weight_buf2_u32` at `binding 1`).
    #[inline]
    pub const fn uses_buffer2(self) -> bool {
        matches!(
            self,
            Self::Bf16ChainedPopcount12OctSplitDraft
                | Self::Int8Centered7BitSwarTile
                | Self::Nvfp4E2M1Delta4Scales
                | Self::Bf16SubtractiveSevenOctave
                | Self::Fp16SubtractiveFourOctave
                | Self::Fp32SevenOctaveSplitDraft
                | Self::GptqInt4SplitThreeBitCore
                | Self::Fp8E4M3SevenOctaveSplitDraft
        )
    }

    /// True if this format represents lossless `BF16` weights.
    #[inline]
    pub const fn is_bf16(self) -> bool {
        matches!(
            self,
            Self::Bf16ChainedPopcount12OctSplitDraft
                | Self::Bf16ChainedPopcount12OctDirect
                | Self::Bf16ChainedPopcount20OctDirect
                | Self::Bf16Swar4Lane12OctDirect
                | Self::Bf16SubtractiveSevenOctave
        )
    }

    /// True if this format represents lossless `FP16` weights.
    #[inline]
    pub const fn is_fp16(self) -> bool {
        matches!(
            self,
            Self::Fp16ChainedPopcount10OctDirect | Self::Fp16SubtractiveFourOctave
        )
    }

    /// True if this format represents lossless `FP32` weights.
    #[inline]
    pub const fn is_fp32(self) -> bool {
        matches!(
            self,
            Self::Fp32ChainedPopcount11OctDirect | Self::Fp32SevenOctaveSplitDraft
        )
    }
}

/// Runtime activation / output dtype codes encoded in `MatrixPushConstants.flags[3:0]` and `[7:4]`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NextGenDtype {
    Bf16 = 0,
    Fp16 = 1,
    Fp32 = 2,
    Int8 = 3,
    Fp8E4M3 = 4,
}

impl NextGenDtype {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

// `Buffer1Header.flags` bit masks (`ZERO_TO_ONE_SPEC.md` §1.3).
pub const BUF1_FLAG_HAS_O1_ROW_OFFSETS: u32 = 1 << 0;
pub const BUF1_FLAG_FITS_STICKY_I32: u32 = 1 << 1;
pub const BUF1_FLAG_HAS_ROW_CSR: u32 = 1 << 2;
pub const BUF1_FLAG_HAS_FUNNEL_NORMS: u32 = 1 << 3;
pub const BUF1_FLAG_IS_MOE_3D: u32 = 1 << 4;
pub const BUF1_FLAG_HAS_COLUMN_SHIFT: u32 = 1 << 5;
pub const BUF1_FLAG_USE_SWAR_4LANE: u32 = 1 << 6;
pub const BUF1_FLAG_PLANE_A_IS_8BIT: u32 = 1 << 7;
pub const BUF1_FLAG_PLANE_A_IS_S8: u32 = 1 << 8;
/// Bit shift for `log2(group_k_blocks)` (`0..=6` -> `G in {1, 2, 4, 8, 16, 32, 64}`) in `Buffer1Header.flags` bits `9..=11`.
pub const BUF1_FLAG_GROUP_K_LOG2_SHIFT: u32 = 9;
/// Bit mask for `log2(group_k_blocks)` in `Buffer1Header.flags` (disjoint from bits `0..=8`).
pub const BUF1_FLAG_GROUP_K_LOG2_MASK: u32 = 0x7 << BUF1_FLAG_GROUP_K_LOG2_SHIFT;
/// Bit `12`: `weight_buf2_u32` carries chunked `Tail-CSR` (`Buffer2Header` words `4..=5`) for
/// `delta in {8, 9, 10}` weights (or `BitNest-1R` `16b` `Tail-CSR` for `delta in {6..=9}`).
pub const BUF1_FLAG_BUF2_HAS_TAIL_CSR: u32 = 1 << 12;
/// Bit `15`: `BitNest-1R` zero-shift direct-to-3-pass-Karatsuba format (`draft_q6` `5b+esc6` in
/// `Buffer 1`, flat `high_limb_lsb` + flat `low_limb_neg` + `1`-stream `findMSB` `W0` in `Buffer 2`).
pub const BUF1_FLAG_BITNEST_1R: u32 = 1 << 15;
/// Bit `16`: `w0_b6`-tightened `1`-stream `findMSB(abs_high - 1 + same_sign)` `W0` packing (`-0.091 bpw`).
pub const BUF1_FLAG_W0_B6_TIGHT: u32 = 1 << 16;
/// Bit `17`: Optional `Z x 2Z` index-`2` sublattice Draft tier (`4.90 bpw` Draft).
pub const BUF1_FLAG_Z_CROSS_2Z: u32 = 1 << 17;
/// Bit `18`: Strict `3`-pass Same-Sign Subtractive `R = 128` seven-octave format
/// (`FormatId::Bf16SubtractiveSevenOctave = 10`, zero `Tail16`, zero finite scalar `Row-CSR`).
pub const BUF1_FLAG_SUBTRACTIVE_SEVEN_OCTAVE: u32 = 1 << 18;
/// Bit `19`: Super-block mode directory present (`Mode 1..3` non-primary tiles; word offset in
/// `Buffer1Header.reserved_zero`; `0 B` when clear).
pub const BUF1_FLAG_HAS_NON_PRIMARY_MODES: u32 = 1 << 19;
/// Bit `20`: Arbitrary-depth deep-band `3`-pass `CoopMat` groups (`deep_band_index in [0..38]`)
/// present in `weight_buf2_u32`.
pub const BUF1_FLAG_HAS_DEEP_BANDS: u32 = 1 << 20;
/// Bit `21`: Optional `nonfinite_exception_table` (`±Inf`/`NaN`) present at
/// `Buffer1Header.csr_entries_word_off` (`0 B` on all finite tensors).
pub const BUF1_FLAG_HAS_NONFINITE: u32 = 1 << 21;
/// Bit `22`: Ragged boundary tiles (`row_limit < 16` or `col_limit < 64`) packed without zero padding.
pub const BUF1_FLAG_RAGGED_ZERO_PAD: u32 = 1 << 22;

/// Decode the offline-selected super-block `group_k_blocks` (`G in {1, 2, 4, 8, 16, 32, 64}`)
/// from `Buffer1Header.flags` bits `9..=11` (`0` -> `G = 1`).
#[inline]
pub const fn decode_buf1_group_k_blocks(flags: u32) -> u32 {
    let log2_group_k = (flags & BUF1_FLAG_GROUP_K_LOG2_MASK) >> BUF1_FLAG_GROUP_K_LOG2_SHIFT;
    let clamped_log2 = if log2_group_k > 6 { 6 } else { log2_group_k };
    1u32 << clamped_log2
}

/// `64 B` (`16 x u32`) header at the start of every `weight_buf1_u32` tensor (`binding 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Buffer1Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub flags: u32,
    pub orig_m: u32,
    pub orig_k: u32,
    pub num_experts: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    pub csr_rowptr_word_off: u32,
    pub csr_entries_word_off: u32,
    pub expert_desc_word_off: u32,
    pub funnel_norms_word_off: u32,
    pub csr_chunk_count: u32,
    pub n_csr_entries: u32,
    pub total_tiles: u32,
    pub reserved_zero: u32,
}

/// `64 B` (`16 x u32`) dedicated `Buffer 1` header for `FormatId::Bf16SubtractiveSevenOctave = 10`
/// (word-for-word match to `next_gen_codec::binary_format::SubtractiveSevenOctaveBuffer1Header`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SubtractiveSevenOctaveBuffer1Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub flags: u32,
    pub orig_m: u32,
    pub orig_k: u32,
    pub num_experts: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    pub unused_slot8_word_off: u32,
    pub nonfinite_table_word_off: u32,
    pub expert_desc_word_off: u32,
    pub funnel_norms_word_off: u32,
    pub nonfinite_entry_count: u32,
    pub zero_finite_csr_sentinel: u32,
    pub total_tiles: u32,
    pub superblock_mode_dir_word_off: u32,
}

impl Buffer1Header {
    /// View this `64 B` header as a dedicated `SubtractiveSevenOctaveBuffer1Header` when
    /// `format_id` is `10` (`Bf16SubtractiveSevenOctave`) or `11` (`Fp16SubtractiveFourOctave`).
    #[inline]
    pub fn as_subtractive_seven_octave_header(&self) -> Option<SubtractiveSevenOctaveBuffer1Header> {
        if self.is_subtractive_seven_octave() || self.is_fp16_subtractive_four_octave() {
            Some(bytemuck::cast(*self))
        } else {
            None
        }
    }

    /// Return the offline-selected super-block `group_k_blocks` (`G in {1, 2, 4, 8, 16, 32, 64}`)
    /// encoded in `self.flags` bits `9..=11`.
    #[inline]
    pub const fn group_k_blocks(&self) -> u32 {
        decode_buf1_group_k_blocks(self.flags)
    }

    /// Return `true` when `weight_buf1_u32` / `weight_buf2_u32` use the `BitNest-1R` layout.
    #[inline]
    pub const fn is_bitnest_1r(&self) -> bool {
        (self.flags & BUF1_FLAG_BITNEST_1R) != 0
    }

    /// Return `true` when `BitNest-1R` `w0_b6`-tightened `findMSB` `W0` packing is enabled.
    #[inline]
    pub const fn is_w0_b6_tight(&self) -> bool {
        (self.flags & BUF1_FLAG_W0_B6_TIGHT) != 0
    }

    /// Return `true` when this tensor uses the strict `3`-pass `SubtractiveSevenOctave` (`BF16`) layout.
    #[inline]
    pub const fn is_subtractive_seven_octave(&self) -> bool {
        self.format_id == FormatId::Bf16SubtractiveSevenOctave.as_u32()
            || ((self.flags & BUF1_FLAG_SUBTRACTIVE_SEVEN_OCTAVE) != 0
                && self.format_id != FormatId::Fp16SubtractiveFourOctave.as_u32())
    }

    /// Return `true` when this tensor uses the strict `3`-pass `Fp16SubtractiveFourOctave` (`FP16`) layout.
    #[inline]
    pub const fn is_fp16_subtractive_four_octave(&self) -> bool {
        self.format_id == FormatId::Fp16SubtractiveFourOctave.as_u32()
    }

    /// Return `true` when `superblock_mode` directory (`Mode 1..3`) is present in `weight_buf1_u32`.
    #[inline]
    pub const fn has_non_primary_modes(&self) -> bool {
        (self.flags & BUF1_FLAG_HAS_NON_PRIMARY_MODES) != 0
    }

    /// Return `true` when deep-band (`Band 2..39` / modal `deep_band_index == 0`) groups are present.
    #[inline]
    pub const fn has_deep_bands(&self) -> bool {
        (self.flags & BUF1_FLAG_HAS_DEEP_BANDS) != 0
    }

    /// Return `true` when the optional `nonfinite_exception_table` (`±Inf`/`NaN`) is present.
    #[inline]
    pub const fn has_nonfinite_exceptions(&self) -> bool {
        (self.flags & BUF1_FLAG_HAS_NONFINITE) != 0
    }

    /// Return `true` when ragged boundary tiles omit zero-padding bits.
    #[inline]
    pub const fn has_ragged_zero_pad(&self) -> bool {
        (self.flags & BUF1_FLAG_RAGGED_ZERO_PAD) != 0
    }

    /// Return the word offset of the `2`-bit packed `superblock_mode` directory inside
    /// `weight_buf1_u32` when `BUF1_FLAG_HAS_NON_PRIMARY_MODES` is set.
    #[inline]
    pub fn superblock_mode_dir_word_off(&self) -> Option<u32> {
        if self.has_non_primary_modes() {
            self.as_subtractive_seven_octave_header()
                .map(|sub_hdr| sub_hdr.superblock_mode_dir_word_off)
        } else {
            None
        }
    }

    /// Return the word offset of the optional `nonfinite_exception_table` inside `weight_buf1_u32`.
    #[inline]
    pub fn nonfinite_table_word_off(&self) -> Option<u32> {
        if self.has_nonfinite_exceptions() {
            self.as_subtractive_seven_octave_header()
                .map(|sub_hdr| sub_hdr.nonfinite_table_word_off)
                .filter(|&word_off| word_off != WORD_OFFSET_ABSENT)
        } else {
            None
        }
    }

    /// Parse and validate a `Buffer1Header` from the first `64 B` of a `weight_buf1_u32` slice.
    pub fn parse_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < core::mem::size_of::<Self>() {
            return Err(format!(
                "weight_buf1_u32 too short for Buffer1Header: {} < 64 bytes",
                bytes.len()
            ));
        }
        let header: Self = *bytemuck::from_bytes(&bytes[..core::mem::size_of::<Self>()]);
        header.validate(bytes.len() / 4)?;
        Ok(header)
    }

    /// Validate magic, format ID, dimensions, and word offsets against total `u32` word count.
    pub fn validate(&self, total_words: usize) -> Result<(), String> {
        if self.magic_u32 != BUFFER1_MAGIC_U32 {
            return Err(format!(
                "Buffer1Header bad magic: got 0x{:08X}, expected 0x{:08X}",
                self.magic_u32, BUFFER1_MAGIC_U32
            ));
        }
        let fmt = FormatId::from_u32(self.format_id)
            .ok_or_else(|| format!("Buffer1Header unknown format_id {}", self.format_id))?;
        if fmt == FormatId::Passthrough {
            return Err("Buffer1Header cannot carry format_id=0 (Passthrough)".to_string());
        }
        if fmt == FormatId::Nvfp4E2M1Delta4Scales {
            let words: [u32; 16] = bytemuck::cast(*self);
            if words[2] == 0 || words[3] == 0 || words[12] != 108 || (words[6] as usize) >= total_words {
                return Err(format!(
                    "Nvfp4Delta4Buffer1Header invalid: M={}, K={}, stride={}, tiles_off={}, total_words={}",
                    words[2], words[3], words[12], words[6], total_words
                ));
            }
            return Ok(());
        }
        if self.orig_m == 0 || self.orig_k == 0 || self.num_experts == 0 {
            return Err(format!(
                "Buffer1Header zero dimension: M={}, K={}, E={}",
                self.orig_m, self.orig_k, self.num_experts
            ));
        }
        let num_m_tiles = self.orig_m.div_ceil(16);
        let num_blk64 = self.orig_k.div_ceil(64);
        let expected_tiles = self
            .num_experts
            .checked_mul(num_m_tiles)
            .and_then(|v| v.checked_mul(num_blk64))
            .ok_or_else(|| "Buffer1Header total_tiles overflow".to_string())?;
        if self.total_tiles != expected_tiles {
            return Err(format!(
                "Buffer1Header total_tiles mismatch: header={}, expected={}",
                self.total_tiles, expected_tiles
            ));
        }
        let tw = total_words as u64;
        if self.tile_off_word_off != WORD_OFFSET_ABSENT
            && (self.tile_off_word_off as u64) + (self.total_tiles as u64) + 1 > tw
        {
            return Err("Buffer1Header tile_off_u32 table exceeds buffer bounds".to_string());
        }
        if (self.tiles_data_word_off as u64) >= tw {
            return Err("Buffer1Header tiles_data_word_off exceeds buffer bounds".to_string());
        }
        if let Some(sub_hdr) = self.as_subtractive_seven_octave_header() {
            if sub_hdr.zero_finite_csr_sentinel != 0 {
                return Err(
                    "Buffer1Header SubtractiveSevenOctave must have zero_finite_csr_sentinel == 0 (zero finite Row-CSR)"
                        .to_string(),
                );
            }
            if self.has_non_primary_modes() && (sub_hdr.superblock_mode_dir_word_off as u64) >= tw {
                return Err(
                    "Buffer1Header superblock_mode directory offset exceeds buffer bounds"
                        .to_string(),
                );
            }
            if self.has_nonfinite_exceptions() {
                if sub_hdr.nonfinite_table_word_off == WORD_OFFSET_ABSENT
                    || (sub_hdr.nonfinite_table_word_off as u64) >= tw
                {
                    return Err(
                        "Buffer1Header nonfinite_exception_table offset invalid or out of bounds"
                            .to_string(),
                    );
                }
            }
        } else if self.n_csr_entries > 0 {
            if self.csr_rowptr_word_off == WORD_OFFSET_ABSENT
                || self.csr_entries_word_off == WORD_OFFSET_ABSENT
            {
                return Err(
                    "Buffer1Header n_csr_entries > 0 but CSR offsets are absent".to_string()
                );
            }
            if (self.csr_rowptr_word_off as u64) >= tw || (self.csr_entries_word_off as u64) >= tw {
                return Err("Buffer1Header CSR offsets exceed buffer bounds".to_string());
            }
        }
        if self.num_experts > 1 && self.expert_desc_word_off == WORD_OFFSET_ABSENT {
            return Err("Buffer1Header E > 1 requires expert_desc_word_off".to_string());
        }
        if (self.flags & BUF1_FLAG_HAS_FUNNEL_NORMS) != 0
            && self.funnel_norms_word_off == WORD_OFFSET_ABSENT
        {
            return Err(
                "Buffer1Header HAS_FUNNEL_NORMS set but funnel_norms_word_off is absent"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// `24 B` (`6 x u32`) header at the start of every `weight_buf2_u32` tensor (`binding 1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Buffer2Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    /// Word offset of chunked `Tail-CSR` `rowptr` table (`(M * csr_chunk_count + 1)` `u32`s)
    /// for `delta in {8, 9, 10}` weights (`WORD_OFFSET_ABSENT` when absent).
    pub tail_csr_rowptr_word_off: u32,
    /// Word offset of chunked `Tail-CSR` packed `(raw_bf16_u16 << 16) | local_col_in_chunk`
    /// entries (`WORD_OFFSET_ABSENT` when absent).
    pub tail_csr_entries_word_off: u32,
}

/// `24 B` (`6 x u32`) dedicated `Buffer 2` header for `FormatId::Bf16SubtractiveSevenOctave = 10`
/// (word-for-word match to `next_gen_codec::binary_format::SubtractiveSevenOctaveBuffer2Header`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SubtractiveSevenOctaveBuffer2Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    pub deep_bands_dir_word_off: u32,
    pub deep_bands_groups_word_off: u32,
}

impl Buffer2Header {
    /// View this `24 B` header as a dedicated `SubtractiveSevenOctaveBuffer2Header`.
    #[inline]
    pub fn as_subtractive_seven_octave_header(&self) -> SubtractiveSevenOctaveBuffer2Header {
        bytemuck::cast(*self)
    }

    /// Return `true` when both `Tail-CSR` word offsets are present (`!= WORD_OFFSET_ABSENT`).
    #[inline]
    pub const fn has_tail_csr(&self) -> bool {
        self.tail_csr_rowptr_word_off != WORD_OFFSET_ABSENT
            && self.tail_csr_entries_word_off != WORD_OFFSET_ABSENT
    }

    /// Return `true` when `SubtractiveSevenOctave` deep-band directory and group buffers are present.
    #[inline]
    pub fn has_deep_bands(&self) -> bool {
        let sub_hdr = self.as_subtractive_seven_octave_header();
        sub_hdr.deep_bands_dir_word_off != WORD_OFFSET_ABSENT
            && sub_hdr.deep_bands_groups_word_off != WORD_OFFSET_ABSENT
    }

    /// Word offset of the `SubtractiveSevenOctave` deep-band per-row-tile directory
    /// (`[first_group_word_off, total_groups]` per `(expert, row_tile)`).
    #[inline]
    pub fn deep_bands_dir_word_off(&self) -> u32 {
        self.as_subtractive_seven_octave_header().deep_bands_dir_word_off
    }

    /// Word offset of the `SubtractiveSevenOctave` deep-band group payload stream.
    #[inline]
    pub fn deep_bands_groups_word_off(&self) -> u32 {
        self.as_subtractive_seven_octave_header().deep_bands_groups_word_off
    }

    /// Parse and validate a `Buffer2Header` from the first `24 B` of a `weight_buf2_u32` slice.
    pub fn parse_bytes(bytes: &[u8]) -> Result<Self, String> {
        let header_bytes = core::mem::size_of::<Self>();
        if bytes.len() < header_bytes {
            return Err(format!(
                "weight_buf2_u32 too short for Buffer2Header: {} < {} bytes",
                bytes.len(),
                header_bytes
            ));
        }
        let header: Self = *bytemuck::from_bytes(&bytes[..header_bytes]);
        if header.magic_u32 != BUFFER2_MAGIC_U32 {
            return Err(format!(
                "Buffer2Header bad magic: got 0x{:08X}, expected 0x{:08X}",
                header.magic_u32, BUFFER2_MAGIC_U32
            ));
        }
        let header_words = (header_bytes / 4) as u32;
        let total_words = (bytes.len() / 4) as u32;
        if header.format_id == FormatId::Nvfp4E2M1Delta4Scales.as_u32() {
            let w2: [u32; 6] = bytemuck::cast(header);
            if w2[4] < header_words || w2[4] >= total_words || w2[5] != 32 {
                return Err("Nvfp4Delta4Buffer2Header invalid offsets or stride".to_string());
            }
            return Ok(header);
        }
        if header.format_id == FormatId::Int8Centered7BitSwarTile.as_u32() {
            // Format 7 layout: [magic, fmt=7, esc_tile_off, low3_data_off, esc_data_off, total_escape_nibbles].
            let w2: [u32; 6] = bytemuck::cast(header);
            if w2[2] < header_words
                || w2[2] >= total_words
                || w2[3] < w2[2]
                || w2[3] >= total_words
                || w2[4] < w2[3]
                || w2[4] > total_words
            {
                return Err("Int8SplitDraftBuffer2Header invalid offsets".to_string());
            }
            return Ok(header);
        }
        if header.tile_off_word_off < header_words
            || header.tile_off_word_off >= total_words
            || header.tiles_data_word_off >= total_words
        {
            return Err("Buffer2Header offsets exceed buffer bounds".to_string());
        }
        let has_rowptr = header.tail_csr_rowptr_word_off != WORD_OFFSET_ABSENT;
        let has_entries = header.tail_csr_entries_word_off != WORD_OFFSET_ABSENT;
        if has_rowptr != has_entries {
            return Err("Buffer2Header partial Tail-CSR offsets".to_string());
        }
        if has_rowptr
            && (header.tail_csr_rowptr_word_off >= total_words
                || header.tail_csr_entries_word_off >= total_words)
        {
            return Err("Buffer2Header Tail-CSR offsets exceed buffer bounds".to_string());
        }
        Ok(header)
    }
}

// `MatrixPushConstants.flags` bit shifts & masks (`ZERO_TO_ONE_SPEC.md` §6.3).
pub const PC_FLAG_OUT_DTYPE_SHIFT: u32 = 0;
pub const PC_FLAG_ACT_DTYPE_SHIFT: u32 = 4;
pub const PC_FLAG_FORMAT_ID_SHIFT: u32 = 8;
pub const PC_FLAG_IS_MODE_A_DRAFT: u32 = 1 << 12;
pub const PC_FLAG_HAS_COL_SHIFT: u32 = 1 << 13;
pub const PC_FLAG_HAS_BIAS: u32 = 1 << 14;
pub const PC_FLAG_HAS_ROW_SCALE: u32 = 1 << 15;
pub const PC_FLAG_ROW_FITS_STICKY_I32: u32 = 1 << 16;
pub const PC_FLAG_IS_SPLIT_K_PASS1: u32 = 1 << 17;
pub const PC_FLAG_IS_MOE_3D: u32 = 1 << 18;
pub const PC_FLAG_IS_FUNNEL_PASS3: u32 = 1 << 19;
pub const PC_FLAG_HAS_O1_ROW_OFFSETS: u32 = 1 << 20;
pub const PC_FLAG_USE_SWAR_4LANE: u32 = 1 << 21;
pub const PC_FLAG_PLANE_A_IS_8BIT: u32 = 1 << 23;
pub const PC_FLAG_EMIT_ACT_SUBBLOCK_NORMS: u32 = 1 << 24;
pub const PC_FLAG_STAGE_A_KARATSUBA: u32 = 1 << 25;
pub const PC_FLAG_PLANE_A_IS_S8: u32 = 1 << 26;
pub const PC_FLAG_HAS_BUF2_TAIL_CSR: u32 = 1 << 27;
/// Bit `27` (when `format_id == 10`): ragged boundary tiles omit zero-padding bits.
pub const PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD: u32 = 1 << 27;
/// Bit `28`: `BitNest-1R` zero-shift direct-to-Karatsuba weight layout (`BUF1_FLAG_BITNEST_1R`).
pub const PC_FLAG_BITNEST_1R: u32 = 1 << 28;
/// Bit `28` (when `format_id == 10`): self-reset `subtractive_nonfinite_indirect_buf` slot `[0, 1, 1, 0]`
/// on the final completing persistent workgroup of `epilogue_subtractive_nonfinite_ieee754`.
pub const PC_FLAG_RESET_NONFINITE_INDIRECT: u32 = 1 << 28;
/// Bits `23..=20` (when `format_id == 10` and `PC_FLAG_RESET_NONFINITE_INDIRECT` is set):
/// number of concurrent consumers (`1..=15`; `0` aliases `1`) sharing the indirect slot.
pub const PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT: u32 = 20;
pub const PC_FLAG_NONFINITE_RESET_CONSUMERS_MASK: u32 =
    0xF << PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT;
/// Persistent workgroup count dispatched for `epilogue_subtractive_nonfinite_ieee754`.
pub const SUBTRACTIVE_NONFINITE_INDIRECT_WGS: u32 = 64;
/// Number of `256 B`-aligned concurrent Stage-A `VkDispatchIndirectCommand` slots allocated once
/// inside `MatrixDispatchScratch` (`0` per-dispatch buffer clears).
pub const SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS: usize = 8;
/// Base word index (`+256 B`) in each Stage-A `act_meta_buf` slot for per-group activation metadata.
pub const SUBTRACTIVE_ACT_META_BASE_U32: u32 = 64;
/// Per-group word stride (`128 B`, cache-line aligned: `[+0..+19]` base summary + `[+20..+31]`
/// per-half-block `(A_{2p}, A_{2p+1}, tok_mask16)` deep gating masks) in each Stage-A `act_meta_buf` slot.
pub const SUBTRACTIVE_ACT_META_GROUP_STRIDE_U32: u32 = 32;
/// Maximum active activation exponent pairs tracked by Format `10` (`Bf16SubtractiveSevenOctave`).
pub const SUBTRACTIVE_MAX_ACT_PAIRS: usize = 33;
/// Minimum byte size (`256 KiB`) per Stage-A `act_meta_buf` slot.
pub const SUBTRACTIVE_STAGE_A_META_SLOT_MIN_BYTES: usize = 256 * 1024;
/// Bit `29`: `w0_b6`-tightened `findMSB(abs_high - 1 + same_sign)` `W0` decode (`BUF1_FLAG_W0_B6_TIGHT`).
pub const PC_FLAG_W0_B6_TIGHT: u32 = 1 << 29;
/// Bit `29` (when `format_id == 10`): super-block mode directory (`Mode 1..3`) active.
pub const PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES: u32 = 1 << 29;
/// Bits `30..=31`: `Stage A` / `Pass 1` activation column-packing layout mode
/// (`0 = standard A0+A1`, `1 = Dual-Window A0|A1 cols 0..7|8..15 for N<=8`,
/// `2 = Triple-Window A0|A1|A2 cols 0..3|4..7|8..11 for N<=4`, or Format 10
/// `ACT_LAYOUT_MODE_MOE_PER_TOKEN` storing pair-0 `A0/A1` in each `(tok, blk64)` record).
pub const PC_FLAG_ACT_LAYOUT_MODE_SHIFT: u32 = 30;
pub const PC_FLAG_ACT_LAYOUT_MODE_MASK: u32 = 0x3 << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
pub const ACT_LAYOUT_MODE_STANDARD_A0_A1: u32 = 0;
pub const ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1: u32 = 1;
pub const ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2: u32 = 2;
/// Format `10` (`Bf16SubtractiveSevenOctave`) per-token `Stage A` layout for `3D` MoE
/// (`0` cross-token exponent coupling; writes pair-0 `A0/A1` into words `[72..135]` of each
/// `196`-word `(tok, blk64)` record with `0` extra VRAM).
pub const ACT_LAYOUT_MODE_MOE_PER_TOKEN: u32 = 2;
/// Inline raw packed `FP16` activations (`2` FP16s/u32 directly in `binding = 2`, zero Stage-A dispatch).
pub const ACT_LAYOUT_MODE_RAW_FP16_DRAFT: u32 = 3;

/// Universal `112 B` (`28 x u32`, `<= 128 B`) Vulkan push-constant block shared across all
/// next-generation compute pipelines (`ZERO_TO_ONE_SPEC.md` §6.3).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct MatrixPushConstants {
    // +0..+12
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub num_blk64: u32,
    // +16..+28
    pub flags: u32,
    pub split_k_slices: u32,
    pub split_k_tiles_per_slice: u32,
    pub num_experts_or_survivors: u32,
    // +32..+44
    pub buf1_tile_off_u32: u32,
    pub buf1_tiles_data_u32: u32,
    pub buf1_csr_rowptr_u32: u32,
    pub buf1_csr_entries_u32: u32,
    // +48..+60
    pub buf2_tile_off_u32: u32,
    pub buf2_tiles_data_u32: u32,
    pub act_b1_or_rem_u32: u32,
    pub act_xt_u32: u32,
    // +64..+76
    pub out_row_stride_u32: u32,
    pub bias_word_offset: u32,
    pub scale_word_offset: u32,
    pub moe_expert_desc_u32: u32,
    // +80..+92
    pub num_m_tiles: u32,
    pub recip_num_blk64_mul: u32,
    pub recip_num_blk64_shift: u32,
    pub tensor_scale_exp_bias: u32,
    // +96..+108
    pub funnel_norms_word_off: u32,
    pub aux_word_offset: u32,
    pub token_offset: u32,
    pub reserved_pad: u32,
}

impl MatrixPushConstants {
    /// Populate static matrix geometry, header offsets, and `umulHi` reciprocal from
    /// `Buffer1Header` (and optional `Buffer2Header`).
    pub fn from_headers(
        b1: &Buffer1Header,
        b2: Option<&Buffer2Header>,
        n: u32,
        act_dtype: NextGenDtype,
        out_dtype: NextGenDtype,
    ) -> Self {
        let num_blk64 = b1.orig_k.div_ceil(64);
        let num_m_tiles = b1.orig_m.div_ceil(16);
        let (recip_mul, recip_shift) = compute_umul_hi_recip(num_blk64);
        let mut flags = (out_dtype.as_u32() << PC_FLAG_OUT_DTYPE_SHIFT)
            | (act_dtype.as_u32() << PC_FLAG_ACT_DTYPE_SHIFT)
            | ((b1.format_id & 0xF) << PC_FLAG_FORMAT_ID_SHIFT);
        if (b1.flags & BUF1_FLAG_HAS_COLUMN_SHIFT) != 0 {
            flags |= PC_FLAG_HAS_COL_SHIFT;
        }
        if (b1.flags & BUF1_FLAG_FITS_STICKY_I32) != 0 {
            flags |= PC_FLAG_ROW_FITS_STICKY_I32;
        }
        if (b1.flags & BUF1_FLAG_IS_MOE_3D) != 0 {
            flags |= PC_FLAG_IS_MOE_3D;
        }
        if (b1.flags & BUF1_FLAG_HAS_O1_ROW_OFFSETS) != 0 {
            flags |= PC_FLAG_HAS_O1_ROW_OFFSETS;
        }
        if (b1.flags & BUF1_FLAG_USE_SWAR_4LANE) != 0 {
            flags |= PC_FLAG_USE_SWAR_4LANE;
        }
        if (b1.flags & BUF1_FLAG_PLANE_A_IS_8BIT) != 0 {
            flags |= PC_FLAG_PLANE_A_IS_8BIT;
        }
        if (b1.flags & BUF1_FLAG_PLANE_A_IS_S8) != 0 {
            flags |= PC_FLAG_PLANE_A_IS_S8;
        }
        if b1.is_subtractive_seven_octave() || b1.is_fp16_subtractive_four_octave() {
            if b1.has_non_primary_modes() {
                flags |= PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES;
            }
            if b1.has_ragged_zero_pad() {
                flags |= PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD;
            }
        } else {
            if (b1.flags & BUF1_FLAG_BUF2_HAS_TAIL_CSR) != 0 {
                flags |= PC_FLAG_HAS_BUF2_TAIL_CSR;
            }
            if (b1.flags & BUF1_FLAG_BITNEST_1R) != 0 {
                flags |= PC_FLAG_BITNEST_1R;
            }
            if (b1.flags & BUF1_FLAG_W0_B6_TIGHT) != 0 {
                flags |= PC_FLAG_W0_B6_TIGHT;
            }
        }
        Self {
            m: b1.orig_m,
            n,
            k: b1.orig_k,
            num_blk64,
            flags,
            split_k_slices: 1,
            split_k_tiles_per_slice: num_blk64,
            num_experts_or_survivors: b1.num_experts,
            buf1_tile_off_u32: b1.tile_off_word_off,
            buf1_tiles_data_u32: b1.tiles_data_word_off,
            buf1_csr_rowptr_u32: b1.csr_rowptr_word_off,
            buf1_csr_entries_u32: b1.csr_entries_word_off,
            buf2_tile_off_u32: b2.map_or(WORD_OFFSET_ABSENT, |h| h.tile_off_word_off),
            buf2_tiles_data_u32: b2.map_or(WORD_OFFSET_ABSENT, |h| h.tiles_data_word_off),
            act_b1_or_rem_u32: 0,
            act_xt_u32: 0,
            out_row_stride_u32: if out_dtype == NextGenDtype::Fp32 {
                b1.orig_m
            } else {
                b1.orig_m.div_ceil(2)
            },
            bias_word_offset: WORD_OFFSET_ABSENT,
            scale_word_offset: WORD_OFFSET_ABSENT,
            moe_expert_desc_u32: b1.expert_desc_word_off,
            num_m_tiles,
            recip_num_blk64_mul: recip_mul,
            recip_num_blk64_shift: recip_shift,
            tensor_scale_exp_bias: 0,
            funnel_norms_word_off: b1.funnel_norms_word_off,
            aux_word_offset: b1.superblock_mode_dir_word_off().unwrap_or(0),
            token_offset: 0,
            reserved_pad: if b1.is_bitnest_1r() {
                b1.group_k_blocks()
            } else {
                0
            },
        }
    }

    #[inline]
    pub fn set_group_k_blocks(&mut self, group_k_blocks: u32) {
        self.reserved_pad = group_k_blocks;
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

/// Dedicated `112 B` (`28 x u32 <= 128 B`) Vulkan push-constant block for
/// `FormatId::Bf16SubtractiveSevenOctave = 10`, matching `subtractive_seven_octave_abi.glsl`
/// word-for-word while keeping shared Stage A / epilogue slots aligned with `MatrixPushConstants`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SubtractiveSevenOctavePushConstants {
    // +0..+12
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub num_blk64: u32,
    // +16..+28
    pub flags: u32,
    pub split_k_slices: u32,
    pub split_k_tiles_per_slice: u32,
    pub num_experts_or_survivors: u32,
    // +32..+44
    pub buf1_tile_off_u32: u32,
    pub buf1_tiles_data_u32: u32,
    pub deep_output_slice_base: u32,
    pub nonfinite_table_word_off: u32,
    // +48..+60
    pub buf2_tile_off_u32: u32,
    pub buf2_tiles_data_u32: u32,
    pub act_b1_or_rem_u32: u32,
    pub act_xt_u32: u32,
    // +64..+76
    pub out_row_stride_u32: u32,
    pub bias_word_offset: u32,
    pub activation_pair_index: u32,
    pub moe_expert_desc_u32: u32,
    // +80..+92
    pub num_m_tiles: u32,
    pub recip_num_blk64_mul: u32,
    pub recip_num_blk64_shift: u32,
    pub deep_bands_dir_word_off: u32,
    // +96..+108
    pub funnel_norms_word_off: u32,
    pub aux_word_offset: u32,
    pub token_offset: u32,
    pub group_k_blocks: u32,
}

impl SubtractiveSevenOctavePushConstants {
    /// Populate static matrix geometry, Format-10 header offsets, and `umulHi` reciprocal from
    /// `Buffer1Header` (and optional `Buffer2Header`).
    pub fn from_headers(
        b1: &Buffer1Header,
        b2: Option<&Buffer2Header>,
        n: u32,
        act_dtype: NextGenDtype,
        out_dtype: NextGenDtype,
    ) -> Self {
        let num_blk64 = b1.orig_k.div_ceil(64);
        let num_m_tiles = b1.orig_m.div_ceil(16);
        let (recip_mul, recip_shift) = compute_umul_hi_recip(num_blk64);
        let mut flags = (out_dtype.as_u32() << PC_FLAG_OUT_DTYPE_SHIFT)
            | (act_dtype.as_u32() << PC_FLAG_ACT_DTYPE_SHIFT)
            | ((b1.format_id & 0xF) << PC_FLAG_FORMAT_ID_SHIFT);
        if (b1.flags & BUF1_FLAG_HAS_COLUMN_SHIFT) != 0 {
            flags |= PC_FLAG_HAS_COL_SHIFT;
        }
        if (b1.flags & BUF1_FLAG_FITS_STICKY_I32) != 0 {
            flags |= PC_FLAG_ROW_FITS_STICKY_I32;
        }
        if (b1.flags & BUF1_FLAG_IS_MOE_3D) != 0 {
            flags |= PC_FLAG_IS_MOE_3D;
        }
        if b1.has_non_primary_modes() {
            flags |= PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES;
        }
        if b1.has_ragged_zero_pad() {
            flags |= PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD;
        }
        Self {
            m: b1.orig_m,
            n,
            k: b1.orig_k,
            num_blk64,
            flags,
            split_k_slices: 1,
            split_k_tiles_per_slice: num_blk64,
            num_experts_or_survivors: b1.num_experts,
            buf1_tile_off_u32: b1.tile_off_word_off,
            buf1_tiles_data_u32: b1.tiles_data_word_off,
            deep_output_slice_base: 0,
            nonfinite_table_word_off: b1.nonfinite_table_word_off().unwrap_or(WORD_OFFSET_ABSENT),
            buf2_tile_off_u32: b2.map_or(WORD_OFFSET_ABSENT, |h| h.tile_off_word_off),
            buf2_tiles_data_u32: b2.map_or(WORD_OFFSET_ABSENT, |h| h.tiles_data_word_off),
            act_b1_or_rem_u32: 0,
            act_xt_u32: 0,
            out_row_stride_u32: if out_dtype == NextGenDtype::Fp32 {
                b1.orig_m
            } else {
                b1.orig_m.div_ceil(2)
            },
            bias_word_offset: WORD_OFFSET_ABSENT,
            activation_pair_index: 0,
            moe_expert_desc_u32: b1.expert_desc_word_off,
            num_m_tiles,
            recip_num_blk64_mul: recip_mul,
            recip_num_blk64_shift: recip_shift,
            deep_bands_dir_word_off: b2.map_or(WORD_OFFSET_ABSENT, |h| h.deep_bands_dir_word_off()),
            funnel_norms_word_off: b1.funnel_norms_word_off,
            aux_word_offset: b1.superblock_mode_dir_word_off().unwrap_or(0),
            token_offset: 0,
            group_k_blocks: b1.group_k_blocks(),
        }
    }

    /// Build a dedicated `SubtractiveSevenOctavePushConstants` from a pre-populated shared
    /// `MatrixPushConstants` plus the tensor's `Buffer1Header` / optional `Buffer2Header`.
    #[inline]
    pub fn from_matrix_pc_and_headers(
        base: &MatrixPushConstants,
        b1: &Buffer1Header,
        b2: Option<&Buffer2Header>,
    ) -> Self {
        let mut pc: Self = bytemuck::cast(*base);
        pc.deep_output_slice_base = 0;
        pc.nonfinite_table_word_off = b1.nonfinite_table_word_off().unwrap_or(WORD_OFFSET_ABSENT);
        pc.activation_pair_index = 0;
        pc.deep_bands_dir_word_off = b2.map_or(WORD_OFFSET_ABSENT, |h| h.deep_bands_dir_word_off());
        pc.aux_word_offset = b1.superblock_mode_dir_word_off().unwrap_or(0);
        pc.group_k_blocks = b1.group_k_blocks();
        pc
    }

    /// Configure `SubtractiveSevenOctave` primary-pass dispatch parameters, enforcing
    /// `split_k_tiles_per_slice % group_k_blocks == 0` so every slice aligns with super-block headers.
    #[inline]
    pub fn configure_primary_pass(
        &mut self,
        total_split_k_slices: u32,
        tiles_per_slice: u32,
        group_k_blocks: u32,
        activation_pair_index: u32,
        superblock_mode_dir_word_off: u32,
    ) {
        let safe_group = group_k_blocks.max(1);
        debug_assert_eq!(
            tiles_per_slice % safe_group,
            0,
            "SubtractiveSevenOctave requires split_k_tiles_per_slice ({tiles_per_slice}) % group_k_blocks ({safe_group}) == 0"
        );
        self.split_k_slices = total_split_k_slices;
        self.split_k_tiles_per_slice = tiles_per_slice;
        self.group_k_blocks = safe_group;
        self.activation_pair_index = activation_pair_index;
        self.aux_word_offset = superblock_mode_dir_word_off;
    }

    /// Configure `SubtractiveSevenOctave` deep-bands pass (`Band 2..39` + modal `deep_band_index == 0`)
    /// parameters, writing partials to `deep_output_slice_base + gl_WorkGroupID.y` where
    /// `deep_slices = total_split_k_slices - deep_output_slice_base` is a power of two (`1, 2, 4, or 8`).
    #[inline]
    pub fn configure_deep_bands_pass(
        &mut self,
        total_split_k_slices: u32,
        deep_output_slice_base: u32,
        group_k_blocks: u32,
        activation_pair_index: u32,
        deep_bands_dir_word_off: u32,
    ) {
        let deep_slices = total_split_k_slices.saturating_sub(deep_output_slice_base);
        debug_assert!(
            deep_slices.is_power_of_two(),
            "SubtractiveSevenOctave deep_slices ({deep_slices}) must be a power of two"
        );
        self.split_k_slices = total_split_k_slices;
        self.split_k_tiles_per_slice = 0;
        self.deep_output_slice_base = deep_output_slice_base;
        self.group_k_blocks = group_k_blocks.max(1);
        self.activation_pair_index = activation_pair_index;
        self.deep_bands_dir_word_off = deep_bands_dir_word_off;
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

/// Four static `SSBO` descriptor-set layouts (`set = 0`, `<= 6` bindings each, `ZERO_TO_ONE_SPEC.md` §6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NextGenLayoutKind {
    /// Layout A (`ActivationPreSliceLayout`, `4` SSBOs).
    LayoutA,
    /// Layout B (`MatrixComputeLayout`, `6` SSBOs).
    LayoutB,
    /// Layout C (`SplitKReduceLayout`, `3` SSBOs).
    LayoutC,
    /// Layout D (`FunnelFilterAndSpecControlLayout`, `5` SSBOs).
    LayoutD,
}

impl NextGenLayoutKind {
    #[inline]
    pub const fn binding_count(self) -> u32 {
        match self {
            Self::LayoutA => 4,
            Self::LayoutB => 6,
            Self::LayoutC => 3,
            Self::LayoutD => 5,
        }
    }
}

// Next-gen `SpecId 4` (`SPEC_STORAGE_FLAGS`) bit definitions (`NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` §3.1).
pub const NEXTGEN_STORAGE_FLAG_COOP_MAT: u32 = 1 << 0;
pub const NEXTGEN_STORAGE_FLAG_INT_DOT: u32 = 1 << 1;
pub const NEXTGEN_STORAGE_FLAG_SHADER_INT64: u32 = 1 << 2;
pub const NEXTGEN_STORAGE_FLAG_16BIT_STORAGE: u32 = 1 << 3;

/// Convert a probed `VulkanExecProfile` into `VulkanSpecConstants` using the next-generation
/// `SpecId 4` bit layout (`bit0=coop_mat, bit1=int_dot, bit2=shader_int64, bit3=16bit_storage`).
pub fn nextgen_spec_constants_from_profile(profile: &VulkanExecProfile) -> VulkanSpecConstants {
    let (cm_m, cm_n, cm_k) = profile
        .coop_int8_shape
        .map(|s| (s.m, s.n, s.k))
        .unwrap_or((16, 16, 16));
    let mut storage_flags = 0u32;
    if matches!(profile.prefill_int_tier, VulkanTier::TierA) && profile.coop_int8_shape.is_some() {
        storage_flags |= NEXTGEN_STORAGE_FLAG_COOP_MAT;
    }
    if matches!(
        profile.decode_tier,
        VulkanTier::TierA | VulkanTier::TierB
    ) || matches!(
        profile.prefill_int_tier,
        VulkanTier::TierA | VulkanTier::TierB
    ) {
        storage_flags |= NEXTGEN_STORAGE_FLAG_INT_DOT;
    }
    if (profile.storage_flags & crate::backends::vulkan::VULKAN_STORAGE_FLAG_INT64) != 0 {
        storage_flags |= NEXTGEN_STORAGE_FLAG_SHADER_INT64;
    }
    if (profile.storage_flags & crate::backends::vulkan::VULKAN_STORAGE_FLAG_16BIT) != 0 {
        storage_flags |= NEXTGEN_STORAGE_FLAG_16BIT_STORAGE;
    }
    VulkanSpecConstants {
        cm_m,
        cm_n,
        cm_k,
        subgroup_size: profile.target_subgroup_size,
        storage_flags,
        local_size_x: profile.default_local_size_x,
    }
}

/// Sentinel value in `SpecControlState.low_accept_cooldown` indicating that the current `K = 3`
/// burst is a post-cooldown probe (`ZERO_TO_ONE_SPEC.md` §4.1–§4.2).
pub const SPEC_COOLDOWN_PROBE_ACTIVE: u32 = 0xFFFF_FFFF;

/// Initial Q8 Wald-Identity EMA (`218 / 256 ≈ 85.2%`):
/// from `K = 3`, `accepted = 3/3 -> 225` (clears `TinyLlama` `threshold_k7_q8 = 224` immediately
/// and stays strong on `Qwen3-8B`), while `accepted <= 2/3 -> <= 209` (drops `TinyLlama` straight
/// to cooldown and keeps `Qwen3-8B` in profitable `K = 3` at `threshold_k3_q8 = 196`).
pub const SPEC_EMA_INIT_Q8: u32 = 218;

/// Default cooldown length in direct `N = 1` steps before probing `K = 3` again.
pub const SPEC_DEFAULT_COOLDOWN_STEPS: u32 = 16;

/// Cost-ratio-derived speculative burst controller thresholds packed into
/// `MatrixPushConstants.num_blk64` for `spec_verify_and_kv_rollback.comp` (`0` = `DEFAULT`).
///
/// Backed formally by `BitLock.NextGenLosslessOperational.wave112_spec_wald_ema_exact`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecThresholdConfig {
    /// Minimum Q8 Wald-Identity EMA to remain in / enter `K = 3` (`N = 4` Verify).
    pub threshold_k3_q8: u8,
    /// Minimum Q8 Wald-Identity EMA to step up to `K = 7` (`N = 8` Verify).
    pub threshold_k7_q8: u8,
    /// Minimum Q8 Wald-Identity EMA to step up to `K = 15` (`N = 16` Verify).
    pub threshold_k15_q8: u8,
    /// Direct `N = 1` cooldown steps before issuing a `K = 3` recovery probe (`>= 1`).
    pub cooldown_base: u8,
}

impl SpecThresholdConfig {
    /// Universal default thresholds matching `pc.num_blk64 == 0` in `spec_verify_and_kv_rollback.comp`.
    pub const DEFAULT: Self = Self {
        threshold_k3_q8: 196,
        threshold_k7_q8: 230,
        threshold_k15_q8: 242,
        cooldown_base: 16,
    };

    /// Pack into a single `u32` for `MatrixPushConstants.num_blk64`.
    #[inline]
    pub const fn pack_u32(self) -> u32 {
        (self.threshold_k3_q8 as u32)
            | ((self.threshold_k7_q8 as u32) << 8)
            | ((self.threshold_k15_q8 as u32) << 16)
            | ((self.cooldown_base as u32) << 24)
    }

    /// Unpack from `MatrixPushConstants.num_blk64` (`0` returns `Self::DEFAULT`).
    #[inline]
    pub const fn unpack_u32(packed: u32) -> Self {
        if packed == 0 {
            return Self::DEFAULT;
        }
        let cooldown_raw = (packed >> 24) as u8;
        Self {
            threshold_k3_q8: (packed & 0xFF) as u8,
            threshold_k7_q8: ((packed >> 8) & 0xFF) as u8,
            threshold_k15_q8: ((packed >> 16) & 0xFF) as u8,
            cooldown_base: if cooldown_raw == 0 { 16 } else { cooldown_raw },
        }
    }

    /// Derive optimal pure-integer Q8 thresholds from a model's Draft (`buf1`) vs Full (`buf1+buf2`)
    /// byte footprint and layer count (`0` floats, `0` hardcoded model names).
    ///
    /// Models fixed per-layer backbone/launch overhead as `16 MiB/layer` equivalent bandwidth floor,
    /// computes `draft_cost_ratio_q8 = round(256 * (buf1 + overhead) / (full + overhead))`, and solves
    /// the exact strictly-increasing cubic break-even `1 + prob + prob^2 + prob^3 >= 3 * draft_ratio + verify_ratio`
    /// (`verify_ratio = 248/256`) in Q24 integer arithmetic.
    pub const fn from_model_bytes(
        buf1_total_bytes: u64,
        full_total_bytes: u64,
        num_layers: u32,
    ) -> Self {
        let layer_overhead_bytes: u128 = (num_layers as u128) * (16 * 1024 * 1024);
        let draft_cost: u128 = (buf1_total_bytes as u128) + layer_overhead_bytes;
        let direct_cost_raw: u128 = (full_total_bytes as u128) + layer_overhead_bytes;
        let direct_cost: u128 = if direct_cost_raw == 0 { 1 } else { direct_cost_raw };
        let draft_cost_ratio_raw: u128 = (draft_cost * 256 + (direct_cost >> 1)) / direct_cost;
        let draft_cost_ratio_q8: u64 = if draft_cost_ratio_raw < 128 {
            128
        } else if draft_cost_ratio_raw > 240 {
            240
        } else {
            draft_cost_ratio_raw as u64
        };

        let break_even_rhs_q24: u64 = (3 * draft_cost_ratio_q8 + 248) * 65_536;
        let mut threshold_k3_raw: u64 = 236;
        let mut candidate_prob_q8: u64 = 192;
        while candidate_prob_q8 <= 236 {
            let break_even_lhs_q24: u64 = 16_777_216
                + candidate_prob_q8 * 65_536
                + candidate_prob_q8 * candidate_prob_q8 * 256
                + candidate_prob_q8 * candidate_prob_q8 * candidate_prob_q8;
            if break_even_lhs_q24 >= break_even_rhs_q24 {
                threshold_k3_raw = candidate_prob_q8;
                break;
            }
            candidate_prob_q8 += 1;
        }
        let (threshold_k3_q8, threshold_k7_q8, threshold_k15_q8, cooldown_base) =
            if threshold_k3_raw >= 210 {
                // Launch-heavy / small models (e.g. TinyLlama, synthetics): `K = 3` is slower than
                // `direct_n1`, so set `threshold_k3_q8 == threshold_k7_q8` to use `K = 3` strictly
                // as a cheap probe and jump cleanly between `K = 0` and `K = 7 / 15`; require two
                // full `7/7` bursts (`225 -> 239 -> 246 >= 243`) before stepping up to `K = 15`.
                let threshold_k3_k7 = if threshold_k3_raw <= 224 {
                    224
                } else {
                    threshold_k3_raw
                };
                let threshold_k15 = if threshold_k3_k7 <= 224 {
                    243
                } else {
                    let candidate_k15 = threshold_k3_k7 + 10;
                    if candidate_k15 > 246 {
                        246
                    } else {
                        candidate_k15
                    }
                };
                (threshold_k3_k7, threshold_k3_k7, threshold_k15, 24u8)
            } else {
                let threshold_k3 = if threshold_k3_raw > 200 {
                    200
                } else {
                    threshold_k3_raw
                };
                (threshold_k3, 230, 242, 16u8)
            };
        Self {
            threshold_k3_q8: threshold_k3_q8 as u8,
            threshold_k7_q8: threshold_k7_q8 as u8,
            threshold_k15_q8: threshold_k15_q8 as u8,
            cooldown_base,
        }
    }
}

/// 1-line order-invariant Wald-Identity EMA update
/// (`observed_trials = min(accepted + 1, draft_k) in [1..15]`,
/// `ema' = ((16 - observed_trials) * ema + (accepted << 8) + 8) >> 4`, `0` loops, `0` div),
/// mirrored bit-for-bit in `spec_verify_and_kv_rollback.comp` and proved in `wave112_spec_wald_ema_exact`.
#[inline]
pub const fn wald_ema_burst_q8(ema_q8: u32, draft_k: u32, accepted: u32) -> u32 {
    let clamped_ema_q8 = if ema_q8 > 256 { 256 } else { ema_q8 };
    let observed_raw = if accepted < draft_k {
        accepted + 1
    } else {
        draft_k
    };
    let observed_trials = if observed_raw > 15 { 15 } else { observed_raw };
    ((16 - observed_trials) * clamped_ema_q8 + (accepted << 8) + 8) >> 4
}

/// Exact cost-optimal tail clamp preserving `launched_k in {0, 3, 7, 15}` and `launched_k <= active_draft_k`.
#[inline]
pub const fn clamp_burst_draft_k_for_remaining(active_draft_k: u32, remaining_tokens: u32) -> u32 {
    if remaining_tokens <= 1 {
        0
    } else if remaining_tokens <= 6 {
        if active_draft_k < 3 {
            active_draft_k
        } else {
            3
        }
    } else if remaining_tokens <= 12 {
        if active_draft_k < 7 {
            active_draft_k
        } else {
            7
        }
    } else if remaining_tokens <= 24 {
        if active_draft_k < 15 {
            active_draft_k
        } else {
            15
        }
    } else {
        active_draft_k
    }
}

/// `160 B` (`40 x u32`) GPU-resident control block for self-speculative burst decoding
/// (`K ∈ {0, 3, 7, 15, 31}` -> `N ∈ {1, 4, 8, 16, 32}`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SpecControlState {
    pub kv_len: u32,
    pub active_draft_k: u32,
    pub last_accepted: u32,
    pub ema_accept_q8: u32,
    pub low_accept_cooldown: u32,
    pub generated_count: u32,
    pub eos_hit: u32,
    pub draft_tokens: [u32; 32],
    pub bonus_draft_token: u32,
}

impl SpecControlState {
    /// Initialize a fresh `SpecControlState` after prefill completes with `initial_kv_len` exact
    /// KV entries and `first_committed_token` ready to decode at position `initial_kv_len`.
    pub fn new_after_prefill(
        initial_kv_len: u32,
        first_committed_token: u32,
        initial_draft_k: u32,
    ) -> Self {
        let mut draft_tokens = [0u32; 32];
        draft_tokens[0] = first_committed_token;
        Self {
            kv_len: initial_kv_len,
            active_draft_k: initial_draft_k,
            last_accepted: 0,
            ema_accept_q8: SPEC_EMA_INIT_Q8,
            low_accept_cooldown: 0,
            generated_count: 0,
            eos_hit: 0,
            draft_tokens,
            bonus_draft_token: 0,
        }
    }

    /// Pure-integer CPU reference oracle for `spec_verify_and_kv_rollback.comp` using default
    /// thresholds (`SpecThresholdConfig::DEFAULT`).
    pub fn step_verify_and_kv_rollback(
        &mut self,
        verify_argmax: &[u32],
        eos_token_id: u32,
        output_ring: &mut Vec<u32>,
    ) {
        self.step_verify_and_kv_rollback_with_cfg(
            verify_argmax,
            eos_token_id,
            SpecThresholdConfig::DEFAULT,
            output_ring,
        );
    }

    /// Pure-integer CPU reference oracle for `spec_verify_and_kv_rollback.comp` (`0` `OpUDiv`,
    /// `K ∈ {0, 3, 7, 15}` -> `N ∈ {1, 4, 8, 16}`, unbiased per-trial Bernoulli EMA + `cfg`).
    pub fn step_verify_and_kv_rollback_with_cfg(
        &mut self,
        verify_argmax: &[u32],
        eos_token_id: u32,
        cfg: SpecThresholdConfig,
        output_ring: &mut Vec<u32>,
    ) {
        if self.eos_hit != 0 {
            return;
        }
        let threshold_k3_q8 = cfg.threshold_k3_q8 as u32;
        let threshold_k7_q8 = cfg.threshold_k7_q8 as u32;
        let threshold_k15_q8 = cfg.threshold_k15_q8 as u32;
        let cooldown_base = if cfg.cooldown_base == 0 {
            SPEC_DEFAULT_COOLDOWN_STEPS
        } else {
            cfg.cooldown_base as u32
        };

        let draft_k = self.active_draft_k;
        if draft_k == 0 {
            let tok = verify_argmax[0];
            output_ring.push(tok);
            self.generated_count += 1;
            self.kv_len += 1;
            self.last_accepted = 0;
            self.draft_tokens[0] = tok;
            if tok == eos_token_id {
                self.eos_hit = 1;
                return;
            }
            if self.low_accept_cooldown > 0 && self.low_accept_cooldown != SPEC_COOLDOWN_PROBE_ACTIVE
            {
                self.low_accept_cooldown -= 1;
                if self.low_accept_cooldown == 0 {
                    self.active_draft_k = 3;
                    self.low_accept_cooldown = SPEC_COOLDOWN_PROBE_ACTIVE;
                }
            }
            return;
        }

        debug_assert!(draft_k == 3 || draft_k == 7 || draft_k == 15);
        let draft_k_usize = draft_k as usize;
        let mut accepted: u32 = draft_k;
        for idx in 0..draft_k_usize {
            if verify_argmax[idx] != self.draft_tokens[idx + 1] {
                accepted = idx as u32;
                break;
            }
        }
        let emit_count = (accepted + 1) as usize;
        for &tok in &verify_argmax[..emit_count] {
            output_ring.push(tok);
            self.generated_count += 1;
            if tok == eos_token_id {
                self.eos_hit = 1;
                break;
            }
        }
        self.kv_len += accepted + 1;
        self.last_accepted = accepted;
        self.draft_tokens[0] = verify_argmax[accepted as usize];

        if self.low_accept_cooldown == SPEC_COOLDOWN_PROBE_ACTIVE {
            if accepted >= 3 {
                self.ema_accept_q8 = threshold_k7_q8;
                self.low_accept_cooldown = 0;
                self.active_draft_k = 7;
            } else if accepted == 2 && threshold_k3_q8 <= 200 {
                self.ema_accept_q8 = (threshold_k3_q8 + 6).min(256);
                self.low_accept_cooldown = 0;
                self.active_draft_k = 3;
            } else {
                self.ema_accept_q8 = threshold_k3_q8.saturating_sub(16);
                self.active_draft_k = 0;
                self.low_accept_cooldown = cooldown_base + 8;
            }
        } else {
            self.ema_accept_q8 = wald_ema_burst_q8(self.ema_accept_q8, draft_k, accepted);
            if self.ema_accept_q8 >= threshold_k15_q8 {
                self.active_draft_k = 15;
            } else if self.ema_accept_q8 >= threshold_k7_q8 {
                self.active_draft_k = 7;
            } else if self.ema_accept_q8 >= threshold_k3_q8 {
                self.active_draft_k = 3;
            } else {
                self.active_draft_k = 0;
                self.low_accept_cooldown = cooldown_base;
            }
        }
    }
}

/// Compute branchless `0`-subtract `umulHi(n, mul) >> shift` magic constants for unsigned integer
/// division by `d` (`1 <= d <= 4096`), exact for all `0 <= n < 2^31` (`ZERO_TO_ONE_SPEC.md` §0).
///
/// For `d == 1`, returns `(0, 0)` (caller or shader fast-paths `d == 1` or uses `shift = 0` when
/// `d` is power-of-two; here `d == 1` uses `(1, 0)`? No: `umulHi(n, 0)` is `0`, whereas for `d == 1`
/// `n / 1 == n` is handled by checking `d == 1` or returning `(0xFFFF_FFFF, 0)`? Actually for `d == 1`,
/// `mul = 0, shift = 32` fails. Instead, for `d == 1`, we return `(0, 0)` and note `d >= 2` is the
/// proved domain; for `d == 1`, `num_blk64 == 1` means `q = n, r = 0` directly!).
pub fn compute_umul_hi_recip(d: u32) -> (u32, u32) {
    assert!(d >= 1, "divisor d must be >= 1");
    if d == 1 {
        return (0, 0);
    }
    // Find smallest s in [0..31] such that ceil(2^(32+s) / d) < 2^32 AND
    // error term (m * d - 2^(32+s)) * (2^31 - 1) < 2^(32+s), guaranteeing
    // floor((n * m) / 2^(32+s)) == floor(n / d) for all 0 <= n < 2^31 with 0 compare-subtract.
    let n_max: u128 = (1u128 << 31) - 1;
    let du = d as u128;
    for shift in 0u32..32u32 {
        let two_pow = 1u128 << (32 + shift);
        let mul = two_pow.div_ceil(du);
        if mul < (1u128 << 32) {
            let err = mul * du - two_pow;
            if err * n_max < two_pow {
                return (mul as u32, shift);
            }
        }
    }
    unreachable!("umulHi reciprocal always exists for 2 <= d <= 4096 and n < 2^31");
}

/// Evaluate `floor(n / d)` using `(mul, shift)` from [`compute_umul_hi_recip`] (`d >= 2`).
#[inline]
pub const fn umul_hi_div(n: u32, d: u32, mul: u32, shift: u32) -> u32 {
    if d == 1 {
        return n;
    }
    let hi = (((n as u64) * (mul as u64)) >> 32) as u32;
    hi >> shift
}

/// Pure-integer `16`-sub-block partition boundary `blk_start(g) = (g * K) >> 4` for `g in 0..=16`
/// (`ZERO_TO_ONE_SPEC.md` §5.1).
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_abi_struct_sizes_and_offsets() {
        assert_eq!(core::mem::size_of::<Buffer1Header>(), 64);
        assert_eq!(core::mem::size_of::<Buffer2Header>(), 24);
        assert_eq!(core::mem::size_of::<MatrixPushConstants>(), 112);
        assert_eq!(core::mem::size_of::<SpecControlState>(), 160);

        // Verify critical byte offsets in MatrixPushConstants (`ZERO_TO_ONE_SPEC.md` §6.3).
        let pc = MatrixPushConstants::default();
        let base = (&pc as *const MatrixPushConstants) as usize;
        assert_eq!((&pc.flags as *const u32 as usize) - base, 16);
        assert_eq!((&pc.buf1_tile_off_u32 as *const u32 as usize) - base, 32);
        assert_eq!((&pc.buf2_tile_off_u32 as *const u32 as usize) - base, 48);
        assert_eq!((&pc.out_row_stride_u32 as *const u32 as usize) - base, 64);
        assert_eq!((&pc.moe_expert_desc_u32 as *const u32 as usize) - base, 76);
        assert_eq!((&pc.num_m_tiles as *const u32 as usize) - base, 80);
        assert_eq!((&pc.funnel_norms_word_off as *const u32 as usize) - base, 96);
        assert_eq!((&pc.reserved_pad as *const u32 as usize) - base, 108);

        // Verify Buffer1Header.flags group_k_blocks bitfield (bits 9..=11) is disjoint from bits 0..=8.
        assert_eq!(BUF1_FLAG_GROUP_K_LOG2_MASK & ((1u32 << 9) - 1), 0);
        assert_eq!(decode_buf1_group_k_blocks(BUF1_FLAG_PLANE_A_IS_S8), 1);
        for log2_value in 0u32..=6u32 {
            let encoded_flags = BUF1_FLAG_PLANE_A_IS_S8 | (log2_value << BUF1_FLAG_GROUP_K_LOG2_SHIFT);
            assert_eq!(decode_buf1_group_k_blocks(encoded_flags), 1u32 << log2_value);
        }
        assert_eq!(
            decode_buf1_group_k_blocks(7u32 << BUF1_FLAG_GROUP_K_LOG2_SHIFT),
            64
        );
        // Verify Buffer1Header.flags bit 12 (`BUF1_FLAG_BUF2_HAS_TAIL_CSR`) is disjoint and forwarded.
        assert_eq!(BUF1_FLAG_BUF2_HAS_TAIL_CSR & ((1u32 << 12) - 1), 0);
        assert_eq!(BUF1_FLAG_BUF2_HAS_TAIL_CSR & BUF1_FLAG_GROUP_K_LOG2_MASK, 0);
        let tail_csr_buf1 = Buffer1Header {
            magic_u32: BUFFER1_MAGIC_U32,
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft as u32,
            flags: BUF1_FLAG_USE_SWAR_4LANE | BUF1_FLAG_BUF2_HAS_TAIL_CSR,
            orig_m: 16,
            orig_k: 64,
            num_experts: 1,
            tile_off_word_off: 16,
            tiles_data_word_off: 18,
            csr_rowptr_word_off: WORD_OFFSET_ABSENT,
            csr_entries_word_off: WORD_OFFSET_ABSENT,
            expert_desc_word_off: WORD_OFFSET_ABSENT,
            funnel_norms_word_off: WORD_OFFSET_ABSENT,
            csr_chunk_count: 1,
            n_csr_entries: 0,
            total_tiles: 1,
            reserved_zero: 0,
        };
        let forwarded_pc = MatrixPushConstants::from_headers(
            &tail_csr_buf1,
            None,
            4,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        );
        assert_ne!(forwarded_pc.flags & PC_FLAG_HAS_BUF2_TAIL_CSR, 0);

        // Verify BitNest-1R header/push-constant bits (15..=17 and 28..=31) are disjoint and forwarded.
        assert_eq!(BUF1_FLAG_BITNEST_1R & ((1u32 << 15) - 1), 0);
        assert_eq!(BUF1_FLAG_W0_B6_TIGHT & BUF1_FLAG_BITNEST_1R, 0);
        assert_eq!(BUF1_FLAG_Z_CROSS_2Z & (BUF1_FLAG_BITNEST_1R | BUF1_FLAG_W0_B6_TIGHT), 0);
        assert_eq!(PC_FLAG_BITNEST_1R & ((1u32 << 28) - 1), 0);
        assert_eq!(PC_FLAG_W0_B6_TIGHT & PC_FLAG_BITNEST_1R, 0);
        assert_eq!(
            PC_FLAG_ACT_LAYOUT_MODE_MASK & (PC_FLAG_BITNEST_1R | PC_FLAG_W0_B6_TIGHT),
            0
        );
        let bitnest_b1 = Buffer1Header {
            flags: BUF1_FLAG_BITNEST_1R
                | BUF1_FLAG_W0_B6_TIGHT
                | BUF1_FLAG_BUF2_HAS_TAIL_CSR
                | (1u32 << BUF1_FLAG_GROUP_K_LOG2_SHIFT),
            ..tail_csr_buf1
        };
        assert!(bitnest_b1.is_bitnest_1r());
        assert!(bitnest_b1.is_w0_b6_tight());
        assert_eq!(bitnest_b1.group_k_blocks(), 2);
        let bitnest_pc = MatrixPushConstants::from_headers(
            &bitnest_b1,
            None,
            8,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        );
        assert_ne!(bitnest_pc.flags & PC_FLAG_BITNEST_1R, 0);
        assert_ne!(bitnest_pc.flags & PC_FLAG_W0_B6_TIGHT, 0);
        assert_ne!(bitnest_pc.flags & PC_FLAG_HAS_BUF2_TAIL_CSR, 0);
        assert_eq!(bitnest_pc.flags & PC_FLAG_ACT_LAYOUT_MODE_MASK, 0);

        // Verify dedicated Format 10 struct sizes and byte offsets match subtractive_seven_octave_abi.glsl.
        assert_eq!(core::mem::size_of::<SubtractiveSevenOctaveBuffer1Header>(), 64);
        assert_eq!(core::mem::size_of::<SubtractiveSevenOctaveBuffer2Header>(), 24);
        assert_eq!(core::mem::size_of::<SubtractiveSevenOctavePushConstants>(), 112);
        let sub_pc = SubtractiveSevenOctavePushConstants::default();
        let sub_base = (&sub_pc as *const SubtractiveSevenOctavePushConstants) as usize;
        assert_eq!((&sub_pc.deep_output_slice_base as *const u32 as usize) - sub_base, 40);
        assert_eq!((&sub_pc.nonfinite_table_word_off as *const u32 as usize) - sub_base, 44);
        assert_eq!((&sub_pc.activation_pair_index as *const u32 as usize) - sub_base, 72);
        assert_eq!((&sub_pc.deep_bands_dir_word_off as *const u32 as usize) - sub_base, 92);
        assert_eq!((&sub_pc.aux_word_offset as *const u32 as usize) - sub_base, 100);
        assert_eq!((&sub_pc.group_k_blocks as *const u32 as usize) - sub_base, 108);
        // Verify Format 10 non-finite indirect reset flag bits are disjoint from active Format 10 flags.
        let fmt10_active_flags = PC_FLAG_HAS_COL_SHIFT
            | PC_FLAG_HAS_BIAS
            | PC_FLAG_ROW_FITS_STICKY_I32
            | PC_FLAG_IS_SPLIT_K_PASS1
            | PC_FLAG_IS_MOE_3D
            | PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD
            | PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES
            | PC_FLAG_ACT_LAYOUT_MODE_MASK;
        assert_eq!(PC_FLAG_RESET_NONFINITE_INDIRECT & fmt10_active_flags, 0);
        assert_eq!(PC_FLAG_NONFINITE_RESET_CONSUMERS_MASK & fmt10_active_flags, 0);
        assert_eq!(
            PC_FLAG_RESET_NONFINITE_INDIRECT & PC_FLAG_NONFINITE_RESET_CONSUMERS_MASK,
            0
        );
    }

    #[test]
    fn test_umul_hi_recip_exact_for_all_d_2_to_4096() {
        for d in 2u32..=4096u32 {
            let (mul, shift) = compute_umul_hi_recip(d);
            // Check boundary values around multiples of d and near 2^31 - 1.
            let max_n = (1u32 << 31) - 1;
            let probes = [
                0u32,
                1,
                d - 1,
                d,
                d + 1,
                2 * d - 1,
                2 * d,
                (max_n / d) * d - 1,
                (max_n / d) * d,
                max_n,
            ];
            for &n in &probes {
                assert_eq!(
                    umul_hi_div(n, d, mul, shift),
                    n / d,
                    "umulHi mismatch for n={n}, d={d}, mul={mul}, shift={shift}"
                );
            }
        }
    }

    #[test]
    fn test_spec_control_state_accept_rollback_and_cooldown_probe() {
        // Wald-Identity EMA from K=3 (init_ema=218): 3/3 -> 225, next 3/3 -> 231 >= 230 -> K=7,
        // 7/7 -> 242 >= 242 -> K=15, and 14/15 from 248 -> 240 (stays in K=7, no K=3 collapse!).
        assert_eq!(wald_ema_burst_q8(248, 15, 14), 240);
        assert_eq!(wald_ema_burst_q8(256, 15, 15), 256);
        assert_eq!(wald_ema_burst_q8(0, 3, 0), 0);

        let mut st = SpecControlState::new_after_prefill(12, 100, 3);
        st.draft_tokens[1] = 101;
        st.draft_tokens[2] = 102;
        st.draft_tokens[3] = 103;
        let mut out = Vec::new();
        st.step_verify_and_kv_rollback(&[101, 102, 103, 104], 2, &mut out);
        assert_eq!(out, vec![101, 102, 103, 104]);
        assert_eq!(st.kv_len, 16);
        assert_eq!(st.last_accepted, 3);
        assert_eq!(st.draft_tokens[0], 104);
        assert_eq!(st.ema_accept_q8, 225);
        assert_eq!(st.active_draft_k, 3);

        // Second 3/3 burst climbs cleanly to K=7 (225 -> 231 >= 230).
        st.draft_tokens[1] = 105;
        st.draft_tokens[2] = 106;
        st.draft_tokens[3] = 107;
        out.clear();
        st.step_verify_and_kv_rollback(&[105, 106, 107, 108], 2, &mut out);
        assert_eq!(st.ema_accept_q8, 231);
        assert_eq!(st.active_draft_k, 7);

        // 7/7 burst climbs cleanly to K=15 (231 -> 242 >= 242).
        for i in 1..=7 {
            st.draft_tokens[i] = 108 + i as u32;
        }
        out.clear();
        st.step_verify_and_kv_rollback(&[109, 110, 111, 112, 113, 114, 115, 116], 2, &mut out);
        assert_eq!(st.kv_len, 28);
        assert_eq!(st.ema_accept_q8, 242);
        assert_eq!(st.active_draft_k, 15);

        // Low-acceptance burst -> drops to K=0 with cooldown=16, then probes K=3 and recovers on a==2.
        st.ema_accept_q8 = 200;
        st.active_draft_k = 3;
        st.draft_tokens[1] = 200;
        st.draft_tokens[2] = 201;
        st.draft_tokens[3] = 202;
        out.clear();
        st.step_verify_and_kv_rollback(&[999, 998, 997, 996], 2, &mut out);
        assert_eq!(out, vec![999]);
        assert_eq!(st.ema_accept_q8, 188);
        assert_eq!(st.active_draft_k, 0);
        assert_eq!(st.low_accept_cooldown, 16);

        for step in 0..16 {
            st.step_verify_and_kv_rollback(&[300 + step], 2, &mut out);
        }
        assert_eq!(st.active_draft_k, 3);
        assert_eq!(st.low_accept_cooldown, SPEC_COOLDOWN_PROBE_ACTIVE);

        // Probe succeeds with a == 2 -> resets ema=t_k3+6=202, cooldown=0, K=3.
        st.draft_tokens[1] = 401;
        st.draft_tokens[2] = 402;
        st.draft_tokens[3] = 403;
        st.step_verify_and_kv_rollback(&[401, 402, 999, 998], 2, &mut out);
        assert_eq!(st.ema_accept_q8, 202);
        assert_eq!(st.low_accept_cooldown, 0);
        assert_eq!(st.active_draft_k, 3);

        // Verify SpecThresholdConfig pack/unpack & pure-integer physics derivation.
        assert_eq!(SpecThresholdConfig::unpack_u32(0), SpecThresholdConfig::DEFAULT);
        let qwen_cfg = SpecThresholdConfig::from_model_bytes(6_500_000_000, 11_150_000_000, 36);
        assert_eq!(SpecThresholdConfig::unpack_u32(qwen_cfg.pack_u32()), qwen_cfg);
        assert_eq!(
            qwen_cfg,
            SpecThresholdConfig {
                threshold_k3_q8: 196,
                threshold_k7_q8: 230,
                threshold_k15_q8: 242,
                cooldown_base: 16
            }
        );
        let tiny_cfg = SpecThresholdConfig::from_model_bytes(1_010_000_000, 1_549_000_000, 22);
        assert_eq!(
            tiny_cfg,
            SpecThresholdConfig {
                threshold_k3_q8: 224,
                threshold_k7_q8: 224,
                threshold_k15_q8: 243,
                cooldown_base: 24
            }
        );
        assert_eq!(clamp_burst_draft_k_for_remaining(15, 1), 0);
        assert_eq!(clamp_burst_draft_k_for_remaining(15, 5), 3);
        assert_eq!(clamp_burst_draft_k_for_remaining(15, 10), 7);
        assert_eq!(clamp_burst_draft_k_for_remaining(15, 13), 15);
    }
}
