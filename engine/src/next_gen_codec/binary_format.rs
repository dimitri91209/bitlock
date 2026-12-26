// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Binary container framing, Format IDs (`0..10`), `Buffer1Header` (`64 B`),
//! `Buffer2Header` (`24 B`), dedicated `SubtractiveSevenOctaveBuffer1Header` /
//! `SubtractiveSevenOctaveBuffer2Header`, `Row-CSR`, `Tail-CSR`, and shift-safe LSB-first
//! bitstreams for the next-generation lossless dyadic integer codec (`lossless_dyadic_integer_v1`).
//!
//! All arithmetic is 100% exact integer / bit-exact (`0` hardware float math).
//! Backed formally by `BitLock.NextGenLosslessOperational` (`Core Rule 13`).
//!
//! Used by: `engine/src/next_gen_codec/*`, `engine/src/next_gen_runtime/*`, `bitlock` CLI.
//! Calls: `serde` for `"tensor_descriptors_json"` shard metadata serialization.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Magic word for `weight_buf1_u32`: ASCII `"BLK1"`.
pub const BUFFER1_MAGIC_U32: u32 = 0x424C_4B31;
/// Magic word for `weight_buf2_u32`: ASCII `"BLK2"`.
pub const BUFFER2_MAGIC_U32: u32 = 0x424C_4B32;
/// Sentinel word offset meaning "section absent".
pub const ABSENT_WORD_OFF: u32 = 0xFFFF_FFFF;

/// Required byte alignment for `.safetensors` header end and every tensor payload start.
pub const SAFETENSORS_ALIGN_BYTES: usize = 256;

/// `Buffer1Header.flags` bit positions (`ZERO_TO_ONE_SPEC.md` §1.3).
pub const BUF1_FLAG_HAS_O1_ROW_OFFSETS: u32 = 1 << 0;
pub const BUF1_FLAG_FITS_STICKY_I32: u32 = 1 << 1;
pub const BUF1_FLAG_HAS_ROW_CSR: u32 = 1 << 2;
pub const BUF1_FLAG_HAS_FUNNEL_NORMS: u32 = 1 << 3;
pub const BUF1_FLAG_IS_MOE_3D: u32 = 1 << 4;
pub const BUF1_FLAG_HAS_COLUMN_SHIFT: u32 = 1 << 5;
pub const BUF1_FLAG_USE_SWAR_4LANE: u32 = 1 << 6;
pub const BUF1_FLAG_PLANE_A_IS_8BIT: u32 = 1 << 7;
/// Coalesced `1`-byte `SINT8` `Plane-A` (`q_s8 in [-127..+127]`) + variable-width `Plane-B`
/// (`rem_bits = 7 - findMSB(|q_s8|)`) for `lm_head` / tied `embed_tokens <-> lm_head` (`#1097`).
pub const BUF1_FLAG_PLANE_A_IS_S8: u32 = 1 << 8;
/// Bit shift in `Buffer1Header.flags` for `log2(group_k_blocks)` (`0..=6` -> `G in {1,2,4,8,16,32,64}`).
/// Occupies bits `9..11` (zero collision with `BUF1_FLAG_PLANE_A_IS_S8` at bit `8`).
pub const BUF1_FLAG_GROUP_K_LOG2_SHIFT: u32 = 9;
pub const BUF1_FLAG_GROUP_K_LOG2_MASK: u32 = 0x7 << BUF1_FLAG_GROUP_K_LOG2_SHIFT;
/// `Buffer 2` carries a chunked `Tail-CSR` section (at `Buffer2Header` words `4..5`) holding
/// all shifted-tail (`delta in {8, 9, 10}`) weights so Verify runs a pure 1-pass `CoopMat`
/// (`delta in {0..7}`) while `Buffer 1` (`draft_n1`) remains 100% unchanged.
pub const BUF1_FLAG_BUF2_HAS_TAIL_CSR: u32 = 1 << 12;
/// `BitNest-1R` zero-shift direct-to-3-pass-Karatsuba split-draft encoding (`Spec 04` §§1–2):
/// `Buffer 1` holds `5b + esc6` nearest-multiple-of-`256` `draft_q6`; `Buffer 2` holds flat
/// `high_limb_lsb`, flat `low_limb_neg`, `1`-stream `findMSB` `w0[5:0]`, and `16b` `Tail-CSR`.
pub const BUF1_FLAG_BITNEST_1R: u32 = 1 << 15;
/// Enables zero-circularity `w0_b6`-tightened power-of-two boundary bit-width reduction
/// (`|w1| = 2^(k+1)` with matching sign) inside `BitNest-1R` `Buffer 2` `w0[5:0]` streams.
pub const BUF1_FLAG_W0_B6_TIGHT: u32 = 1 << 16;
/// Optional `Z x 2Z` index-`2` sublattice Draft tier (`4.90 bpw` Draft, `11.92 GB` full-36L).
pub const BUF1_FLAG_Z_CROSS_2Z: u32 = 1 << 17;
/// Universal strict `3`-pass Same-Sign Subtractive `R = 128` (`7`-octave + `ctz`) `BF16` format
/// (`FormatId::Bf16SubtractiveSevenOctave = 10`, zero `Tail16`, zero finite scalar `Row-CSR`).
pub const BUF1_FLAG_SUBTRACTIVE_SEVEN_OCTAVE: u32 = 1 << 18;
/// Tensor contains at least one non-primary (`Mode 1..3`) `[16 x 128]` super-block;
/// `SubtractiveSevenOctaveBuffer1Header.superblock_mode_dir_word_off` holds the word offset of
/// the `2`-bit packed `superblock_mode` directory (`0 B` when clear).
pub const BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS: u32 = 1 << 19;
/// `Buffer 2` contains arbitrary-depth `deep_bands` groups (`deep_band_index in [0..=38]`) at
/// `SubtractiveSevenOctaveBuffer2Header.deep_bands_dir_word_off` (directory) and
/// `SubtractiveSevenOctaveBuffer2Header.deep_bands_groups_word_off` (groups).
pub const BUF1_FLAG_HAS_DEEP_BANDS: u32 = 1 << 20;
/// `Buffer 1` contains a non-empty `nonfinite_exception_table` (`±Inf`/`NaN`, `exp == 255`) at
/// `SubtractiveSevenOctaveBuffer1Header.nonfinite_table_word_off` (`0 B` on all finite tensors).
pub const BUF1_FLAG_HAS_NONFINITE: u32 = 1 << 21;
/// Boundary tiles with `row_limit < 16` or `col_limit < 64` store strictly the valid
/// `row_limit * col_limit` elements without zero-padding storage overhead.
pub const BUF1_FLAG_RAGGED_ZERO_PAD: u32 = 1 << 22;

/// Opt-in environment gate for `SubtractiveSevenOctave` (`FormatId = 10`) encoding
/// (`BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE=1`).
#[inline]
pub fn subtractive_seven_octave_env_enabled() -> bool {
    std::env::var("BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE")
        .map(|raw_value| raw_value.trim() == "1")
        .unwrap_or(false)
}

/// Opt-in environment gate for `BitNest-1R` Mode-A encoding (`BITLOCK_NEXT_GEN_BITNEST_1R=1`).
/// Preserves the verified `e84e768` default whenever unset or not equal to `"1"`.
#[inline]
pub fn bitnest_1r_env_enabled() -> bool {
    std::env::var("BITLOCK_NEXT_GEN_BITNEST_1R")
        .map(|raw_value| raw_value.trim() == "1")
        .unwrap_or(false)
}

/// Encode power-of-2 `group_k_blocks` (`1..=64`) into `Buffer1Header.flags` bits `9..11`.
#[inline]
pub const fn encode_group_k_blocks_flag(group_k_blocks: u32) -> u32 {
    let clamped_blocks = if group_k_blocks < 1 {
        1
    } else if group_k_blocks > 64 {
        64
    } else {
        group_k_blocks
    };
    (clamped_blocks.trailing_zeros() & 0x7) << BUF1_FLAG_GROUP_K_LOG2_SHIFT
}

/// Decode `group_k_blocks` (`1..=64`, default `1` when bits `9..11` are `0`) from `Buffer1Header.flags`.
#[inline]
pub const fn decode_group_k_blocks_flag(flags: u32) -> u32 {
    let log2_blocks = (flags & BUF1_FLAG_GROUP_K_LOG2_MASK) >> BUF1_FLAG_GROUP_K_LOG2_SHIFT;
    let clamped_log2 = if log2_blocks > 6 { 6 } else { log2_blocks };
    1u32 << clamped_log2
}

/// Select the largest power-of-2 `group_k_blocks` in `{1, 2, 4, 8, 16}` such that
/// `num_blk64 >= group_k_blocks * 4` (`>= 4` K-groups preserved for CU occupancy across all models).
#[inline]
pub const fn select_optimal_group_k_blocks(num_blk64: u32) -> u32 {
    if num_blk64 >= 64 {
        16
    } else if num_blk64 >= 32 {
        8
    } else if num_blk64 >= 16 {
        4
    } else if num_blk64 >= 8 {
        2
    } else {
        1
    }
}

/// Clamp `select_optimal_group_k_blocks(num_blk64)` to a power-of-2 upper bound in `{1, 2, 4, 8, 16}`.
#[inline]
pub const fn select_capped_group_k_blocks(num_blk64: u32, max_group_k_blocks: u32) -> u32 {
    let clamped_cap = if max_group_k_blocks >= 16 {
        16
    } else if max_group_k_blocks >= 8 {
        8
    } else if max_group_k_blocks >= 4 {
        4
    } else if max_group_k_blocks >= 2 {
        2
    } else {
        1
    };
    let optimal_blocks = select_optimal_group_k_blocks(num_blk64);
    if optimal_blocks < clamped_cap {
        optimal_blocks
    } else {
        clamped_cap
    }
}

/// Default Mode-A `group_k_blocks` cap (`G = 2`, `128` cols — empirically won every `N`
/// with smallest checkpoint size while preserving `BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K` for sweeps).
pub const DEFAULT_CODEC_MAX_GROUP_K_BLOCKS: u32 = 2;

/// Resolve the Mode-A `group_k_blocks` for `num_blk64`, honoring optional
/// `BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K` (`1, 2, 4, 8, 16`; defaults to `2` when unset).
#[inline]
pub fn resolve_codec_group_k_blocks(num_blk64: u32) -> u32 {
    let env_max_group_k = std::env::var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K")
        .ok()
        .and_then(|raw_text| raw_text.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_CODEC_MAX_GROUP_K_BLOCKS);
    select_capped_group_k_blocks(num_blk64, env_max_group_k)
}

/// Tile geometry constants (`[16 x 64]` tiles, `32` half-rows of `32` columns).
pub const TILE_ROWS: usize = 16;
pub const TILE_COLS: usize = 64;
pub const HALF_ROW_COLS: usize = 32;
pub const CSR_CHUNK_COLS: usize = 65_536;

/// Canonical plain-English Format IDs (`0..11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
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
    pub fn from_u32(value: u32) -> Option<Self> {
        match value {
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

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    /// Maximum inline exponent delta `delta = row_anchor_exp - (e - column_shift_i8[k])`.
    /// Note: `12`-state `ext3` covers `0..=10` + `+0.0`; `20`-state `ext4` covers `0..=18` + `+0.0`;
    /// `Bf16SubtractiveSevenOctave` covers `0..=6` full octaves + `7..=13` via `2`-adic trailing zeros;
    /// `Fp16SubtractiveFourOctave` covers `0..=3` full octaves + `4..=13` via `2`-adic trailing zeros.
    pub fn max_inline_delta(self) -> i32 {
        match self {
            Self::Bf16ChainedPopcount12OctSplitDraft
            | Self::Bf16ChainedPopcount12OctDirect
            | Self::Bf16Swar4Lane12OctDirect => 10,
            Self::Bf16ChainedPopcount20OctDirect => 18,
            Self::Fp16ChainedPopcount10OctDirect => 9,
            Self::Fp32ChainedPopcount11OctDirect => 10,
            Self::Bf16SubtractiveSevenOctave | Self::Fp16SubtractiveFourOctave => 13,
            Self::Fp32SevenOctaveSplitDraft => 6,
            _ => 0,
        }
    }
}

/// Logical layout of the original tensor before offline lowering/fusion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLayout {
    Dense2d,
    Split2dExperts,
    Native3dExperts,
    Conv1dLowered,
    Conv2dLowered,
    Conv3dLowered,
    TiedEmbedOnly,
    TiedBothPresent,
}

/// Per-tensor metadata stored in `.safetensors` `"__metadata__"["tensor_descriptors_json"]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDescriptor {
    pub format_id: u32,
    pub orig_dtype: String,
    pub orig_shape: Vec<usize>,
    pub flags: u32,
    pub source_layout: SourceLayout,
    pub source_name_template: Option<String>,
    pub shared_column_shift_ref: Option<String>,
    pub paired_perm_group: Option<String>,
    pub tied_target_ref: Option<String>,
}

/// Top-level map serialized into `"tensor_descriptors_json"`.
pub type TensorDescriptorMap = BTreeMap<String, TensorDescriptor>;

/// `Buffer1Header`: `16 x u32 = 64 B` at words `0..15` of `weight_buf1_u32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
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

impl Buffer1Header {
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
            self.csr_rowptr_word_off,
            self.csr_entries_word_off,
            self.expert_desc_word_off,
            self.funnel_norms_word_off,
            self.csr_chunk_count,
            self.n_csr_entries,
            self.total_tiles,
            self.reserved_zero,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < Self::WORD_COUNT {
            return Err(format!(
                "Buffer1Header truncated: got {} words, need {}",
                words.len(),
                Self::WORD_COUNT
            ));
        }
        if words[0] != BUFFER1_MAGIC_U32 {
            return Err(format!(
                "Buffer1Header invalid magic: 0x{:08X} (expected 0x{:08X})",
                words[0], BUFFER1_MAGIC_U32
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
            csr_rowptr_word_off: words[8],
            csr_entries_word_off: words[9],
            expert_desc_word_off: words[10],
            funnel_norms_word_off: words[11],
            csr_chunk_count: words[12],
            n_csr_entries: words[13],
            total_tiles: words[14],
            reserved_zero: words[15],
        })
    }
}

/// `Buffer2Header`: `6 x u32 = 24 B` at words `0..5` of `weight_buf2_u32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Buffer2Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    pub tail_csr_rowptr_word_off: u32,
    pub tail_csr_entries_word_off: u32,
}

impl Buffer2Header {
    pub const WORD_COUNT: usize = 6;

    pub fn to_words(self) -> [u32; Self::WORD_COUNT] {
        [
            self.magic_u32,
            self.format_id,
            self.tile_off_word_off,
            self.tiles_data_word_off,
            self.tail_csr_rowptr_word_off,
            self.tail_csr_entries_word_off,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < Self::WORD_COUNT {
            return Err(format!(
                "Buffer2Header truncated: got {} words, need {}",
                words.len(),
                Self::WORD_COUNT
            ));
        }
        if words[0] != BUFFER2_MAGIC_U32 {
            return Err(format!(
                "Buffer2Header invalid magic: 0x{:08X} (expected 0x{:08X})",
                words[0], BUFFER2_MAGIC_U32
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            tile_off_word_off: words[2],
            tiles_data_word_off: words[3],
            tail_csr_rowptr_word_off: words[4],
            tail_csr_entries_word_off: words[5],
        })
    }
}

/// Dedicated `Buffer 1` header (`16 x u32 = 64 B`) for `FormatId::Bf16SubtractiveSevenOctave = 10`.
///
/// Words `0..=7`, `10`, and `14` stay slot-aligned with `Buffer1Header` for shared container
/// parsing (`LoadedNextGenWeight`), while words `8`, `9`, `12`, `13`, and `15` carry explicit
/// FormatId 10 metadata with zero hijacked CSR or reserved slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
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

impl SubtractiveSevenOctaveBuffer1Header {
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
            self.unused_slot8_word_off,
            self.nonfinite_table_word_off,
            self.expert_desc_word_off,
            self.funnel_norms_word_off,
            self.nonfinite_entry_count,
            self.zero_finite_csr_sentinel,
            self.total_tiles,
            self.superblock_mode_dir_word_off,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < Self::WORD_COUNT {
            return Err(format!(
                "SubtractiveSevenOctaveBuffer1Header truncated: got {} words, need {}",
                words.len(),
                Self::WORD_COUNT
            ));
        }
        if words[0] != BUFFER1_MAGIC_U32 {
            return Err(format!(
                "SubtractiveSevenOctaveBuffer1Header invalid magic: 0x{:08X} (expected 0x{:08X})",
                words[0], BUFFER1_MAGIC_U32
            ));
        }
        let expected_fmt = FormatId::Bf16SubtractiveSevenOctave.as_u32();
        if words[1] != expected_fmt {
            return Err(format!(
                "SubtractiveSevenOctaveBuffer1Header invalid format_id: {} (expected {})",
                words[1], expected_fmt
            ));
        }
        if words[13] != 0u32 {
            return Err(format!(
                "SubtractiveSevenOctaveBuffer1Header non-zero zero_finite_csr_sentinel: {}",
                words[13]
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
            unused_slot8_word_off: words[8],
            nonfinite_table_word_off: words[9],
            expert_desc_word_off: words[10],
            funnel_norms_word_off: words[11],
            nonfinite_entry_count: words[12],
            zero_finite_csr_sentinel: words[13],
            total_tiles: words[14],
            superblock_mode_dir_word_off: words[15],
        })
    }
}

/// Dedicated `Buffer 2` header (`6 x u32 = 24 B`) for `FormatId::Bf16SubtractiveSevenOctave = 10`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SubtractiveSevenOctaveBuffer2Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    pub deep_bands_dir_word_off: u32,
    pub deep_bands_groups_word_off: u32,
}

impl SubtractiveSevenOctaveBuffer2Header {
    pub const WORD_COUNT: usize = 6;

    pub fn to_words(self) -> [u32; Self::WORD_COUNT] {
        [
            self.magic_u32,
            self.format_id,
            self.tile_off_word_off,
            self.tiles_data_word_off,
            self.deep_bands_dir_word_off,
            self.deep_bands_groups_word_off,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < Self::WORD_COUNT {
            return Err(format!(
                "SubtractiveSevenOctaveBuffer2Header truncated: got {} words, need {}",
                words.len(),
                Self::WORD_COUNT
            ));
        }
        if words[0] != BUFFER2_MAGIC_U32 {
            return Err(format!(
                "SubtractiveSevenOctaveBuffer2Header invalid magic: 0x{:08X} (expected 0x{:08X})",
                words[0], BUFFER2_MAGIC_U32
            ));
        }
        let expected_fmt = FormatId::Bf16SubtractiveSevenOctave.as_u32();
        if words[1] != expected_fmt {
            return Err(format!(
                "SubtractiveSevenOctaveBuffer2Header invalid format_id: {} (expected {})",
                words[1], expected_fmt
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            tile_off_word_off: words[2],
            tiles_data_word_off: words[3],
            deep_bands_dir_word_off: words[4],
            deep_bands_groups_word_off: words[5],
        })
    }
}

/// Dedicated `Buffer 1` header (`16 x u32 = 64 B`) for `FormatId::Fp16SubtractiveFourOctave = 11`.
///
/// Words `0..=7`, `10`, and `14` stay slot-aligned with `Buffer1Header` for shared container
/// parsing (`LoadedNextGenWeight`), while words `8`, `9`, `12`, `13`, and `15` carry explicit
/// FormatId 11 metadata with zero hijacked CSR or reserved slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SubtractiveFourOctaveFp16Buffer1Header {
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

impl SubtractiveFourOctaveFp16Buffer1Header {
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
            self.unused_slot8_word_off,
            self.nonfinite_table_word_off,
            self.expert_desc_word_off,
            self.funnel_norms_word_off,
            self.nonfinite_entry_count,
            self.zero_finite_csr_sentinel,
            self.total_tiles,
            self.superblock_mode_dir_word_off,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < Self::WORD_COUNT {
            return Err(format!(
                "SubtractiveFourOctaveFp16Buffer1Header truncated: got {} words, need {}",
                words.len(),
                Self::WORD_COUNT
            ));
        }
        if words[0] != BUFFER1_MAGIC_U32 {
            return Err(format!(
                "SubtractiveFourOctaveFp16Buffer1Header invalid magic: 0x{:08X} (expected 0x{:08X})",
                words[0], BUFFER1_MAGIC_U32
            ));
        }
        let expected_fmt = FormatId::Fp16SubtractiveFourOctave.as_u32();
        if words[1] != expected_fmt {
            return Err(format!(
                "SubtractiveFourOctaveFp16Buffer1Header invalid format_id: {} (expected {})",
                words[1], expected_fmt
            ));
        }
        if words[13] != 0u32 {
            return Err(format!(
                "SubtractiveFourOctaveFp16Buffer1Header non-zero zero_finite_csr_sentinel: {}",
                words[13]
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
            unused_slot8_word_off: words[8],
            nonfinite_table_word_off: words[9],
            expert_desc_word_off: words[10],
            funnel_norms_word_off: words[11],
            nonfinite_entry_count: words[12],
            zero_finite_csr_sentinel: words[13],
            total_tiles: words[14],
            superblock_mode_dir_word_off: words[15],
        })
    }
}

/// Dedicated `Buffer 2` header (`6 x u32 = 24 B`) for `FormatId::Fp16SubtractiveFourOctave = 11`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SubtractiveFourOctaveFp16Buffer2Header {
    pub magic_u32: u32,
    pub format_id: u32,
    pub tile_off_word_off: u32,
    pub tiles_data_word_off: u32,
    pub deep_bands_dir_word_off: u32,
    pub deep_bands_groups_word_off: u32,
}

impl SubtractiveFourOctaveFp16Buffer2Header {
    pub const WORD_COUNT: usize = 6;

    pub fn to_words(self) -> [u32; Self::WORD_COUNT] {
        [
            self.magic_u32,
            self.format_id,
            self.tile_off_word_off,
            self.tiles_data_word_off,
            self.deep_bands_dir_word_off,
            self.deep_bands_groups_word_off,
        ]
    }

    pub fn from_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < Self::WORD_COUNT {
            return Err(format!(
                "SubtractiveFourOctaveFp16Buffer2Header truncated: got {} words, need {}",
                words.len(),
                Self::WORD_COUNT
            ));
        }
        if words[0] != BUFFER2_MAGIC_U32 {
            return Err(format!(
                "SubtractiveFourOctaveFp16Buffer2Header invalid magic: 0x{:08X} (expected 0x{:08X})",
                words[0], BUFFER2_MAGIC_U32
            ));
        }
        let expected_fmt = FormatId::Fp16SubtractiveFourOctave.as_u32();
        if words[1] != expected_fmt {
            return Err(format!(
                "SubtractiveFourOctaveFp16Buffer2Header invalid format_id: {} (expected {})",
                words[1], expected_fmt
            ));
        }
        Ok(Self {
            magic_u32: words[0],
            format_id: words[1],
            tile_off_word_off: words[2],
            tiles_data_word_off: words[3],
            deep_bands_dir_word_off: words[4],
            deep_bands_groups_word_off: words[5],
        })
    }
}

/// Per-expert `8 B` descriptor stored inside `weight_buf1_u32` at `expert_desc_word_off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ExpertDescriptor {
    pub tile_off_base_idx: u32,
    pub csr_rowptr_base_idx: u32,
}

/// Round `n` up to the next multiple of `256` bytes.
#[inline]
pub fn align_up_256(n: usize) -> usize {
    (n + (SAFETENSORS_ALIGN_BYTES - 1)) & !(SAFETENSORS_ALIGN_BYTES - 1)
}

/// Round `n` up to the next multiple of `m` (`m > 0`).
#[inline]
pub fn ceil_div(n: usize, m: usize) -> usize {
    (n + m - 1) / m
}

/// LSB-first `u32` bitstream writer for variable-length tile tails.
#[derive(Debug, Default, Clone)]
pub struct BitWriter {
    words: Vec<u32>,
    bit_len: usize,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bit_len(&self) -> usize {
        self.bit_len
    }

    /// Push the lowest `nbits` (`0..=32`) of `val` LSB-first.
    pub fn push_bits(&mut self, val: u32, nbits: u32) {
        if nbits == 0 {
            return;
        }
        let mask = if nbits >= 32 {
            u32::MAX
        } else {
            (1u32 << nbits) - 1
        };
        let masked = val & mask;
        let word_idx = self.bit_len / 32;
        let bit_shift = (self.bit_len % 32) as u32;
        if word_idx >= self.words.len() {
            self.words.resize(word_idx + 1, 0);
        }
        self.words[word_idx] |= masked << bit_shift;
        let rem = 32 - bit_shift;
        if nbits > rem {
            if word_idx + 1 >= self.words.len() {
                self.words.resize(word_idx + 2, 0);
            }
            self.words[word_idx + 1] |= masked >> rem;
        }
        self.bit_len += nbits as usize;
    }

    /// Consume writer and return `4 B`-aligned `u32` words.
    pub fn into_words(self) -> Vec<u32> {
        self.words
    }
}

/// Shift-UB-safe LSB-first `u32` bitstream reader matching `bitstream_cross_word_extract_exact`.
#[inline]
pub fn read_bits_u32(words: &[u32], bit_off: usize, nbits: u32) -> u32 {
    if nbits == 0 {
        return 0;
    }
    let mask = if nbits >= 32 {
        u32::MAX
    } else {
        (1u32 << nbits) - 1
    };
    let w = bit_off / 32;
    let s = (bit_off % 32) as u32;
    let lo = words[w] >> s;
    let combined = if s == 0 {
        lo
    } else {
        lo | (words[w + 1] << (32 - s))
    };
    combined & mask
}

/// Pack `4` signed `i8` shifts into one `u32` word (`0` `shaderInt8` required on GPU).
#[inline]
pub fn pack_column_shifts_i8(shifts: &[i8], k_pad: usize) -> Vec<u32> {
    let word_count = ceil_div(k_pad, 4);
    let mut out = vec![0u32; word_count];
    for (k, &sh) in shifts.iter().enumerate() {
        let byte_val = (sh as u8) as u32;
        out[k >> 2] |= byte_val << ((k & 3) * 8);
    }
    out
}

/// Unpack signed `i8` shift for column `k` from `column_shift_u32` (matches GLSL formula).
#[inline]
pub fn unpack_column_shift_i8(packed: &[u32], k: usize) -> i8 {
    let word = packed[k >> 2];
    let shift = 24 - 8 * (k & 3);
    (((word << shift) as i32) >> 24) as i8
}

/// Convert `u32` slice to little-endian raw bytes.
pub fn u32_slice_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

/// Convert `u16` slice to little-endian raw bytes.
pub fn u16_slice_to_le_bytes(vals: &[u16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Decode little-endian bytes into `u16` vector.
pub fn le_bytes_to_u16_vec(bytes: &[u8]) -> Result<Vec<u16>, String> {
    if bytes.len() % 2 != 0 {
        return Err(format!("Expected even byte length for u16 slice, got {}", bytes.len()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    Ok(out)
}

/// Decode little-endian bytes into `u32` vector.
pub fn le_bytes_to_u32_vec(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("Expected 4-byte aligned length for u32 slice, got {}", bytes.len()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Split raw IEEE-754 BF16 bits into `(sign, biased_exp, mantissa_7bit)`.
#[inline]
pub fn bf16_unpack(raw: u16) -> (u16, u16, u16) {
    ((raw >> 15) & 1, (raw >> 7) & 0xFF, raw & 0x7F)
}

/// Reconstruct raw IEEE-754 BF16 bits from `(sign, biased_exp, mantissa_7bit)`.
#[inline]
pub fn bf16_pack(sign: u16, biased_exp: u16, mantissa: u16) -> u16 {
    ((sign & 1) << 15) | ((biased_exp & 0xFF) << 7) | (mantissa & 0x7F)
}

/// Split raw IEEE-754 FP16 bits into `(sign, biased_exp_5bit, mantissa_10bit)`.
#[inline]
pub fn fp16_unpack(raw: u16) -> (u16, u16, u16) {
    ((raw >> 15) & 1, (raw >> 10) & 0x1F, raw & 0x3FF)
}

/// Reconstruct raw IEEE-754 FP16 bits from `(sign, biased_exp_5bit, mantissa_10bit)`.
#[inline]
pub fn fp16_pack(sign: u16, biased_exp: u16, mantissa10: u16) -> u16 {
    ((sign & 1) << 15) | ((biased_exp & 0x1F) << 10) | (mantissa10 & 0x3FF)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_group_k_blocks_flag_roundtrip_and_selection() {
        assert_eq!(BUF1_FLAG_PLANE_A_IS_S8 & BUF1_FLAG_GROUP_K_LOG2_MASK, 0);
        assert_eq!(decode_group_k_blocks_flag(0), 1);
        for group_blocks in [1u32, 2, 4, 8, 16, 32, 64] {
            let encoded_flag = encode_group_k_blocks_flag(group_blocks);
            assert_eq!(encoded_flag & BUF1_FLAG_PLANE_A_IS_S8, 0);
            assert_eq!(
                decode_group_k_blocks_flag(BUF1_FLAG_USE_SWAR_4LANE | encoded_flag),
                group_blocks
            );
        }
        assert_eq!(select_optimal_group_k_blocks(1), 1);
        assert_eq!(select_optimal_group_k_blocks(7), 1);
        assert_eq!(select_optimal_group_k_blocks(8), 2);
        assert_eq!(select_optimal_group_k_blocks(16), 4);
        assert_eq!(select_optimal_group_k_blocks(32), 8);
        assert_eq!(select_optimal_group_k_blocks(64), 16);
        assert_eq!(select_optimal_group_k_blocks(192), 16);
        assert_eq!(select_capped_group_k_blocks(64, 16), 16);
        assert_eq!(select_capped_group_k_blocks(64, 8), 8);
        assert_eq!(select_capped_group_k_blocks(64, 4), 4);
        assert_eq!(select_capped_group_k_blocks(64, 2), 2);
        assert_eq!(select_capped_group_k_blocks(64, 1), 1);
        assert_eq!(select_capped_group_k_blocks(64, 0), 1);
        assert_eq!(select_capped_group_k_blocks(64, 6), 4);
        assert_eq!(select_capped_group_k_blocks(16, 8), 4);
        assert_eq!(DEFAULT_CODEC_MAX_GROUP_K_BLOCKS, 2);
        assert_eq!(
            select_capped_group_k_blocks(64, DEFAULT_CODEC_MAX_GROUP_K_BLOCKS),
            2
        );
        assert_eq!(
            select_capped_group_k_blocks(7, DEFAULT_CODEC_MAX_GROUP_K_BLOCKS),
            1
        );
    }

    #[test]
    fn test_buffer2_header_24b_and_tail_csr_flag_disjoint() {
        assert_eq!(Buffer2Header::WORD_COUNT, 6);
        assert_eq!(BUF1_FLAG_BUF2_HAS_TAIL_CSR & BUF1_FLAG_PLANE_A_IS_S8, 0);
        assert_eq!(BUF1_FLAG_BUF2_HAS_TAIL_CSR & BUF1_FLAG_GROUP_K_LOG2_MASK, 0);
        let sample_header = Buffer2Header {
            magic_u32: BUFFER2_MAGIC_U32,
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft.as_u32(),
            tile_off_word_off: 6,
            tiles_data_word_off: 32,
            tail_csr_rowptr_word_off: 1024,
            tail_csr_entries_word_off: 1280,
        };
        let encoded_words = sample_header.to_words();
        assert_eq!(encoded_words.len(), 6);
        let decoded_header = Buffer2Header::from_words(&encoded_words).expect("valid Buffer2Header");
        assert_eq!(decoded_header, sample_header);
    }
}
