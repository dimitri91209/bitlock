// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Quantization codec descriptor types, tier classifications, roofline models, and plane directory framing.
//!
//! Re-exports canonical data-type identifiers, C Application Binary Interface (`C-ABI`) descriptor layouts,
//! disabled data-type bitmasks, and AMD Radeon DNA 4 (`gfx1201`) hardware peak-throughput constants from
//! `crate::common`, and defines the tier enumerations (`QuantTier`, `QuantTierV3`), compression telemetry
//! accumulators (`QuantTierStats`, `QuantTierV3Stats`), roofline decision predicates, generic slice traits,
//! and multi-plane `CODEC_BITLOCK_V3` payload directory builders and parsers.
//!
//! Used by: All sibling modules in `crate::codec`, `crate::packaging`,
//! `crate::runtime`, `crate::verification`, and integration tests in `engine/tests/`.
//! Calls: `crate::common::{binary_io, disable_flags, dtypes, gpu_abi_layout, hardware_specs}`, `bytemuck`, and `serde`.

use crate::common::binary_io::{pad256, pad8};
use serde::{Deserialize, Serialize};
use std::mem::size_of;

pub use crate::common::disable_flags::DisabledDtypesMask;
pub use crate::common::dtypes::{CascadeInputFormat, DtypeCode, FloatFormat, FloatSpec};
pub use crate::common::gpu_abi_layout::{
    lookup_swizzled_tile_in_plane, lookup_v3_block_body_in_plane, pack_multi_chunk_v3,
    parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice,
    read_swizzled_plane_logical_dims, tile_scale_stride_bytes, unpack_indexed_tier_plane,
    v3_plane_slice, wrap_single_plane_v3, write_swizzled_plane_logical_dims, AccuracyMode,
    BasisFlags, EncodingVariant,
    Lsi4DyadicOutlierStrip32, Lsi4GpuExecMeta, Lsi4IntPostScale, Lsi4OutlierTileEntry,
    ResidencyHint, RuntimeIntPrecisionTier, SwizzledTilePlaneHeader, TensorRole, TensorRuntimeDesc,
    TransformKind, V3PayloadHeader, V3PlaneEntry, CANONICAL_2OF4_LUT, CODEC_BITLOCK_V3,
    DESC_FLAG_EVEN_ODD_SINGLEBUF, DESC_FLAG_HAS_BIAS, DESC_FLAG_HAS_INPUT_SCALE,
    DESC_FLAG_HAS_POST_SCALE, DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE,
    DESC_FLAG_HAS_SCALE2, DESC_FLAG_HAS_SIGN_MASK, DESC_FLAG_HAS_SIMHASH_FUNNEL,
    DESC_FLAG_HAS_WEIGHT_SCALE_INV, DESC_FLAG_HAS_W_SUM, DESC_FLAG_IS_MULTI_CHUNK_PLANES,
    DESC_FLAG_IS_PASSTHROUGH, DESC_FLAG_STRICT, DESC_FLAG_TIED_EMBED_LM_HEAD,
    DESC_FLAG_USE_24BIT_ACT_LOW, ENC_ASYM_AFFINE_INT4, ENC_BALANCED_DUAL_S4,
    ENC_BF16_CAST, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ, ENC_BLOCK_CSR_PATCH, ENC_BLOCK_SCALES,
    ENC_BLOCK_TAGS, ENC_COMPACT_DELTA_INT8, ENC_DIRECT_NVFP4, ENC_E2M1_PAIR_SPLIT, ENC_F16_CAST,
    ENC_F32_CAST, ENC_FINE_SLICE_2OF4, ENC_FP8_CAST, ENC_FP8_POS_COMPACT_5B,
    ENC_FP8_POS_COMPACT_6B, ENC_GPU_EXEC_META, ENC_H64_SLICE1_INT4, ENC_INT8_SCALED,
    ENC_LEGACY_CASCADE_V2_COMPAT, ENC_MIXED_S4_U4, ENC_MULTI_SLICE_INT4, ENC_NF4_LUT_Q16,
    ENC_PACKED_INT4, ENC_PASSTHROUGH, ENC_RAW_LINEAR, ENC_ROW_ENVELOPE, ENC_SIGN_MASK,
    ENC_SIMHASH_20B, ENC_SPARSE_2OF4, ENC_SPLIT3_BF16, ENC_STATIC_W_SUM, ENC_SWIZZLED_INT8,
    ENC_UNSIGNED_MID_RISER, LSI4_DESC_MAGIC_V3, LSI4_DYADIC_OUTLIER_STRIP_BYTES,
    LSI4_DYADIC_OUTLIER_STRIP_LANES, LSI4_EXEC_META_FLAG_HAS_BLK_DIR_A,
    LSI4_EXEC_META_FLAG_HAS_BLK_DIR_B, LSI4_EXEC_META_FLAG_HAS_CANON_COMP,
    LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS, LSI4_EXEC_META_FLAG_HAS_EMAX_EXP8,
    LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS, LSI4_EXEC_META_FLAG_HAS_MC_BUCKETS,
    LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP, LSI4_EXEC_META_FLAG_HAS_ROW_POST_SCALE,
    LSI4_EXEC_META_FLAG_HAS_SIGN_MASK, LSI4_EXEC_META_FLAG_HAS_TILE_DIR,
    LSI4_EXEC_META_FLAG_ZERO_F64_GPU_CSR, LSI4_EXEC_META_MC_ALL_SWIZZLED,
    LSI4_EXEC_META_MC_ANY_ZERO_TILE, LSI4_EXEC_META_MC_NEEDS_H64, LSI4_EXEC_META_MC_NEEDS_NAT,
    LSI4_EXEC_META_MC_NEEDS_X_H64_F32, LSI4_EXEC_META_MC_ROW_ERR_NONZERO,
    LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC, LSI4_GPU_EXEC_META_ALIGN_BYTES,
    LSI4_GPU_EXEC_META_HEADER_BYTES, LSI4_GPU_EXEC_META_MAGIC, LSI4_GPU_EXEC_META_VERSION,
    LSI4_MULTI_CHUNK_MAGIC, LSI4_POST_SCALE_FLAG_NEGATIVE, LSI4_POST_SCALE_FLAG_POW2,
    LSI4_POST_SCALE_FLAG_ZERO, PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_INDEXED_BLOCKS,
    PLANE_FLAG_NATIVE_REMAINDER, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND,
    PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_ID_GPU_EXEC_META, PLANE_TIER_BIAS, PLANE_TIER_BLOCK_TAGS,
    PLANE_TIER_G_IDX, PLANE_TIER_RESIDUAL_B, PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_SCALE,
    PLANE_TIER_SIGN_MASK, PLANE_TIER_SIMHASH, PLANE_TIER_W_SUM, PLANE_TIER_ZERO_POINT,
    TILE_SCALE_BF16_16, TILE_SCALE_BF16_PAIR_16, TILE_SCALE_EXP8_16, TILE_SCALE_F32_16,
    TILE_SCALE_F32_AFFINE_16, TILE_SCALE_NONE, TILE_SUBFMT_ASYM_AFFINE_INT4,
    TILE_SUBFMT_BF16_8OCT_11BIT, TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT,
    TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4, TILE_SUBFMT_BF16_SPLIT15_6P6, TILE_SUBFMT_BF16_SPLIT8_6P5,
    TILE_SUBFMT_BF16_TAPERED10, TILE_SUBFMT_BF16_TAPERED9, TILE_SUBFMT_BF16_TWO_PLANE_4BIT,
    TILE_SUBFMT_DENSE_INT4_WMMA, TILE_SUBFMT_DENSE_INT8,
    TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4, TILE_SUBFMT_DUAL_16B_INT8,
    TILE_SUBFMT_DUAL_S4U4_INT8, TILE_SUBFMT_DYADIC_EXPDELTA_INT8, TILE_SUBFMT_FP16_8OCT_14BIT,
    TILE_SUBFMT_FP32_8OCT_27BIT, TILE_SUBFMT_FP8_8OCT_7BIT, TILE_SUBFMT_HYBRID_12B_INT8_DENSE4,
    TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4, TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8,
    TILE_SUBFMT_NVFP4_E2M1_INT8, TILE_SUBFMT_SPARSE_FINE_INT4, TILE_SUBFMT_SPARSE_INT4_2OF4,
    TILE_SUBFMT_SPARSE_INT8_2OF4, TILE_SUBFMT_SPLIT3_24B_INT8, TILE_SUBFMT_SPLIT4_28B_INT8_INT4,
    TILE_SUBFMT_SPLIT4_32B_INT8, TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE, V3_TILE_PLANE_MAGIC,
};
pub use crate::common::hardware_specs::{
    rdna4_legacy_tier_peak_tops, rdna4_v3_tier_peak_tops, RDNA4_DRAM_BW_EFF_GBPS,
    RDNA4_INFINITY_CACHE_BYTES, RDNA4_PEAK_TFLOPS_BF16, RDNA4_PEAK_TFLOPS_FP32,
    RDNA4_PEAK_TFLOPS_FP64, RDNA4_PEAK_TOPS_DENSE_INT4, RDNA4_PEAK_TOPS_DUAL_INT4,
    RDNA4_PEAK_TOPS_FINESLICE, RDNA4_PEAK_TOPS_SPARSE_INT4, RDNA4_PEAK_TOPS_SPARSE_INT8,
};

/// Encoded output of the legacy 7-substream block-aligned octave-sliced 2-of-4 sparse 4-bit integer
/// (`BAOST-4`) chunk encoder.
///
/// Stores the 7 separated byte substreams (`pass_counts`, `e_max`, `quad_modes`, `sparse_selectors`,
/// `slice_payloads`, `escape_stream`, and optional `NVFP4` `UE4M3` micro-scales) along with exact
/// block, octave-pass, quad-mode, and escape telemetry counts.
///
/// Used by: `crate::codec::cascade_selector::{encode_float_chunk, encode_nvfp4_chunk}` and `engine/tests/exhaustive_parity.rs`.
/// Calls: None (plain data container).
#[derive(Debug, Clone)]
pub struct EncodedChunk {
    /// Seven byte substreams ordered `[pass_counts, e_max, quad_modes, sparse_selectors, slice_payloads, escapes, scales]`.
    pub substreams: [Vec<u8>; 7],
    /// Total number of 16-element blocks encoded in this chunk.
    pub num_blocks: u64,
    /// Total number of 4-octave passes emitted across all blocks.
    pub total_passes: u64,
    /// Histogram of passes per block (`0..=16`).
    pub pass_hist: [u64; 17],
    /// Counts of 4-lane quads classified into `[0-op zero, 1-op 2-of-4 sparse, 2-op dense]`.
    pub quad_mode_counts: [u64; 3],
    /// Number of non-normal (subnormal, negative-zero, infinite, or not-a-number) escape elements stored verbatim.
    pub escape_count: u64,
}

/// Seven-tier throughput-leaning ascending multi-data-type cascade classification (`CODEC_TCAS` version 0.2)
/// per 16-element block, plus exact `Passthrough` fallback (`stored_bytes <= native_bytes`).
///
/// Mathematical exactness: Tiers are ordered monotonically from highest Matrix-Core throughput (`Zero` ->
/// `Sparse2of4Int4` -> `DenseInt4` -> `Int8OrFp8` -> `CascadeBf16` -> `CascadeFp32` -> `CascadeFp64`)
/// to verbatim `Passthrough`, guaranteeing every block selects the fastest lossless representation.
///
/// Used by: `QuantTierStats`, `CascadeEncodedChunk`, `CascadeTagReader`, `QuantTierV3::to_legacy_quant_tier`,
/// `crate::packaging`, `crate::runtime`, and parity tests.
/// Calls: `rdna4_legacy_tier_peak_tops`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QuantTier {
    /// All-zero 16-element block (`0` arithmetic operations, `0` payload bytes).
    Zero = 0,
    /// Structured 2-of-4 sparse signed 4-bit integer block (`1,531.0 TOPS` on AMD RDNA 4).
    Sparse2of4Int4 = 1,
    /// Dense signed 4-bit integer or verbatim 4-bit `E2M1` block (`765.5 TOPS` on AMD RDNA 4).
    DenseInt4 = 2,
    /// Scaled 8-bit signed integer or 8-bit floating-point block (`382.8 TOPS` on AMD RDNA 4).
    Int8OrFp8 = 3,
    /// Lossless 16-bit brain-float / half-precision cast or single-window octave block (`191.4 TFLOPS`).
    CascadeBf16 = 4,
    /// Lossless 32-bit single-precision cast or single-window octave block (`48.0 TFLOPS`).
    CascadeFp32 = 5,
    /// Lossless 64-bit double-precision single-window octave block (`3.0 TFLOPS`).
    CascadeFp64 = 6,
    /// Verbatim native little-endian bytes (`stored_bytes == native_bytes`).
    Passthrough = 7,
}

impl QuantTier {
    /// Convert a 3-bit raw discriminant (`0..=7`) into a typed `QuantTier`.
    ///
    /// Used by: `CascadeTagReader::tier_at`, `parse_cascade_tags`, and `QuantTierStats::compute_effective_uniform_tier`.
    /// Calls: None (exact discriminant match).
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(QuantTier::Zero),
            1 => Some(QuantTier::Sparse2of4Int4),
            2 => Some(QuantTier::DenseInt4),
            3 => Some(QuantTier::Int8OrFp8),
            4 => Some(QuantTier::CascadeBf16),
            5 => Some(QuantTier::CascadeFp32),
            6 => Some(QuantTier::CascadeFp64),
            7 => Some(QuantTier::Passthrough),
            _ => None,
        }
    }

    /// Return the human-readable display label for inspection and benchmark reports.
    ///
    /// Used by: Diagnostics and CLI inspection summaries.
    /// Calls: None (static string lookup).
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            QuantTier::Zero => "ZERO (0-Op)",
            QuantTier::Sparse2of4Int4 => "2:4 Sparse-INT4",
            QuantTier::DenseInt4 => "Dense-INT4",
            QuantTier::Int8OrFp8 => "INT8/FP8",
            QuantTier::CascadeBf16 => "Cascade-BF16",
            QuantTier::CascadeFp32 => "Cascade-FP32",
            QuantTier::CascadeFp64 => "Cascade-FP64",
            QuantTier::Passthrough => "Passthrough",
        }
    }

    /// Return the official AMD RDNA 4 (`gfx1201`) peak throughput in tera-operations per second (`TOPS`) for this tier.
    ///
    /// Used by: Benchmark summaries and parity tests.
    /// Calls: `crate::common::hardware_specs::rdna4_legacy_tier_peak_tops`.
    #[inline]
    pub const fn rdna4_peak_tops(self) -> f64 {
        rdna4_legacy_tier_peak_tops(self as u8)
    }
}

/// Return the natural unpromoted ceiling tier (`uniform_base_tier`) corresponding to input format `fmt`.
///
/// Used by: Container quantization telemetry and parity tests.
/// Calls: `Into::into`.
#[inline]
pub fn uniform_base_tier(fmt: impl Into<CascadeInputFormat>) -> QuantTier {
    match fmt.into() {
        CascadeInputFormat::Nvfp4 => QuantTier::DenseInt4,
        CascadeInputFormat::Float(FloatFormat::F8E4M3 | FloatFormat::F8E5M2) => QuantTier::Int8OrFp8,
        CascadeInputFormat::Float(FloatFormat::BF16 | FloatFormat::F16) => QuantTier::CascadeBf16,
        CascadeInputFormat::Float(FloatFormat::F32) => QuantTier::CascadeFp32,
        CascadeInputFormat::Float(FloatFormat::F64) => QuantTier::CascadeFp64,
    }
}

/// Aggregate block, element, and byte statistics across all 8 legacy `QuantTier` levels (`0..=7`).
///
/// Used by: `CascadeEncodedChunk`, `BitLockV3Encoded`, `QuantTierV3Stats::to_legacy_stats`, and `.lsi4` / `.safetensors`
/// inspection reports in `crate::packaging`.
/// Calls: `QuantTier::from_u8`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantTierStats {
    /// Total blocks observed across all tiers.
    pub total_blocks: u64,
    /// Total logical scalar elements observed across all tiers.
    pub total_elements: u64,
    /// Original uncompressed payload byte count.
    pub native_bytes: u64,
    /// Compressed serialized payload byte count.
    pub stored_bytes: u64,
    /// Per-tier block counts indexed by `QuantTier as usize`.
    pub tier_blocks: [u64; 8],
    /// Per-tier logical element counts indexed by `QuantTier as usize`.
    pub tier_elements: [u64; 8],
    /// Per-tier stored byte counts indexed by `QuantTier as usize`.
    pub tier_bytes: [u64; 8],
    /// Highest tier observed across all recorded blocks.
    pub uniform_base_tier: QuantTier,
}

impl Default for QuantTierStats {
    /// Initialize an empty `QuantTierStats` starting at `QuantTier::Zero`.
    ///
    /// Used by: `QuantTierStats::new`, `QuantTierV3Stats::to_legacy_stats`, and streaming accumulators.
    /// Calls: None.
    fn default() -> Self {
        Self {
            total_blocks: 0,
            total_elements: 0,
            native_bytes: 0,
            stored_bytes: 0,
            tier_blocks: [0; 8],
            tier_elements: [0; 8],
            tier_bytes: [0; 8],
            uniform_base_tier: QuantTier::Zero,
        }
    }
}

impl QuantTierStats {
    /// Initialize an empty `QuantTierStats` seeded with a baseline `uniform_base_tier`.
    ///
    /// Used by: `crate::codec::cascade_selector` and `crate::packaging`.
    /// Calls: `QuantTierStats::default`.
    pub fn new(uniform_base_tier: QuantTier) -> Self {
        Self {
            uniform_base_tier,
            ..Default::default()
        }
    }

    /// Record one encoded block in `tier` covering `valid_elems` elements and `stored_block_bytes` bytes.
    ///
    /// Used by: `encode_cascade_v2_chunk` and `.lsi4` container inspectors.
    /// Calls: None (integer accumulation).
    #[inline]
    pub fn record_block(&mut self, tier: QuantTier, valid_elems: u64, stored_block_bytes: u64) {
        let idx = tier as usize;
        self.total_blocks += 1;
        self.total_elements += valid_elems;
        self.tier_blocks[idx] += 1;
        self.tier_elements[idx] += valid_elems;
        self.tier_bytes[idx] += stored_block_bytes;
        if tier > self.uniform_base_tier {
            self.uniform_base_tier = tier;
        }
    }

    /// Add all counts from `other` into `self` associatively across chunks or shards.
    ///
    /// Used by: Streaming `.lsi4` and multi-shard checkpoint packagers.
    /// Calls: None (integer accumulation).
    pub fn merge(&mut self, other: &QuantTierStats) {
        self.total_blocks += other.total_blocks;
        self.total_elements += other.total_elements;
        self.native_bytes += other.native_bytes;
        self.stored_bytes += other.stored_bytes;
        for i in 0..8 {
            self.tier_blocks[i] += other.tier_blocks[i];
            self.tier_elements[i] += other.tier_elements[i];
            self.tier_bytes[i] += other.tier_bytes[i];
        }
        if other.uniform_base_tier > self.uniform_base_tier {
            self.uniform_base_tier = other.uniform_base_tier;
        }
    }

    /// Compute the percentage (`0.0..=100.0`) of blocks assigned to `tier`.
    ///
    /// Used by: Diagnostic reports and unit tests.
    /// Calls: None.
    #[inline]
    pub fn tier_block_pct(&self, tier: QuantTier) -> f64 {
        if self.total_blocks == 0 {
            0.0
        } else {
            100.0 * (self.tier_blocks[tier as usize] as f64) / (self.total_blocks as f64)
        }
    }

    /// Compute the percentage (`0.0..=100.0`) of logical elements assigned to `tier`.
    ///
    /// Used by: `tier_pct` and diagnostic reports.
    /// Calls: None.
    #[inline]
    pub fn tier_elem_pct(&self, tier: QuantTier) -> f64 {
        if self.total_elements == 0 {
            0.0
        } else {
            100.0 * (self.tier_elements[tier as usize] as f64) / (self.total_elements as f64)
        }
    }

    /// Alias for `tier_elem_pct` returning element share percentage (`0.0..=100.0`).
    ///
    /// Used by: Integration tests and inspection reports.
    /// Calls: `QuantTierStats::tier_elem_pct`.
    #[inline]
    pub fn tier_pct(&self, tier: QuantTier) -> f64 {
        self.tier_elem_pct(tier)
    }

    /// Recompute the lowest uniform tier covering every non-empty recorded block (`QuantTier::Zero` when empty).
    ///
    /// Used by: `encode_cascade_v2_chunk`, `QuantTierV3Stats::to_legacy_stats`, and `crate::packaging`.
    /// Calls: `QuantTier::from_u8`.
    pub fn compute_effective_uniform_tier(&self) -> QuantTier {
        for idx in (0..8).rev() {
            if self.tier_blocks[idx] > 0 {
                return QuantTier::from_u8(idx as u8).unwrap_or(QuantTier::Passthrough);
            }
        }
        QuantTier::Zero
    }
}

/// Encoded chunk result produced by `encode_cascade_v2_chunk` (`CODEC_CASCADE_V2` version 0.2).
///
/// Used by: `crate::codec::cascade_selector::encode_cascade_v2_chunk`, `crate::codec::exact_funnel_planes::pack_exact_funnel_matrix`,
/// `crate::packaging`, and `engine/tests/exhaustive_parity.rs`.
/// Calls: None (plain data container).
#[derive(Debug, Clone)]
pub struct CascadeEncodedChunk {
    /// Input floating-point or `NVFP4` format encoded in `payload`.
    pub fmt: CascadeInputFormat,
    /// Logical element count for `Float(fmt)` or packed byte count for `Nvfp4`.
    pub num_elems: usize,
    /// Whether negative zero (`-0.0`) was preserved bit-for-bit (`true`) or canonicalized to `+0.0` (`false`).
    pub bitwise_strict: bool,
    /// Highest tier present in `payload`.
    pub uniform_base_tier: QuantTier,
    /// `true` when every block in `payload` shares one identical `QuantTier`.
    pub is_uniform: bool,
    /// Serialized `CODEC_CASCADE_V2` byte stream (`flags` + compact tag directory + concatenated block bodies).
    pub payload: Vec<u8>,
    /// Optional verbatim `UE4M3` micro-scale bytes for `Nvfp4` chunks.
    pub scales_payload: Vec<u8>,
    /// Per-tier block/element/byte telemetry for this chunk.
    pub tier_stats: QuantTierStats,
    /// `true` when `payload.len() >= raw_bytes.len()`, signaling callers to store verbatim passthrough bytes instead.
    pub passthrough_preferred: bool,
}

/// Borrowed block-tier tag reader for `CODEC_CASCADE_V2` payloads (`0x10` uniform 1-byte header,
/// `0x40` two-tier 1-bit bitmap, or general 3-bit packed stream).
///
/// Mathematical exactness: Decodes the exact `QuantTier` assigned to block `blk` (`0..num_blocks`)
/// in `O(1)` bit shifts without allocating a heap tag vector.
///
/// Used by: `parse_cascade_tags`, `crate::codec::cascade_selector::decode_cascade_v2_chunk`, `crate::packaging`, and `crate::runtime`.
/// Calls: `QuantTier::from_u8`.
pub enum CascadeTagReader<'a> {
    /// Every block in the chunk uses the single constant tier `.0`.
    Uniform(QuantTier),
    /// Every block uses either `t0` (`bit == 0`) or `t1` (`bit == 1`) from 1-bit packed `tags`.
    TwoTier {
        /// Primary tier selected when bitmap bit `blk` is `0`.
        t0: QuantTier,
        /// Secondary tier selected when bitmap bit `blk` is `1`.
        t1: QuantTier,
        /// Little-endian 1-bit-per-block bitmap (`ceil(num_blocks / 8)` bytes).
        tags: &'a [u8],
    },
    /// General 3-bit-per-block packed tag stream (`ceil(3 * num_blocks / 8)` bytes).
    ThreeBit(&'a [u8]),
}

impl<'a> CascadeTagReader<'a> {
    /// Read the `QuantTier` of block `blk` (`0 <= blk < num_blocks`).
    ///
    /// Mathematical exactness: For `ThreeBit`, bit offset `3 * blk` spans two adjacent bytes iff
    /// `(3 * blk) % 8 > 5` (`bit_off` in `{6, 7}`), in which case `(tags[byte_idx + 1] << (8 - bit_off)) & 7`
    /// supplies the upper `1` or `2` tag bits losslessly.
    ///
    /// Used by: `decode_cascade_v2_chunk`, `crate::packaging`, and `crate::runtime`.
    /// Calls: `QuantTier::from_u8`.
    #[inline]
    pub fn tier_at(&self, blk: usize) -> Result<QuantTier, String> {
        match self {
            CascadeTagReader::Uniform(t) => Ok(*t),
            CascadeTagReader::TwoTier { t0, t1, tags } => {
                let bit = (tags[blk >> 3] >> (blk & 7)) & 1;
                Ok(if bit != 0 { *t1 } else { *t0 })
            }
            CascadeTagReader::ThreeBit(tags) => {
                let bit_pos = blk * 3;
                let byte_idx = bit_pos / 8;
                let bit_off = bit_pos % 8;
                let mut val = (tags[byte_idx] >> bit_off) & 7;
                if bit_off > 5 && byte_idx + 1 < tags.len() {
                    val |= (tags[byte_idx + 1] << (8 - bit_off)) & 7;
                }
                QuantTier::from_u8(val).ok_or_else(|| "invalid cascade v2 tier".to_string())
            }
        }
    }
}

/// Parse the block-tier tag header following the leading `flags` byte of a `CODEC_CASCADE_V2` payload,
/// returning `(tag_reader, remaining_block_bodies_slice)`.
///
/// Used by: `crate::codec::cascade_selector::decode_cascade_v2_chunk`, `crate::packaging`, and `crate::runtime`.
/// Calls: `QuantTier::from_u8`.
pub fn parse_cascade_tags<'a>(
    flags: u8,
    num_blocks: usize,
    body: &'a [u8],
) -> Result<(CascadeTagReader<'a>, &'a [u8]), String> {
    let is_uniform = (flags & 0x10) != 0;
    let is_two_tier = (flags & 0x40) != 0;
    if is_uniform {
        if body.is_empty() {
            return Err("truncated cascade uniform header".to_string());
        }
        let ut = QuantTier::from_u8(body[0]).ok_or_else(|| "invalid cascade tier".to_string())?;
        Ok((CascadeTagReader::Uniform(ut), &body[1..]))
    } else if is_two_tier {
        let tag_bytes = num_blocks.div_ceil(8);
        if body.len() < 2 + tag_bytes {
            return Err("truncated cascade two-tier header".to_string());
        }
        let t0 = QuantTier::from_u8(body[0]).ok_or_else(|| "invalid cascade tier0".to_string())?;
        let t1 = QuantTier::from_u8(body[1]).ok_or_else(|| "invalid cascade tier1".to_string())?;
        Ok((
            CascadeTagReader::TwoTier {
                t0,
                t1,
                tags: &body[2..2 + tag_bytes],
            },
            &body[2 + tag_bytes..],
        ))
    } else {
        let tag_bytes = (num_blocks * 3).div_ceil(8);
        if body.len() < tag_bytes {
            return Err("truncated cascade tag stream".to_string());
        }
        Ok((CascadeTagReader::ThreeBit(&body[..tag_bytes]), &body[tag_bytes..]))
    }
}

/// Serialize `flags_base`, `block_tiers`, and concatenated `block_bodies` into the compact `CODEC_CASCADE_V2`
/// wire representation, choosing automatically between 1-byte uniform (`0x10`), 1-bit two-tier (`0x40`),
/// and 3-bit general tag encodings (`parse_cascade_tags` inverse).
///
/// Used by: `crate::codec::cascade_selector::encode_cascade_v2_chunk`.
/// Calls: None (exact bit packing).
pub(crate) fn pack_cascade_payload_with_tags(
    flags_base: u8,
    block_tiers: &[QuantTier],
    block_bodies: &[u8],
) -> (Vec<u8>, bool) {
    let first_tier = block_tiers.first().copied().unwrap_or(QuantTier::Zero);
    let is_uniform = !block_tiers.is_empty() && block_tiers.iter().all(|&t| t == first_tier);
    let mut second_tier: Option<QuantTier> = None;
    let mut two_tier_ok = !is_uniform && !block_tiers.is_empty();
    if two_tier_ok {
        for &t in block_tiers {
            if t != first_tier {
                match second_tier {
                    None => second_tier = Some(t),
                    Some(s) if s == t => {}
                    Some(_) => {
                        two_tier_ok = false;
                        break;
                    }
                }
            }
        }
    }
    let n = block_tiers.len();
    let use_two_tier =
        two_tier_ok && second_tier.is_some() && (2 + n.div_ceil(8)) < (n * 3).div_ceil(8);

    let mut payload = Vec::new();
    let flags = flags_base
        | (if is_uniform {
            0x10
        } else if use_two_tier {
            0x40
        } else {
            0
        });
    payload.push(flags);
    if is_uniform {
        payload.push(first_tier as u8);
        payload.extend_from_slice(block_bodies);
    } else if use_two_tier {
        let t1 = second_tier.unwrap();
        payload.push(first_tier as u8);
        payload.push(t1 as u8);
        let tag_bytes = n.div_ceil(8);
        let start = payload.len();
        payload.resize(start + tag_bytes, 0u8);
        for (idx, &t) in block_tiers.iter().enumerate() {
            if t == t1 {
                payload[start + (idx >> 3)] |= 1u8 << (idx & 7);
            }
        }
        payload.extend_from_slice(block_bodies);
    } else {
        let tag_bytes = (n * 3).div_ceil(8);
        let start = payload.len();
        payload.resize(start + tag_bytes, 0u8);
        for (idx, &t) in block_tiers.iter().enumerate() {
            let bit_pos = idx * 3;
            let val = (t as u8) & 7;
            let byte_idx = start + bit_pos / 8;
            let bit_off = bit_pos % 8;
            payload[byte_idx] |= val << bit_off;
            if bit_off > 5 && byte_idx + 1 < start + tag_bytes {
                payload[byte_idx + 1] |= val >> (8 - bit_off);
            }
        }
        payload.extend_from_slice(block_bodies);
    }
    (payload, is_uniform)
}

/// Eight-tier throughput-leaning cascade classification (`T0..T7`) for `CODEC_BITLOCK_V3`.
///
/// Orders Matrix-Core and vector execution tiers monotonically from `T0Zero` (`0` ops) and
/// `T1Sparse2of4` (`1,531.0 TOPS`) down to `T7Fp64OrPassthrough` (`3.0 TFLOPS`).
///
/// Used by: `QuantTierV3Stats`, `roofline_tier_beats_native`, `crate::codec::{swizzled_matrix_tiles,
/// exact_funnel_planes, cascade_selector}`, `crate::packaging`, and parity tests.
/// Calls: `rdna4_v3_tier_peak_tops`, `QuantTier`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QuantTierV3 {
    /// All-zero block or `[16x64]` tile (`0` bytes, `0` Matrix-Core operations).
    T0Zero = 0,
    /// Pre-rotation natural 2-of-4 structured sparse 4-bit integer (`1,531.0 TOPS`).
    T1Sparse2of4 = 1,
    /// Single-slice 4-bit integer (natural or `H_64`-rotated) or direct 4-bit `NVFP4` (`765.5 TOPS`).
    T2H64Slice1OrFp4 = 2,
    /// Composite 1-dense + 1-sparse 2-of-4 4-bit integer `FineSlice` (`510.3 TOPS`).
    T3H64FineSlice = 3,
    /// Dual-slice 4-bit integer (`s4 + u4` / `s4 + s4`) or 8-bit integer (`382.8 TOPS`).
    T4H64DualInt4Or8Bit = 4,
    /// 16-bit brain-float / half-precision cast, dyadic exponent-delta, or hybrid 12/16-bit integer (`191.4 TFLOPS`).
    T5Bf16OrFp16 = 5,
    /// 32-bit single-precision cast, 24/28-bit integer split, or Compressed Sparse Row (`CSR`) outlier patch (`48.0 TFLOPS`).
    T6Fp32OrCsr = 6,
    /// 64-bit double-precision exponent-delta or verbatim native remainder (`3.0 TFLOPS`).
    T7Fp64OrPassthrough = 7,
}

impl QuantTierV3 {
    /// Convert a raw tier byte (`0..=7`) into a typed `QuantTierV3`.
    ///
    /// Used by: `QuantTierV3Stats`, `crate::codec::cascade_selector`, and `crate::packaging`.
    /// Calls: None (exact discriminant match).
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::T0Zero),
            1 => Some(Self::T1Sparse2of4),
            2 => Some(Self::T2H64Slice1OrFp4),
            3 => Some(Self::T3H64FineSlice),
            4 => Some(Self::T4H64DualInt4Or8Bit),
            5 => Some(Self::T5Bf16OrFp16),
            6 => Some(Self::T6Fp32OrCsr),
            7 => Some(Self::T7Fp64OrPassthrough),
            _ => None,
        }
    }

    /// Return the human-readable v0.3 tier label for diagnostics and inspection reports.
    ///
    /// Used by: Diagnostics and unit tests.
    /// Calls: None (static string lookup).
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::T0Zero => "T0 ZERO (0-Op)",
            Self::T1Sparse2of4 => "T1 2:4 Sparse-INT4",
            Self::T2H64Slice1OrFp4 => "T2 H64-1Slice/FP4",
            Self::T3H64FineSlice => "T3 H64-FineSlice",
            Self::T4H64DualInt4Or8Bit => "T4 H64-DualINT4/8b",
            Self::T5Bf16OrFp16 => "T5 BF16/FP16",
            Self::T6Fp32OrCsr => "T6 FP32/CSR",
            Self::T7Fp64OrPassthrough => "T7 FP64/Native",
        }
    }

    /// Return the official AMD RDNA 4 (`gfx1201`) peak throughput (`TOPS` or `TFLOPS`) for this v0.3 tier.
    ///
    /// Used by: `QuantTierV3Stats::weighted_effective_tops`, `roofline_tier_beats_native`, and tests.
    /// Calls: `crate::common::hardware_specs::rdna4_v3_tier_peak_tops`.
    #[inline]
    pub const fn rdna4_peak_tops(self) -> f64 {
        rdna4_v3_tier_peak_tops(self as u8)
    }

    /// Project a v0.3 `QuantTierV3` onto its backward-compatible 8-tier `QuantTier` bucket for unified `.lsi4` reports.
    ///
    /// Used by: `QuantTierV3Stats::to_legacy_stats` and `crate::packaging`.
    /// Calls: None.
    #[inline]
    pub const fn to_legacy_quant_tier(self, is_f64_cascade: bool) -> QuantTier {
        match self {
            Self::T0Zero => QuantTier::Zero,
            Self::T1Sparse2of4 => QuantTier::Sparse2of4Int4,
            Self::T2H64Slice1OrFp4 => QuantTier::DenseInt4,
            Self::T3H64FineSlice | Self::T4H64DualInt4Or8Bit => QuantTier::Int8OrFp8,
            Self::T5Bf16OrFp16 => QuantTier::CascadeBf16,
            Self::T6Fp32OrCsr => QuantTier::CascadeFp32,
            Self::T7Fp64OrPassthrough => {
                if is_f64_cascade {
                    QuantTier::CascadeFp64
                } else {
                    QuantTier::Passthrough
                }
            }
        }
    }
}

/// Aggregate block, element, byte, `H_64` rotation, and harmonic-mean throughput statistics for `CODEC_BITLOCK_V3`.
///
/// Used by: `BitLockV3Encoded`, `crate::codec::{swizzled_matrix_tiles, exact_funnel_planes, cascade_selector}`,
/// and parity tests.
/// Calls: `QuantTierV3::from_u8`, `QuantTierV3::rdna4_peak_tops`, `QuantTierV3::to_legacy_quant_tier`, `QuantTierStats`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantTierV3Stats {
    /// Total encoded blocks across `T0..T7`.
    pub total_blocks: u64,
    /// Total logical scalar elements across `T0..T7`.
    pub total_elements: u64,
    /// Uncompressed native byte count.
    pub native_bytes: u64,
    /// Serialized `CODEC_BITLOCK_V3` payload byte count.
    pub stored_bytes: u64,
    /// Per-tier block counts indexed by `QuantTierV3 as usize`.
    pub tier_blocks: [u64; 8],
    /// Per-tier element counts indexed by `QuantTierV3 as usize`.
    pub tier_elements: [u64; 8],
    /// Per-tier stored byte counts indexed by `QuantTierV3 as usize`.
    pub tier_bytes: [u64; 8],
    /// Number of blocks stored in the `H_64`-rotated domain.
    pub h64_blocks: u64,
    /// Number of sparse outlier elements stored in `PLANE_FLAG_CSR_PATCH` sidebands.
    pub csr_patch_elements: u64,
    /// Maximum per-block relative L2 reconstruction error (`0.0` in lossless modes).
    pub max_rel_error: f64,
}

impl Default for QuantTierV3Stats {
    /// Initialize zeroed `QuantTierV3Stats`.
    ///
    /// Used by: All `CODEC_BITLOCK_V3` encoders.
    /// Calls: None.
    fn default() -> Self {
        Self {
            total_blocks: 0,
            total_elements: 0,
            native_bytes: 0,
            stored_bytes: 0,
            tier_blocks: [0; 8],
            tier_elements: [0; 8],
            tier_bytes: [0; 8],
            h64_blocks: 0,
            csr_patch_elements: 0,
            max_rel_error: 0.0,
        }
    }
}

impl QuantTierV3Stats {
    /// Record one block of `elems` elements and `bytes` stored bytes in `tier` (optionally `H_64`-rotated).
    ///
    /// Used by: `encode_v3_swizzled_wave32_grid`, `try_encode_v3_two_plane_funnel_grid`,
    /// `encode_v3_h64_grid`, and `encode_v3_block16_path`.
    /// Calls: None (integer accumulation).
    pub fn record_block(&mut self, tier: QuantTierV3, elems: u64, bytes: u64, h64: bool) {
        let idx = tier as usize;
        self.total_blocks += 1;
        self.total_elements += elems;
        self.tier_blocks[idx] += 1;
        self.tier_elements[idx] += elems;
        self.tier_bytes[idx] += bytes;
        if h64 {
            self.h64_blocks += 1;
        }
    }

    /// Merge `other` into `self` across chunks or shards.
    ///
    /// Used by: Multi-chunk and multi-shard telemetry aggregators.
    /// Calls: None.
    pub fn merge(&mut self, other: &Self) {
        self.total_blocks += other.total_blocks;
        self.total_elements += other.total_elements;
        self.native_bytes += other.native_bytes;
        self.stored_bytes += other.stored_bytes;
        for i in 0..8 {
            self.tier_blocks[i] += other.tier_blocks[i];
            self.tier_elements[i] += other.tier_elements[i];
            self.tier_bytes[i] += other.tier_bytes[i];
        }
        self.h64_blocks += other.h64_blocks;
        self.csr_patch_elements += other.csr_patch_elements;
        if other.max_rel_error > self.max_rel_error {
            self.max_rel_error = other.max_rel_error;
        }
    }

    /// Return the fraction (`0.0..=1.0`) of blocks using `H_64` Walsh-Hadamard rotation.
    ///
    /// Used by: Diagnostics and codec tests.
    /// Calls: None.
    pub fn h64_trigger_ratio(&self) -> f64 {
        if self.total_blocks == 0 {
            0.0
        } else {
            (self.h64_blocks as f64) / (self.total_blocks as f64)
        }
    }

    /// Compute the element-weighted harmonic mean peak `TOPS` on AMD RDNA 4 across `T0..T7`.
    ///
    /// Mathematical exactness: Total ideal compute time is proportional to `sum_i (elems_i / peak_tops_i)`
    /// (with `T0Zero` contributing `0.0` time since `peak_tops_0 = +infinity`), so dividing `total_elements`
    /// by that time sum gives the exact effective throughput ceiling.
    ///
    /// Used by: Codec parity tests and benchmark telemetry.
    /// Calls: `TopsTierV3::from_u8`, `TopsTierV3::rdna4_peak_tops`.
    pub fn weighted_effective_tops(&self) -> f64 {
        if self.total_elements == 0 {
            return RDNA4_PEAK_TOPS_SPARSE_INT4;
        }
        let mut inv_sum = 0.0f64;
        for i in 0..8 {
            let elems = self.tier_elements[i] as f64;
            if elems > 0.0 {
                let t = QuantTierV3::from_u8(i as u8).unwrap();
                let r = t.rdna4_peak_tops();
                if r.is_finite() && r > 0.0 {
                    inv_sum += elems / r;
                }
            }
        }
        if inv_sum <= 0.0 {
            f64::INFINITY
        } else {
            (self.total_elements as f64) / inv_sum
        }
    }

    /// Convert `QuantTierV3Stats` into backward-compatible `QuantTierStats` for `.lsi4` container summaries.
    ///
    /// Used by: `encode_bitlock_v3` paths and `crate::packaging`.
    /// Calls: `QuantTierStats::default`, `QuantTierV3::from_u8`, `QuantTierV3::to_legacy_quant_tier`,
    /// `QuantTierStats::compute_effective_uniform_tier`.
    pub fn to_legacy_stats(&self, has_f64: bool) -> QuantTierStats {
        let mut st = QuantTierStats {
            total_blocks: self.total_blocks,
            total_elements: self.total_elements,
            native_bytes: self.native_bytes,
            stored_bytes: self.stored_bytes,
            ..Default::default()
        };
        for i in 0..8 {
            let t = QuantTierV3::from_u8(i as u8)
                .unwrap()
                .to_legacy_quant_tier(has_f64);
            let li = t as usize;
            st.tier_blocks[li] += self.tier_blocks[i];
            st.tier_elements[li] += self.tier_elements[i];
            st.tier_bytes[li] += self.tier_bytes[i];
        }
        st.uniform_base_tier = st.compute_effective_uniform_tier();
        st
    }
}

/// Return the baseline AMD RDNA 4 (`gfx1201`) peak throughput (`TOPS` or `TFLOPS`) of unquantized `dtype`.
///
/// Used by: `roofline_tier_beats_native`.
/// Calls: None (table lookup over `RDNA4_PEAK_*` constants).
#[inline]
pub const fn native_peak_tops(dtype: DtypeCode) -> f64 {
    match dtype {
        DtypeCode::I4 | DtypeCode::U4 | DtypeCode::Nvfp4 | DtypeCode::Nf4 => {
            RDNA4_PEAK_TOPS_DENSE_INT4
        }
        DtypeCode::F8E4M3 | DtypeCode::F8E5M2 | DtypeCode::I8 | DtypeCode::U8 => {
            RDNA4_PEAK_TOPS_DUAL_INT4
        }
        DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::I16 | DtypeCode::U16 => {
            RDNA4_PEAK_TFLOPS_BF16
        }
        DtypeCode::F32 | DtypeCode::I32 | DtypeCode::U32 => RDNA4_PEAK_TFLOPS_FP32,
        DtypeCode::F64 | DtypeCode::I64 | DtypeCode::U64 => RDNA4_PEAK_TFLOPS_FP64,
        DtypeCode::Bool | DtypeCode::Other => RDNA4_PEAK_TFLOPS_FP32,
    }
}

/// Evaluate the AMD RDNA 4 (`gfx1201`) memory-and-compute roofline gate `T_candidate <= T_native`
/// for a 64-element candidate block in `cand_tier` of size `cand_bytes` (plus `csr_extra_elems` outlier ops)
/// against `native_bytes` of `native_dtype`.
///
/// Mathematical exactness: Rejects any candidate with `cand_bytes >= native_bytes` upfront, immediately
/// accepts `T0Zero` (`0` bytes, `0` ops), and otherwise compares `max(t_mem, t_compute)` under
/// `RDNA4_DRAM_BW_EFF_GBPS` (`540 GB/s`) and `rdna4_peak_tops`, permitting compute-bound ties (`1.001x`)
/// only because `cand_bytes < native_bytes` already strictly reduces DRAM traffic.
///
/// Used by: `crate::codec::cascade_selector::encode_v3_h64_grid` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `native_peak_tops`, `TopsTierV3::rdna4_peak_tops`.
#[inline]
pub fn roofline_tier_beats_native(
    native_dtype: DtypeCode,
    cand_tier: QuantTierV3,
    cand_bytes: usize,
    native_bytes: usize,
    csr_extra_elems: usize,
) -> bool {
    if cand_bytes >= native_bytes {
        return false;
    }
    if cand_tier == QuantTierV3::T0Zero {
        return true;
    }
    let bw = RDNA4_DRAM_BW_EFF_GBPS * 1e9;
    let t_mem_nat = (native_bytes as f64) / bw;
    let t_cmp_nat = 64.0 / (native_peak_tops(native_dtype) * 1e12);
    let t_nat = t_mem_nat.max(t_cmp_nat);

    let t_mem_new = (cand_bytes as f64) / bw;
    let t_cmp_new = 64.0 / (cand_tier.rdna4_peak_tops() * 1e12)
        + ((csr_extra_elems as f64) / (RDNA4_PEAK_TFLOPS_FP32 * 1e12));
    let t_new = t_mem_new.max(t_cmp_new);
    t_new <= t_nat * 1.001
}

/// Return the calibrated effective Matrix-Core / vector throughput (`TOPS` or `TFLOPS`) on AMD RDNA 4
/// (`gfx1201`) for a pre-swizzled `[16 x 64]` `TILE_SUBFMT_*` (`1..=31`), accounting for multi-slice
/// harmonic-mean op counts (`EntropyAndAmortization.lean::sparse_tops_amortization_law`, `L416-508`,
/// and `IntegerMantissaReductionAndZeroTies.lean::bf16_post_lift_cascade_qa_and_clz_octave_trimmed_rb_exact`).
///
/// Used by: `estimate_tile_roofline_latency_sec`, `crate::codec::swizzled_matrix_tiles`, and tests (`Core Rule 2`).
/// Calls: `native_peak_tops`.
#[inline]
pub const fn subfmt_effective_peak_tops_rdna4(
    subfmt: u8,
    weight_slice_count: u8,
    native_dtype: DtypeCode,
) -> f64 {
    match subfmt {
        TILE_SUBFMT_SPARSE_INT4_2OF4 => RDNA4_PEAK_TOPS_SPARSE_INT4,
        TILE_SUBFMT_DENSE_INT4_WMMA
        | TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE
        | TILE_SUBFMT_ASYM_AFFINE_INT4
        | TILE_SUBFMT_NVFP4_E2M1_INT8 => RDNA4_PEAK_TOPS_DENSE_INT4,
        TILE_SUBFMT_SPARSE_INT8_2OF4 => RDNA4_PEAK_TOPS_SPARSE_INT8,
        TILE_SUBFMT_SPARSE_FINE_INT4 => RDNA4_PEAK_TOPS_FINESLICE,
        TILE_SUBFMT_DUAL_S4U4_INT8
        | TILE_SUBFMT_DENSE_INT8
        | TILE_SUBFMT_FP8_8OCT_7BIT
        | TILE_SUBFMT_BF16_TWO_PLANE_4BIT => RDNA4_PEAK_TOPS_DUAL_INT4,
        // `subfmt 9`: 1 dense `INT8` (`382.8 TOPS`) + 1 `2:4` sparse `INT4` (`1,531.0 TOPS`) -> `306.2 TOPS`.
        TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4 => 306.2,
        // `subfmt 10` (`INT8 + UINT4`) & `subfmt 11` (`INT8 + 2:4 INT8`): `255.2 TOPS` (`sparse_tops_amortization_law`).
        TILE_SUBFMT_HYBRID_12B_INT8_DENSE4 | TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8 => 255.2,
        // `subfmt 20` (`INT8 + UINT4 + 2:4 UINT4`): `208.8 TOPS`.
        TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4 => 208.8,
        TILE_SUBFMT_DUAL_16B_INT8
        | TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
        | TILE_SUBFMT_BF16_8OCT_11BIT
        | TILE_SUBFMT_BF16_SPLIT15_6P6
        | TILE_SUBFMT_BF16_SPLIT8_6P5
        | TILE_SUBFMT_BF16_TAPERED10
        | TILE_SUBFMT_BF16_TAPERED9
        | TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT
        | TILE_SUBFMT_FP16_8OCT_14BIT => RDNA4_PEAK_TFLOPS_BF16,
        TILE_SUBFMT_DYADIC_EXPDELTA_INT8 => {
            if weight_slice_count == 14 {
                RDNA4_PEAK_TFLOPS_FP32
            } else {
                RDNA4_PEAK_TFLOPS_BF16
            }
        }
        TILE_SUBFMT_SPLIT3_24B_INT8 => 127.6,
        TILE_SUBFMT_SPLIT4_28B_INT8_INT4 => 109.4,
        TILE_SUBFMT_SPLIT4_32B_INT8 => 95.7,
        TILE_SUBFMT_FP32_8OCT_27BIT => RDNA4_PEAK_TFLOPS_FP32,
        _ => native_peak_tops(native_dtype),
    }
}

/// Estimate the single-token `H_64` (`Wht64Dyadic`) activation-slicer execution time in seconds for
/// reduction dimension `k_cols` (`8` bytes read+write in `64 MiB` RDNA 4 `L3` Infinity Cache at
/// `>= 4x` GDDR6 bandwidth whenever `8 * k_cols <= RDNA4_INFINITY_CACHE_BYTES`, else GDDR6, plus `6`
/// butterfly stages per column; `VulkanPortableRuntime.lean::vulkan_gddr6_multislice_vs_packed_float_roofline_law`).
///
/// Used by: `estimate_tile_roofline_latency_sec` and `estimate_tensor_swizzled_roofline_beats_native`.
/// Calls: None.
#[inline]
pub fn estimate_h64_activation_slicer_sec(k_cols: usize) -> f64 {
    let act_bytes = k_cols.saturating_mul(8);
    let bw_gddr6 = RDNA4_DRAM_BW_EFF_GBPS * 1e9;
    let bw = if act_bytes <= RDNA4_INFINITY_CACHE_BYTES {
        4.0 * bw_gddr6
    } else {
        bw_gddr6
    };
    let mem_s = (act_bytes as f64) / bw;
    let cmp_s = ((k_cols * 6) as f64) / (RDNA4_PEAK_TFLOPS_FP32 * 1e12);
    mem_s + cmp_s
}

/// Calibrated Wave32 scalar lane-cycles per inline outlier strip word at `N = 1` decode on
/// AMD RDNA 4 (`gfx1201`): `32` Wave32 lanes × `8` cycles for inline pre-dot 16-entry strip
/// patching without a separate global CSR kernel launch (`~10.7 ps` per outlier word across
/// `64` CUs; `EntropyAndAmortization.lean::sparse_tops_amortization_law`).
const WAVE32_SPARSE_CSR_LANE_CYCLES_PER_WORD: f64 = 256.0;

/// Calibrated Wave32 scalar lane-cycles per `[16 x 64]` tile when a swizzled tensor spans `> 1`
/// tile buckets (`tile_dir` / inline bucket-rank lookup + secondary subformat branch).
const WAVE32_MULTI_BUCKET_LANE_CYCLES_PER_TILE: f64 = 128.0;

/// Estimate calibrated single-tile `[16 x 64]` decode latency in seconds (`max(t_mem, t_compute)` plus
/// Wave32 divergent `NAT_CSR` seek/patch cost and row-amortized `H_64` activation-slicer cost when
/// `is_h64 == true`) for candidate ranking (`Core Rule 2`).
///
/// Used by: `crate::codec::swizzled_matrix_tiles`.
/// Calls: `estimate_h64_activation_slicer_sec`.
#[inline]
pub fn estimate_tile_roofline_latency_sec(
    tile_bytes: usize,
    eff_tops: f64,
    outlier_words: usize,
    is_h64: bool,
    m_rows: usize,
) -> f64 {
    let bw = RDNA4_DRAM_BW_EFF_GBPS * 1e9;
    let wave32_valu_ops_per_sec = 0.5 * RDNA4_PEAK_TFLOPS_FP32 * 1e12;
    let t_mem = (tile_bytes as f64) / bw;
    let t_cmp = 2048.0 / (eff_tops.max(1.0) * 1e12);
    let csr_pen =
        ((outlier_words as f64) * WAVE32_SPARSE_CSR_LANE_CYCLES_PER_WORD) / wave32_valu_ops_per_sec;
    let h64_pen = if is_h64 {
        let tiles_m = m_rows.max(16).div_ceil(16) as f64;
        estimate_h64_activation_slicer_sec(64) / tiles_m
    } else {
        0.0
    };
    t_mem.max(t_cmp) + csr_pen + h64_pen
}

/// Evaluate the tensor-level calibrated `N = 1` decode roofline gate (`stored_bytes < native_bytes`
/// and `T_candidate <= T_native`), modeling `N = 1` native vector/dot throughput, packed-float SWAR /
/// `StickySuperAccI128` VALU unpack cost (`fam_mask`), Wave32 sparse `NAT_CSR` binary-search &
/// divergent quad-patch cost (`outlier_words`), multi-bucket routing (`num_buckets > 1`), `H_64`
/// activation-slicer latency (`any_h64`), and multi-family kernel launch overhead (`num_mc_families > 1`)
/// (`EntropyAndAmortization.lean::sparse_tops_amortization_law`, `cascade_passthrough_fallback_guarantee`).
///
/// Used by: `crate::codec::swizzled_matrix_tiles::encode_v3_swizzled_wave32_grid`.
/// Calls: `estimate_h64_activation_slicer_sec`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn estimate_tensor_swizzled_roofline_beats_native(
    native_dtype: DtypeCode,
    native_bytes: usize,
    stored_bytes: usize,
    total_tiles: usize,
    k_cols: usize,
    eff_tops: f64,
    outlier_words: usize,
    any_h64: bool,
    num_mc_families: u32,
    num_buckets: usize,
    fam_mask: u32,
) -> bool {
    if stored_bytes >= native_bytes || total_tiles == 0 {
        return false;
    }
    let bw = RDNA4_DRAM_BW_EFF_GBPS * 1e9;
    let wave32_valu_ops_per_sec = 0.5 * RDNA4_PEAK_TFLOPS_FP32 * 1e12;
    let elems = (total_tiles * 1024) as f64;
    let ops = 2.0 * elems;
    let nat_n1_tops = match native_dtype {
        DtypeCode::F64 | DtypeCode::I64 | DtypeCode::U64 => RDNA4_PEAK_TFLOPS_FP64,
        DtypeCode::F32 | DtypeCode::I32 | DtypeCode::U32 => RDNA4_PEAK_TFLOPS_FP32,
        DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::I16 | DtypeCode::U16 => {
            2.0 * RDNA4_PEAK_TFLOPS_FP32
        }
        _ => 4.0 * RDNA4_PEAK_TFLOPS_FP32,
    };
    let t_nat = ((native_bytes as f64) / bw).max(ops / (nat_n1_tops * 1e12));

    let n1_int_vdot_tops = eff_tops.min(4.0 * RDNA4_PEAK_TFLOPS_FP32).max(1.0);
    let mut t_cmp_inner = ops / (n1_int_vdot_tops * 1e12);
    if (fam_mask & (1u32 << 5)) != 0 {
        // Packed-float SWAR unpack + non-contracted `FP32` / `StickyAccI64` inner dot (`subfmt 16/19/21/22/23/25`).
        let swar_ops_per_elem = match native_dtype {
            DtypeCode::BF16 => 5.0,
            DtypeCode::F16 => 7.0,
            _ => 6.0,
        };
        t_cmp_inner = t_cmp_inner.max((elems * swar_ops_per_elem) / wave32_valu_ops_per_sec);
    }

    let csr_pen =
        ((outlier_words as f64) * WAVE32_SPARSE_CSR_LANE_CYCLES_PER_WORD) / wave32_valu_ops_per_sec;
    let multi_bkt_pen = if num_buckets > 1 {
        ((total_tiles as f64) * WAVE32_MULTI_BUCKET_LANE_CYCLES_PER_TILE) / wave32_valu_ops_per_sec
    } else {
        0.0
    };
    let h64_pen = if any_h64 {
        estimate_h64_activation_slicer_sec(k_cols)
    } else {
        0.0
    };
    let launch_pen = if native_bytes >= 1_048_576 {
        (num_mc_families.saturating_sub(1) as f64) * 2.5e-6
    } else {
        0.0
    };
    let t_cmp_total = t_cmp_inner + csr_pen + multi_bkt_pen;
    let t_new = ((stored_bytes as f64) / bw).max(t_cmp_total)
        + h64_pen
        + launch_pen;
    t_new <= t_nat
}

/// Evaluate whether two-plane `ExactFunnel` (`plane_a_bytes` in VRAM + tail `Plane-B` in host-mapped
/// memory) strictly beats single-plane execution (`T_funnel < T_single <= T_native`) while shrinking
/// total bytes (`total_funnel_bytes < native_bytes`).
///
/// Mathematical exactness: Models `Pass-1 -> Pass-2 -> Pass-3` (`sqrt(M)` clamped to `8..=64`
/// survivors) on `EmbedOrTiedLmHead`, vs. single-launch Dense `Pass-3` (`0` `Pass-1`/`Pass-2`)
/// across all `M` rows on `LinearWeight2D`.
///
/// Used by: `crate::codec::cascade_selector::encode_v3_h64_grid`.
/// Calls: `native_peak_tops`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn estimate_funnel_vs_single_roofline(
    native_dtype: DtypeCode,
    role: TensorRole,
    m_rows: usize,
    k_cols: usize,
    plane_a_bytes: usize,
    total_funnel_bytes: usize,
    pa_tops: f64,
    _non_voronoi_rows: usize,
    single_bytes_opt: Option<usize>,
    single_tops_opt: Option<f64>,
    native_bytes: usize,
) -> bool {
    if total_funnel_bytes >= native_bytes || m_rows == 0 || k_cols == 0 {
        return false;
    }
    let bw = RDNA4_DRAM_BW_EFF_GBPS * 1e9;
    let pcie_bw = 64.0e9;
    let ops = 2.0 * (m_rows as f64) * (k_cols as f64);
    let t_nat = ((native_bytes as f64) / bw).max(ops / (native_peak_tops(native_dtype) * 1e12));
    if role == TensorRole::LinearWeight2D {
        let Some(sb) = single_bytes_opt.filter(|&b| b < native_bytes) else {
            // Single-plane swizzle fell back to Passthrough -> accept smaller Dense Pass-3 ExactFunnel.
            return true;
        };
        let stops = single_tops_opt.unwrap_or(1.0).max(1.0);
        let t_single = ((sb as f64) / bw).max(ops / (stops * 1e12)).min(t_nat);
        let pb_bytes = total_funnel_bytes.saturating_sub(plane_a_bytes) as f64;
        let t_funnel = (((plane_a_bytes as f64) / bw) + (pb_bytes / pcie_bw))
            .max(ops / (pa_tops.min(4.0 * RDNA4_PEAK_TFLOPS_FP32).max(1.0) * 1e12));
        return t_funnel < t_single && t_single <= t_nat * 1.001;
    }
    let t_single = match (single_bytes_opt, single_tops_opt) {
        (Some(sb), Some(stops)) if sb < native_bytes => {
            ((sb as f64) / bw).max(ops / (stops.max(1.0) * 1e12)).min(t_nat)
        }
        _ => t_nat,
    };
    let t_p1 = ((plane_a_bytes as f64) / bw).max(ops / (pa_tops.max(1.0) * 1e12));
    let t_p2 = ((m_rows * 16) as f64) / bw;
    let replay_rows = (m_rows as f64).sqrt().clamp(8.0, 64.0).min(m_rows as f64);
    let pb_bytes = total_funnel_bytes.saturating_sub(plane_a_bytes) as f64;
    let pb_replayed = pb_bytes * (replay_rows / (m_rows as f64));
    let ops_p3 = 2.0 * replay_rows * (k_cols as f64);
    let t_p3 = (pb_replayed / pcie_bw).max(ops_p3 / (RDNA4_PEAK_TFLOPS_FP32 * 1e12));
    let t_funnel = t_p1 + t_p2 + t_p3;
    t_funnel < t_single && t_single <= t_nat * 1.001
}

/// Estimate hot GPU video memory (`VRAM` Plane-A) residency bytes for `num_elems` of `native_dtype`
/// (`8.5` bits/weight for `>= 16`-bit floats, native width for `<= 8`-bit types).
///
/// Used by: `encode_v3_block16_path` and `crate::packaging`.
/// Calls: `DtypeCode::elem_byte_width`.
#[inline]
pub const fn estimate_v3_plane_a_bytes(native_dtype: DtypeCode, num_elems: usize) -> u64 {
    if num_elems == 0 {
        return 0;
    }
    match native_dtype {
        DtypeCode::Nvfp4 | DtypeCode::Nf4 | DtypeCode::I4 | DtypeCode::U4 => {
            num_elems.div_ceil(2) as u64 + num_elems.div_ceil(16) as u64
        }
        DtypeCode::F8E4M3 | DtypeCode::F8E5M2 | DtypeCode::I8 | DtypeCode::U8 => num_elems as u64,
        DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64 => {
            let blks = num_elems.div_ceil(64) as u64;
            (num_elems as u64) + blks * 4
        }
        _ => (num_elems * native_dtype.elem_byte_width()) as u64,
    }
}

/// Input specification for `encode_bitlock_v3` describing tensor shape, role, accuracy mode, disabled
/// data-type mask, optional `H_64` preconditioning parameters, and companion scale metadata.
///
/// Used by: `encode_bitlock_v3`, `crate::packaging`, and `engine/tests/`.
/// Calls: None (configuration struct).
#[derive(Debug, Clone)]
pub struct BitLockV3EncodeSpec {
    /// Original `.safetensors` element data type (`1..=20`).
    pub native_dtype: DtypeCode,
    /// Functional architectural role of the tensor (`LinearWeight2D`, `MoeExpert3D`, `EmbedOrTiedLmHead`, etc.).
    pub role: TensorRole,
    /// Output feature row count per expert (`N_out`, `>= 1`).
    pub m_rows: u32,
    /// Reduction input column count (`K_in`).
    pub k_cols: u32,
    /// Expert count (`1` for 2D tensors, `E` for 3D `[E, M, K]` Mixture-of-Experts tensors).
    pub num_experts: u32,
    /// Requested lossless quantization accuracy mode (`StrictBitwise = 0` or `OutputReferred = 1`).
    pub accuracy_mode: AccuracyMode,
    /// Detected checkpoint input activation `DtypeCode` (`0` = infer from `native_dtype`, `BF16` for quantized weights).
    pub activation_dtype: u8,
    /// Bitmask of user-disabled output data types (`--disable-*`).
    pub disabled_dtypes: DisabledDtypesMask,
    /// When `true`, preserves `-0.0` sign bits verbatim instead of canonicalizing `-0.0 -> +0.0`.
    pub bitwise_strict: bool,
    /// Optional explicit orthogonal preconditioning transform (`Wht64Dyadic`, etc.).
    pub transform_kind: Option<TransformKind>,
    /// Deterministic 64-bit Rademacher diagonal sign seed (`0` = identity signs).
    pub sign_seed_u64: u64,
    /// Optional cyclic column-dispersion modulus `B`.
    pub dispersion_mod_b: u16,
    /// Global secondary tensor-level scale factor persisted in `TensorRuntimeDesc.tensor_scale_secondary`.
    pub tensor_scale_secondary: f32,
    /// Post-reduction scale factor persisted in `TensorRuntimeDesc.post_scale_f32`.
    pub post_scale_f32: f32,
    /// Static activation divisor `input_scale` persisted in `TensorRuntimeDesc.input_scale_f32`.
    pub input_scale: f32,
    /// Downstream layer sensitivity gain `alpha` persisted in `TensorRuntimeDesc.downstream_alpha_f32`.
    pub downstream_alpha: f32,
    /// Enable Two-Plane `ExactFunnel` encoding on eligible `EmbedOrTiedLmHead` matrices.
    pub enable_exact_funnel: bool,
    /// Mark `DESC_FLAG_TIED_EMBED_LM_HEAD` when input embeddings and output `lm_head` share weights.
    pub tied_embed_lm_head: bool,
    /// Pre-detected `DESC_FLAG_HAS_*` companion flags from the surrounding checkpoint.
    pub companion_flags: u16,
    /// Optional embedded block/row companion scale payload bytes.
    pub optional_scales_bytes: Option<Vec<u8>>,
    /// Data type of `optional_scales_bytes` when present.
    pub optional_scales_dtype: Option<DtypeCode>,
    /// Optional embedded asymmetric zero-point (`qzeros`) payload bytes.
    pub optional_qzeros_bytes: Option<Vec<u8>>,
    /// Optional embedded `GPTQ` column-to-group index (`g_idx`) payload bytes.
    pub optional_g_idx_bytes: Option<Vec<u8>>,
    /// Optional companion reduction group size (`16`, `32`, `64`, `128`) for canonical `0..K` pre-swizzling.
    pub optional_group_size: u32,
    /// Opt in (multi-tensor shard packager only) to pre-swizzle equal-tile companion-scaled `2D` projections (`subfmt 1/2/7/8`).
    pub allow_companion_preswizzle: bool,
    /// Prefer clean-room `BF16` two-plane 4-bit (`subfmt 32`) + `4 B/row` `row_err_u` `ExactFunnel` over legacy `LPB7` (`ENC_SPLIT3_BF16`) on `BF16` `>= 1,024`-row heads.
    pub prefer_bf16_two_plane_funnel: bool,
}

impl Default for BitLockV3EncodeSpec {
    /// Construct a default `BF16` `LinearWeight2D` `BitLockV3EncodeSpec` with unit scales and zero disabled types.
    ///
    /// Used by: `crate::packaging` and codec/runtime integration tests.
    /// Calls: None.
    fn default() -> Self {
        Self {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: 1,
            k_cols: 0,
            num_experts: 1,
            accuracy_mode: AccuracyMode::OutputReferred,
            activation_dtype: 0,
            disabled_dtypes: DisabledDtypesMask::NONE,
            bitwise_strict: false,
            transform_kind: None,
            sign_seed_u64: 0,
            dispersion_mod_b: 0,
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            input_scale: 1.0,
            downstream_alpha: 1.0,
            enable_exact_funnel: false,
            tied_embed_lm_head: false,
            companion_flags: 0,
            optional_scales_bytes: None,
            optional_scales_dtype: None,
            optional_qzeros_bytes: None,
            optional_g_idx_bytes: None,
            optional_group_size: 0,
            allow_companion_preswizzle: false,
            prefer_bf16_two_plane_funnel: false,
        }
    }
}

/// Output bundle returned by `encode_bitlock_v3`, pairing the `64`-byte `TensorRuntimeDesc` with its
/// `8`-byte-aligned `CODEC_BITLOCK_V3` plane buffer and tier telemetry.
///
/// Used by: `encode_bitlock_v3`, `crate::packaging`, and `engine/tests/`.
/// Calls: None (plain output struct).
#[derive(Debug, Clone)]
pub struct BitLockV3Encoded {
    /// Populated `64`-byte C-ABI runtime descriptor (`<prefix>.lsi4_desc`).
    pub desc: TensorRuntimeDesc,
    /// Serialized `8`-byte-aligned `CODEC_BITLOCK_V3` planes buffer (`<prefix>.lsi4_planes`).
    pub payload: Vec<u8>,
    /// Detailed v0.3 `T0..T7` tier telemetry.
    pub tier_stats: QuantTierV3Stats,
    /// Projected legacy 8-tier telemetry for unified container inspection reports.
    pub legacy_tier_stats: QuantTierStats,
    /// `true` when `payload` fell back to verbatim passthrough because compressed planes were not smaller than native bytes.
    pub passthrough_preferred: bool,
    /// Estimated GPU video memory (`Plane-A`) byte footprint.
    pub plane_a_bytes_est: u64,
}

/// Polymorphic slice adapter allowing callers to pass `&[u16]`, `&[u32]`, `Vec<u16>`, `Vec<u32>`, or
/// fixed-size arrays of raw `BF16` bit patterns (in the low 16 bits) without copying.
///
/// Used by: `crate::codec::gpu_execution_metadata::{pack_full_bf16_for_gpu_gemm, pack_native_bf16_pairs}`.
/// Calls: Slice indexers.
pub trait Bf16WordSlice {
    /// Total number of `BF16` scalar elements in `self`.
    /// Used by: `crate::codec::gpu_execution_metadata`. Calls: Underlying slice `.len()`.
    fn bf16_len(&self) -> usize;
    /// Raw 16-bit `BF16` bit pattern at element `idx`.
    /// Used by: `crate::codec::gpu_execution_metadata`. Calls: Underlying slice indexing.
    fn bf16_at(&self, idx: usize) -> u16;
}

impl Bf16WordSlice for [u16] {
    /// Used by: `Bf16WordSlice` callers. Calls: `[u16]::len`.
    #[inline]
    fn bf16_len(&self) -> usize {
        self.len()
    }
    /// Used by: `Bf16WordSlice` callers. Calls: Slice indexing.
    #[inline]
    fn bf16_at(&self, idx: usize) -> u16 {
        self[idx]
    }
}

impl Bf16WordSlice for Vec<u16> {
    /// Used by: `Bf16WordSlice` callers. Calls: `Vec::len`.
    #[inline]
    fn bf16_len(&self) -> usize {
        self.len()
    }
    /// Used by: `Bf16WordSlice` callers. Calls: `Vec` indexing.
    #[inline]
    fn bf16_at(&self, idx: usize) -> u16 {
        self[idx]
    }
}

impl Bf16WordSlice for [u32] {
    /// Used by: `Bf16WordSlice` callers. Calls: `[u32]::len`.
    #[inline]
    fn bf16_len(&self) -> usize {
        self.len()
    }
    /// Used by: `Bf16WordSlice` callers. Calls: Slice indexing.
    #[inline]
    fn bf16_at(&self, idx: usize) -> u16 {
        self[idx] as u16
    }
}

impl Bf16WordSlice for Vec<u32> {
    /// Used by: `Bf16WordSlice` callers. Calls: `Vec::len`.
    #[inline]
    fn bf16_len(&self) -> usize {
        self.len()
    }
    /// Used by: `Bf16WordSlice` callers. Calls: `Vec` indexing.
    #[inline]
    fn bf16_at(&self, idx: usize) -> u16 {
        self[idx] as u16
    }
}

impl<const N: usize> Bf16WordSlice for [u16; N] {
    /// Used by: `Bf16WordSlice` callers. Calls: Constant `N`.
    #[inline]
    fn bf16_len(&self) -> usize {
        N
    }
    /// Used by: `Bf16WordSlice` callers. Calls: Array indexing.
    #[inline]
    fn bf16_at(&self, idx: usize) -> u16 {
        self[idx]
    }
}

impl<const N: usize> Bf16WordSlice for [u32; N] {
    /// Used by: `Bf16WordSlice` callers. Calls: Constant `N`.
    #[inline]
    fn bf16_len(&self) -> usize {
        N
    }
    /// Used by: `Bf16WordSlice` callers. Calls: Array indexing.
    #[inline]
    fn bf16_at(&self, idx: usize) -> u16 {
        self[idx] as u16
    }
}

impl<T: Bf16WordSlice + ?Sized> Bf16WordSlice for &T {
    /// Used by: `Bf16WordSlice` callers. Calls: `T::bf16_len`.
    #[inline]
    fn bf16_len(&self) -> usize {
        (*self).bf16_len()
    }
    /// Used by: `Bf16WordSlice` callers. Calls: `T::bf16_at`.
    #[inline]
    fn bf16_at(&self, idx: usize) -> u16 {
        (*self).bf16_at(idx)
    }
}

/// Polymorphic activation vector adapter allowing `ExactFunnelMatrix::eval_row_exact_f64` to accept
/// `&[f32]` or `&[f64]` slices and arrays seamlessly with lossless `f64` promotion.
///
/// Used by: `crate::codec::exact_funnel_planes::{ExactFunnelMatrix::eval_row_exact_f64, eval_row_exact_f64}`.
/// Calls: Lossless `f32 as f64` widening.
pub trait FloatSlice {
    /// Total number of scalar elements in `self`.
    /// Used by: `crate::codec::exact_funnel_planes`. Calls: Underlying slice `.len()`.
    fn float_len(&self) -> usize;
    /// Exact `f64` value of element `idx`.
    /// Used by: `crate::codec::exact_funnel_planes`. Calls: Underlying slice indexing.
    fn float_at_f64(&self, idx: usize) -> f64;
}

impl FloatSlice for [f32] {
    /// Used by: `FloatSlice` callers. Calls: `[f32]::len`.
    #[inline]
    fn float_len(&self) -> usize {
        self.len()
    }
    /// Used by: `FloatSlice` callers. Calls: Slice indexing.
    #[inline]
    fn float_at_f64(&self, idx: usize) -> f64 {
        self[idx] as f64
    }
}

impl FloatSlice for Vec<f32> {
    /// Used by: `FloatSlice` callers. Calls: `Vec::len`.
    #[inline]
    fn float_len(&self) -> usize {
        self.len()
    }
    /// Used by: `FloatSlice` callers. Calls: `Vec` indexing.
    #[inline]
    fn float_at_f64(&self, idx: usize) -> f64 {
        self[idx] as f64
    }
}

impl FloatSlice for [f64] {
    /// Used by: `FloatSlice` callers. Calls: `[f64]::len`.
    #[inline]
    fn float_len(&self) -> usize {
        self.len()
    }
    /// Used by: `FloatSlice` callers. Calls: Slice indexing.
    #[inline]
    fn float_at_f64(&self, idx: usize) -> f64 {
        self[idx]
    }
}

impl FloatSlice for Vec<f64> {
    /// Used by: `FloatSlice` callers. Calls: `Vec::len`.
    #[inline]
    fn float_len(&self) -> usize {
        self.len()
    }
    /// Used by: `FloatSlice` callers. Calls: `Vec` indexing.
    #[inline]
    fn float_at_f64(&self, idx: usize) -> f64 {
        self[idx]
    }
}

impl<const N: usize> FloatSlice for [f32; N] {
    /// Used by: `FloatSlice` callers. Calls: Constant `N`.
    #[inline]
    fn float_len(&self) -> usize {
        N
    }
    /// Used by: `FloatSlice` callers. Calls: Array indexing.
    #[inline]
    fn float_at_f64(&self, idx: usize) -> f64 {
        self[idx] as f64
    }
}

impl<const N: usize> FloatSlice for [f64; N] {
    /// Used by: `FloatSlice` callers. Calls: Constant `N`.
    #[inline]
    fn float_len(&self) -> usize {
        N
    }
    /// Used by: `FloatSlice` callers. Calls: Array indexing.
    #[inline]
    fn float_at_f64(&self, idx: usize) -> f64 {
        self[idx]
    }
}

impl<T: FloatSlice + ?Sized> FloatSlice for &T {
    /// Used by: `FloatSlice` callers. Calls: `T::float_len`.
    #[inline]
    fn float_len(&self) -> usize {
        (*self).float_len()
    }
    /// Used by: `FloatSlice` callers. Calls: `T::float_at_f64`.
    #[inline]
    fn float_at_f64(&self, idx: usize) -> f64 {
        (*self).float_at_f64(idx)
    }
}

/// Internal staging record for a single plane prior to `assemble_v3_payload` offset assignment.
///
/// Used by: `assemble_v3_payload`, `assemble_v3_passthrough`, `pack_indexed_tier_plane`, and
/// `crate::codec::{swizzled_matrix_tiles, exact_funnel_planes, cascade_selector}`.
/// Calls: None (internal builder struct).
pub(crate) struct PlaneBuild {
    pub(crate) tier_id: u8,
    pub(crate) plane_flags: u8,
    pub(crate) elem_dtype: u8,
    pub(crate) encoding: u8,
    pub(crate) elem_count: u32,
    pub(crate) data: Vec<u8>,
}

/// Saturate a `usize` element count to `u32::MAX` for 32-bit `V3PlaneEntry.elem_count` headers.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}`.
/// Calls: `usize::min`.
#[inline]
pub(crate) fn total_elems_u32(n: usize) -> u32 {
    n.min(u32::MAX as usize) as u32
}

/// Group encoded block payloads into deterministic first-seen buckets keyed by `K`, tracking
/// whether all blocks in each bucket share a uniform fixed byte stride (`strides[pos] > 0`) or
/// require an explicit `u32` offset table (`strides[pos] = 0`).
///
/// Used by: `crate::codec::cascade_selector::{encode_v3_h64_grid, encode_v3_float_block16_filtered, encode_v3_int_block16}`.
/// Calls: `Iterator::position`, `Vec::push`.
#[inline]
pub(crate) fn push_bucket<K: Eq + Copy>(
    keys: &mut Vec<K>,
    ids: &mut Vec<Vec<u32>>,
    bodies: &mut Vec<Vec<Vec<u8>>>,
    strides: &mut Vec<usize>,
    key: K,
    blk_id: u32,
    body: Vec<u8>,
) {
    if let Some(pos) = keys.iter().position(|&k| k == key) {
        ids[pos].push(blk_id);
        if strides[pos] != body.len() {
            strides[pos] = 0;
        }
        bodies[pos].push(body);
    } else {
        keys.push(key);
        strides.push(body.len());
        ids.push(vec![blk_id]);
        bodies.push(vec![body]);
    }
}

/// Assemble a complete `8`-byte-aligned `CODEC_BITLOCK_V3` payload buffer from `planes`, aligning
/// `PLANE_FLAG_SWIZZLED_EVEN_ODD` planes to `256`-byte boundaries so every Wave32 Structure-of-Arrays
/// weight slice starts at a `256`-byte-aligned offset relative to the payload base.
///
/// Mathematical exactness: Directory size `8 + 16 * N` is already a multiple of 8 bytes (`pad8(dir_bytes) == 0`),
/// every non-swizzled plane is padded by `pad8`, and swizzled planes add `pad256(total_size)` before their
/// `256`-byte header so `weight_slice_offset = 256` lands on an exact `256`-byte multiple.
///
/// Used by: `assemble_v3_passthrough` and `crate::codec::{swizzled_matrix_tiles, exact_funnel_planes, cascade_selector}`.
/// Calls: `pad8`, `pad256`, `bytemuck::bytes_of`.
pub(crate) fn assemble_v3_payload(
    block_size: u16,
    tag_fmt: u16,
    planes: Vec<PlaneBuild>,
) -> Vec<u8> {
    let dir_bytes = size_of::<V3PayloadHeader>() + planes.len() * size_of::<V3PlaneEntry>();
    let data_start = dir_bytes + pad8(dir_bytes);

    let mut total_size = data_start;
    let mut entries = Vec::with_capacity(planes.len());
    for p in &planes {
        if (p.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
            || p.tier_id == PLANE_ID_GPU_EXEC_META
        {
            total_size += pad256(total_size);
        }
        let off = total_size as u32;
        debug_assert_eq!(off % 8, 0);
        entries.push(V3PlaneEntry {
            tier_id: p.tier_id,
            plane_flags: p.plane_flags,
            elem_dtype: p.elem_dtype,
            encoding: p.encoding,
            offset_u32: off,
            byte_len_u32: p.data.len() as u32,
            elem_count: p.elem_count,
        });
        total_size += p.data.len() + pad8(p.data.len());
    }

    let hdr = V3PayloadHeader {
        num_planes: planes.len() as u32,
        block_size,
        tag_fmt,
    };

    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(bytemuck::bytes_of(&hdr));
    for e in &entries {
        out.extend_from_slice(bytemuck::bytes_of(e));
    }
    out.resize(data_start, 0u8);
    for (p, e) in planes.into_iter().zip(entries.iter()) {
        let target_off = e.offset_u32 as usize;
        if out.len() < target_off {
            out.resize(target_off, 0u8);
        }
        out.extend_from_slice(&p.data);
        let p8 = pad8(p.data.len());
        if p8 > 0 {
            out.resize(out.len() + p8, 0u8);
        }
    }
    debug_assert_eq!(out.len(), total_size);
    debug_assert_eq!(out.len() % 8, 0);
    out
}

/// Wrap `raw_bytes` in a single-plane `ENC_PASSTHROUGH` `CODEC_BITLOCK_V3` payload (`PLANE_FLAG_NATIVE_REMAINDER`).
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}`.
/// Calls: `assemble_v3_payload`.
pub(crate) fn assemble_v3_passthrough(
    dtype: DtypeCode,
    raw_bytes: &[u8],
    elem_count: u32,
) -> Vec<u8> {
    let plane = PlaneBuild {
        tier_id: QuantTierV3::T7Fp64OrPassthrough as u8,
        plane_flags: PLANE_FLAG_NATIVE_REMAINDER,
        elem_dtype: dtype as u8,
        encoding: ENC_PASSTHROUGH,
        elem_count,
        data: raw_bytes.to_vec(),
    };
    assemble_v3_payload(16, 7u16 << 4, vec![plane])
}

/// Parse and validate the `8`-byte `V3PayloadHeader` and `num_planes` `V3PlaneEntry` items of a
/// `CODEC_BITLOCK_V3` buffer, enforcing valid block sizes (`16` or `64`), zero-plane invariants, and
/// in-bounds byte ranges on every plane entry.
///
/// Used by: `crate::codec::cascade_selector::decode_bitlock_v3_inner`, `crate::packaging`, `crate::runtime`,
/// and parity tests.
/// Calls: `parse_v3_payload_directory_slice`.
#[inline]
pub fn parse_v3_payload_directory(
    payload: &[u8],
) -> Result<(V3PayloadHeader, Vec<V3PlaneEntry>), String> {
    parse_v3_payload_directory_slice(payload).map(|(hdr, entries)| (hdr, entries.to_vec()))
}

/// Byte stride (`8` bytes: `4`-byte little-endian `u32` element index + `4`-byte payload) for narrow
/// (`BF16`, `F16`, `F32`) Compressed Sparse Row (`ENC_BLOCK_CSR_PATCH`) outlier records.
///
/// Used by: `csr_patch_record_bytes`, `crate::codec::swizzled_matrix_tiles`, and `crate::codec::cascade_selector`.
/// Calls: None (compile-time constant).
pub const CSR_PATCH_RECORD_BYTES_DEFAULT: usize = 8;

/// Byte stride (`12` bytes: `4`-byte little-endian `u32` element index + `8`-byte IEEE-754 `f64` payload)
/// for lossless `64`-bit floating-point (`DtypeCode::F64`) Compressed Sparse Row (`ENC_BLOCK_CSR_PATCH`) outlier records.
///
/// Mathematical exactness: Stores all `64` IEEE-754 bits verbatim (`[e_idx: u32 LE, val_bits: u64 LE]`)
/// so `F64` outliers such as `1.0f64 + 2^-40` never truncate through `32`-bit float (`0` unit-in-the-last-place loss).
///
/// Used by: `csr_patch_record_bytes`, `crate::codec::swizzled_matrix_tiles`, and `crate::codec::cascade_selector`.
/// Calls: None (compile-time constant).
pub const CSR_PATCH_RECORD_BYTES_F64: usize = 12;

/// Return the serialized byte stride (`12` bytes for `DtypeCode::F64`, `8` bytes otherwise) of a single
/// `ENC_BLOCK_CSR_PATCH` Compressed Sparse Row outlier record with element data-type code `elem_dtype`.
///
/// Used by: `csr_patch_record_count`, `decode_csr_patch_record_f64`, `crate::codec`, and `crate::runtime`.
/// Calls: None (pure comparison against `DtypeCode::F64`).
#[inline]
pub const fn csr_patch_record_bytes(elem_dtype: u8) -> usize {
    if elem_dtype == DtypeCode::F64 as u8 {
        CSR_PATCH_RECORD_BYTES_F64
    } else {
        CSR_PATCH_RECORD_BYTES_DEFAULT
    }
}

/// Validate that a `PLANE_FLAG_CSR_PATCH` slice `plane_slice` is an exact integer multiple of
/// `csr_patch_record_bytes(elem_dtype)` and return the number of Compressed Sparse Row outlier records.
///
/// Used by: `crate::codec::cascade_selector` and `crate::runtime` (`plan_binder`, `linear_executor`,
/// `embedding_executor`).
/// Calls: `csr_patch_record_bytes`.
#[inline]
pub fn csr_patch_record_count(plane_slice: &[u8], elem_dtype: u8) -> Result<usize, String> {
    let rec_bytes = csr_patch_record_bytes(elem_dtype);
    if plane_slice.len() % rec_bytes != 0 {
        return Err(format!(
            "corrupt V3 CSR patch plane: len {} is not a multiple of {}-byte record stride",
            plane_slice.len(),
            rec_bytes
        ));
    }
    Ok(plane_slice.len() / rec_bytes)
}

/// Decode Compressed Sparse Row outlier record `rec_idx` from `plane_slice` into `(elem_idx, val_f64, is_neg_zero)`
/// using unaligned little-endian byte reads (`12`-byte stride for `DtypeCode::F64`, `8`-byte stride otherwise).
///
/// Mathematical exactness: Reads unaligned `4`-byte `u32` and `8`-byte `u64` slices directly from byte offsets
/// `rec_idx * 12` and `rec_idx * 12 + 4` when `elem_dtype == DtypeCode::F64 as u8` (since `12` is not a
/// multiple of `8`), preserving all `64` IEEE-754 bits including negative zero (`0x8000_0000_0000_0000`).
///
/// Used by: `crate::codec::cascade_selector` and `crate::runtime` (`plan_binder`, `linear_executor`,
/// `embedding_executor`).
/// Calls: `csr_patch_record_bytes`, `FloatFormat::raw_bits_to_f64`, `f32::from_bits`, `f64::from_bits`.
#[inline]
pub fn decode_csr_patch_record_f64(
    plane_slice: &[u8],
    rec_idx: usize,
    elem_dtype: u8,
) -> (usize, f64, bool) {
    let rec_bytes = csr_patch_record_bytes(elem_dtype);
    let off = rec_idx * rec_bytes;
    let elem_idx = u32::from_le_bytes(plane_slice[off..off + 4].try_into().unwrap()) as usize;
    if elem_dtype == DtypeCode::F64 as u8 {
        let bits = u64::from_le_bytes(plane_slice[off + 4..off + 12].try_into().unwrap());
        (elem_idx, f64::from_bits(bits), bits == 0x8000_0000_0000_0000)
    } else if elem_dtype == DtypeCode::BF16 as u8 {
        let bf = u16::from_le_bytes([plane_slice[off + 4], plane_slice[off + 5]]);
        (elem_idx, FloatFormat::BF16.raw_bits_to_f64(bf as u32), bf == 0x8000)
    } else if elem_dtype == DtypeCode::F16 as u8 {
        let h = u16::from_le_bytes([plane_slice[off + 4], plane_slice[off + 5]]);
        (elem_idx, FloatFormat::F16.raw_bits_to_f64(h as u32), h == 0x8000)
    } else {
        let bits = u32::from_le_bytes(plane_slice[off + 4..off + 8].try_into().unwrap());
        (elem_idx, f32::from_bits(bits) as f64, bits == 0x8000_0000)
    }
}

/// Build an indexed (`PLANE_FLAG_INDEXED_BLOCKS`) fixed-stride or variable-stride tier plane:
/// `[count: u32, fixed_stride: u32]` (`8` bytes) + `pad8([blk_id: u32; count])` + either concatenated
/// fixed-stride `bodies` (`fixed_stride > 0`) or `pad8([offset: u32; count + 1])` + concatenated `bodies`.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, exact_funnel_planes, cascade_selector}`.
/// Calls: `pad8`.
pub(crate) fn pack_indexed_tier_plane(
    tier_id: u8,
    plane_flags: u8,
    elem_dtype: u8,
    encoding: u8,
    blk_ids: &[u32],
    bodies: &[Vec<u8>],
    fixed_stride: usize,
) -> PlaneBuild {
    let count = blk_ids.len();
    let idx_bytes = count * 4;
    let idx_pad = pad8(idx_bytes);
    let mut data = Vec::new();
    data.extend_from_slice(&(count as u32).to_le_bytes());
    data.extend_from_slice(&(fixed_stride as u32).to_le_bytes());
    for &id in blk_ids {
        data.extend_from_slice(&id.to_le_bytes());
    }
    data.resize(data.len() + idx_pad, 0u8);

    if fixed_stride > 0 {
        for b in bodies {
            debug_assert_eq!(b.len(), fixed_stride);
            data.extend_from_slice(b);
        }
    } else {
        let off_bytes = (count + 1) * 4;
        let off_pad = pad8(off_bytes);
        let mut cur = 0u32;
        for b in bodies {
            data.extend_from_slice(&cur.to_le_bytes());
            cur += b.len() as u32;
        }
        data.extend_from_slice(&cur.to_le_bytes());
        data.resize(data.len() + off_pad, 0u8);
        for b in bodies {
            data.extend_from_slice(b);
        }
    }

    PlaneBuild {
        tier_id,
        plane_flags: plane_flags | PLANE_FLAG_INDEXED_BLOCKS,
        elem_dtype,
        encoding,
        elem_count: (count * 64) as u32,
        data,
    }
}
