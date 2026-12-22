// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact integer `PosRat10fs` roofline speed and `256 B`-aligned byte-size
//! Passthrough gate (`Core Rule 1` & `Rule #1`).
//!
//! Backed formally by:
//! - `LosslessSparseInt4.VulkanPortableRuntime.PosRat10fs`
//! - `LosslessSparseInt4.NextGenLosslessOperational.posrat10fs_roofline_gate_sound`
//!
//! Zero floats (`u128` cross-multiplication only).
//!
//! Used by: `column_shift.rs`, `quantize_model.rs`.
//! Calls: `binary_format::align_up_256`.

use crate::next_gen_codec::binary_format::align_up_256;

/// Exact positive rational in `10`-femtosecond units (`num / den`, `den > 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PosRat10fs {
    pub num: u128,
    pub den: u128,
}

impl PosRat10fs {
    pub const fn new(num: u128, den: u128) -> Self {
        Self {
            num,
            den: if den == 0 { 1 } else { den },
        }
    }

    /// Exact `self <= other` via cross-multiplication (`0` floats, `0` division).
    #[inline]
    pub fn le(self, other: Self) -> bool {
        self.num.saturating_mul(other.den) <= other.num.saturating_mul(self.den)
    }

    /// Exact `self < other` via cross-multiplication (`0` floats, `0` division).
    #[inline]
    pub fn lt(self, other: Self) -> bool {
        self.num.saturating_mul(other.den) < other.num.saturating_mul(self.den)
    }

    /// Exact addition `self + other`.
    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self {
            num: self
                .num
                .saturating_mul(other.den)
                .saturating_add(other.num.saturating_mul(self.den)),
            den: self.den.saturating_mul(other.den),
        }
    }
}

/// Hardware roofline profile for offline `PosRat10fs` gating (default: AMD RDNA 4 `gfx1201`).
#[derive(Debug, Clone, Copy)]
pub struct RooflineProfile {
    /// Effective DRAM bandwidth in bytes/sec (e.g. `540_000_000_000` for 540 GB/s GDDR6).
    pub dram_bytes_per_sec: u128,
    /// Fixed launch + Stage-A overhead in `10 fs` units (`1 us = 100_000_000` `10 fs`).
    pub stage_a_launch_10fs: u128,
    /// Minimum tensor byte size worth compressing (tiny tensors stay verbatim `Passthrough`).
    pub min_compressible_bytes: usize,
}

impl Default for RooflineProfile {
    fn default() -> Self {
        Self {
            dram_bytes_per_sec: 540_000_000_000,
            // ~1.5 us Stage-A overhead amortized across sibling group.
            stage_a_launch_10fs: 150_000_000,
            // 4 KiB minimum (tiny routers/norms/biases stay verbatim Passthrough).
            min_compressible_bytes: 4096,
        }
    }
}

impl RooflineProfile {
    /// Convert byte traffic to exact `PosRat10fs` transfer time (`bytes * 10^14 / dram_bps`).
    #[inline]
    pub fn bytes_to_latency_10fs(&self, bytes: usize) -> PosRat10fs {
        const TEN_FS_PER_SEC: u128 = 100_000_000_000_000;
        PosRat10fs::new((bytes as u128).saturating_mul(TEN_FS_PER_SEC), self.dram_bytes_per_sec)
    }

    /// Evaluate the mandatory `Rule #1` offline gate for a single tensor or `3D` MoE slab:
    /// returns `true` iff `aligned_cand_bytes < aligned_native_bytes` AND
    /// `cand_latency <= native_latency`.
    pub fn accept_compressed(
        &self,
        native_bytes: usize,
        candidate_payload_bytes: usize,
        extra_overhead_10fs: u128,
    ) -> bool {
        if native_bytes < self.min_compressible_bytes {
            return false;
        }
        let aligned_native = align_up_256(native_bytes);
        let aligned_cand = align_up_256(candidate_payload_bytes);
        if aligned_cand >= aligned_native {
            return false;
        }
        let native_lat = self.bytes_to_latency_10fs(aligned_native);
        let cand_lat = self
            .bytes_to_latency_10fs(aligned_cand)
            .add(PosRat10fs::new(extra_overhead_10fs, 1));
        cand_lat.le(native_lat)
    }
}
