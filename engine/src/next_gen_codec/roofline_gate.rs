// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact integer `PositiveRationalTenFemtoseconds` roofline speed and `256 B`-aligned byte-size
//! Passthrough gate (`Core Rule 1` & `Rule #1`).
//!
//! Backed formally by:
//! - `BitLock.VulkanPortableRuntime.PosRat10fs`
//! - `BitLock.NextGenLosslessOperational.posrat10fs_roofline_gate_sound`
//!
//! Zero floats (`u128` exact GCD reduction and cross-multiplication only).
//!
//! Used by: `column_shift.rs`, `quantize_model.rs`.
//! Calls: `binary_format::align_up_256`.

use crate::next_gen_codec::binary_format::align_up_256;

/// Exact Euclidean greatest common divisor for `u128` (`0` floats; returns `1` when both inputs are `0`).
#[inline]
fn gcd_u128(mut dividend: u128, mut divisor: u128) -> u128 {
    while divisor != 0 {
        let remainder = dividend % divisor;
        dividend = divisor;
        divisor = remainder;
    }
    if dividend == 0 {
        1
    } else {
        dividend
    }
}

/// Exact `128 x 128 -> 256`-bit unsigned integer product `(high_u128, low_u128)` (`0` floats, `0` overflow).
#[inline]
fn mul_u128_wide(left_value: u128, right_value: u128) -> (u128, u128) {
    let left_low = left_value as u64 as u128;
    let left_high = left_value >> 64;
    let right_low = right_value as u64 as u128;
    let right_high = right_value >> 64;

    let low_low = left_low * right_low;
    let low_high = left_low * right_high;
    let high_low = left_high * right_low;
    let high_high = left_high * right_high;

    let middle_sum = (low_low >> 64) + (low_high as u64 as u128) + (high_low as u64 as u128);
    let product_low = (low_low & 0xFFFF_FFFF_FFFF_FFFF) | (middle_sum << 64);
    let product_high = high_high + (low_high >> 64) + (high_low >> 64) + (middle_sum >> 64);
    (product_high, product_low)
}

/// Exact positive rational in `10`-femtosecond units (`num / den`, `den > 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositiveRationalTenFemtoseconds {
    pub num: u128,
    pub den: u128,
}

impl PositiveRationalTenFemtoseconds {
    pub const fn new(num: u128, den: u128) -> Self {
        Self {
            num,
            den: if den == 0 { 1 } else { den },
        }
    }

    /// Reduce `num / den` by `gcd(num, den)` (`den == 0` coerced to `1`) to keep terms compact.
    #[inline]
    pub fn reduced(self) -> Self {
        let safe_den = self.den.max(1);
        if self.num == 0 {
            return Self { num: 0, den: 1 };
        }
        let divisor = gcd_u128(self.num, safe_den);
        Self {
            num: self.num / divisor,
            den: safe_den / divisor,
        }
    }

    /// Exact `self <= other` via same-denominator fast path or exact `256`-bit cross-multiplication (`0` floats).
    #[inline]
    pub fn le(self, other: Self) -> bool {
        let left_den = self.den.max(1);
        let right_den = other.den.max(1);
        if left_den == right_den {
            return self.num <= other.num;
        }
        mul_u128_wide(self.num, right_den) <= mul_u128_wide(other.num, left_den)
    }

    /// Exact `self < other` via same-denominator fast path or exact `256`-bit cross-multiplication (`0` floats).
    #[inline]
    pub fn lt(self, other: Self) -> bool {
        let left_den = self.den.max(1);
        let right_den = other.den.max(1);
        if left_den == right_den {
            return self.num < other.num;
        }
        mul_u128_wide(self.num, right_den) < mul_u128_wide(other.num, left_den)
    }

    /// Exact addition `self + other` factoring `gcd(left_den, right_den)` before scaling to prevent
    /// premature `u128` denominator overflow.
    #[inline]
    pub fn add(self, other: Self) -> Self {
        let left_den = self.den.max(1);
        let right_den = other.den.max(1);
        if left_den == right_den {
            return Self {
                num: self.num.saturating_add(other.num),
                den: left_den,
            }
            .reduced();
        }
        let common_divisor = gcd_u128(left_den, right_den);
        let left_scale = right_den / common_divisor;
        let right_scale = left_den / common_divisor;
        Self {
            num: self
                .num
                .saturating_mul(left_scale)
                .saturating_add(other.num.saturating_mul(right_scale)),
            den: left_den.saturating_mul(left_scale),
        }
        .reduced()
    }
}

/// Hardware roofline profile for offline `PositiveRationalTenFemtoseconds` gating (default: AMD RDNA 4 `gfx1201`).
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
    /// Convert byte traffic to exact reduced `PositiveRationalTenFemtoseconds` transfer time
    /// (`bytes * 10^14 / dram_bps`).
    #[inline]
    pub fn bytes_to_latency_10fs(&self, bytes: usize) -> PositiveRationalTenFemtoseconds {
        const TEN_FS_PER_SEC: u128 = 100_000_000_000_000;
        PositiveRationalTenFemtoseconds::new(
            (bytes as u128).saturating_mul(TEN_FS_PER_SEC),
            self.dram_bytes_per_sec,
        )
        .reduced()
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
            .add(PositiveRationalTenFemtoseconds::new(extra_overhead_10fs, 1));
        cand_lat.le(native_lat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_positive_rational_edge_cases_and_wide_ordering() {
        // Zero numerator and direct struct-literal den == 0 normalization:
        let zero_rat = PositiveRationalTenFemtoseconds { num: 0, den: 0 }.reduced();
        assert_eq!(zero_rat, PositiveRationalTenFemtoseconds { num: 0, den: 1 });
        let zero_den_nonzero = PositiveRationalTenFemtoseconds { num: 5, den: 0 }.reduced();
        assert_eq!(
            zero_den_nonzero,
            PositiveRationalTenFemtoseconds { num: 5, den: 1 }
        );
        assert!(zero_rat.lt(zero_den_nonzero));

        // Irreducible u128::MAX cross-multiplication (exact 256-bit product comparison):
        let larger = PositiveRationalTenFemtoseconds::new(u128::MAX, 2);
        let smaller = PositiveRationalTenFemtoseconds::new(u128::MAX, 7);
        assert!(!larger.le(smaller));
        assert!(smaller.lt(larger));
        assert!(smaller.le(larger));
        assert!(larger.le(larger));
        assert!(!larger.lt(larger));

        // Shared-factor add avoids premature u128 denominator overflow:
        let first = PositiveRationalTenFemtoseconds::new(1, 200_000_000_000_000_000_000);
        let second = PositiveRationalTenFemtoseconds::new(1, 300_000_000_000_000_000_000);
        let sum = first.add(second);
        assert_eq!(
            sum,
            PositiveRationalTenFemtoseconds::new(1, 120_000_000_000_000_000_000)
        );
    }
}
