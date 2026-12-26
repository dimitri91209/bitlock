// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Canonical live C-ABI backend/dtype numeric identifiers, retired lossless accuracy-mode CLI stub,
//! and exact integer reciprocal multiplier helper for GPU convolution dispatch.
//!
//! Ordered top-to-bottom from C-ABI backend preference constants and activation dtype codes to the
//! retired `AccuracyMode` flag parser and the `compute_recip_u32` division-free GPU index helper.
//!
//! Used by: `crate::cli::{args, commands_bench, commands_serve, yaml_config}`,
//! `crate::runtime::model_runner`, `crate::next_gen_runtime::{conv_dispatch, multimodal_tests}`,
//! and `include/bitlock_runtime.h`.
//! Calls: Pure integer arithmetic and `serde` derive macros only.

use serde::{Deserialize, Serialize};

/// Automatic backend preference (`0`): selects the Vulkan pure-integer runtime.
pub const BITLOCK_BACKEND_AUTO: u8 = 0;
/// CPU backend code (`1`, reserved for C-ABI enum compatibility).
pub const BITLOCK_BACKEND_CPU: u8 = 1;
/// AMD ROCm/HIP backend code (`2`, retired in v0.6.0; preserved for explicit error reporting).
pub const BITLOCK_BACKEND_HIP: u8 = 2;
/// Vulkan 1.3+ pure-integer compute backend code (`3`).
pub const BITLOCK_BACKEND_VULKAN: u8 = 3;

/// C-ABI numeric data-type code (`3`) for 16-bit brain floating-point (`BF16`) activations/KV cache.
/// Matches `BitLockModelRunnerInfo::act_dtype` in `include/bitlock_runtime.h`.
pub const BITLOCK_DTYPE_BF16: u8 = 3;
/// C-ABI numeric data-type code (`4`) for 16-bit IEEE-754 half-precision (`FP16`) activations/KV cache.
/// Matches `BitLockModelRunnerInfo::act_dtype` in `include/bitlock_runtime.h`.
pub const BITLOCK_DTYPE_F16: u8 = 4;
/// C-ABI numeric data-type code (`5`) for 32-bit IEEE-754 single-precision (`FP32`) activations/KV cache.
/// Matches `BitLockModelRunnerInfo::act_dtype` in `include/bitlock_runtime.h`.
pub const BITLOCK_DTYPE_F32: u8 = 5;

/// Retired quantization accuracy-mode enum retained strictly so older scripts passing
/// `--accuracy-mode` or `bitlock.yaml` `mode:` remain accepted as lossless no-ops in v0.6.0.
///
/// In BitLock v0.6.0 every checkpoint uses the single canonical `0.0`-ULP lossless `u32` format
/// with native IEEE-754 `NaN`/`Inf` preservation.
///
/// Used by: `crate::cli::{args, yaml_config}`.
/// Calls: `from_u8`, `parse_str`, `as_str`, `is_lossless`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccuracyMode {
    /// Bitwise-exact zero-tolerance lossless encoding (`0`).
    StrictBitwise = 0,
    /// Value-exact `0.0`-ULP lossless encoding (`1`).
    OutputReferred = 1,
}

impl AccuracyMode {
    /// Convert a persisted byte code (`0..=1`) into lossless `AccuracyMode`.
    ///
    /// Used by: CLI and config compatibility helpers.
    /// Calls: None.
    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::StrictBitwise),
            1 => Some(Self::OutputReferred),
            _ => None,
        }
    }

    /// Parse a CLI `--accuracy-mode` or `bitlock.yaml` `mode:` string into lossless `AccuracyMode`.
    ///
    /// Accepts lossless names (`"strict"`, `"lossless"`, `"strict_bitwise"`, `"bitwise_strict"`, `"0"`,
    /// `"compact"`, `"output_referred"`, `"1"`, plus legacy `"bh7"` alias) and rejects unknown modes.
    ///
    /// Used by: `crate::cli::args::CommonFlags::{apply_yaml, try_consume}` and `crate::cli::yaml_config`.
    /// Calls: `str::trim`, `str::to_ascii_lowercase`.
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" | "lossless" | "strict_bitwise" | "strict-bitwise" | "bitwise_strict"
            | "bitwise-strict" | "0" => Ok(Self::StrictBitwise),
            "compact" | "bh7" | "output_referred" | "output-referred" | "output_referred_bh7"
            | "output-referred-bh7" | "1" => Ok(Self::OutputReferred),
            other => Err(format!(
                "unknown or unsupported accuracy mode '{}' (only lossless modes strict|compact|output_referred are supported)",
                other
            )),
        }
    }

    /// Return the canonical metadata string (`"strict"` or `"output_referred"`).
    ///
    /// Used by: CLI/config compatibility callers.
    /// Calls: None.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictBitwise => "strict",
            Self::OutputReferred => "output_referred",
        }
    }

    /// Return `true` (`100%` value-exact `0.0`-ULP lossless guarantee across all supported modes).
    ///
    /// Used by: CLI/config compatibility callers.
    /// Calls: None.
    #[inline]
    pub const fn is_lossless(self) -> bool {
        true
    }
}

/// Compute the exact 32-bit unsigned reciprocal multiplier `min(floor(2^32 / divisor), 2^32 - 1)`
/// matching `proofs/BitLock/Rdna4ConvIm2colEquivalence.lean::divmodRecipCoeff` and GPU
/// division-free `conv_divmod_u32` shaders.
///
/// Exactness: Pure `u64` integer floor division (`(1u64 << 32) / divisor`) with `0` float math;
/// combined with the single-step remainder correction on GPU, reproduces `(n / divisor, n % divisor)`
/// exactly across all 32-bit unsigned numerators `n`.
///
/// Used by: `crate::next_gen_runtime::conv_dispatch` and unit tests.
/// Calls: None.
#[inline]
pub const fn compute_recip_u32(divisor: u32) -> u32 {
    if divisor <= 1 {
        u32::MAX
    } else {
        ((1u64 << 32) / (divisor as u64)) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_recip_u32_exact_divmod() {
        assert_eq!(compute_recip_u32(0), u32::MAX);
        assert_eq!(compute_recip_u32(1), u32::MAX);
        for divisor in [1u32, 2, 3, 7, 14, 196, 1024, 65535, u32::MAX] {
            let recip = compute_recip_u32(divisor);
            for numer in [0u32, 1, 2, 13, 14, 15, 195, 196, 197, 999_999, u32::MAX] {
                let (quot, rem) = if divisor <= 1 {
                    (if divisor == 0 { 0 } else { numer }, 0)
                } else {
                    let mut q0 = (((numer as u64) * (recip as u64)) >> 32) as u32;
                    let mut rem0 = numer.wrapping_sub(q0.wrapping_mul(divisor));
                    if rem0 >= divisor {
                        rem0 -= divisor;
                        q0 += 1;
                    }
                    (q0, rem0)
                };
                if divisor > 0 {
                    assert_eq!(quot, numer / divisor);
                    assert_eq!(rem, numer % divisor);
                }
            }
        }
    }

    #[test]
    fn test_accuracy_mode_stub_and_abi_codes() {
        assert_eq!(BITLOCK_BACKEND_AUTO, 0);
        assert_eq!(BITLOCK_BACKEND_HIP, 2);
        assert_eq!(BITLOCK_BACKEND_VULKAN, 3);
        assert_eq!(BITLOCK_DTYPE_BF16, 3);
        assert_eq!(BITLOCK_DTYPE_F16, 4);
        assert_eq!(BITLOCK_DTYPE_F32, 5);
        assert_eq!(
            AccuracyMode::parse_str("strict").unwrap(),
            AccuracyMode::StrictBitwise
        );
        assert_eq!(
            AccuracyMode::parse_str("compact").unwrap(),
            AccuracyMode::OutputReferred
        );
        assert!(AccuracyMode::StrictBitwise.is_lossless());
        assert!(AccuracyMode::OutputReferred.is_lossless());
        assert!(AccuracyMode::parse_str("lossy").is_err());
    }
}
