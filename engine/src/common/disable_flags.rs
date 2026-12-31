// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Compatibility-only disabled output data-type bitmask, CLI/YAML boolean flags, and environment parsers.
//!
//! Retained solely for locked integration test harnesses (`engine/tests/cli_and_abi_integration.rs`
//! and `scripts/common/engine_runner_cli.py`). Active BitLock v0.6.0 codecs and the Vulkan runtime
//! do not filter on `DisabledDtypesMask` — they automatically select the best lossless codec or
//! verbatim `Passthrough`.
//!
//! Defines the 9-bit `DisabledDtypesMask` shared across the CLI flag parser, YAML parser, and
//! Python compatibility mirror (`integrations/bitlock/options.py`), honoring all 10 legacy CLI
//! `--disable-*` flags (`--disable-fp4`, `--disable-int4`, `--disable-sparse-int4`,
//! `--disable-dense-int4`, `--disable-fp8`, `--disable-int8`, `--disable-bf16`, `--disable-fp16`,
//! `--disable-fp32`, `--disable-f64`).
//!
//! Used by: `crate::cli::{yaml_config, args, commands_quantize, commands_bench, commands_emit_configs}`,
//! `crate::common`, and locked `engine/tests/cli_and_abi_integration.rs`.
//! Calls: `crate::common::hardware_specs::arch_has_native_fp4_tensor_cores` and standard library
//! string/environment utilities.

use crate::common::hardware_specs::arch_has_native_fp4_tensor_cores;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Bit 0 (`1 << 0`): Disable 4-bit floating-point (`NVFP4` / `E2M1` / `NF4`) output encodings.
/// Used by: `DisabledDtypesMask::FP4` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_FP4: u32 = 1 << 0;

/// Bit 1 (`1 << 1`): Disable structured 2-of-4 sparse 4-bit signed integer (`Sparse-INT4`) output encodings.
/// Used by: `DisabledDtypesMask::SPARSE_INT4` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_SPARSE_INT4: u32 = 1 << 1;

/// Bit 2 (`1 << 2`): Disable dense 4-bit integer (`Dense-INT4` / `Dual-INT4`) output encodings.
/// Used by: `DisabledDtypesMask::DENSE_INT4` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_DENSE_INT4: u32 = 1 << 2;

/// Combined mask (`DISABLE_SPARSE_INT4 | DISABLE_DENSE_INT4`) disabling all 4-bit integer encodings (`--disable-int4`).
/// Used by: `DisabledDtypesMask::INT4` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_INT4: u32 = DISABLE_SPARSE_INT4 | DISABLE_DENSE_INT4;

/// Bit 3 (`1 << 3`): Disable 8-bit floating-point (`F8_E4M3` / `F8_E5M2`) output encodings.
/// Used by: `DisabledDtypesMask::FP8` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_FP8: u32 = 1 << 3;

/// Bit 4 (`1 << 4`): Disable 8-bit integer (`I8` / `U8`) output encodings.
/// Used by: `DisabledDtypesMask::INT8` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_INT8: u32 = 1 << 4;

/// Bit 5 (`1 << 5`): Disable 16-bit brain floating-point (`BF16`) output encodings.
/// Used by: `DisabledDtypesMask::BF16` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_BF16: u32 = 1 << 5;

/// Bit 6 (`1 << 6`): Disable 16-bit IEEE-754 half-precision (`FP16`) output encodings.
/// Used by: `DisabledDtypesMask::FP16` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_FP16: u32 = 1 << 6;

/// Bit 7 (`1 << 7`): Disable 32-bit IEEE-754 single-precision (`FP32`) output encodings.
/// Used by: `DisabledDtypesMask::FP32` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_FP32: u32 = 1 << 7;

/// Bit 8 (`1 << 8`): Disable 64-bit IEEE-754 double-precision (`FP64`) output encodings.
/// Used by: `DisabledDtypesMask::F64` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_F64: u32 = 1 << 8;

/// Transparent `u32` compatibility bitmask for legacy disabled output data-type flags.
///
/// Notice `SPARSE_INT4` (`1 << 1`) and `DENSE_INT4` (`1 << 2`) are independent bits so callers
/// can represent sparse INT4 and dense INT4 separately, while `INT4` sets both bits simultaneously.
/// Compatibility-only: active codecs and the Vulkan runtime do not filter on this mask.
///
/// Used by: Compatibility CLI flag resolvers, YAML parsers, and locked integration tests.
/// Calls: `std::env::var`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, Pod, Zeroable)]
pub struct DisabledDtypesMask(pub u32);

impl DisabledDtypesMask {
    /// Empty mask (`0`): all output data types permitted.
    pub const NONE: Self = Self(0);
    /// Bit 0 (`1 << 0`): 4-bit floating-point (`FP4`).
    pub const FP4: u32 = DISABLE_FP4;
    /// Bit 1 (`1 << 1`): 2-of-4 sparse 4-bit integer (`Sparse-INT4`).
    pub const SPARSE_INT4: u32 = DISABLE_SPARSE_INT4;
    /// Bit 2 (`1 << 2`): dense 4-bit integer (`Dense-INT4`).
    pub const DENSE_INT4: u32 = DISABLE_DENSE_INT4;
    /// Bits 1 and 2 (`(1 << 1) | (1 << 2)`): all 4-bit integer tiers (`INT4`).
    pub const INT4: u32 = DISABLE_INT4;
    /// Bit 3 (`1 << 3`): 8-bit floating-point (`FP8`).
    pub const FP8: u32 = DISABLE_FP8;
    /// Bit 4 (`1 << 4`): 8-bit integer (`INT8`).
    pub const INT8: u32 = DISABLE_INT8;
    /// Bit 5 (`1 << 5`): 16-bit brain floating-point (`BF16`).
    pub const BF16: u32 = DISABLE_BF16;
    /// Bit 6 (`1 << 6`): 16-bit half-precision floating-point (`FP16`).
    pub const FP16: u32 = DISABLE_FP16;
    /// Bit 7 (`1 << 7`): 32-bit single-precision floating-point (`FP32`).
    pub const FP32: u32 = DISABLE_FP32;
    /// Bit 8 (`1 << 8`): 64-bit double-precision floating-point (`FP64`).
    pub const F64: u32 = DISABLE_F64;

    /// Return a new mask with `bit` bitwise-ORed into `self`.
    ///
    /// Used by: Fluent mask builders in unit tests.
    /// Calls: None.
    #[inline]
    pub const fn with_flag(self, bit: u32) -> Self {
        Self(self.0 | bit)
    }

    /// Set `bit` in-place inside `self`.
    ///
    /// Used by: `DisabledDtypesMask::from_csv`.
    /// Calls: None.
    #[inline]
    pub fn set(&mut self, bit: u32) {
        self.0 |= bit;
    }

    /// Return `true` if any bit in `bit` is set in `self`.
    ///
    /// Used by: Individual flag inspectors.
    /// Calls: None.
    #[inline]
    pub const fn has(self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }

    /// Return `true` when 4-bit floating-point (`FP4` / `NVFP4` / `NF4`) output is allowed.
    /// Used by: `allows_dtype_code`, `to_disabled_names`, and codec tier selectors.
    /// Calls: None.
    #[inline]
    pub const fn allows_fp4(self) -> bool {
        (self.0 & Self::FP4) == 0
    }

    /// Return `true` when 2-of-4 sparse 4-bit integer (`Sparse-INT4`) output is allowed.
    /// Used by: `allows_int4_any`, `to_disabled_names`, and codec tier selectors.
    /// Calls: None.
    #[inline]
    pub const fn allows_sparse_int4(self) -> bool {
        (self.0 & Self::SPARSE_INT4) == 0
    }

    /// Return `true` when dense 4-bit integer (`Dense-INT4` / `Dual-INT4`) output is allowed.
    /// Used by: `allows_int4_any`, `allows_dtype_code`, `to_disabled_names`, and codec tier selectors.
    /// Calls: None.
    #[inline]
    pub const fn allows_dense_int4(self) -> bool {
        (self.0 & Self::DENSE_INT4) == 0
    }

    /// Return `true` when at least one 4-bit integer family (sparse or dense) is allowed.
    /// Used by: Codec preconditioning gates.
    /// Calls: `allows_sparse_int4`, `allows_dense_int4`.
    #[inline]
    pub const fn allows_int4_any(self) -> bool {
        self.allows_sparse_int4() || self.allows_dense_int4()
    }

    /// Return `true` when 8-bit floating-point (`FP8`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_fp8(self) -> bool {
        (self.0 & Self::FP8) == 0
    }

    /// Return `true` when 8-bit integer (`INT8`) output is allowed.
    /// Used by: `allows_dtype_code`, `to_disabled_names`, and codec tier selectors.
    /// Calls: None.
    #[inline]
    pub const fn allows_int8(self) -> bool {
        (self.0 & Self::INT8) == 0
    }

    /// Return `true` when 16-bit brain floating-point (`BF16`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_bf16(self) -> bool {
        (self.0 & Self::BF16) == 0
    }

    /// Return `true` when 16-bit half-precision floating-point (`FP16`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_fp16(self) -> bool {
        (self.0 & Self::FP16) == 0
    }

    /// Return `true` when 32-bit single-precision floating-point (`FP32`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_fp32(self) -> bool {
        (self.0 & Self::FP32) == 0
    }

    /// Return `true` when 64-bit double-precision floating-point (`FP64`) output is allowed.
    /// Used by: `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_f64(self) -> bool {
        (self.0 & Self::F64) == 0
    }

    /// Parse a comma-, semicolon-, or whitespace-delimited list of disabled data-type names into a `DisabledDtypesMask`.
    ///
    /// Returns an `Err` naming the unrecognized token if an invalid label is supplied.
    ///
    /// Used by: `parse_disabled_dtypes_csv`, `parse_disabled_dtypes_flags`, and `from_env`.
    /// Calls: `DisabledDtypesMask::set`.
    pub fn from_csv(csv: &str) -> Result<Self, String> {
        let mut mask = Self::NONE;
        for raw_tok in csv.split([',', ';', ' ']) {
            let tok = raw_tok.trim().to_ascii_lowercase();
            if tok.is_empty() || tok == "none" {
                continue;
            }
            match tok.as_str() {
                "fp4" | "nvfp4" | "e2m1" | "nf4" | "f4" => mask.set(Self::FP4),
                "int4" | "i4" | "u4" | "uint4" => mask.set(Self::INT4),
                "sparse-int4" | "sparse_int4" | "sparse-i4" | "sparse_i4" | "2of4" | "2:4" => {
                    mask.set(Self::SPARSE_INT4)
                }
                "dense-int4" | "dense_int4" | "dense-i4" | "dual-int4" | "dual_int4" => {
                    mask.set(Self::DENSE_INT4)
                }
                "fp8" | "f8" | "e4m3" | "e5m2" | "f8_e4m3" | "f8_e5m2" | "ue4m3" => {
                    mask.set(Self::FP8)
                }
                "int8" | "i8" | "u8" | "uint8" => mask.set(Self::INT8),
                "bf16" | "bfloat16" => mask.set(Self::BF16),
                "fp16" | "f16" | "float16" | "half" => mask.set(Self::FP16),
                "fp32" | "f32" | "float32" | "float" => mask.set(Self::FP32),
                "fp64" | "f64" | "float64" | "double" => mask.set(Self::F64),
                _ => return Err(format!("unknown dtype in disable-dtypes: '{}'", raw_tok.trim())),
            }
        }
        Ok(mask)
    }

    /// Read and parse `BITLOCK_DISABLE_DTYPES` from the process environment.
    ///
    /// Used by: `parse_disabled_dtypes_flags` and `crate::cli::args::CommonFlags::resolve_disabled_mask`.
    /// Calls: `std::env::var`, `DisabledDtypesMask::from_csv`.
    pub fn from_env() -> Result<Self, String> {
        match std::env::var("BITLOCK_DISABLE_DTYPES") {
            Ok(v) if !v.trim().is_empty() => Self::from_csv(&v),
            Ok(_) | Err(std::env::VarError::NotPresent) => Ok(Self::NONE),
            Err(e) => Err(format!("failed reading BITLOCK_DISABLE_DTYPES: {}", e)),
        }
    }

    /// Read and parse `BITLOCK_ENABLE_DTYPES` from the process environment.
    ///
    /// Used by: `crate::cli::args::CommonFlags::resolve_disabled_mask` to clear architecture-default `DISABLE_FP4` bits.
    /// Calls: `std::env::var`, `DisabledDtypesMask::from_csv`.
    pub fn from_enable_env() -> Result<Self, String> {
        match std::env::var("BITLOCK_ENABLE_DTYPES") {
            Ok(v) if !v.trim().is_empty() => Self::from_csv(&v),
            Ok(_) | Err(std::env::VarError::NotPresent) => Ok(Self::NONE),
            Err(e) => Err(format!("failed reading BITLOCK_ENABLE_DTYPES: {}", e)),
        }
    }

    /// Format this bitmask as canonical ordered lowercase string tokens (`"fp4"`, `"int4"` or `"sparse-int4"`/`"dense-int4"`, etc.).
    ///
    /// Used by: `disabled_dtypes_names`.
    /// Calls: `allows_*` predicates.
    pub fn to_disabled_names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if !self.allows_fp4() {
            out.push("fp4");
        }
        if (self.0 & Self::INT4) == Self::INT4 {
            out.push("int4");
        } else {
            if !self.allows_sparse_int4() {
                out.push("sparse-int4");
            }
            if !self.allows_dense_int4() {
                out.push("dense-int4");
            }
        }
        if !self.allows_fp8() {
            out.push("fp8");
        }
        if !self.allows_int8() {
            out.push("int8");
        }
        if !self.allows_bf16() {
            out.push("bf16");
        }
        if !self.allows_fp16() {
            out.push("fp16");
        }
        if !self.allows_fp32() {
            out.push("fp32");
        }
        if !self.allows_f64() {
            out.push("f64");
        }
        out
    }
}

/// Structured boolean toggle set for all 10 `--disable-*` / YAML `disable:` options.
///
/// Used by: `crate::cli::yaml_config::BitLockYamlConfig`, `crate::cli::args::CommonFlags`, and `crate::config_yaml`.
/// Calls: `DisabledDtypesMask` conversion helpers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DisableConfig {
    /// Disable 4-bit floating-point (`fp4`).
    pub fp4: bool,
    /// Disable both sparse and dense 4-bit integer (`int4`).
    pub int4: bool,
    /// Disable 2-of-4 sparse 4-bit integer (`sparse-int4`).
    pub sparse_int4: bool,
    /// Disable dense 4-bit integer (`dense-int4`).
    pub dense_int4: bool,
    /// Disable 8-bit floating-point (`fp8`).
    pub fp8: bool,
    /// Disable 8-bit integer (`int8`).
    pub int8: bool,
    /// Disable 16-bit brain floating-point (`bf16`).
    pub bf16: bool,
    /// Disable 16-bit IEEE-754 half-precision floating-point (`fp16`).
    pub fp16: bool,
    /// Disable 32-bit IEEE-754 single-precision floating-point (`fp32`).
    pub fp32: bool,
    /// Disable 64-bit IEEE-754 double-precision floating-point (`f64`).
    pub f64: bool,
}

impl DisableConfig {
    /// Return the 10 `(canonical_name, is_disabled)` pairs in deterministic CLI/YAML order.
    ///
    /// Used by: `to_disabled_tokens` and `crate::cli::args::CommonFlags::resolve_disabled_mask`.
    /// Calls: None.
    #[inline]
    pub const fn as_flag_pairs(&self) -> [(&'static str, bool); 10] {
        [
            ("fp4", self.fp4),
            ("int4", self.int4),
            ("sparse-int4", self.sparse_int4),
            ("dense-int4", self.dense_int4),
            ("fp8", self.fp8),
            ("int8", self.int8),
            ("bf16", self.bf16),
            ("fp16", self.fp16),
            ("fp32", self.fp32),
            ("f64", self.f64),
        ]
    }

    /// Merge boolean `disable:` toggles with `extra_csv` strings into deduplicated canonical hyphenated tokens.
    ///
    /// Used by: `crate::cli::yaml_config` tests and external configuration serializers.
    /// Calls: `DisableConfig::as_flag_pairs`.
    pub fn to_disabled_tokens(&self, extra_csv: &[String]) -> Vec<String> {
        let mut out = Vec::new();
        for (name, flag) in self.as_flag_pairs() {
            if flag {
                out.push(name.to_string());
            }
        }
        for raw in extra_csv {
            for part in raw.split(',') {
                let s = part.trim().to_ascii_lowercase().replace('_', "-");
                if !s.is_empty() && !out.iter().any(|existing| existing == &s) {
                    out.push(s);
                }
            }
        }
        out
    }

    /// Convert all `true` toggles in this `DisableConfig` into their corresponding `DISABLE_*` bitmask (`false` stays neutral `0`).
    ///
    /// Used by: `crate::cli::args::CommonFlags::apply_yaml` for both `disable:` and `enable:` YAML sections.
    /// Calls: None.
    #[inline]
    pub const fn to_mask(&self) -> u32 {
        let mut m = 0u32;
        if self.fp4 {
            m |= DISABLE_FP4;
        }
        if self.int4 {
            m |= DISABLE_INT4;
        }
        if self.sparse_int4 {
            m |= DISABLE_SPARSE_INT4;
        }
        if self.dense_int4 {
            m |= DISABLE_DENSE_INT4;
        }
        if self.fp8 {
            m |= DISABLE_FP8;
        }
        if self.int8 {
            m |= DISABLE_INT8;
        }
        if self.bf16 {
            m |= DISABLE_BF16;
        }
        if self.fp16 {
            m |= DISABLE_FP16;
        }
        if self.fp32 {
            m |= DISABLE_FP32;
        }
        if self.f64 {
            m |= DISABLE_F64;
        }
        m
    }
}

/// Canonical `(cli_name, disable_bit)` lookup table across all 10 user-configurable data-type toggles.
///
/// Used by: `crate::cli::args::CommonFlags::try_consume` and `crate::cli::yaml_config::parse_yaml_str`.
/// Calls: None.
pub const CANONICAL_DTYPE_FLAG_BITS: [(&str, u32); 10] = [
    ("fp4", DISABLE_FP4),
    ("int4", DISABLE_INT4),
    ("sparse-int4", DISABLE_SPARSE_INT4),
    ("dense-int4", DISABLE_DENSE_INT4),
    ("fp8", DISABLE_FP8),
    ("int8", DISABLE_INT8),
    ("bf16", DISABLE_BF16),
    ("fp16", DISABLE_FP16),
    ("fp32", DISABLE_FP32),
    ("f64", DISABLE_F64),
];

/// Return the default disabled-dtype bitmask for `target_arch`: `0` on compiler-verified native-`FP4`
/// Tensor/Matrix-Core targets (`gfx950`, `gfx1250`, `gfx1251`, Blackwell `sm_100`/`sm_120`), and
/// `DISABLE_FP4` (`1 << 0`) on `gfx120x` (`gfx1200`/`gfx1201`), `gfx942`, `cpu`, `vulkan`, `None`, and all other arches.
///
/// Used by: `resolve_disabled_mask_for_arch` and unit/CLI tests.
/// Calls: `arch_has_native_fp4_tensor_cores`.
#[inline]
pub fn default_disabled_mask_for_arch(target_arch: Option<&str>) -> u32 {
    if arch_has_native_fp4_tensor_cores(target_arch) {
        0
    } else {
        DISABLE_FP4
    }
}

/// Resolve the effective disabled-dtype bitmask for `target_arch`, applying environment (`BITLOCK_ENABLE_DTYPES` /
/// `BITLOCK_DISABLE_DTYPES`), YAML (`enable:` / `disable:`), and command-line (`--fp4=true` / `--enable-*` /
/// `--disable-*`) overrides in increasing precedence order.
///
/// Exactness: Starts from `default_disabled_mask_for_arch(target_arch)`, then applies `&= !enable` followed by
/// `|= disable` at each layer (`env -> yaml -> cli`) so explicit `--fp4=true` or `enable.fp4: true` clears
/// `DISABLE_FP4` on `gfx1201`, while `--fp4=false` or `--disable-fp4` sets `DISABLE_FP4` even on `gfx950`/`gfx1250`.
///
/// Used by: `crate::cli::args::CommonFlags::resolve_disabled_mask` and unit/integration tests.
/// Calls: `default_disabled_mask_for_arch`.
#[inline]
pub fn resolve_disabled_mask_for_arch(
    target_arch: Option<&str>,
    env_disable: u32,
    env_enable: u32,
    yaml_disable: u32,
    yaml_enable: u32,
    cli_disable: u32,
    cli_enable: u32,
) -> u32 {
    let mut mask = default_disabled_mask_for_arch(target_arch);
    mask &= !env_enable;
    mask |= env_disable;
    mask &= !yaml_enable;
    mask |= yaml_disable;
    mask &= !cli_enable;
    mask |= cli_disable;
    mask
}

/// Parse a CSV string of disabled data-type labels into a raw `u32` bitmask, returning `Err` on unknown names.
///
/// Used by: CLI flag validation and integration tests.
/// Calls: `DisabledDtypesMask::from_csv`.
#[inline]
pub fn parse_disabled_dtypes_csv(csv: &str) -> Result<u32, String> {
    DisabledDtypesMask::from_csv(csv).map(|m| m.0)
}

/// Parse a CSV string of disabled data-type labels into a raw `u32` bitmask, returning `0` on parse error (C-ABI semantics).
///
/// Used by: `effective_disabled_dtypes_mask` and lossy CSV parsing callers.
/// Calls: `DisabledDtypesMask::from_csv`.
#[inline]
pub fn parse_disabled_dtypes_csv_lossy(csv: &str) -> u32 {
    DisabledDtypesMask::from_csv(csv).map(|m| m.0).unwrap_or(0)
}

/// Combine process environment variable (`BITLOCK_DISABLE_DTYPES`), optional
/// `--disable-dtypes <csv>`, and individual `--disable-*` booleans into a validated `u32` bitmask.
///
/// Used by: `crate::cli::args::CommonFlags::resolve_disabled_mask` and `cli_and_abi_integration.rs`.
/// Calls: `DisabledDtypesMask::from_env`, `DisabledDtypesMask::from_csv`.
pub fn parse_disabled_dtypes_flags(
    cli_csv: Option<&str>,
    individual_flags: &[(&str, bool)],
) -> Result<u32, String> {
    let mut mask = DisabledDtypesMask::from_env()?.0;
    if let Some(csv) = cli_csv {
        mask |= DisabledDtypesMask::from_csv(csv)?.0;
    }
    for &(name, enabled) in individual_flags {
        if enabled {
            mask |= DisabledDtypesMask::from_csv(name)?.0;
        }
    }
    Ok(mask)
}

/// Compute the effective compatibility `u32` disable bitmask by optionally ORing `BITLOCK_DISABLE_DTYPES` into `explicit_mask`.
///
/// Used by: Locked integration tests and compatibility callers.
/// Calls: `parse_disabled_dtypes_csv_lossy`.
pub fn effective_disabled_dtypes_mask(explicit_mask: u32, honor_env: bool) -> u32 {
    let mut mask = explicit_mask;
    if honor_env {
        if let Ok(env_val) = std::env::var("BITLOCK_DISABLE_DTYPES") {
            mask |= parse_disabled_dtypes_csv_lossy(&env_val);
        }
    }
    mask
}

/// Convert a raw `u32` disable bitmask into canonical owned lowercase string names for `config.json` and CLI env propagation.
///
/// Used by: `crate::cli::args::CommonFlags::propagate_runtime_env`, `crate::cli::commands_emit_configs`, and `crate::cli::commands_bench`.
/// Calls: `DisabledDtypesMask::to_disabled_names`.
pub fn disabled_dtypes_names(mask: u32) -> Vec<String> {
    DisabledDtypesMask(mask)
        .to_disabled_names()
        .into_iter()
        .map(|s| s.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decoupled_sparse_and_dense_int4_bits() {
        let m_s = DisabledDtypesMask::from_csv("sparse-int4").unwrap();
        let m_d = DisabledDtypesMask::from_csv("dense-int4").unwrap();
        let m_both = DisabledDtypesMask::from_csv("int4").unwrap();
        assert!(!m_s.allows_sparse_int4() && m_s.allows_dense_int4());
        assert!(m_d.allows_sparse_int4() && !m_d.allows_dense_int4());
        assert_eq!(m_s.0 | m_d.0, m_both.0);
        assert_eq!(disabled_dtypes_names(m_both.0), vec!["int4"]);
    }

    #[test]
    fn test_arch_default_disable_fp4_and_override_precedence() {
        for arch in [None, Some("gfx1200"), Some("gfx1201"), Some("gfx942"), Some("cpu"), Some("vulkan")] {
            assert_eq!(default_disabled_mask_for_arch(arch), DISABLE_FP4);
        }
        for arch in [Some("gfx950"), Some("gfx1250"), Some("gfx1251"), Some("sm_100"), Some("sm_120")] {
            assert_eq!(default_disabled_mask_for_arch(arch), 0);
        }
        // Default on gfx1201 disables FP4; YAML or CLI enable clears it; CLI disable overrides YAML enable.
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx1201"), 0, 0, 0, 0, 0, 0),
            DISABLE_FP4
        );
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx1201"), 0, 0, 0, DISABLE_FP4, 0, 0),
            0
        );
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx1201"), 0, 0, 0, 0, 0, DISABLE_FP4),
            0
        );
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx1201"), 0, 0, 0, DISABLE_FP4, DISABLE_FP4, 0),
            DISABLE_FP4
        );
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx950"), 0, 0, 0, 0, DISABLE_FP4, 0),
            DISABLE_FP4
        );
    }
}
