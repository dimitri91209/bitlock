// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Hardware peak-throughput constants, cache specifications, and kernel bandwidth/throughput calculators.
//!
//! Defines the single canonical table of AMD Radeon DNA 4 (`gfx1201`) and Compute DNA (`gfx942`/`gfx950`)
//! Matrix-Core peak tera-operations per second (`TOPS`), tera-floating-point operations per second (`TFLOPS`),
//! effective memory bandwidth, Infinity Cache capacity, wavefront lane counts, and benchmark throughput formulas.
//!
//! Used by: `crate::common::disable_flags`, `crate::backends::hip::driver_ffi`,
//! `crate::backends::vulkan::device_caps`, `crate::next_gen_runtime::vulkan_context`,
//! `crate::cli`, `crate::serve`, `crate::verification::backend_bench_runner`,
//! quantization cascade roofline selectors, and parity tests.
//! Calls: `std::env`, `std::fs`, `std::sync::atomic` plus pure arithmetic.

use std::sync::atomic::{AtomicU32, Ordering};

/// Default estimated Compute Unit count for discrete Vulkan GPUs when no explicit override is set
/// (Vulkan exposes no standard API to query AMD CU / NVIDIA SM / Intel Xe-Core count).
/// Used by: `crate::backends::vulkan::device_caps`, `crate::next_gen_runtime::vulkan_context`,
/// `crate::cli`, and `crate::serve`.
/// Calls: None (constant).
pub const DEFAULT_DISCRETE_COMPUTE_UNITS: u32 = 64;

/// Default estimated Compute Unit count for integrated Vulkan GPUs (`VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`).
/// Used by: `crate::backends::vulkan::device_caps` and `crate::next_gen_runtime::vulkan_context`.
/// Calls: None (constant).
pub const DEFAULT_INTEGRATED_COMPUTE_UNITS: u32 = 16;

/// Upper bound on user-configurable Vulkan Compute Units (`1..=4096`).
/// Used by: `parse_compute_units_spec`, `set_vulkan_compute_units_override`, CLI, and Web UI validation.
/// Calls: None (constant).
pub const MAX_CONFIGURABLE_COMPUTE_UNITS: u32 = 4096;

/// Process-wide atomic runtime override for Vulkan GPU Compute Units (`0` = auto / unset).
static VULKAN_COMPUTE_UNITS_OVERRIDE: AtomicU32 = AtomicU32::new(0);

/// Parse a `--compute-units` specification string into `Ok(None)` (`"auto"` or `"0"`) or
/// `Ok(Some(n))` for `1..=MAX_CONFIGURABLE_COMPUTE_UNITS`, returning a descriptive error otherwise.
///
/// Used by: `effective_vulkan_compute_units`, `crate::cli`, and `crate::serve`.
/// Calls: `str::trim`, `str::eq_ignore_ascii_case`, `str::parse`.
pub fn parse_compute_units_spec(raw: &str) -> Result<Option<u32>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!(
            "invalid --compute-units value '': expected 'auto', '0', or an integer in 1..={}",
            MAX_CONFIGURABLE_COMPUTE_UNITS
        ));
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let parsed = trimmed.parse::<u32>().map_err(|_| {
        format!(
            "invalid --compute-units value '{}': expected 'auto', '0', or an integer in 1..={}",
            trimmed, MAX_CONFIGURABLE_COMPUTE_UNITS
        )
    })?;
    if parsed == 0 {
        return Ok(None);
    }
    if parsed > MAX_CONFIGURABLE_COMPUTE_UNITS {
        return Err(format!(
            "invalid --compute-units value '{}': must be between 1 and {} (or 'auto')",
            parsed, MAX_CONFIGURABLE_COMPUTE_UNITS
        ));
    }
    Ok(Some(parsed))
}

/// Set or clear the process-wide runtime Vulkan Compute Units override (`None` restores auto/env).
///
/// Used by: `crate::cli`, `crate::serve`, and unit tests.
/// Calls: `AtomicU32::store`.
#[inline]
pub fn set_vulkan_compute_units_override(override_cus: Option<u32>) {
    let encoded = match override_cus {
        Some(n) if n >= 1 => n.min(MAX_CONFIGURABLE_COMPUTE_UNITS),
        _ => 0,
    };
    VULKAN_COMPUTE_UNITS_OVERRIDE.store(encoded, Ordering::Release);
}

/// Read the active process-wide runtime Vulkan Compute Units override (`None` when auto/unset).
///
/// Used by: `effective_vulkan_compute_units`, `crate::cli`, and `crate::serve`.
/// Calls: `AtomicU32::load`.
#[inline]
pub fn vulkan_compute_units_override() -> Option<u32> {
    match VULKAN_COMPUTE_UNITS_OVERRIDE.load(Ordering::Acquire) {
        0 => None,
        n => Some(n),
    }
}

/// Resolve the effective Vulkan Compute Unit count using strict precedence:
/// 1. Process-wide runtime atomic override (`set_vulkan_compute_units_override`),
/// 2. `BITLOCK_COMPUTE_UNITS` environment variable (`"auto"` / `"0"` -> `auto_default`, `1..=4096`),
/// 3. Legacy `BITLOCK_VULKAN_CU_COUNT` environment variable (`1..=4096`),
/// 4. `auto_default` clamped to `1..=MAX_CONFIGURABLE_COMPUTE_UNITS`.
///
/// Used by: `crate::next_gen_runtime::vulkan_context::NextGenVulkanContext::estimated_compute_units`,
/// `crate::cli`, and `crate::serve`.
/// Calls: `vulkan_compute_units_override`, `std::env::var`, `parse_compute_units_spec`.
pub fn effective_vulkan_compute_units(auto_default: u32) -> u32 {
    let clamped_auto = auto_default.clamp(1, MAX_CONFIGURABLE_COMPUTE_UNITS);
    if let Some(override_cus) = vulkan_compute_units_override() {
        return override_cus.clamp(1, MAX_CONFIGURABLE_COMPUTE_UNITS);
    }
    if let Ok(raw) = std::env::var("BITLOCK_COMPUTE_UNITS") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(parsed) = parse_compute_units_spec(trimmed) {
                return parsed.unwrap_or(clamped_auto);
            }
        }
    }
    if let Ok(raw) = std::env::var("BITLOCK_VULKAN_CU_COUNT") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(Some(parsed)) = parse_compute_units_spec(trimmed) {
                return parsed;
            }
        }
    }
    clamped_auto
}

/// Peak 2-of-4 structured sparse 4-bit integer (`v_swmmac_i32_16x16x64_iu4`) throughput on AMD RDNA 4 (`1,531.0 TOPS`).
/// Used by: `rdna4_v3_tier_peak_tops`, `rdna4_legacy_tier_peak_tops`, and cascade roofline gates.
/// Calls: None (constant).
pub const RDNA4_PEAK_TOPS_SPARSE_INT4: f64 = 1531.0;

/// Peak dense 4-bit integer (`v_wmma_i32_16x16x32_iu4`) throughput on AMD RDNA 4 (`765.5 TOPS`).
/// Used by: `rdna4_v3_tier_peak_tops` and `rdna4_legacy_tier_peak_tops`.
/// Calls: None (constant).
pub const RDNA4_PEAK_TOPS_DENSE_INT4: f64 = 765.5;

/// Peak composite 1-dense + 1-sparse 4-bit integer (`FineSlice`, `3` equivalent half-ops) throughput on AMD RDNA 4 (`510.3 TOPS`).
/// Used by: `rdna4_v3_tier_peak_tops`.
/// Calls: None (constant).
pub const RDNA4_PEAK_TOPS_FINESLICE: f64 = 510.3;

/// Peak 2-slice Dual-INT4 or sparse 8-bit integer throughput on AMD RDNA 4 (`382.8 TOPS`).
/// Used by: `rdna4_v3_tier_peak_tops` and `rdna4_legacy_tier_peak_tops`.
/// Calls: None (constant).
pub const RDNA4_PEAK_TOPS_DUAL_INT4: f64 = 382.8;

/// Peak 2-of-4 structured sparse 8-bit integer (`v_swmmac_i32_16x16x32_iu8`) throughput on AMD RDNA 4 (`765.5 TOPS`).
/// Used by: Matrix-Core roofline estimators.
/// Calls: None (constant).
pub const RDNA4_PEAK_TOPS_SPARSE_INT8: f64 = 765.5;

/// Peak dense 16-bit brain floating-point (`BF16`) Matrix-Core throughput on AMD RDNA 4 (`191.4 TFLOPS`).
/// Used by: `rdna4_v3_tier_peak_tops` and `rdna4_legacy_tier_peak_tops`.
/// Calls: None (constant).
pub const RDNA4_PEAK_TFLOPS_BF16: f64 = 191.4;

/// Peak 32-bit single-precision (`FP32`) vector arithmetic logic unit throughput on AMD RDNA 4 (`48.0 TFLOPS`).
/// Used by: `rdna4_v3_tier_peak_tops` and `rdna4_legacy_tier_peak_tops`.
/// Calls: None (constant).
pub const RDNA4_PEAK_TFLOPS_FP32: f64 = 48.0;

/// Peak 64-bit double-precision (`FP64`) vector arithmetic logic unit throughput on AMD RDNA 4 (`3.0 TFLOPS`).
/// Used by: `rdna4_v3_tier_peak_tops` and `rdna4_legacy_tier_peak_tops`.
/// Calls: None (constant).
pub const RDNA4_PEAK_TFLOPS_FP64: f64 = 3.0;

/// Sustained effective GDDR6 device memory read bandwidth on AMD Radeon AI PRO R9700 (`540.0 GB/s`).
/// Used by: Quantization roofline time-per-block comparisons (`bytes / RDNA4_DRAM_BW_EFF_GBPS`).
/// Calls: None (constant).
pub const RDNA4_DRAM_BW_EFF_GBPS: f64 = 540.0;

/// On-die Infinity Cache (L3) capacity on AMD RDNA 4 `gfx1201` (`64 MiB = 67,108,864 bytes`).
/// Used by: Decode activation cache sizing and tile residency heuristics.
/// Calls: None (constant).
pub const RDNA4_INFINITY_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Look up the official AMD RDNA 4 peak throughput (`TOPS` or `TFLOPS`) for a v0.3 cascade tier (`0..=7`).
///
/// Tier `0` (all-zero block, `0` operations) returns `+infinity`.
///
/// Used by: `QuantTierV3::rdna4_peak_tops` and weighted effective throughput statistics.
/// Calls: None (table lookup).
#[inline]
pub const fn rdna4_v3_tier_peak_tops(tier_id: u8) -> f64 {
    match tier_id {
        0 => f64::INFINITY,
        1 => RDNA4_PEAK_TOPS_SPARSE_INT4,
        2 => RDNA4_PEAK_TOPS_DENSE_INT4,
        3 => RDNA4_PEAK_TOPS_FINESLICE,
        4 => RDNA4_PEAK_TOPS_DUAL_INT4,
        5 => RDNA4_PEAK_TFLOPS_BF16,
        6 => RDNA4_PEAK_TFLOPS_FP32,
        _ => RDNA4_PEAK_TFLOPS_FP64,
    }
}

/// Look up the official AMD RDNA 4 peak throughput (`TOPS` or `TFLOPS`) for a legacy v0.2 `QuantTier` (`0..=7`).
///
/// Used by: `QuantTier::rdna4_peak_tops`.
/// Calls: None (table lookup).
#[inline]
pub const fn rdna4_legacy_tier_peak_tops(tier_id: u8) -> f64 {
    match tier_id {
        0 => f64::INFINITY,
        1 => RDNA4_PEAK_TOPS_SPARSE_INT4,
        2 => RDNA4_PEAK_TOPS_DENSE_INT4,
        3 => RDNA4_PEAK_TOPS_DUAL_INT4,
        4 => RDNA4_PEAK_TFLOPS_BF16,
        5 => RDNA4_PEAK_TFLOPS_FP32,
        _ => RDNA4_PEAK_TFLOPS_FP64,
    }
}

/// Compute effective memory bandwidth in gigabytes per second (`10^9` bytes/s) from `bytes` transferred in `ms` milliseconds.
///
/// Mathematical exactness: `(bytes / (ms * 10^-3)) / 10^9 == bytes / (ms * 10^6)`, guarding `ms <= 0.0` -> `0.0`.
///
/// Used by: `crate::verification::backend_bench_runner::run_single_backend_verification`.
/// Calls: None (pure floating-point division).
#[inline]
pub fn effective_gbps(bytes: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (bytes as f64) / (ms * 1e6)
    }
}

/// Compute effective general matrix-matrix multiplication throughput in `TFLOPS` (`2 * M * N * K` ops in `ms` milliseconds).
///
/// Mathematical exactness: `(2 * M * N * K) / (ms * 10^-3 * 10^12) == (2 * M * N * K) / (ms * 10^9)`, guarding `ms <= 0.0` -> `0.0`.
///
/// Used by: `crate::verification::backend_bench_runner::run_single_backend_verification`.
/// Calls: None (pure floating-point arithmetic).
#[inline]
pub fn gemm_tflops(m: usize, n: usize, k: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (2.0 * (m as f64) * (n as f64) * (k as f64)) / (ms * 1e9)
    }
}

/// Map a Linux Kernel Fusion Driver (`KFD`) decimal `gfx_target_version` integer onto its canonical
/// AMD `gfx` target string (`120001` -> `"gfx1201"`, `90500` -> `"gfx950"`, `120500` -> `"gfx1250"`, etc.).
///
/// Used by: `detect_kfd_sysfs_gfx_arch` and unit tests.
/// Calls: None.
#[inline]
pub fn format_kfd_gfx_target_version(ver: u64) -> Option<String> {
    if ver == 0 {
        return None;
    }
    match ver {
        120001 => Some("gfx1201".to_string()),
        120000 => Some("gfx1200".to_string()),
        90402 => Some("gfx942".to_string()),
        90500 => Some("gfx950".to_string()),
        120500 => Some("gfx1250".to_string()),
        120501 => Some("gfx1251".to_string()),
        other => {
            let major = other / 10000;
            let minor = (other / 100) % 100;
            let stepping = other % 100;
            if major > 0 {
                Some(format!("gfx{}{:x}{:x}", major, minor, stepping))
            } else {
                None
            }
        }
    }
}

/// Inspect Linux `/sys/class/kfd/kfd/topology/nodes/*/properties` to detect the active AMD GPU
/// target architecture (`gfx1201`, `gfx1200`, `gfx942`, `gfx950`, `gfx1250`, `gfx1251`, etc.).
///
/// Single canonical sysfs KFD topology scanner imported across both `detect_host_gpu_arch` and
/// `crate::backends::hip::driver_ffi::detect_kfd_gfx_arch`.
///
/// Used by: `detect_host_gpu_arch` and `crate::backends::hip::driver_ffi::detect_kfd_gfx_arch`.
/// Calls: `std::fs::read_dir`, `std::fs::read_to_string`, `format_kfd_gfx_target_version`.
pub fn detect_kfd_sysfs_gfx_arch() -> Option<String> {
    let nodes_dir = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()?;
    let mut entries: Vec<_> = nodes_dir.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let prop_path = entry.path().join("properties");
        if let Ok(txt) = std::fs::read_to_string(prop_path) {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("gfx_target_version ") {
                    if let Ok(ver) = rest.trim().parse::<u64>() {
                        if let Some(arch) = format_kfd_gfx_target_version(ver) {
                            return Some(arch);
                        }
                    }
                }
            }
        }
    }
    None
}

/// Detect the target GPU/accelerator architecture, checking explicit `BITLOCK_TARGET_ARCH` and
/// `BITLOCK_TARGET_ARCH` environment overrides first before scanning KFD sysfs topology nodes.
///
/// Used by: `crate::cli::args::CommonFlags::resolve_disabled_mask`.
/// Calls: `std::env::var`, `detect_kfd_sysfs_gfx_arch`.
pub fn detect_host_gpu_arch() -> Option<String> {
    for key in ["BITLOCK_TARGET_ARCH", "BITLOCK_TARGET_ARCH"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    detect_kfd_sysfs_gfx_arch()
}

/// Return `true` ONLY when `arch` has compiler-verified native `FP4` (`NVFP4` / `E2M1`) Tensor or
/// Matrix-Core instructions (`gfx950`, `gfx1250`, `gfx1250-strict`, `gfx1251`, and NVIDIA Blackwell
/// `sm_100`/`sm_100a`/`sm_101`/`sm_103`/`sm_120`/`sm_120a`/`sm_121`).
///
/// Returns `false` on `gfx1200`, `gfx1201` (`gfx120x` RDNA 4), `gfx942` (CDNA 3), `cpu`, `vulkan`,
/// `None`, and all other architectures so `FP4` (`NVFP4`/`NF4`) output encodings default to disabled
/// unless explicitly enabled by the user (`--fp4=true` / `enable.fp4: true`).
///
/// Used by: `crate::common::disable_flags::default_disabled_mask_for_arch` and unit/CLI tests.
/// Calls: `str::trim`, `str::to_ascii_lowercase`, `str::split`.
#[inline]
pub fn arch_has_native_fp4_tensor_cores(arch: Option<&str>) -> bool {
    let Some(raw) = arch else {
        return false;
    };
    let lower = raw.trim().to_ascii_lowercase();
    let base = lower.split(':').next().unwrap_or("").trim();
    matches!(
        base,
        "gfx950"
            | "gfx1250"
            | "gfx1250-strict"
            | "gfx1251"
            | "sm_100"
            | "sm_100a"
            | "sm_101"
            | "sm_103"
            | "sm_120"
            | "sm_120a"
            | "sm_121"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rdna4_peak_constants_consistency() {
        assert_eq!(RDNA4_PEAK_TOPS_SPARSE_INT4, 1531.0);
        assert_eq!(RDNA4_PEAK_TOPS_SPARSE_INT4 / 2.0, RDNA4_PEAK_TOPS_DENSE_INT4);
        assert_eq!(rdna4_v3_tier_peak_tops(1), 1531.0);
        assert_eq!(rdna4_legacy_tier_peak_tops(1), 1531.0);
        assert!((effective_gbps(540_000_000, 1.0) - 540.0).abs() < 1e-9);
        assert!((gemm_tflops(1000, 1000, 1000, 1.0) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn test_arch_has_native_fp4_tensor_cores_and_kfd_mapping() {
        for yes in [
            "gfx950",
            "GFX950:sramecc+:xnack-",
            "gfx1250",
            "gfx1250-strict",
            "gfx1251",
            "sm_100",
            "sm_100a",
            "sm_101",
            "sm_103",
            "sm_120",
            "sm_120a",
            "sm_121",
        ] {
            assert!(
                arch_has_native_fp4_tensor_cores(Some(yes)),
                "expected native FP4 support on {}",
                yes
            );
        }
        for no in [
            None,
            Some(""),
            Some("gfx1200"),
            Some("gfx1201"),
            Some("gfx1201:xnack-"),
            Some("gfx942"),
            Some("gfx942:sramecc+:xnack-"),
            Some("cpu"),
            Some("x86_64"),
            Some("vulkan"),
            Some("sm_90a"),
        ] {
            assert!(
                !arch_has_native_fp4_tensor_cores(no),
                "expected NO native FP4 support on {:?}",
                no
            );
        }
        assert_eq!(format_kfd_gfx_target_version(120001).as_deref(), Some("gfx1201"));
        assert_eq!(format_kfd_gfx_target_version(120000).as_deref(), Some("gfx1200"));
        assert_eq!(format_kfd_gfx_target_version(90402).as_deref(), Some("gfx942"));
        assert_eq!(format_kfd_gfx_target_version(90500).as_deref(), Some("gfx950"));
        assert_eq!(format_kfd_gfx_target_version(120500).as_deref(), Some("gfx1250"));
        assert_eq!(format_kfd_gfx_target_version(120501).as_deref(), Some("gfx1251"));
    }

    #[test]
    fn test_parse_compute_units_spec() {
        assert_eq!(parse_compute_units_spec("auto"), Ok(None));
        assert_eq!(parse_compute_units_spec("  AUTO "), Ok(None));
        assert_eq!(parse_compute_units_spec("0"), Ok(None));
        assert_eq!(parse_compute_units_spec("1"), Ok(Some(1)));
        assert_eq!(parse_compute_units_spec("64"), Ok(Some(64)));
        assert_eq!(
            parse_compute_units_spec("4096"),
            Ok(Some(MAX_CONFIGURABLE_COMPUTE_UNITS))
        );
        assert!(parse_compute_units_spec("").is_err());
        assert!(parse_compute_units_spec("4097").is_err());
        assert!(parse_compute_units_spec("-4").is_err());
        assert!(parse_compute_units_spec("abc").is_err());
    }

    #[test]
    fn test_vulkan_compute_units_override_and_env_precedence() {
        let prev_override = vulkan_compute_units_override();
        let prev_new_env = std::env::var("BITLOCK_COMPUTE_UNITS").ok();
        let prev_legacy_env = std::env::var("BITLOCK_VULKAN_CU_COUNT").ok();

        set_vulkan_compute_units_override(None);
        std::env::remove_var("BITLOCK_COMPUTE_UNITS");
        std::env::remove_var("BITLOCK_VULKAN_CU_COUNT");

        // 1. Auto default fallback.
        assert_eq!(vulkan_compute_units_override(), None);
        assert_eq!(
            effective_vulkan_compute_units(DEFAULT_DISCRETE_COMPUTE_UNITS),
            64
        );
        assert_eq!(
            effective_vulkan_compute_units(DEFAULT_INTEGRATED_COMPUTE_UNITS),
            16
        );

        // 2. Legacy env BITLOCK_VULKAN_CU_COUNT overrides auto_default.
        std::env::set_var("BITLOCK_VULKAN_CU_COUNT", "48");
        assert_eq!(effective_vulkan_compute_units(64), 48);

        // 3. BITLOCK_COMPUTE_UNITS overrides legacy BITLOCK_VULKAN_CU_COUNT.
        std::env::set_var("BITLOCK_COMPUTE_UNITS", "84");
        assert_eq!(effective_vulkan_compute_units(64), 84);
        std::env::set_var("BITLOCK_COMPUTE_UNITS", "auto");
        assert_eq!(effective_vulkan_compute_units(16), 16);

        // 4. Runtime atomic override takes highest precedence over both env vars.
        std::env::set_var("BITLOCK_COMPUTE_UNITS", "84");
        set_vulkan_compute_units_override(Some(128));
        assert_eq!(vulkan_compute_units_override(), Some(128));
        assert_eq!(effective_vulkan_compute_units(64), 128);

        // Clearing runtime override restores env precedence.
        set_vulkan_compute_units_override(None);
        assert_eq!(effective_vulkan_compute_units(64), 84);

        // Restore process state cleanly.
        set_vulkan_compute_units_override(prev_override);
        match prev_new_env {
            Some(v) => std::env::set_var("BITLOCK_COMPUTE_UNITS", v),
            None => std::env::remove_var("BITLOCK_COMPUTE_UNITS"),
        }
        match prev_legacy_env {
            Some(v) => std::env::set_var("BITLOCK_VULKAN_CU_COUNT", v),
            None => std::env::remove_var("BITLOCK_VULKAN_CU_COUNT"),
        }
    }
}
