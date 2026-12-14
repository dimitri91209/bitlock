// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Hardware peak-throughput constants, cache specifications, and kernel bandwidth/throughput calculators.
//!
//! Defines the single canonical table of AMD Radeon DNA 4 (`gfx1201`) and Compute DNA (`gfx942`/`gfx950`)
//! Matrix-Core peak tera-operations per second (`TOPS`), tera-floating-point operations per second (`TFLOPS`),
//! effective memory bandwidth, Infinity Cache capacity, wavefront lane counts, and benchmark throughput formulas.
//!
//! Used by: `crate::common::disable_flags`, `crate::backends::hip::driver_ffi`,
//! `crate::verification::backend_bench_runner`, quantization cascade roofline selectors, and parity tests.
//! Calls: `std::env` and `std::fs` (for host GPU architecture discovery) plus pure arithmetic.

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

/// Peak dense 8-bit integer (`v_wmma_i32_16x16x16_iu8`) throughput on AMD RDNA 4 (`382.8 TOPS`).
/// Used by: Matrix-Core roofline estimators.
/// Calls: None (constant).
pub const RDNA4_PEAK_TOPS_DENSE_INT8: f64 = 382.8;

/// Peak dense 16-bit brain floating-point (`BF16`) Matrix-Core throughput on AMD RDNA 4 (`191.4 TFLOPS`).
/// Used by: `rdna4_v3_tier_peak_tops` and `rdna4_legacy_tier_peak_tops`.
/// Calls: None (constant).
pub const RDNA4_PEAK_TFLOPS_BF16: f64 = 191.4;

/// Peak dense 16-bit IEEE-754 half-precision (`FP16`) Matrix-Core throughput on AMD RDNA 4 (`191.4 TFLOPS`).
/// Used by: `rdna4_v3_tier_peak_tops`.
/// Calls: None (constant).
pub const RDNA4_PEAK_TFLOPS_FP16: f64 = 191.4;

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

/// Number of physical Workgroup Processors (`32` WGPs = `64` Compute Units) on AMD RDNA 4 `gfx1201`.
/// Used by: Split-K and grouped Mixture-of-Experts grid occupancy schedulers.
/// Calls: None (constant).
pub const RDNA4_WGP_COUNT: u32 = 32;

/// Hardware wavefront width in lanes on AMD RDNA 4 (`gfx1201` / `gfx1200` `wave32`).
/// Used by: Tile swizzlers and wavefront launch dimensions.
/// Calls: None (constant).
pub const RDNA4_WAVEFRONT_LANES: usize = 32;

/// Hardware wavefront width in lanes on AMD Instinct CDNA 3/4 (`gfx942` / `gfx950` `wave64`).
/// Used by: CDNA Matrix-Core launch dimensions.
/// Calls: None (constant).
pub const CDNA_WAVEFRONT_LANES: usize = 64;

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
/// `LSI4_TARGET_ARCH` environment overrides first before scanning KFD sysfs topology nodes.
///
/// Used by: `crate::cli::args::CommonFlags::resolve_disabled_mask`.
/// Calls: `std::env::var`, `detect_kfd_sysfs_gfx_arch`.
pub fn detect_host_gpu_arch() -> Option<String> {
    for key in ["BITLOCK_TARGET_ARCH", "LSI4_TARGET_ARCH"] {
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
}
