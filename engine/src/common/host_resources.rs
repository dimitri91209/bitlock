// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic host CPU and RAM budget auto-detection (`80%` target, pure-integer `u64`/`usize`,
//! zero floats, zero `unsafe`, zero new crates).
//!
//! Respects explicit environment overrides:
//! - `BITLOCK_MAX_CPU_THREADS` or `RAYON_NUM_THREADS` for CPU worker count.
//! - `BITLOCK_MAX_RAM_BYTES` for RAM budget in bytes.
//!
//! Used by: `engine/src/main.rs`, `engine/src/bin/bitlock.rs`, `next_gen_codec::verify_lossless`,
//! `next_gen_codec::quantize_model`, and `next_gen_codec::nvfp4_e2m1_delta4_scales::streaming_ingest`.
//! Calls: Rust `std::thread::available_parallelism`, `std::env`, and `std::fs` (Linux `/proc/meminfo`
//! with clean cross-OS fallback).

/// Compute `80%` of `total` using exact pure-integer arithmetic (zero floats, floor rounding, >= 1 when `total > 0`).
pub fn compute_eighty_percent_u64(total: u64) -> u64 {
    if total == 0 {
        return 0;
    }
    let scaled = ((total as u128) * 80u128 / 100u128) as u64;
    scaled.max(1)
}

/// Detect the target CPU worker thread count (`80%` of logical CPUs, minimum `1`).
///
/// Precedence:
/// 1. `BITLOCK_MAX_CPU_THREADS` (positive decimal integer)
/// 2. `RAYON_NUM_THREADS` (positive decimal integer)
/// 3. `max(1, (available_parallelism() * 80) / 100)`
pub fn detect_target_cpu_threads() -> usize {
    for var_name in ["BITLOCK_MAX_CPU_THREADS", "RAYON_NUM_THREADS"] {
        if let Ok(raw) = std::env::var(var_name) {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed >= 1 {
                    return parsed;
                }
            }
        }
    }
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    compute_eighty_percent_u64(logical_cpus as u64) as usize
}

/// Parse Linux `/proc/meminfo` text for `MemAvailable` (falling back to `MemFree` if absent),
/// returning exact available RAM in bytes (`0` if unparseable).
pub fn parse_proc_meminfo_available_bytes(text: &str) -> u64 {
    let mut mem_free_bytes = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                return kib.saturating_mul(1024);
            }
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            if let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                mem_free_bytes = kib.saturating_mul(1024);
            }
        }
    }
    mem_free_bytes
}

/// Detect available system RAM in bytes using pure `std` (Linux `/proc/meminfo`, safe `8 GiB`
/// fallback on platforms without `/proc/meminfo`).
pub fn detect_available_ram_bytes() -> u64 {
    const FALLBACK_AVAILABLE_RAM_BYTES: u64 = 8u64 * 1024 * 1024 * 1024;
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let avail = parse_proc_meminfo_available_bytes(&text);
            if avail > 0 {
                return avail;
            }
        }
    }
    FALLBACK_AVAILABLE_RAM_BYTES
}

/// Detect the target RAM budget in bytes (`80%` of available system RAM).
///
/// Precedence:
/// 1. `BITLOCK_MAX_RAM_BYTES` (positive decimal integer in bytes)
/// 2. `(detect_available_ram_bytes() * 80) / 100`
pub fn detect_target_ram_budget_bytes() -> u64 {
    if let Ok(raw) = std::env::var("BITLOCK_MAX_RAM_BYTES") {
        if let Ok(parsed) = raw.trim().parse::<u64>() {
            if parsed >= 1 {
                return parsed;
            }
        }
    }
    compute_eighty_percent_u64(detect_available_ram_bytes())
}

/// Initialize the global `rayon` thread pool once using [`detect_target_cpu_threads`].
/// Safe to call multiple times (ignores `ThreadPoolBuildError` if already initialized).
pub fn init_default_rayon_pool() {
    let target_threads = detect_target_cpu_threads();
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(target_threads)
        .build_global();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eighty_percent_cpu_and_ram_math_exact() {
        assert_eq!(compute_eighty_percent_u64(0), 0);
        assert_eq!(compute_eighty_percent_u64(1), 1);
        assert_eq!(compute_eighty_percent_u64(4), 3);
        assert_eq!(compute_eighty_percent_u64(8), 6);
        assert_eq!(compute_eighty_percent_u64(16), 12);
        assert_eq!(compute_eighty_percent_u64(32), 25);
        assert_eq!(compute_eighty_percent_u64(64), 51);
        assert_eq!(compute_eighty_percent_u64(100), 80);

        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(compute_eighty_percent_u64(100 * gib), 80 * gib);

        let sample_meminfo = "MemTotal:       98304000 kB\nMemFree:        12345678 kB\nMemAvailable:   83886080 kB\n";
        assert_eq!(parse_proc_meminfo_available_bytes(sample_meminfo), 80 * gib);

        let fallback_meminfo = "MemTotal:       16777216 kB\nMemFree:         2097152 kB\n";
        assert_eq!(parse_proc_meminfo_available_bytes(fallback_meminfo), 2 * gib);
        assert_eq!(parse_proc_meminfo_available_bytes(""), 0);

        assert!(detect_target_cpu_threads() >= 1);
        assert!(detect_target_ram_budget_bytes() >= 1);
    }
}
