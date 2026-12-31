// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic host CPU and RAM budget auto-detection (`80%` target, pure-integer `u64`/`usize`,
//! zero floats, zero `unsafe`, zero new crates).
//!
//! Respects explicit environment overrides (delegated to `crate::common::memory_budget`):
//! - `BITLOCK_THREADS`, `BITLOCK_MAX_CPU_THREADS`, or `RAYON_NUM_THREADS` for CPU worker count.
//! - `BITLOCK_MAX_MEMORY`, `BITLOCK_MEM_MAX`, or `BITLOCK_MAX_RAM_BYTES` for RAM budget.
//!
//! Used by: `engine/src/main.rs`, `engine/src/bin/bitlock.rs`, `common::memory_budget`,
//! `next_gen_codec::quantize_model`, `next_gen_codec::nvfp4_e2m1_delta4_scales::streaming_ingest`,
//! and `next_gen_runtime::{nvfp4_hybrid_cpu_gpu::host_memory_guard, qwen4_hybrid_moe::vram_and_ram_loader}`.
//! Calls: `crate::common::memory_budget`, `rayon::ThreadPoolBuilder`.

/// Compute `80%` of `total` using exact pure-`u64` integer arithmetic (zero floats, zero `u128`,
/// floor rounding, `>= 1` when `total > 0`).
///
/// Exactness: Writing `total = 5 * quotient + remainder` (`0 <= remainder <= 4`),
/// `floor(4 * total / 5) = 4 * quotient + floor(4 * remainder / 5)` with zero `u64` overflow.
pub fn compute_eighty_percent_u64(total: u64) -> u64 {
    if total == 0 {
        return 0;
    }
    let quotient = total / 5;
    let remainder = total % 5;
    quotient
        .saturating_mul(4)
        .saturating_add((remainder * 4) / 5)
        .max(1)
}

/// Detect the target CPU worker thread count (`80%` of logical CPUs, minimum `1`).
///
/// Precedence (via `crate::common::memory_budget::resolve_threads_override_from_env`):
/// 1. `BITLOCK_THREADS` (`"auto"` stops fallback and uses `80%` cap)
/// 2. `BITLOCK_MAX_CPU_THREADS`
/// 3. `RAYON_NUM_THREADS`
/// 4. `max(1, floor(4 * available_parallelism() / 5))`
pub fn detect_target_cpu_threads() -> usize {
    if let Ok(Some(override_threads)) =
        crate::common::memory_budget::resolve_threads_override_from_env()
    {
        return override_threads.max(1);
    }
    crate::common::memory_budget::compute_cpu_thread_cap_80pct(
        crate::common::memory_budget::detect_available_cpus(),
    )
}

/// Parse a `Key: <value> [kB]` entry from Linux `/proc/meminfo`-formatted text in pure `std`.
/// Returns `0` when the key is absent or malformed.
pub fn parse_meminfo_bytes(meminfo_text: &str, key: &str) -> u64 {
    for line in meminfo_text.lines() {
        let mut fields = line.split_whitespace();
        let Some(raw_key) = fields.next() else {
            continue;
        };
        if raw_key.len() != key.len() + 1 || !raw_key.starts_with(key) || !raw_key.ends_with(':') {
            continue;
        }
        let Some(raw_val) = fields.next() else {
            return 0;
        };
        let Ok(value) = raw_val.parse::<u64>() else {
            return 0;
        };
        return match fields.next() {
            Some("kB") => value.saturating_mul(1024),
            None | Some("B") => value,
            _ => 0,
        };
    }
    0
}

/// Parse Linux `/proc/meminfo` text for `MemAvailable` (falling back to `MemFree` if absent),
/// returning exact available RAM in bytes (`0` if unparseable).
pub fn parse_proc_meminfo_available_bytes(text: &str) -> u64 {
    let available_bytes = parse_meminfo_bytes(text, "MemAvailable");
    if available_bytes > 0 {
        available_bytes
    } else {
        parse_meminfo_bytes(text, "MemFree")
    }
}

/// Detect available system RAM in bytes via `crate::common::memory_budget::detect_mem_available_bytes`
/// (Linux/Android `/proc/meminfo`, macOS Mach VM stats, Windows `GlobalMemoryStatusEx`, safe `8 GiB`
/// fallback on unsupported platforms).
pub fn detect_available_ram_bytes() -> u64 {
    const FALLBACK_AVAILABLE_RAM_BYTES: u64 = 8u64 * 1024 * 1024 * 1024;
    crate::common::memory_budget::detect_mem_available_bytes()
        .unwrap_or(FALLBACK_AVAILABLE_RAM_BYTES)
}

/// Detect the target RAM budget in bytes (`80%` of available system RAM, or explicit env ceiling).
///
/// Precedence (via `crate::common::memory_budget::resolve_explicit_ram_limit_bytes`):
/// 1. `BITLOCK_MAX_MEMORY`, `BITLOCK_MEM_MAX`, or `BITLOCK_MAX_RAM_BYTES` (clamped to `75%` of `cgroup v2` `memory.max`)
/// 2. `compute_eighty_percent_u64(detect_available_ram_bytes())`
pub fn detect_target_ram_budget_bytes() -> u64 {
    if let Some(explicit_limit) =
        crate::common::memory_budget::resolve_explicit_ram_limit_bytes()
    {
        return explicit_limit;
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
        assert_eq!(
            compute_eighty_percent_u64(u64::MAX),
            14_757_395_258_967_641_292
        );

        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(compute_eighty_percent_u64(100 * gib), 80 * gib);

        let sample_meminfo = "MemTotal:       98304000 kB\nMemFree:        12345678 kB\nMemAvailable:   83886080 kB\n";
        assert_eq!(parse_proc_meminfo_available_bytes(sample_meminfo), 80 * gib);

        let fallback_meminfo = "MemTotal:       16777216 kB\nMemFree:         2097152 kB\n";
        assert_eq!(parse_proc_meminfo_available_bytes(fallback_meminfo), 2 * gib);
        assert_eq!(parse_proc_meminfo_available_bytes(""), 0);

        let key_meminfo = "MemAvailable:   1234 kB\nCached:  567 kB\nSwapFree: 0 kB\nRawBytes: 42 B\n";
        assert_eq!(parse_meminfo_bytes(key_meminfo, "MemAvailable"), 1234 * 1024);
        assert_eq!(parse_meminfo_bytes(key_meminfo, "Cached"), 567 * 1024);
        assert_eq!(parse_meminfo_bytes(key_meminfo, "RawBytes"), 42);
        assert_eq!(parse_meminfo_bytes(key_meminfo, "Missing"), 0);

        assert!(detect_target_cpu_threads() >= 1);
        assert!(detect_target_ram_budget_bytes() >= 1);
    }
}
