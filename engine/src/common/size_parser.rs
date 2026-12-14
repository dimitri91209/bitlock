// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Human-readable byte-size parsers, cross-platform native available-RAM detectors
//! (Linux/Android `/proc/meminfo` + cgroup v2, macOS Mach `host_statistics64` / `sysctlbyname`,
//! Windows `GlobalMemoryStatusEx`), and scoped-pool parallelism guard.
//!
//! Centralizes parsing of CLI/YAML/environment memory caps (`--mem-max`, `--max-memory`, `--vram-max`,
//! `"512M"`, `"60G"`, `"auto"`) and live host memory-ceiling detection without adding external crates.
//!
//! Used by: Streaming checkpoint packagers, codec tile encoders/decoders, runtime memory budgeters,
//! CLI flags, and ABI tests.
//! Calls: Standard library `std::fs`, `std::env`, `std::path`, `libc` (Unix/macOS), `kernel32` (Windows), and `rayon`.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::path::Path;

/// Parse an integer byte-size specification string (`"512M"`, `"60G"`, `"16GiB"`, `"auto"`) using binary `1024^k` units.
///
/// Returns `Ok(None)` for empty strings or `"auto"`, `Ok(Some(bytes))` for valid integer specs,
/// and `Err` for malformed strings. Matches `stream::parse_size_spec` identically.
///
/// Used by: Streaming `MemBudget` calculations and size-parser unit tests.
/// Calls: `u64::saturating_mul`.
pub fn parse_size_spec(spec: &str) -> Result<Option<u64>, String> {
    let s = spec.trim();
    if s.eq_ignore_ascii_case("auto") || s.is_empty() {
        return Ok(None);
    }
    let lower = s.to_ascii_lowercase();
    let (num_part, mult): (&str, u64) = if let Some(p) = lower.strip_suffix("gib") {
        (p, 1024 * 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix("gb") {
        (p, 1024 * 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix('g') {
        (p, 1024 * 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix("mib") {
        (p, 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix("mb") {
        (p, 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix('m') {
        (p, 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix("kib") {
        (p, 1024)
    } else if let Some(p) = lower.strip_suffix("kb") {
        (p, 1024)
    } else if let Some(p) = lower.strip_suffix('k') {
        (p, 1024)
    } else if let Some(p) = lower.strip_suffix('b') {
        (p, 1)
    } else {
        (lower.as_str(), 1)
    };
    let n: u64 = num_part
        .trim()
        .parse()
        .map_err(|_| format!("invalid size spec '{}'", spec))?;
    Ok(Some(n.saturating_mul(mult)))
}

/// Parse an integer or fractional byte-size argument (`"8G"`, `"1.5GiB"`, `"512M"`, `"auto"`).
///
/// Returns `Ok(None)` for empty strings or `"auto"`. Matches `runtime_exec::parse_size_arg` identically.
///
/// Used by: `detect_mem_max_bytes`, runtime `--vram-max` / `--mem-max` parsers, and ABI tests.
/// Calls: `f64::parse`.
pub fn parse_size_arg(raw: &str) -> Result<Option<u64>, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "auto" {
        return Ok(None);
    }
    let (num_str, mult) = if let Some(p) = s.strip_suffix("gib") {
        (p.trim(), 1024.0 * 1024.0 * 1024.0)
    } else if let Some(p) = s.strip_suffix("gb") {
        (p.trim(), 1_000_000_000.0)
    } else if let Some(p) = s.strip_suffix('g') {
        (p.trim(), 1024.0 * 1024.0 * 1024.0)
    } else if let Some(p) = s.strip_suffix("mib") {
        (p.trim(), 1024.0 * 1024.0)
    } else if let Some(p) = s.strip_suffix("mb") {
        (p.trim(), 1_000_000.0)
    } else if let Some(p) = s.strip_suffix('m') {
        (p.trim(), 1024.0 * 1024.0)
    } else if let Some(p) = s.strip_suffix("kib") {
        (p.trim(), 1024.0)
    } else if let Some(p) = s.strip_suffix('k') {
        (p.trim(), 1024.0)
    } else if let Some(p) = s.strip_suffix('b') {
        (p.trim(), 1.0)
    } else {
        (s.as_str(), 1.0)
    };
    let val: f64 = num_str
        .parse()
        .map_err(|e| format!("invalid size specification '{}': {}", raw, e))?;
    if val < 0.0 || !val.is_finite() {
        return Err(format!("invalid negative/nonfinite size '{}'", raw));
    }
    Ok(Some((val * mult) as u64))
}

/// Query live host available physical RAM in bytes using native OS interfaces (`0` external crates):
/// - Linux / Android: `/proc/meminfo` (`MemAvailable`, fallback `MemFree`).
/// - macOS: Mach `host_statistics64` (`HOST_VM_INFO64` `free_count + inactive_count`) scaled by
///   hardware page size and clamped to `sysctlbyname("hw.memsize")`.
/// - Windows: `kernel32::GlobalMemoryStatusEx` (`ullAvailPhys`).
/// - Other platforms: `None` (caller falls back to `--max-memory` or conservative defaults).
///
/// Exactness: Uses integer saturating multiplication (`u64::saturating_mul`) with `0` float rounding.
///
/// Used by: `detect_mem_max_bytes` and streaming `MemBudget` auto-sizing.
/// Calls: `std::fs::read_to_string` (Linux/Android), `libc::{host_statistics64, mach_host_self, sysconf, sysctlbyname}` (macOS),
/// or `kernel32::GlobalMemoryStatusEx` (Windows).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn detect_mem_available_bytes() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut mem_free_bytes: Option<u64> = None;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kib) = tok.parse::<u64>() {
                    return Some(kib.saturating_mul(1024));
                }
            }
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kib) = tok.parse::<u64>() {
                    mem_free_bytes = Some(kib.saturating_mul(1024));
                }
            }
        }
    }
    mem_free_bytes
}

#[cfg(target_os = "macos")]
fn macos_sysctl_u64(name_nul: &[u8]) -> Option<u64> {
    let mut val: u64 = 0;
    let mut len: libc::size_t = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            name_nul.as_ptr() as *const libc::c_char,
            (&mut val as *mut u64) as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && len == std::mem::size_of::<u64>() {
        Some(val)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn detect_mem_available_bytes() -> Option<u64> {
    let total_bytes = macos_sysctl_u64(b"hw.memsize\0").filter(|&b| b > 0);
    let page_size: u64 = {
        let sc = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if sc > 0 {
            sc as u64
        } else {
            macos_sysctl_u64(b"hw.pagesize\0").filter(|&p| p > 0)?
        }
    };
    let mut vm_stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count: libc::mach_msg_type_number_t = libc::HOST_VM_INFO64_COUNT;
    let kr = unsafe {
        libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            (&mut vm_stats as *mut libc::vm_statistics64) as libc::host_info64_t,
            &mut count,
        )
    };
    if kr == libc::KERN_SUCCESS {
        // On XNU Mach, `free_count` already includes `speculative_count`; adding `inactive_count`
        // gives conservative immediately-reclaimable + free physical RAM without double-counting.
        let free_pages = vm_stats.free_count as u64;
        let inactive_pages = vm_stats.inactive_count as u64;
        let avail_pages = free_pages.saturating_add(inactive_pages);
        let mut avail_bytes = avail_pages.saturating_mul(page_size);
        if let Some(tot) = total_bytes {
            avail_bytes = avail_bytes.min(tot);
        }
        if avail_bytes > 0 {
            return Some(avail_bytes);
        }
    }
    total_bytes
}

#[cfg(target_os = "windows")]
pub fn detect_mem_available_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 && status.ull_avail_phys > 0 {
        Some(status.ull_avail_phys)
    } else {
        None
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "windows"
)))]
pub fn detect_mem_available_bytes() -> Option<u64> {
    None
}

/// Walk the Linux/Android cgroup v2 ancestor chain of the current process (`/proc/self/cgroup` -> `/sys/fs/cgroup/.../memory.max`)
/// and return the tightest finite `memory.max` byte ceiling, or `None` when unconstrained (`"max"`) or on non-Linux hosts.
///
/// Used by: `detect_mem_max_bytes` and `systemd-run -p MemoryMax=...` bounded streaming runs.
/// Calls: `std::fs::read_to_string`, `Path::pop` (Linux/Android).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn detect_cgroup_memory_max_bytes() -> Option<u64> {
    let mut min_limit: Option<u64> = None;
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            if let Some(rel) = line.strip_prefix("0::") {
                let rel_trimmed = rel.trim().trim_start_matches('/');
                let mut cur = Path::new("/sys/fs/cgroup").to_path_buf();
                if !rel_trimmed.is_empty() {
                    cur = cur.join(rel_trimmed);
                }
                loop {
                    let max_file = cur.join("memory.max");
                    if let Ok(val) = std::fs::read_to_string(&max_file) {
                        let t = val.trim();
                        if t != "max" {
                            if let Ok(v) = t.parse::<u64>() {
                                min_limit = Some(min_limit.map_or(v, |m| m.min(v)));
                            }
                        }
                    }
                    if cur == Path::new("/sys/fs/cgroup") {
                        break;
                    }
                    if !cur.pop() {
                        break;
                    }
                }
            }
        }
    }
    min_limit
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn detect_cgroup_memory_max_bytes() -> Option<u64> {
    None
}

std::thread_local! {
    static OUTER_TENSOR_PARALLEL_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Execute `f` while marking the current Rayon worker thread as already inside an outer
/// tensor/chunk-level parallel iterator so nested tile-level `par_iter` calls run sequentially
/// instead of triggering unbounded Rayon work-stealing stack recursion.
///
/// Used by: `crate::packaging::{checkpoint_packager, lsi4_container}`.
/// Calls: `OUTER_TENSOR_PARALLEL_DEPTH`.
#[inline]
pub fn with_outer_tensor_parallel_guard<R>(f: impl FnOnce() -> R) -> R {
    struct DepthResetGuard;
    impl Drop for DepthResetGuard {
        #[inline]
        fn drop(&mut self) {
            OUTER_TENSOR_PARALLEL_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    OUTER_TENSOR_PARALLEL_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
    let _reset = DepthResetGuard;
    f()
}

/// Return `true` when the calling thread is running inside a scoped multi-thread Rayon worker
/// pool configured with more than one worker thread and is not already nested inside an outer
/// tensor/chunk-level parallel iterator.
///
/// Exactness: Guarding nested parallel iterators with this predicate prevents offline codec and
/// packager helpers from ever lazily spawning Rayon's unbounded global thread pool when invoked
/// sequentially (`--threads 1` or standalone unit tests) and eliminates recursive work-stealing
/// stack overflows when outer tensor batches already saturate the worker pool.
///
/// Used by: `crate::codec::swizzled_matrix_tiles` and `crate::packaging::{checkpoint_packager, lsi4_container, memory_budget}`.
/// Calls: `rayon::current_thread_index`, `rayon::current_num_threads`, `OUTER_TENSOR_PARALLEL_DEPTH`.
#[inline]
pub fn in_scoped_parallel_pool() -> bool {
    rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1
        && OUTER_TENSOR_PARALLEL_DEPTH.with(|depth| depth.get() == 0)
}

/// Resolve the effective host memory ceiling in bytes from an explicit `user_mem` override (`> 0`),
/// environment variables (`LSI4_MAX_MEMORY`, `LSI4_MEM_MAX`, `BITLOCK_MAX_MEMORY`, `BITLOCK_MEM_MAX`),
/// or `45%` of `min(MemAvailable, cgroup_memory_max)` clamped to `[64 MiB, 12 GiB]`.
///
/// Used by: Runtime host-memory budget initialization and integration tests.
/// Calls: `parse_size_arg`, `detect_mem_available_bytes`, `detect_cgroup_memory_max_bytes`.
pub fn detect_mem_max_bytes(user_mem: u64) -> u64 {
    if user_mem > 0 {
        return user_mem;
    }
    for env_key in [
        "LSI4_MAX_MEMORY",
        "LSI4_MEM_MAX",
        "BITLOCK_MAX_MEMORY",
        "BITLOCK_MEM_MAX",
    ] {
        if let Ok(env_val) = std::env::var(env_key) {
            if let Ok(Some(sz)) = parse_size_arg(&env_val) {
                if sz > 0 {
                    return sz;
                }
            }
        }
    }
    let mut mem_avail = detect_mem_available_bytes().unwrap_or(2u64 * 1024 * 1024 * 1024);
    if let Some(cg_limit) = detect_cgroup_memory_max_bytes() {
        mem_avail = mem_avail.min(cg_limit);
    }
    let twelve_gib = 12u64 * 1024 * 1024 * 1024;
    ((mem_avail / 20) * 9).min(twelve_gib).max(64 * 1024 * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_size_spec_and_arg() {
        assert_eq!(parse_size_spec("auto").unwrap(), None);
        assert_eq!(parse_size_spec("512M").unwrap(), Some(512 * 1024 * 1024));
        assert_eq!(parse_size_spec("60G").unwrap(), Some(60 * 1024 * 1024 * 1024));
        assert_eq!(parse_size_arg("auto").unwrap(), None);
        assert_eq!(parse_size_arg("8G").unwrap(), Some(8 * 1024 * 1024 * 1024));
    }

    #[test]
    fn test_cross_platform_ram_detection_and_scoped_pool_guard() {
        #[cfg(target_os = "linux")]
        {
            let avail = detect_mem_available_bytes()
                .expect("Linux /proc/meminfo must report MemAvailable");
            assert!(
                avail >= 64 * 1024 * 1024,
                "expected >= 64 MiB live available RAM, got {}",
                avail
            );
        }
        assert!(
            !in_scoped_parallel_pool(),
            "ordinary test thread must not report being inside a scoped parallel pool"
        );
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("1-thread pool");
        assert!(!pool1.install(in_scoped_parallel_pool));
        let pool2 = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("2-thread pool");
        assert!(pool2.install(in_scoped_parallel_pool));
    }
}
