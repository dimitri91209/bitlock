// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Host and control-group memory-ceiling detection, byte-size and `--threads` specification
//! parsers, and adaptive worker-thread / streaming chunk-size budgeting (`MemBudget`).
//!
//! Ordered top-to-bottom from pure-integer byte-size string parsing and native OS / Linux
//! `cgroup v2` memory-ceiling detection to CPU/RAM worker-thread budgeting, `MemBudget::resolve`,
//! and 16-row / 64-element chunk geometry calculators. Reuses the single canonical `/proc/meminfo`
//! parser in `crate::common::host_resources::parse_proc_meminfo_available_bytes` (Core Rule 2).
//!
//! Used by: `crate::cli::args`, `crate::cli::yaml_config`, and `crate::common`.
//! Calls: `crate::common::host_resources::{compute_eighty_percent_u64, parse_proc_meminfo_available_bytes}`,
//! `rayon`, and native OS memory queries.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Conservative peak host-RAM working-set allowance per concurrent offline worker thread (`256 MiB`).
///
/// Accounts for an active worker's input tile-row/tensor slice, encoded/decoded output buffer,
/// temporary encoder/decoder scratch vectors, thread stack, and per-thread allocator arena so
/// `ram_cap = floor(effective_ram_budget / DEFAULT_PER_WORKER_WORKING_SET_BYTES).max(1)` prevents
/// out-of-memory kills under tight `--max-memory` caps (e.g., `512M -> <= 2` workers, `8M -> 1` worker).
///
/// Used by: `MemBudget::resolve_with_threads` and unit tests.
/// Calls: None (compile-time constant).
pub const DEFAULT_PER_WORKER_WORKING_SET_BYTES: u64 = 256 * 1024 * 1024;

/// Parse an integer byte-size specification string (`"512M"`, `"60G"`, `"16GiB"`, `"auto"`) using
/// exact binary `1024^k` integer units (`0` floating-point math).
///
/// Returns `Ok(None)` for empty strings or case-insensitive `"auto"`, `Ok(Some(bytes))` for valid
/// integer specifications, and `Err` for malformed strings.
///
/// Used by: `MemBudget::resolve_with_threads` and unit tests.
/// Calls: `u64::saturating_mul`.
pub fn parse_size_spec(spec: &str) -> Result<Option<u64>, String> {
    let trimmed = spec.trim();
    if trimmed.eq_ignore_ascii_case("auto") || trimmed.is_empty() {
        return Ok(None);
    }
    let lower = trimmed.to_ascii_lowercase();
    let (num_part, multiplier): (&str, u64) = if let Some(prefix) = lower.strip_suffix("gib") {
        (prefix, 1024 * 1024 * 1024)
    } else if let Some(prefix) = lower.strip_suffix("gb") {
        (prefix, 1024 * 1024 * 1024)
    } else if let Some(prefix) = lower.strip_suffix('g') {
        (prefix, 1024 * 1024 * 1024)
    } else if let Some(prefix) = lower.strip_suffix("mib") {
        (prefix, 1024 * 1024)
    } else if let Some(prefix) = lower.strip_suffix("mb") {
        (prefix, 1024 * 1024)
    } else if let Some(prefix) = lower.strip_suffix('m') {
        (prefix, 1024 * 1024)
    } else if let Some(prefix) = lower.strip_suffix("kib") {
        (prefix, 1024)
    } else if let Some(prefix) = lower.strip_suffix("kb") {
        (prefix, 1024)
    } else if let Some(prefix) = lower.strip_suffix('k') {
        (prefix, 1024)
    } else if let Some(prefix) = lower.strip_suffix('b') {
        (prefix, 1)
    } else {
        (lower.as_str(), 1)
    };
    let count: u64 = num_part
        .trim()
        .parse()
        .map_err(|_| format!("invalid size spec '{}'", spec))?;
    Ok(Some(count.saturating_mul(multiplier)))
}

/// Query live host available physical RAM in bytes using native OS interfaces (`0` external crates):
/// - Linux / Android: `/proc/meminfo` (`MemAvailable`, fallback `MemFree`) via `host_resources`.
/// - macOS: Mach `host_statistics64` (`HOST_VM_INFO64` `free_count + inactive_count`) scaled by
///   hardware page size and clamped to `sysctlbyname("hw.memsize")`.
/// - Windows: `kernel32::GlobalMemoryStatusEx` (`ullAvailPhys`).
/// - Other platforms: `None` (caller falls back to `--max-memory` or conservative defaults).
///
/// Exactness: Uses integer saturating multiplication (`u64::saturating_mul`) with `0` float rounding.
///
/// Used by: `MemBudget::resolve_with_threads` and unit tests.
/// Calls: `crate::common::host_resources::parse_proc_meminfo_available_bytes` (Linux/Android),
/// `libc` Mach APIs (macOS), or `kernel32::GlobalMemoryStatusEx` (Windows).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn detect_mem_available_bytes() -> Option<u64> {
    let meminfo_text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let available_bytes =
        crate::common::host_resources::parse_proc_meminfo_available_bytes(&meminfo_text);
    if available_bytes > 0 {
        Some(available_bytes)
    } else {
        None
    }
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

/// Walk the Linux/Android `cgroup v2` ancestor chain of the current process (`/proc/self/cgroup` ->
/// `/sys/fs/cgroup/.../memory.max`) and return the tightest finite `memory.max` byte ceiling, or
/// `None` when unconstrained (`"max"`) or on non-Linux hosts.
///
/// Used by: `MemBudget::resolve_with_threads`.
/// Calls: `std::fs::read_to_string`, `Path::pop` (Linux/Android).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn detect_cgroup_memory_max_bytes() -> Option<u64> {
    let mut min_limit: Option<u64> = None;
    if let Ok(cgroup_text) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cgroup_text.lines() {
            if let Some(rel) = line.strip_prefix("0::") {
                let rel_trimmed = rel.trim().trim_start_matches('/');
                let mut cur_path = Path::new("/sys/fs/cgroup").to_path_buf();
                if !rel_trimmed.is_empty() {
                    cur_path = cur_path.join(rel_trimmed);
                }
                loop {
                    let max_file = cur_path.join("memory.max");
                    if let Ok(val) = std::fs::read_to_string(&max_file) {
                        let trimmed = val.trim();
                        if trimmed != "max" {
                            if let Ok(bytes) = trimmed.parse::<u64>() {
                                min_limit = Some(min_limit.map_or(bytes, |m| m.min(bytes)));
                            }
                        }
                    }
                    if cur_path == Path::new("/sys/fs/cgroup") || !cur_path.pop() {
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

/// Return `true` when the calling thread is running inside a multi-thread `rayon` worker pool
/// configured with more than one worker thread.
///
/// Used by: `memory_budget::tests`.
/// Calls: `rayon::current_thread_index`, `rayon::current_num_threads`.
#[inline]
pub fn in_scoped_parallel_pool() -> bool {
    rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}

/// Query available logical CPU hardware threads via `std::thread::available_parallelism` (fallback `1`).
///
/// Used by: `MemBudget::resolve_with_threads`.
/// Calls: `std::thread::available_parallelism`.
pub fn detect_available_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .max(1)
}

/// Compute the exact integer `<= 80%` CPU worker cap: `max(floor(4 * available_cpus / 5), 1)`.
///
/// Exactness: Delegates to the canonical pure-integer `compute_eighty_percent_u64` helper with zero
/// floating-point rounding (`1 -> 1`, `2 -> 1`, `4 -> 3`, `8 -> 6`, `16 -> 12`, `32 -> 25`).
///
/// Used by: `compute_worker_thread_budget` and unit tests.
/// Calls: `crate::common::host_resources::compute_eighty_percent_u64`.
#[inline]
pub fn compute_cpu_thread_cap_80pct(available_cpus: usize) -> usize {
    (crate::common::host_resources::compute_eighty_percent_u64(available_cpus as u64) as usize)
        .max(1)
}

/// Parse a CLI/YAML/environment `--threads` / `BITLOCK_THREADS` specification (`"auto"` or positive integer `>= 1`).
///
/// Returns `Ok(None)` for empty strings or case-insensitive `"auto"`, `Ok(Some(count))` for
/// `count >= 1`, and `Err` for `0` or malformed tokens.
///
/// Used by: `resolve_threads_override_from_env`, `crate::cli::args::CommonFlags`, and `crate::cli::yaml_config`.
/// Calls: `str::parse`.
pub fn parse_threads_spec(raw: &str) -> Result<Option<usize>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let count: usize = trimmed.parse().map_err(|_| {
        format!(
            "invalid --threads value '{}' (expected positive integer or 'auto')",
            raw
        )
    })?;
    if count == 0 {
        return Err("invalid --threads value '0' (must be >= 1 or 'auto')".to_string());
    }
    Ok(Some(count))
}

/// Resolve an optional explicit worker-thread override from environment variables in priority order:
/// `BITLOCK_THREADS` -> `BITLOCK_MAX_CPU_THREADS` -> `RAYON_NUM_THREADS`.
///
/// Setting a higher-priority variable to `"auto"` stops the search and returns `Ok(None)`.
///
/// Used by: `MemBudget::resolve_with_threads`, `crate::common::host_resources::detect_target_cpu_threads`,
/// and `crate::cli::args::CommonFlags`.
/// Calls: `std::env::var`, `parse_threads_spec`.
pub fn resolve_threads_override_from_env() -> Result<Option<usize>, String> {
    for env_key in [
        "BITLOCK_THREADS",
        "BITLOCK_MAX_CPU_THREADS",
        "RAYON_NUM_THREADS",
    ] {
        if let Ok(raw_value) = std::env::var(env_key) {
            let trimmed = raw_value.trim();
            if trimmed.is_empty() {
                continue;
            }
            if env_key == "RAYON_NUM_THREADS" && trimmed == "0" {
                return Ok(None);
            }
            return parse_threads_spec(trimmed).map_err(|err| format!("{}: {}", env_key, err));
        }
    }
    Ok(None)
}

/// Compute `(resolved_threads, cpu_cap_80pct, ram_cap)` using exact integer arithmetic:
/// - `cpu_cap_80pct = max(floor(4 * available_cpus / 5), 1)`
/// - `ram_cap = max(floor(effective_ram_budget_bytes / per_worker_bytes), 1)`
/// - Auto (`threads_override == None`): `resolved_threads = min(cpu_cap_80pct, ram_cap).max(1)`
/// - Explicit (`threads_override == Some(req)`): `resolved_threads = min(req.max(1), ram_cap).max(1)`
///   (honors user override past the 80% CPU ceiling while preserving the RAM-safe `ram_cap` ceiling).
///
/// Used by: `MemBudget::resolve_with_threads` and unit tests.
/// Calls: `compute_cpu_thread_cap_80pct`.
#[inline]
pub fn compute_worker_thread_budget(
    available_cpus: usize,
    effective_ram_budget_bytes: u64,
    per_worker_bytes: u64,
    threads_override: Option<usize>,
) -> (usize, usize, usize) {
    let cpu_cap = compute_cpu_thread_cap_80pct(available_cpus.max(1));
    let worker_bytes = per_worker_bytes.max(1);
    let ram_cap_u64 = (effective_ram_budget_bytes / worker_bytes).max(1);
    let ram_cap = ram_cap_u64.min(usize::MAX as u64) as usize;
    let resolved = match threads_override {
        Some(requested) => requested.max(1).min(ram_cap).max(1),
        None => cpu_cap.min(ram_cap).max(1),
    };
    (resolved, cpu_cap, ram_cap)
}

/// Resolve the effective user memory-ceiling specification string from `--max-memory` / `--mem-max`
/// command-line arguments, falling back in priority order to `BITLOCK_MAX_MEMORY`,
/// `BITLOCK_MEM_MAX`, `BITLOCK_MAX_RAM_BYTES`, or `"auto"`.
///
/// Setting a higher-priority environment variable explicitly to `"auto"` stops the search and
/// returns `"auto"` without falling back to lower-priority variables.
///
/// Used by: `MemBudget::resolve_with_threads`, `resolve_explicit_ram_limit_bytes`, and `crate::cli::args::CommonFlags`.
/// Calls: `std::env::var`.
pub fn resolve_max_memory_spec(cli_spec: &str) -> String {
    let trimmed = cli_spec.trim();
    if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
        return trimmed.to_string();
    }
    for env_key in [
        "BITLOCK_MAX_MEMORY",
        "BITLOCK_MEM_MAX",
        "BITLOCK_MAX_RAM_BYTES",
    ] {
        if let Ok(raw_value) = std::env::var(env_key) {
            let env_trimmed = raw_value.trim();
            if env_trimmed.is_empty() {
                continue;
            }
            if env_trimmed.eq_ignore_ascii_case("auto") {
                return "auto".to_string();
            }
            return env_trimmed.to_string();
        }
    }
    "auto".to_string()
}

/// Compute exact `floor(3 * total_bytes / 4)` in pure `u64` (`0` overflow up to `u64::MAX`, `0` floats).
///
/// Used by: `clamp_explicit_ram_bytes_with_cgroup` and `MemBudget::resolve_with_threads`.
/// Calls: None.
#[inline]
pub fn compute_seventy_five_percent_u64(total_bytes: u64) -> u64 {
    let quotient = total_bytes / 4;
    let remainder = total_bytes % 4;
    quotient.saturating_mul(3).saturating_add((remainder * 3) / 4)
}

/// Clamp an explicit non-zero RAM limit to `[8 MiB, 75% of cgroup memory.max]` using exact `u64` math.
///
/// Used by: `resolve_explicit_ram_limit_bytes`, `MemBudget::resolve_with_threads`, and unit tests.
/// Calls: `compute_seventy_five_percent_u64`.
#[inline]
fn clamp_explicit_ram_bytes_with_cgroup(
    requested_bytes: u64,
    cgroup_max_bytes: Option<u64>,
) -> u64 {
    const MIN_EXPLICIT_RAM_BYTES: u64 = 8 * 1024 * 1024;
    let mut limit_bytes = requested_bytes.max(MIN_EXPLICIT_RAM_BYTES);
    if let Some(cgroup_limit) = cgroup_max_bytes {
        let cgroup_cap = compute_seventy_five_percent_u64(cgroup_limit).max(MIN_EXPLICIT_RAM_BYTES);
        limit_bytes = limit_bytes.min(cgroup_cap);
    }
    limit_bytes
}

/// Return the explicit user RAM ceiling in bytes when `BITLOCK_MAX_MEMORY`,
/// `BITLOCK_MEM_MAX`, or `BITLOCK_MAX_RAM_BYTES` is set to a non-zero finite size (clamped to `75%`
/// of any active Linux `cgroup v2` `memory.max`), or `None` when `"auto"` or `"0"`.
///
/// Used by: `crate::common::host_resources::detect_target_ram_budget_bytes` and
/// `crate::next_gen_runtime::qwen4_hybrid_moe::vram_and_ram_loader`.
/// Calls: `resolve_max_memory_spec`, `parse_size_spec`, `detect_cgroup_memory_max_bytes`,
/// `clamp_explicit_ram_bytes_with_cgroup`.
pub fn resolve_explicit_ram_limit_bytes() -> Option<u64> {
    let spec = resolve_max_memory_spec("auto");
    let parsed_bytes = parse_size_spec(&spec).ok().flatten()?;
    if parsed_bytes == 0 {
        return None;
    }
    Some(clamp_explicit_ram_bytes_with_cgroup(
        parsed_bytes,
        detect_cgroup_memory_max_bytes(),
    ))
}

/// Adaptive host RAM and CPU worker-thread budget (`--max-memory <SIZE|auto>`, `--threads <N|auto>`)
/// honoring native OS live available RAM and Linux `cgroup v2` `memory.max` limits so offline tasks
/// utilize up to `80%` of CPU threads while staying strictly inside the allotted RAM ceiling.
///
/// Used by: `crate::cli::{commands_quantize, commands_verify_inspect}`,
/// `crate::next_gen_codec::verify_lossless`, and unit tests.
/// Calls: `detect_mem_available_bytes`, `detect_cgroup_memory_max_bytes`, `parse_size_spec`,
/// `compute_worker_thread_budget`, `rayon::ThreadPoolBuilder`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemBudget {
    /// Effective normalized specification string (for example, `"auto"`, `"512M"`, or `"60G"`).
    pub spec: String,
    /// Resolved host memory ceiling in bytes enforced on streaming buffers.
    pub limit_bytes: u64,
    /// Effective RAM budget for concurrent worker sizing (`min(limit_bytes, mem_available_bytes)` when live RAM is known).
    pub effective_ram_budget_bytes: u64,
    /// Per-chunk raw payload byte budget derived from `limit_bytes` allowing encoder scratch headroom.
    pub target_chunk_bytes: usize,
    /// Snapshot of native OS live available physical RAM in bytes at resolution time, if readable.
    pub mem_available_bytes: Option<u64>,
    /// Tightest finite ancestor `cgroup v2` `memory.max` byte limit at resolution time, if active.
    pub cgroup_memory_max_bytes: Option<u64>,
    /// Logical hardware CPU threads reported by `std::thread::available_parallelism` (fallback `1`).
    pub available_cpus: usize,
    /// Exact integer `<= 80%` CPU worker cap (`max(floor(4 * available_cpus / 5), 1)`).
    pub cpu_thread_cap: usize,
    /// Exact integer RAM-bounded worker cap (`max(floor(effective_ram_budget_bytes / 256 MiB), 1)`).
    pub ram_thread_cap: usize,
    /// Resolved worker thread count used inside the scoped `rayon` thread pool (`>= 1`).
    pub resolved_threads: usize,
}

impl MemBudget {
    /// Resolve `spec` (`"auto"` or an explicit size such as `"8M"`, `"512M"`, `"60G"`) against live
    /// OS available RAM, `cgroup v2` `memory.max` limits, and `BITLOCK_THREADS`.
    ///
    /// Used by: `MemBudget` callers and unit tests.
    /// Calls: `MemBudget::resolve_with_threads`.
    pub fn resolve(spec: &str) -> Result<Self, String> {
        Self::resolve_with_threads(spec, None)
    }

    /// Resolve `spec` and an optional explicit `threads_override` against live OS available RAM,
    /// `cgroup v2` `memory.max` limits, and `80%` CPU + RAM worker caps.
    ///
    /// Used by: `MemBudget::resolve` and unit tests.
    /// Calls: `detect_mem_available_bytes`, `detect_cgroup_memory_max_bytes`, `detect_available_cpus`,
    /// `resolve_max_memory_spec`, `parse_size_spec`, `resolve_threads_override_from_env`,
    /// `compute_worker_thread_budget`, `MemBudget::compute_target_chunk_bytes`.
    pub fn resolve_with_threads(
        spec: &str,
        threads_override: Option<usize>,
    ) -> Result<Self, String> {
        let mem_avail = detect_mem_available_bytes();
        let cg_max = detect_cgroup_memory_max_bytes();
        let eff_spec = resolve_max_memory_spec(spec);
        let parsed = parse_size_spec(&eff_spec)?;

        let twelve_gib = 12u64 * 1024 * 1024 * 1024;
        let auto_cap = {
            let mut cap = twelve_gib;
            if let Some(avail) = mem_avail {
                cap = cap.min((avail.saturating_mul(45) / 100).max(16 * 1024 * 1024));
            }
            if let Some(cg) = cg_max {
                cap = cap.min(compute_seventy_five_percent_u64(cg).max(16 * 1024 * 1024));
            }
            cap
        };
        let limit_bytes = match parsed {
            None | Some(0) => auto_cap,
            Some(requested) => clamp_explicit_ram_bytes_with_cgroup(requested, cg_max),
        };

        let effective_ram_budget_bytes = match mem_avail {
            Some(avail) if avail > 0 => limit_bytes.min(avail),
            _ => limit_bytes,
        };
        let target_chunk_bytes = Self::compute_target_chunk_bytes(limit_bytes);
        let available_cpus = detect_available_cpus();
        let eff_threads_override = match threads_override {
            Some(count) => Some(count.max(1)),
            None => resolve_threads_override_from_env()?,
        };
        let (resolved_threads, cpu_thread_cap, ram_thread_cap) = compute_worker_thread_budget(
            available_cpus,
            effective_ram_budget_bytes,
            DEFAULT_PER_WORKER_WORKING_SET_BYTES,
            eff_threads_override,
        );

        Ok(Self {
            spec: eff_spec,
            limit_bytes,
            effective_ram_budget_bytes,
            target_chunk_bytes,
            mem_available_bytes: mem_avail,
            cgroup_memory_max_bytes: cg_max,
            available_cpus,
            cpu_thread_cap,
            ram_thread_cap,
            resolved_threads,
        })
    }

    /// Return the conservative aggregate working-set byte cap for an in-flight parallel batch of
    /// tensors or chunks (`floor(effective_ram_budget_bytes / 2)` clamped to `>= 4 MiB`).
    ///
    /// Used by: Memory-bounded batch processors.
    /// Calls: None.
    #[inline]
    pub fn batch_ram_cap_bytes(&self) -> usize {
        (self.effective_ram_budget_bytes / 2)
            .max(4 * 1024 * 1024)
            .min(usize::MAX as u64) as usize
    }

    /// Execute closure `f` inside a scoped `rayon::ThreadPool` sized to `self.resolved_threads`
    /// (even when `self.resolved_threads <= 1`) so inner `par_iter()` calls never leak onto
    /// Rayon's global thread pool.
    ///
    /// Used by: `memory_budget::tests`, `crate::cli::{commands_quantize, commands_verify_inspect}`,
    /// and `crate::next_gen_codec::verify_lossless`.
    /// Calls: `rayon::ThreadPoolBuilder::build`, `rayon::ThreadPool::install`.
    pub fn install_in_pool<R: Send, F: FnOnce() -> R + Send>(&self, f: F) -> Result<R, String> {
        const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;
        let num_threads = self.resolved_threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .stack_size(WORKER_STACK_BYTES)
            .thread_name(|idx| format!("bitlock-worker-{}", idx))
            .build()
            .map_err(|err| {
                format!(
                    "failed building {}-thread scoped rayon pool: {}",
                    num_threads, err
                )
            })?;
        Ok(pool.install(f))
    }

    /// Map a resolved `limit_bytes` ceiling to the per-chunk raw tensor payload byte target:
    /// - `limit_bytes <= 64 MiB`  -> `max(limit_bytes / 16, 1 MiB)`
    /// - `limit_bytes <= 4 GiB`   -> `clamp(limit_bytes / 16, 4 MiB, 512 MiB)`
    /// - `limit_bytes > 4 GiB`    -> `clamp(limit_bytes / 4, 512 MiB, 16 GiB)` (`15 GiB` at `60 GiB`)
    ///
    /// Used by: `MemBudget::resolve_with_threads` and unit tests.
    /// Calls: `u64::max`, `u64::clamp`.
    #[inline]
    pub fn compute_target_chunk_bytes(limit_bytes: u64) -> usize {
        const SIXTY_FOUR_MIB: u64 = 64 * 1024 * 1024;
        const FOUR_GIB: u64 = 4 * 1024 * 1024 * 1024;
        const SIXTEEN_GIB: u64 = 16 * 1024 * 1024 * 1024;
        const MAX_CHUNK_U64: u64 = if (usize::MAX as u64) < SIXTEEN_GIB {
            usize::MAX as u64
        } else {
            SIXTEEN_GIB
        };
        if limit_bytes <= SIXTY_FOUR_MIB {
            (limit_bytes / 16).max(1024 * 1024).min(MAX_CHUNK_U64) as usize
        } else if limit_bytes <= FOUR_GIB {
            (limit_bytes / 16)
                .clamp(4 * 1024 * 1024, 512 * 1024 * 1024)
                .min(MAX_CHUNK_U64) as usize
        } else {
            (limit_bytes / 4)
                .clamp(512 * 1024 * 1024, MAX_CHUNK_U64) as usize
        }
    }

    /// Compute a `16`-row-aligned chunk row count for two-dimensional linear matrices,
    /// three-dimensional Mixture-of-Experts tensors, and vocabulary embedding tables.
    ///
    /// Used by: Unit tests and chunked matrix readers.
    /// Calls: `usize::saturating_mul`, `usize::min`, `usize::max`.
    pub fn chunk_rows_for_shape(&self, total_rows: usize, row_native_bytes: usize) -> usize {
        if total_rows == 0 {
            return 0;
        }
        if total_rows < 16 || row_native_bytes == 0 {
            return total_rows;
        }
        let max_rows = self.target_chunk_bytes / row_native_bytes;
        if max_rows < 16 {
            if row_native_bytes.saturating_mul(16) <= self.target_chunk_bytes.saturating_mul(2) {
                16.min(total_rows)
            } else {
                max_rows.max(1).min(total_rows)
            }
        } else {
            (max_rows & !15).max(16).min(total_rows)
        }
    }

    /// Compute a `64`-element-aligned scalar element count per chunk for one-dimensional or generic
    /// multidimensional tensors of element width `elem_bytes`.
    ///
    /// Used by: Unit tests and chunked tensor readers.
    /// Calls: `usize::max`.
    pub fn chunk_elems_for_width(&self, elem_bytes: usize) -> usize {
        let elem_width = elem_bytes.max(1);
        let elems = (self.target_chunk_bytes / elem_width).max(64);
        ((elems + 63) / 64) * 64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_size_spec_and_live_ram_detection() {
        assert_eq!(parse_size_spec("auto").unwrap(), None);
        assert_eq!(parse_size_spec("").unwrap(), None);
        assert_eq!(parse_size_spec("512M").unwrap(), Some(512 * 1024 * 1024));
        assert_eq!(
            parse_size_spec("60G").unwrap(),
            Some(60 * 1024 * 1024 * 1024)
        );
        assert!(parse_size_spec("not-a-size").is_err());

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
    }

    #[test]
    fn test_mem_budget_target_chunk_and_16_row_alignment() {
        assert_eq!(
            MemBudget::compute_target_chunk_bytes(8 * 1024 * 1024),
            1024 * 1024
        );
        assert_eq!(
            MemBudget::compute_target_chunk_bytes(512 * 1024 * 1024),
            32 * 1024 * 1024
        );
        assert_eq!(
            MemBudget::compute_target_chunk_bytes(60 * 1024 * 1024 * 1024),
            15 * 1024 * 1024 * 1024
        );
        let budget = MemBudget {
            spec: "8M".to_string(),
            limit_bytes: 8 * 1024 * 1024,
            effective_ram_budget_bytes: 8 * 1024 * 1024,
            target_chunk_bytes: 1024 * 1024,
            mem_available_bytes: None,
            cgroup_memory_max_bytes: None,
            available_cpus: 8,
            cpu_thread_cap: 6,
            ram_thread_cap: 1,
            resolved_threads: 1,
        };
        assert_eq!(budget.chunk_rows_for_shape(256, 4096 * 4), 64);
        assert_eq!(budget.chunk_elems_for_width(2) % 64, 0);
    }

    #[test]
    fn test_worker_thread_budget_80pct_cpu_and_ram_caps() {
        assert_eq!(compute_cpu_thread_cap_80pct(1), 1);
        assert_eq!(compute_cpu_thread_cap_80pct(2), 1);
        assert_eq!(compute_cpu_thread_cap_80pct(4), 3);
        assert_eq!(compute_cpu_thread_cap_80pct(8), 6);
        assert_eq!(compute_cpu_thread_cap_80pct(16), 12);
        assert_eq!(compute_cpu_thread_cap_80pct(32), 25);

        let per_worker = DEFAULT_PER_WORKER_WORKING_SET_BYTES;
        let ram_8m = 8u64 * 1024 * 1024;
        let ram_512m = 512u64 * 1024 * 1024;
        let ram_1g = 1024u64 * 1024 * 1024;
        let ram_32g = 32u64 * 1024 * 1024 * 1024;

        assert_eq!(
            compute_worker_thread_budget(32, ram_8m, per_worker, None),
            (1, 25, 1)
        );
        assert_eq!(
            compute_worker_thread_budget(32, ram_512m, per_worker, None),
            (2, 25, 2)
        );
        assert_eq!(
            compute_worker_thread_budget(2, ram_512m, per_worker, None),
            (1, 1, 2)
        );
        assert_eq!(
            compute_worker_thread_budget(32, ram_1g, per_worker, None),
            (4, 25, 4)
        );
        assert_eq!(
            compute_worker_thread_budget(32, ram_32g, per_worker, None),
            (25, 25, 128)
        );
        assert_eq!(
            compute_worker_thread_budget(8, ram_32g, per_worker, None),
            (6, 6, 128)
        );

        assert_eq!(
            compute_worker_thread_budget(8, ram_32g, per_worker, Some(8)),
            (8, 6, 128)
        );
        assert_eq!(
            compute_worker_thread_budget(32, ram_512m, per_worker, Some(16)),
            (2, 25, 2)
        );
        assert_eq!(
            compute_worker_thread_budget(32, ram_32g, per_worker, Some(1)),
            (1, 25, 128)
        );

        assert_eq!(parse_threads_spec("auto").unwrap(), None);
        assert_eq!(parse_threads_spec("4").unwrap(), Some(4));
        assert!(parse_threads_spec("0").is_err());
        assert!(parse_threads_spec("abc").is_err());

        let budget_one = MemBudget::resolve_with_threads("512M", Some(1)).unwrap();
        assert_eq!(budget_one.spec, "512M");
        assert_eq!(budget_one.resolved_threads, 1);
        let in_par_one = budget_one.install_in_pool(in_scoped_parallel_pool).unwrap();
        assert!(!in_par_one);
        assert_eq!(
            budget_one.install_in_pool(|| rayon::current_num_threads()),
            Ok(1)
        );

        let budget_two = MemBudget::resolve_with_threads("512M", Some(2)).unwrap();
        assert_eq!(budget_two.resolved_threads, 2);
        let (in_par_two, num_threads_two) = budget_two
            .install_in_pool(|| (in_scoped_parallel_pool(), rayon::current_num_threads()))
            .unwrap();
        assert!(in_par_two);
        assert_eq!(num_threads_two, 2);

        // Exact 75% pure-u64 math (zero overflow even at u64::MAX) and cgroup clamping:
        assert_eq!(compute_seventy_five_percent_u64(0), 0);
        assert_eq!(compute_seventy_five_percent_u64(100), 75);
        assert_eq!(
            compute_seventy_five_percent_u64(u64::MAX),
            ((u64::MAX as u128 * 3) / 4) as u64
        );
        assert_eq!(
            clamp_explicit_ram_bytes_with_cgroup(64 * 1024 * 1024 * 1024, Some(4 * 1024 * 1024 * 1024)),
            3 * 1024 * 1024 * 1024
        );
        assert_eq!(
            clamp_explicit_ram_bytes_with_cgroup(1024, None),
            8 * 1024 * 1024
        );
        // "0" resolves identically to "auto" (auto_cap) instead of clamping to 8 MiB:
        let budget_zero = MemBudget::resolve_with_threads("0", Some(1)).unwrap();
        let budget_auto = MemBudget::resolve_with_threads("auto", Some(1)).unwrap();
        assert_eq!(budget_zero.limit_bytes, budget_auto.limit_bytes);
        assert!(MemBudget::resolve_with_threads("not-a-size", Some(1)).is_err());
    }
}
