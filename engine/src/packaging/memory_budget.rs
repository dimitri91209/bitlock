// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Host and control-group memory-ceiling detection, adaptive streaming chunk-size budgeting
//! (`MemBudget`), and open-file-descriptor soft-limit raising (`ensure_rlimit_nofile_4096`).
//!
//! Ordered chronologically from process resource-limit and environment-variable resolution to
//! `MemBudget::resolve` and 16-row / 64-element chunk geometry calculators. All low-level byte-size
//! string parsing, `/proc/meminfo` `MemAvailable` queries, Linux control group version 2 (`cgroup v2`)
//! `memory.max` walks, resident-set-size (`RSS`) queries, and `RLIMIT_NOFILE` system calls are
//! imported directly from `crate::common` without duplication.
//!
//! Used by: `crate::packaging::{safetensors_io, lsi4_container, checkpoint_packager}`,
//! `crate::stream`, `crate::cli::commands_quantize`, and `engine/tests/v03_streaming_packager.rs`.
//! Calls: `crate::common::binary_io::{ensure_rlimit_nofile_4096, read_proc_self_rss_kib}` and
//! `crate::common::size_parser::{detect_cgroup_memory_max_bytes, detect_mem_available_bytes,
//! detect_mem_max_bytes, parse_size_arg, parse_size_spec}`.

pub use crate::common::binary_io::{ensure_rlimit_nofile_4096, read_proc_self_rss_kib};
pub use crate::common::size_parser::{
    detect_cgroup_memory_max_bytes, detect_mem_available_bytes, detect_mem_max_bytes,
    in_scoped_parallel_pool, parse_size_arg, parse_size_spec,
};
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

/// Query available logical CPU hardware threads via `std::thread::available_parallelism` (fallback `1`).
///
/// Used by: `MemBudget::resolve_with_threads`.
/// Calls: `std::thread::available_parallelism`.
pub fn detect_available_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

/// Compute the exact integer `<= 80%` CPU worker cap: `max(floor(4 * available_cpus / 5), 1)`.
///
/// Exactness: Uses pure integer arithmetic (`saturating_mul(4) / 5`) with zero floating-point rounding
/// (`1 -> 1`, `2 -> 1`, `4 -> 3`, `8 -> 6`, `16 -> 12`, `32 -> 25`).
///
/// Used by: `compute_worker_thread_budget` and unit tests.
/// Calls: `usize::saturating_mul`, `usize::max`.
#[inline]
pub fn compute_cpu_thread_cap_80pct(available_cpus: usize) -> usize {
    (available_cpus.saturating_mul(4) / 5).max(1)
}

/// Parse a CLI/YAML/environment `--threads` / `BITLOCK_THREADS` specification (`"auto"` or positive integer `>= 1`).
///
/// Returns `Ok(None)` for empty strings or case-insensitive `"auto"`, `Ok(Some(n))` for `n >= 1`,
/// and `Err` for `0` or malformed tokens.
///
/// Used by: `resolve_threads_override_from_env`, `crate::cli::args::CommonFlags`, and `crate::cli::yaml_config`.
/// Calls: `str::parse`.
pub fn parse_threads_spec(raw: &str) -> Result<Option<usize>, String> {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let n: usize = s
        .parse()
        .map_err(|_| format!("invalid --threads value '{}' (expected positive integer or 'auto')", raw))?;
    if n == 0 {
        return Err("invalid --threads value '0' (must be >= 1 or 'auto')".to_string());
    }
    Ok(Some(n))
}

/// Resolve an optional explicit worker-thread override from `BITLOCK_THREADS` or `LSI4_THREADS`.
///
/// Used by: `MemBudget::resolve_with_threads`.
/// Calls: `std::env::var`, `parse_threads_spec`.
pub fn resolve_threads_override_from_env() -> Result<Option<usize>, String> {
    for key in ["BITLOCK_THREADS", "LSI4_THREADS"] {
        if let Ok(val) = std::env::var(key) {
            if let Some(n) = parse_threads_spec(&val)? {
                return Ok(Some(n));
            }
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
    let pw = per_worker_bytes.max(1);
    let ram_cap_u64 = (effective_ram_budget_bytes / pw).max(1);
    let ram_cap = ram_cap_u64.min(usize::MAX as u64) as usize;
    let resolved = match threads_override {
        Some(req) => req.max(1).min(ram_cap).max(1),
        None => cpu_cap.min(ram_cap).max(1),
    };
    (resolved, cpu_cap, ram_cap)
}

/// Default scalar element count per streaming chunk (`1,048,576` elements) for legacy version 0.2
/// `.lsi4` container quantization (`bitlock quantize --format v2`).
///
/// Exactness: `1,048,576 = 65,536 * 16 = 16,384 * 64` is an exact multiple of both 16-element
/// micro-scaled blocks and 64-element orthogonal transform blocks, keeping per-chunk working
/// buffers bounded to a few megabytes.
///
/// Used by: `crate::cli::commands_quantize::run_quantize` and `crate::stream::DEFAULT_CHUNK_ELEMS`.
/// Calls: None (compile-time constant).
pub const DEFAULT_CHUNK_ELEMS: usize = 1_048_576;

/// Resolve the effective user memory-ceiling specification string from `--max-memory` / `--mem-max`
/// command-line arguments, falling back in priority order to `BITLOCK_MAX_MEMORY`,
/// `LSI4_MAX_MEMORY`, `BITLOCK_MEM_MAX`, `LSI4_MEM_MAX`, or `"auto"`.
///
/// Exactness: Any explicit non-empty command-line token other than case-insensitive `"auto"`
/// overrides environment variables deterministically; otherwise the first non-empty non-`"auto"`
/// environment variable wins.
///
/// Used by: `MemBudget::resolve` and `crate::stream::resolve_max_memory_spec`.
/// Calls: `std::env::var`.
pub fn resolve_max_memory_spec(cli_spec: &str) -> String {
    let trimmed = cli_spec.trim();
    if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
        return trimmed.to_string();
    }
    for key in [
        "BITLOCK_MAX_MEMORY",
        "LSI4_MAX_MEMORY",
        "BITLOCK_MEM_MAX",
        "LSI4_MEM_MAX",
    ] {
        if let Ok(val) = std::env::var(key) {
            let v = val.trim();
            if !v.is_empty() && !v.eq_ignore_ascii_case("auto") {
                return v.to_string();
            }
        }
    }
    "auto".to_string()
}

/// Adaptive host random-access memory (`RAM`) and CPU worker-thread budget (`--max-memory <SIZE|auto>`,
/// `--threads <N|auto>`) honoring native OS live available RAM (Linux/Android `/proc/meminfo` +
/// `cgroup v2`, macOS Mach `host_statistics64`, Windows `GlobalMemoryStatusEx`) so offline
/// quantization, verification, and dequantization utilize up to `80%` of CPU threads while staying
/// strictly inside the allotted RAM ceiling.
///
/// Used by: `quantize_safetensors_streaming_v3`, `quantize_shard_to_safetensors`,
/// `quantize_model_streaming`, `verify_auto`, `dequantize_auto`, and `engine/tests/v03_streaming_packager.rs`.
/// Calls: `MemBudget::resolve`, `MemBudget::resolve_with_threads`, `MemBudget::install_in_pool`,
/// `MemBudget::compute_target_chunk_bytes`, `MemBudget::chunk_rows_for_shape`, and `MemBudget::chunk_elems_for_width`.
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
    /// OS available RAM, `cgroup v2` `memory.max` limits, and `BITLOCK_THREADS` / `LSI4_THREADS`.
    ///
    /// Used by: `quantize_safetensors_streaming_v3`, `quantize_model_streaming`, and unit/integration tests.
    /// Calls: `MemBudget::resolve_with_threads`.
    pub fn resolve(spec: &str) -> Result<Self, String> {
        Self::resolve_with_threads(spec, None)
    }

    /// Resolve `spec` and an optional explicit `threads_override` against live OS available RAM,
    /// `cgroup v2` `memory.max` limits, and `80%` CPU + RAM worker caps.
    ///
    /// Mathematical exactness:
    /// - Under `"auto"`, caps `limit_bytes` at `min(12 GiB, floor(0.45 * MemAvailable), floor(0.75 * cgroup_max))`
    ///   with a `16 MiB` minimum floor so concurrent processes retain ample headroom.
    /// - Under an explicit `req` byte cap (for example, `"8M"` or `"60G"`), honors `max(req, 8 MiB)`
    ///   while still clamping to `floor(0.75 * cgroup_max)` (`>= 8 MiB`) so hard `systemd-run -p MemoryMax=...`
    ///   control-group scopes never fault past their kernel limit.
    /// - Worker concurrency uses `effective_ram_budget_bytes = min(limit_bytes, live_avail_ram)` (when live
    ///   RAM is readable) and pure integer caps `cpu_cap = max(floor(4 * cpus / 5), 1)`,
    ///   `ram_cap = max(floor(effective_ram_budget_bytes / 256 MiB), 1)`, and
    ///   `resolved_threads = min(cpu_cap, ram_cap).max(1)` (or `min(override, ram_cap).max(1)` when overridden).
    ///
    /// Used by: `MemBudget::resolve`, `quantize_model_streaming_with_options`, `verify_auto_with_budget`,
    /// `dequantize_auto_with_budget`, and unit tests.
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
            let mut c = twelve_gib;
            if let Some(avail) = mem_avail {
                // Up to min(12 GiB, 45% of MemAvailable) unless caller pins --max-memory explicitly.
                c = c.min((avail.saturating_mul(45) / 100).max(16 * 1024 * 1024));
            }
            if let Some(cg) = cg_max {
                c = c.min((cg.saturating_mul(3) / 4).max(16 * 1024 * 1024));
            }
            c
        };
        let limit_bytes = match parsed {
            None => auto_cap,
            Some(req) => {
                let mut c = req.max(8 * 1024 * 1024);
                if let Some(cg) = cg_max {
                    c = c.min((cg.saturating_mul(3) / 4).max(8 * 1024 * 1024));
                }
                c
            }
        };

        let effective_ram_budget_bytes = match mem_avail {
            Some(avail) if avail > 0 => limit_bytes.min(avail),
            _ => limit_bytes,
        };
        let target_chunk_bytes = Self::compute_target_chunk_bytes(limit_bytes);
        let available_cpus = detect_available_cpus();
        let eff_threads_override = match threads_override {
            Some(n) => Some(n.max(1)),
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
    /// Used by: `quantize_shard_to_safetensors`, `verify_safetensors_shard`, `verify_lsi4_against_safetensors`,
    /// and `dequantize_lsi4_streaming`.
    /// Calls: None.
    #[inline]
    pub fn batch_ram_cap_bytes(&self) -> usize {
        (self.effective_ram_budget_bytes / 2)
            .max(4 * 1024 * 1024)
            .min(usize::MAX as u64) as usize
    }

    /// Execute closure `f` inside a scoped `rayon::ThreadPool` sized to `self.resolved_threads`
    /// without mutating or lazily initializing Rayon's global thread pool.
    ///
    /// Exactness: When `self.resolved_threads <= 1` and the caller is not already inside a Rayon
    /// pool, runs `f` directly on the caller thread (`0` worker threads spawned); when `> 1`, builds
    /// a dedicated scoped pool of exactly `self.resolved_threads` threads and drops it upon return.
    ///
    /// Used by: `quantize_model_streaming_with_options`, `quantize_safetensors_streaming_v3`,
    /// `verify_safetensors_shard`, `verify_lsi4_against_safetensors`, `dequantize_safetensors_shard`,
    /// and `dequantize_lsi4_streaming`.
    /// Calls: `rayon::ThreadPoolBuilder::build`, `rayon::ThreadPool::install`.
    pub fn install_in_pool<R: Send, F: FnOnce() -> R + Send>(&self, f: F) -> Result<R, String> {
        const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;
        if self.resolved_threads <= 1 {
            if rayon::current_thread_index().is_some() {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .stack_size(WORKER_STACK_BYTES)
                    .thread_name(|i| format!("bitlock-worker-{}", i))
                    .build()
                    .map_err(|e| format!("failed building 1-thread rayon pool: {}", e))?;
                return Ok(pool.install(f));
            }
            return Ok(f());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(self.resolved_threads)
            .stack_size(WORKER_STACK_BYTES)
            .thread_name(|i| format!("bitlock-worker-{}", i))
            .build()
            .map_err(|e| {
                format!(
                    "failed building {}-thread scoped rayon pool: {}",
                    self.resolved_threads, e
                )
            })?;
        Ok(pool.install(f))
    }

    /// Map a resolved `limit_bytes` ceiling to the per-chunk raw tensor payload byte target:
    /// - `limit_bytes <= 64 MiB`  -> `max(limit_bytes / 16, 1 MiB)`
    /// - `limit_bytes <= 4 GiB`   -> `clamp(limit_bytes / 16, 4 MiB, 512 MiB)`
    /// - `limit_bytes > 4 GiB`    -> `clamp(limit_bytes / 4, 512 MiB, 16 GiB)` (`15 GiB` at `60 GiB`)
    ///
    /// Mathematical exactness: Keeping `target_chunk_bytes <= limit_bytes / 16` under tight budgets
    /// (`<= 4 GiB`) reserves `15/16` of the memory ceiling for simultaneous raw input, normalized row
    /// staging, multi-plane encoded output, and `4 MiB` buffered Input/Output (`I/O`) writers; above
    /// `4 GiB`, `limit_bytes / 4` allows full-tensor single-chunk encoding on large-RAM hosts.
    ///
    /// Used by: `MemBudget::resolve` and `engine/tests/v03_streaming_packager.rs`.
    /// Calls: `usize::max`, `usize::clamp`.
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
    /// Mathematical exactness: Masking `max_rows & !15` rounds down to the largest positive multiple
    /// of `16` fitting inside `self.target_chunk_bytes` so every interior chunk aligns cleanly with
    /// `[16 x 64]` hardware Matrix-Core tiles; if a single `16`-row tile fits within `2 * target_chunk_bytes`,
    /// preserves `16`-row tile granularity before falling back to `max(max_rows, 1)` on extreme row widths.
    ///
    /// Used by: `quantize_safetensors_streaming_v3`, `quantize_shard_to_safetensors`, and tests.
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
    /// Mathematical exactness: Rounding upward via `((elems + 63) / 64) * 64` with floor `64` guarantees
    /// every non-final chunk has an exact multiple of `64` elements (`4 * 16`), preserving block alignment.
    ///
    /// Used by: `quantize_safetensors_streaming_v3`.
    /// Calls: `usize::max`.
    pub fn chunk_elems_for_width(&self, elem_bytes: usize) -> usize {
        let w = elem_bytes.max(1);
        let elems = (self.target_chunk_bytes / w).max(64);
        ((elems + 63) / 64) * 64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify piecewise `MemBudget::compute_target_chunk_bytes` scaling and 16-row Matrix-Core tile alignment.
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `MemBudget::compute_target_chunk_bytes`, `MemBudget::chunk_rows_for_shape`, `MemBudget::chunk_elems_for_width`.
    #[test]
    fn test_mem_budget_target_chunk_and_16_row_alignment() {
        assert_eq!(MemBudget::compute_target_chunk_bytes(8 * 1024 * 1024), 1024 * 1024);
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

    /// Verify exact integer `<= 80%` CPU thread cap, RAM-budget worker caps (`8M`, `512M`, `32G`),
    /// explicit `--threads` overrides, and scoped `rayon::ThreadPool` isolation.
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `compute_cpu_thread_cap_80pct`, `compute_worker_thread_budget`, `parse_threads_spec`,
    /// `MemBudget::resolve_with_threads`, `MemBudget::install_in_pool`.
    #[test]
    fn test_worker_thread_budget_80pct_cpu_and_ram_caps() {
        // Exact integer <= 80% CPU cap across 1, 2, 4, 8, 16, 32 CPUs.
        assert_eq!(compute_cpu_thread_cap_80pct(1), 1);
        assert_eq!(compute_cpu_thread_cap_80pct(2), 1);
        assert_eq!(compute_cpu_thread_cap_80pct(4), 3);
        assert_eq!(compute_cpu_thread_cap_80pct(8), 6);
        assert_eq!(compute_cpu_thread_cap_80pct(16), 12);
        assert_eq!(compute_cpu_thread_cap_80pct(32), 25);

        let pw = DEFAULT_PER_WORKER_WORKING_SET_BYTES; // 256 MiB
        let ram_8m = 8u64 * 1024 * 1024;
        let ram_512m = 512u64 * 1024 * 1024;
        let ram_1g = 1024u64 * 1024 * 1024;
        let ram_32g = 32u64 * 1024 * 1024 * 1024;

        // Tight 8M RAM -> 1 worker even on 32 CPUs.
        assert_eq!(compute_worker_thread_budget(32, ram_8m, pw, None), (1, 25, 1));
        // Tight 512M RAM -> RAM-capped to 2 workers on 32 CPUs (512 MiB / 256 MiB = 2).
        assert_eq!(compute_worker_thread_budget(32, ram_512m, pw, None), (2, 25, 2));
        // Tight 512M RAM on 2 CPUs -> CPU-capped to 1 worker.
        assert_eq!(compute_worker_thread_budget(2, ram_512m, pw, None), (1, 1, 2));
        // 1G RAM on 32 CPUs -> RAM-capped to 4 workers.
        assert_eq!(compute_worker_thread_budget(32, ram_1g, pw, None), (4, 25, 4));
        // 32G RAM on 32 CPUs -> 80% CPU-capped to 25 workers (ram_cap = 128).
        assert_eq!(compute_worker_thread_budget(32, ram_32g, pw, None), (25, 25, 128));
        // 32G RAM on 8 CPUs -> 80% CPU-capped to 6 workers.
        assert_eq!(compute_worker_thread_budget(8, ram_32g, pw, None), (6, 6, 128));

        // Explicit --threads override: can exceed 80% CPU cap when RAM allows, but stays <= ram_cap.
        assert_eq!(compute_worker_thread_budget(8, ram_32g, pw, Some(8)), (8, 6, 128));
        assert_eq!(compute_worker_thread_budget(32, ram_512m, pw, Some(16)), (2, 25, 2));
        assert_eq!(compute_worker_thread_budget(32, ram_32g, pw, Some(1)), (1, 25, 128));

        assert_eq!(parse_threads_spec("auto").unwrap(), None);
        assert_eq!(parse_threads_spec("4").unwrap(), Some(4));
        assert!(parse_threads_spec("0").is_err());
        assert!(parse_threads_spec("abc").is_err());

        // Scoped pool sizing verification without touching global rayon pool.
        let b1 = MemBudget::resolve_with_threads("512M", Some(1)).unwrap();
        assert_eq!(b1.resolved_threads, 1);
        let in_par_1 = b1.install_in_pool(in_scoped_parallel_pool).unwrap();
        assert!(!in_par_1);

        let b2 = MemBudget::resolve_with_threads("512M", Some(2)).unwrap();
        assert_eq!(b2.resolved_threads, 2);
        let (in_par_2, n_threads_2) = b2
            .install_in_pool(|| (in_scoped_parallel_pool(), rayon::current_num_threads()))
            .unwrap();
        assert!(in_par_2);
        assert_eq!(n_threads_2, 2);
    }
}
