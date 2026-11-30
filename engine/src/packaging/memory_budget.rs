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
    parse_size_arg, parse_size_spec,
};
use serde::{Deserialize, Serialize};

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

/// Adaptive host random-access memory (`RAM`) budget (`--max-memory <SIZE|auto>`) honoring both
/// Linux `/proc/meminfo` (`MemAvailable`) and Linux control group version 2 (`cgroup v2`)
/// `memory.max` limits so out-of-core streaming quantization never triggers kernel out-of-memory kills.
///
/// Used by: `quantize_safetensors_streaming_v3`, `quantize_shard_to_safetensors`,
/// `quantize_model_streaming`, and `engine/tests/v03_streaming_packager.rs`.
/// Calls: `MemBudget::resolve`, `MemBudget::compute_target_chunk_bytes`,
/// `MemBudget::chunk_rows_for_shape`, and `MemBudget::chunk_elems_for_width`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemBudget {
    /// Effective normalized specification string (for example, `"auto"`, `"512M"`, or `"60G"`).
    pub spec: String,
    /// Resolved host memory ceiling in bytes enforced on streaming buffers.
    pub limit_bytes: u64,
    /// Per-chunk raw payload byte budget derived from `limit_bytes` allowing encoder scratch headroom.
    pub target_chunk_bytes: usize,
    /// Snapshot of `/proc/meminfo` `MemAvailable` in bytes at resolution time, if readable.
    pub mem_available_bytes: Option<u64>,
    /// Tightest finite ancestor `cgroup v2` `memory.max` byte limit at resolution time, if active.
    pub cgroup_memory_max_bytes: Option<u64>,
}

impl MemBudget {
    /// Resolve `spec` (`"auto"` or an explicit size such as `"8M"`, `"512M"`, `"60G"`) against live
    /// host `MemAvailable` and `cgroup v2` `memory.max` limits.
    ///
    /// Mathematical exactness:
    /// - Under `"auto"`, caps `limit_bytes` at `min(12 GiB, floor(0.45 * MemAvailable), floor(0.75 * cgroup_max))`
    ///   with a `16 MiB` minimum floor so concurrent processes retain ample headroom.
    /// - Under an explicit `req` byte cap (for example, `"8M"` or `"60G"`), honors `max(req, 8 MiB)`
    ///   while still clamping to `floor(0.75 * cgroup_max)` (`>= 8 MiB`) so hard `systemd-run -p MemoryMax=...`
    ///   control-groupscopes never fault past their kernel limit.
    ///
    /// Used by: `quantize_safetensors_streaming_v3`, `quantize_model_streaming`, and unit/integration tests.
    /// Calls: `detect_mem_available_bytes`, `detect_cgroup_memory_max_bytes`,
    /// `resolve_max_memory_spec`, `parse_size_spec`, `MemBudget::compute_target_chunk_bytes`.
    pub fn resolve(spec: &str) -> Result<Self, String> {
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

        let target_chunk_bytes = Self::compute_target_chunk_bytes(limit_bytes);

        Ok(Self {
            spec: eff_spec,
            limit_bytes,
            target_chunk_bytes,
            mem_available_bytes: mem_avail,
            cgroup_memory_max_bytes: cg_max,
        })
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
        if limit_bytes <= 64 * 1024 * 1024 {
            ((limit_bytes / 16) as usize).max(1024 * 1024)
        } else if limit_bytes <= 4 * 1024 * 1024 * 1024 {
            ((limit_bytes / 16) as usize).clamp(4 * 1024 * 1024, 512 * 1024 * 1024)
        } else {
            let scaled = (limit_bytes / 4).min(16 * 1024 * 1024 * 1024) as usize;
            scaled.clamp(512 * 1024 * 1024, 16 * 1024 * 1024 * 1024)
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
            target_chunk_bytes: 1024 * 1024,
            mem_available_bytes: None,
            cgroup_memory_max_bytes: None,
        };
        assert_eq!(budget.chunk_rows_for_shape(256, 4096 * 4), 64);
        assert_eq!(budget.chunk_elems_for_width(2) % 64, 0);
    }
}
