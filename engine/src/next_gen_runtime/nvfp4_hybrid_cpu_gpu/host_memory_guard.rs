// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic host memory, cgroup reclaim accounting, and pinning safety guards
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/host_memory_guard.rs`).
//!
//! Ported cleanly from `Strata-orig/src/core/expert_source.cpp` (`detail::{cgroup_available_bytes,
//! clamp_resident_budget, pin_depends_on_reclaim, pin_step_fits, meminfo_bytes, numa_pin_free}`)
//! and `Strata/Strata/src/platform/memory.cpp` without any OS-specific syscalls, `/proc` hard
//! dependencies, or floating-point arithmetic.
//!
//! Used by: hybrid CPU+GPU resident arena loader and memory planner in `nvfp4_hybrid_cpu_gpu`.
//! Calls: Rust `std` only.

/// Default safety margin left after clamping a resident host-RAM allocation (`256 MiB`).
pub const RESIDENT_CLAMP_MARGIN_BYTES: u64 = 256 * 1024 * 1024;

/// Parsed cgroup memory accounting snapshot used to estimate reclaim-safe headroom.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CgroupMemoryStat {
    pub valid: bool,
    pub current_bytes: u64,
    pub inactive_file_bytes: u64,
    pub file_dirty_bytes: u64,
    pub file_writeback_bytes: u64,
}

/// Snapshot of host memory availability reported by a platform-agnostic `HostMemoryProbe`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMemorySnapshot {
    pub physical_available_bytes: u64,
    pub commit_available_bytes: u64,
    pub reclaimable_cache_bytes: u64,
}

/// Platform-agnostic trait supplying host physical and commit headroom for resident expert pinning.
///
/// Production OS backends (or unit-test fakes) implement this trait without leaking platform-only
/// syscalls (`mlock`, `VirtualLock`, `/proc/meminfo`, `DXGI`) into the core hybrid runtime.
pub trait HostMemoryProbe {
    /// Query current physical and commit headroom, or `None` if unavailable on this platform.
    fn sample(&self) -> Option<HostMemorySnapshot>;
}

/// Deterministic `std`-only fallback probe backed by caller-configured budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticHostMemoryProbe {
    snapshot: Option<HostMemorySnapshot>,
}

impl StaticHostMemoryProbe {
    /// Construct a probe returning a fixed snapshot (useful for explicit CLI limits and tests).
    pub const fn fixed(snapshot: HostMemorySnapshot) -> Self {
        Self {
            snapshot: Some(snapshot),
        }
    }

    /// Construct a probe reporting unknown OS memory limits (`sample()` returns `None`).
    pub const fn unknown() -> Self {
        Self { snapshot: None }
    }
}

impl HostMemoryProbe for StaticHostMemoryProbe {
    #[inline]
    fn sample(&self) -> Option<HostMemorySnapshot> {
        self.snapshot
    }
}

/// Compute available bytes inside a cgroup memory limit after crediting clean inactive file cache.
/// Returns `None` if `stat.valid` is `false`.
pub fn cgroup_available_bytes(limit_bytes: u64, stat: &CgroupMemoryStat) -> Option<u64> {
    if !stat.valid {
        return None;
    }
    // Bound inactive_file to charged current_bytes to tolerate concurrent kernel stat updates.
    let mut reclaimable = stat.inactive_file_bytes.min(stat.current_bytes);
    reclaimable = reclaimable.saturating_sub(stat.file_dirty_bytes);
    reclaimable = reclaimable.saturating_sub(stat.file_writeback_bytes);
    let usage_after_reclaim = stat.current_bytes.saturating_sub(reclaimable);
    Some(limit_bytes.saturating_sub(usage_after_reclaim))
}

/// Clamp a requested resident host-RAM allocation to `min(physical, commit) - headroom`
/// (with an extra `RESIDENT_CLAMP_MARGIN_BYTES` safety buffer when clamping occurs).
#[inline]
pub fn clamp_resident_budget(
    requested_bytes: u64,
    physical_bytes: u64,
    commit_bytes: u64,
    headroom_bytes: u64,
) -> u64 {
    let available = physical_bytes.min(commit_bytes);
    let room = available.saturating_sub(headroom_bytes);
    if requested_bytes <= room {
        requested_bytes
    } else {
        // Matches Strata-orig `expert_source.cpp`: apply extra margin once clamping triggers.
        room.saturating_sub(RESIDENT_CLAMP_MARGIN_BYTES)
    }
}

/// Return `true` when pinning `bytes` requires the kernel to reclaim page cache first.
#[inline]
pub fn pin_depends_on_reclaim(free_now_bytes: u64, bytes: u64, reserve_bytes: u64) -> bool {
    bytes > 0 && free_now_bytes < bytes.saturating_add(reserve_bytes)
}

/// Return `true` when pinning one incremental `step_bytes` chunk preserves `reserve_bytes`.
#[inline]
pub fn pin_step_fits(available_bytes: u64, step_bytes: u64, reserve_bytes: u64) -> bool {
    available_bytes >= step_bytes.saturating_add(reserve_bytes)
}

/// Bound usable multi-NUMA free memory so balanced per-node pinning cannot exhaust the smallest
/// NUMA node prematurely (`Strata-orig` `numa_pin_free`).
#[inline]
pub fn numa_pin_free_bytes(global_free_bytes: u64, node_free_bytes: &[u64]) -> u64 {
    if node_free_bytes.len() < 2 {
        return global_free_bytes;
    }
    let Some(&smallest) = node_free_bytes.iter().min() else {
        return global_free_bytes;
    };
    let balanced_cap = smallest.saturating_mul(node_free_bytes.len() as u64);
    global_free_bytes.min(balanced_cap)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cgroup_available_bytes_credits_only_clean_inactive_file() {
        let invalid = CgroupMemoryStat::default();
        assert_eq!(cgroup_available_bytes(1000, &invalid), None);

        let stat = CgroupMemoryStat {
            valid: true,
            current_bytes: 800,
            inactive_file_bytes: 900, // races above current_bytes; must be clamped to 800
            file_dirty_bytes: 100,
            file_writeback_bytes: 50,
        };
        // Reclaimable = min(900, 800) - 100 - 50 = 650; usage_after = 150; avail = 850.
        assert_eq!(cgroup_available_bytes(1000, &stat), Some(850));
    }

    #[test]
    fn test_clamp_resident_budget_and_pin_guards() {
        let gib = 1024 * 1024 * 1024u64;
        assert_eq!(
            clamp_resident_budget(10 * gib, 32 * gib, 20 * gib, 2 * gib),
            10 * gib
        );
        assert_eq!(
            clamp_resident_budget(30 * gib, 32 * gib, 20 * gib, 2 * gib),
            18 * gib - RESIDENT_CLAMP_MARGIN_BYTES
        );
        assert_eq!(clamp_resident_budget(5 * gib, 1 * gib, 1 * gib, 2 * gib), 0);

        assert!(!pin_depends_on_reclaim(100, 0, 50));
        assert!(pin_depends_on_reclaim(100, 60, 50));
        assert!(!pin_depends_on_reclaim(110, 60, 50));
        assert!(pin_step_fits(110, 60, 50));
        assert!(!pin_step_fits(109, 60, 50));
    }

    #[test]
    fn test_numa_pin_free_and_meminfo_parser_and_static_probe() {
        assert_eq!(numa_pin_free_bytes(100, &[]), 100);
        assert_eq!(numa_pin_free_bytes(100, &[40]), 100);
        assert_eq!(numa_pin_free_bytes(100, &[30, 70]), 60);
        assert_eq!(numa_pin_free_bytes(50, &[30, 70]), 50);

        let text = "MemAvailable:   1234 kB\nCached:  567 kB\nSwapFree: 0 kB\n";
        assert_eq!(parse_meminfo_bytes(text, "MemAvailable"), 1234 * 1024);
        assert_eq!(parse_meminfo_bytes(text, "Cached"), 567 * 1024);
        assert_eq!(parse_meminfo_bytes(text, "Missing"), 0);

        assert_eq!(StaticHostMemoryProbe::unknown().sample(), None);
        let snap = HostMemorySnapshot {
            physical_available_bytes: 1024,
            commit_available_bytes: 2048,
            reclaimable_cache_bytes: 256,
        };
        assert_eq!(StaticHostMemoryProbe::fixed(snap).sample(), Some(snap));
    }
}
