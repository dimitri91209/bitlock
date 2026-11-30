// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Human-readable byte-size parsers and Linux `/proc/meminfo` + cgroup v2 memory-budget detectors.
//!
//! Centralizes parsing of CLI/YAML/environment memory caps (`--mem-max`, `--max-memory`, `--vram-max`,
//! `"512M"`, `"60G"`, `"auto"`) and live host memory-ceiling detection across `/proc/meminfo`
//! (`MemAvailable`) and Linux control group v2 (`memory.max`) hierarchies.
//!
//! Used by: Streaming checkpoint packagers, runtime memory budgeters, CLI flags, and ABI tests.
//! Calls: Standard library `std::fs`, `std::env`, and `std::path`.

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

/// Query `/proc/meminfo` for `MemAvailable` in bytes on Linux, returning `None` if unavailable.
///
/// Used by: `detect_mem_max_bytes` and streaming `MemBudget` auto-sizing.
/// Calls: `std::fs::read_to_string`.
pub fn detect_mem_available_bytes() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kib) = tok.parse::<u64>() {
                    return Some(kib.saturating_mul(1024));
                }
            }
        }
    }
    None
}

/// Walk the Linux cgroup v2 ancestor chain of the current process (`/proc/self/cgroup` -> `/sys/fs/cgroup/.../memory.max`)
/// and return the tightest finite `memory.max` byte ceiling, or `None` when unconstrained (`"max"`).
///
/// Used by: `detect_mem_max_bytes` and `systemd-run -p MemoryMax=...` bounded streaming runs.
/// Calls: `std::fs::read_to_string`, `Path::pop`.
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
}
