// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Canonical benchmark catalog parser and Rule #1 codec recommendation engine.
//!
//! Reads `benchmarks/canonical_benchmark_results.json` using exact integer arithmetic
//! (hundredths of tok/s and shrink basis points, zero float drift per Core Rule 14)
//! and enforces Rule #1 staleness and speedup gates for each canonical source dtype.
//!
//! Used by: `crate::serve::model_metadata::mod`, `crate::cli::serve`.
//! Calls: `crate::serve::model_metadata::capabilities::format_id_label`, `serde_json`.

use super::capabilities::format_id_label;
use crate::next_gen_codec::binary_format::FormatId;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

/// Default repo-relative path to the canonical reproducible benchmark artifact.
pub const CANONICAL_BENCHMARK_REL_PATH: &str = "benchmarks/canonical_benchmark_results.json";

/// Maximum age (seconds) before a canonical benchmark report is surfaced as `"stale"` (`30` days).
pub const CANONICAL_BENCHMARK_MAX_AGE_SECS: u64 = 30 * 24 * 60 * 60;

/// Canonical lowercase input `source_dtype` display order for quantization recommendations.
pub const CANONICAL_SOURCE_DTYPES: &[&str] = &[
    "bf16",
    "fp16",
    "fp32",
    "fp8",
    "int8",
    "gptq_int4",
    "nvfp4",
];

/// Verified benchmark-derived codec recommendation for one canonical `source_dtype`.
///
/// All ratios, shrink basis points, and throughput comparisons are stored and evaluated
/// strictly in exact integer arithmetic (`Core Rule 14`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkRecommendation {
    pub source_dtype: String,
    pub format_id: u32,
    pub format_label: String,
    pub codec_name: String,
    pub model: String,
    pub verified: bool,
    pub recommended: bool,
    /// One of `"verified"`, `"stale"`, or `"unbenchmarked"`.
    pub status: String,
    pub stale: bool,
    pub reason: String,
    pub orig_bytes: u64,
    pub quant_bytes: u64,
    /// Exact integer bytes saved in basis points (`((orig - quant) * 10_000) / orig`).
    pub shrink_bps: u32,
    pub flips: u64,
    pub ties: u64,
    pub verify_tokens: u64,
    pub bench_tokens: u64,
    /// Throughput scaled by `100` (exact integer hundredths of tok/s, e.g. `23953` = `239.53`).
    pub bitlock_tok_per_sec_x100: Option<u64>,
    pub vk_native_tok_per_sec_x100: Option<u64>,
    pub hf_eager_tok_per_sec_x100: Option<u64>,
    pub hf_graph_tok_per_sec_x100: Option<u64>,
    pub timestamp: Option<String>,
    pub notes: String,
}

/// Parsed summary of `benchmarks/canonical_benchmark_results.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalBenchmarkReport {
    /// One of `"verified"`, `"stale"`, `"unbenchmarked"`, or `"invalid"`.
    pub status: String,
    pub source_path: Option<String>,
    pub timestamp: Option<String>,
    pub rocm_path_used: Option<String>,
    pub bench_tokens: Option<u64>,
    pub verify_tokens_min: Option<u64>,
    pub recommendations: BTreeMap<String, BenchmarkRecommendation>,
    pub note: String,
}

fn normalize_source_dtype(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => "bf16".to_string(),
        "fp16" | "f16" | "float16" => "fp16".to_string(),
        "fp32" | "f32" | "float32" => "fp32".to_string(),
        "fp8" | "fp8_e4m3" | "f8_e4m3" | "e4m3" => "fp8".to_string(),
        "int8" | "i8" | "w8a8" | "w8a8_i8" => "int8".to_string(),
        "gptq_int4" | "gptq" | "int4_gptq" => "gptq_int4".to_string(),
        "nvfp4" | "fp4" | "e2m1" => "nvfp4".to_string(),
        other => other.to_string(),
    }
}

/// Parse a non-negative JSON number into exact integer hundredths (`x100`) without float math.
fn parse_json_number_x100(val: Option<&Value>) -> Option<u64> {
    let num = val?.as_number()?;
    let raw = num.to_string();
    parse_decimal_x100(&raw)
}

fn parse_decimal_x100(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() || s.starts_with('-') {
        return None;
    }
    let (mantissa, exp10): (&str, i32) = match s.find(['e', 'E']) {
        Some(idx) => {
            let e = s[idx + 1..].parse::<i32>().ok()?;
            (&s[..idx], e)
        }
        None => (s, 0),
    };
    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mantissa, ""),
    };
    let mut digits = String::with_capacity(int_part.len() + frac_part.len());
    for ch in int_part.chars().chain(frac_part.chars()) {
        if !ch.is_ascii_digit() {
            return None;
        }
        digits.push(ch);
    }
    if digits.is_empty() {
        return None;
    }
    let frac_len = frac_part.len() as i32;
    // Target scale is 10^-2; shift decimal exponent by (exp10 + 2 - frac_len).
    let shift = exp10.checked_add(2)?.checked_sub(frac_len)?;
    if shift >= 0 {
        let mut scaled = digits.parse::<u128>().ok()?;
        for _ in 0..shift {
            scaled = scaled.checked_mul(10)?;
        }
        u64::try_from(scaled).ok()
    } else {
        let drop = (-shift) as usize;
        if drop > digits.len() {
            return Some(0);
        }
        let split = digits.len() - drop;
        let head = if split == 0 {
            0u128
        } else {
            digits[..split].parse::<u128>().ok()?
        };
        let round_up = digits.as_bytes()[split] >= b'5';
        u64::try_from(head + u128::from(round_up)).ok()
    }
}

/// Format an integer scaled by `100` (e.g., `23953` -> `"239.53"`).
pub fn format_x100(val: u64) -> String {
    format!("{}.{:02}", val / 100, val % 100)
}

/// Convert an integer scaled by `100` into a JSON numeric value via exact decimal text.
pub fn json_number_x100(val: Option<u64>) -> Value {
    match val {
        Some(v) => format_x100(v)
            .parse::<serde_json::Number>()
            .map(Value::Number)
            .unwrap_or(Value::Null),
        None => Value::Null,
    }
}

/// Exact integer Gregorian calendar conversion (Howard Hinnant algorithm) to Unix epoch seconds.
pub(super) fn parse_iso8601_utc_to_unix_secs(raw: &str) -> Option<u64> {
    let s = raw.trim();
    let date_part = s.get(0..10)?;
    let sep = s.as_bytes().get(10).copied()?;
    if sep != b'T' && sep != b't' && sep != b' ' {
        return None;
    }
    let time_part = s.get(11..19)?;
    if date_part.as_bytes().get(4) != Some(&b'-') || date_part.as_bytes().get(7) != Some(&b'-') {
        return None;
    }
    if time_part.as_bytes().get(2) != Some(&b':') || time_part.as_bytes().get(5) != Some(&b':') {
        return None;
    }
    let year: i64 = date_part[0..4].parse().ok()?;
    let month: u32 = date_part[5..7].parse().ok()?;
    let day: u32 = date_part[8..10].parse().ok()?;
    let hour: u64 = time_part[0..2].parse().ok()?;
    let minute: u64 = time_part[3..5].parse().ok()?;
    let second: u64 = time_part[6..8].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    if days < 0 {
        return None;
    }
    Some((days as u64) * 86_400 + hour * 3_600 + minute * 60 + second)
}

fn is_timestamp_stale(ts_opt: Option<&str>, now_unix_secs: u64) -> bool {
    let Some(ts) = ts_opt else {
        return true;
    };
    let Some(ts_secs) = parse_iso8601_utc_to_unix_secs(ts) else {
        return true;
    };
    now_unix_secs > ts_secs && (now_unix_secs - ts_secs) > CANONICAL_BENCHMARK_MAX_AGE_SECS
}

fn format_rec_reason(
    format_label: &str,
    model: &str,
    bitlock_x100: Option<u64>,
    hf_graph_x100: Option<u64>,
    hf_eager_x100: Option<u64>,
    shrink_bps: u32,
    verify_tokens: u64,
    bench_tokens: u64,
    stale: bool,
    timestamp: Option<&str>,
) -> String {
    if stale {
        let ts_disp = timestamp.unwrap_or("unknown date");
        return format!(
            "Stale benchmark ({}) for {} on {} — re-run scripts/run_canonical_benchmark.py to refresh.",
            ts_disp, format_label, model
        );
    }
    let mut parts: Vec<String> = Vec::new();
    if let Some(bl) = bitlock_x100 {
        // Rule #1: report headline speedup strictly against native HF/PyTorch (`hf_graph` or
        // `hf_eager`), never against pure-integer unquantized Vulkan (`vk_native`).
        let hf_baseline = hf_graph_x100
            .filter(|&v| v > 0)
            .map(|v| (v, "HF Graph"))
            .or_else(|| hf_eager_x100.filter(|&v| v > 0).map(|v| (v, "HF Eager")));
        if let Some((hf_x100, hf_label)) = hf_baseline {
            let ratio_x100 = ((bl as u128) * 100 + (hf_x100 as u128) / 2) / (hf_x100 as u128);
            parts.push(format!(
                "{} tok/s ({}x vs {})",
                format_x100(bl),
                format_x100(ratio_x100 as u64),
                hf_label
            ));
        } else {
            parts.push(format!("{} tok/s", format_x100(bl)));
        }
    }
    parts.push(format!("-{}% smaller", format_x100(shrink_bps as u64)));
    if verify_tokens > 0 && bench_tokens > 0 {
        parts.push(format!("0 flips ({}t bench / {}t verify)", bench_tokens, verify_tokens));
    } else {
        parts.push("0 flips".to_string());
    }
    format!("Verified on {}: {}", model, parts.join(", "))
}

/// Parse `benchmarks/canonical_benchmark_results.json` and select the best verified
/// recommendation per `source_dtype` strictly using Rule #1 integer invariants.
pub fn parse_canonical_benchmark_json(
    raw: &str,
    now_unix_secs: u64,
    source_path: Option<&str>,
) -> CanonicalBenchmarkReport {
    let source_path_owned = source_path.map(str::to_string);
    let parsed: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(err) => {
            return CanonicalBenchmarkReport {
                status: "invalid".to_string(),
                source_path: source_path_owned,
                timestamp: None,
                rocm_path_used: None,
                bench_tokens: None,
                verify_tokens_min: None,
                recommendations: BTreeMap::new(),
                note: format!(
                    "Invalid benchmark JSON ({}) — run scripts/run_canonical_benchmark.py to regenerate.",
                    err
                ),
            };
        }
    };

    let top_timestamp = parsed
        .get("timestamp")
        .and_then(Value::as_str)
        .map(str::to_string);
    let rocm_path_used = parsed
        .get("rocm_path_used")
        .and_then(Value::as_str)
        .map(str::to_string);
    let top_bench_tokens = parsed.get("bench_tokens").and_then(Value::as_u64);
    let top_verify_tokens_min = parsed.get("verify_tokens_min").and_then(Value::as_u64);

    let Some(rows) = parsed.get("results").and_then(Value::as_array) else {
        return CanonicalBenchmarkReport {
            status: "invalid".to_string(),
            source_path: source_path_owned,
            timestamp: top_timestamp,
            rocm_path_used,
            bench_tokens: top_bench_tokens,
            verify_tokens_min: top_verify_tokens_min,
            recommendations: BTreeMap::new(),
            note: "Benchmark JSON missing 'results' array — run scripts/run_canonical_benchmark.py.".to_string(),
        };
    };

    let mut best_by_dtype: BTreeMap<String, BenchmarkRecommendation> = BTreeMap::new();
    for row in rows {
        let Some(obj) = row.as_object() else {
            continue;
        };
        let verified = obj.get("verified").and_then(Value::as_bool).unwrap_or(false);
        let flips = obj.get("flips").and_then(Value::as_u64).unwrap_or(u64::MAX);
        let ties = obj.get("ties").and_then(Value::as_u64).unwrap_or(u64::MAX);
        let orig_bytes = obj.get("orig_bytes").and_then(Value::as_u64).unwrap_or(0);
        let quant_bytes = obj.get("quant_bytes").and_then(Value::as_u64).unwrap_or(0);
        let format_id = obj
            .get("format_id")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);

        // Enforce Rule #1 strictly from integer/boolean receipts (never trust unverified/non-shrinking rows).
        if !verified
            || flips != 0
            || ties != 0
            || orig_bytes == 0
            || quant_bytes == 0
            || quant_bytes >= orig_bytes
            || format_id == 0
            || FormatId::from_u32(format_id).is_none()
        {
            continue;
        }

        let Some(raw_dtype) = obj.get("source_dtype").and_then(Value::as_str) else {
            continue;
        };
        let source_dtype = normalize_source_dtype(raw_dtype);
        if source_dtype.is_empty() {
            continue;
        }

        let shrink_bps = (((orig_bytes - quant_bytes) as u128) * 10_000u128
            / (orig_bytes as u128)) as u32;
        let tps_obj = obj.get("tok_per_sec").and_then(Value::as_object);
        let bitlock_x100 = parse_json_number_x100(tps_obj.and_then(|m| m.get("bitlock")));
        let vk_native_x100 = parse_json_number_x100(tps_obj.and_then(|m| m.get("vk_native")));
        let hf_eager_x100 = parse_json_number_x100(tps_obj.and_then(|m| m.get("hf_eager")));
        let hf_graph_x100 = parse_json_number_x100(tps_obj.and_then(|m| m.get("hf_graph")));

        // Enforce Rule #1 speed gate strictly in exact integer hundredths of tok/s.
        let (Some(bl_x100), Some(vk_x100)) = (bitlock_x100, vk_native_x100) else {
            continue;
        };
        if bl_x100 == 0 || bl_x100 <= vk_x100 {
            continue;
        }
        // Require beating native HF/PyTorch whenever an HF baseline is available (`N/A` HF
        // formats such as `gptq_int4`/`nvfp4` remain eligible when verified/0-flip/shrinking).
        let detail_obj = obj.get("detail").and_then(Value::as_object);
        let beats_hf_graph = detail_obj
            .and_then(|d| d.get("beats_hf_graph"))
            .and_then(Value::as_bool);
        let beats_hf_eager = detail_obj
            .and_then(|d| d.get("beats_hf_eager"))
            .and_then(Value::as_bool);
        if beats_hf_graph == Some(false) || beats_hf_eager == Some(false) {
            continue;
        }
        if let Some(hf_g) = hf_graph_x100.filter(|&v| v > 0) {
            if bl_x100 <= hf_g {
                continue;
            }
        }
        if let Some(hf_e) = hf_eager_x100.filter(|&v| v > 0) {
            if bl_x100 <= hf_e {
                continue;
            }
        }

        let row_ts = obj
            .get("timestamp")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| top_timestamp.clone());
        let stale = is_timestamp_stale(row_ts.as_deref(), now_unix_secs);
        let recommended = obj.get("recommended").and_then(Value::as_bool).unwrap_or(false);
        let codec_name = obj
            .get("codec_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let verify_tokens = obj
            .get("verify_tokens")
            .and_then(Value::as_u64)
            .or(top_verify_tokens_min)
            .unwrap_or(0);
        let bench_tokens = obj
            .get("bench_tokens")
            .and_then(Value::as_u64)
            .or(top_bench_tokens)
            .unwrap_or(0);
        let notes = obj
            .get("notes")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let format_label = format_id_label(format_id);
        let reason = format_rec_reason(
            &format_label,
            &model,
            bitlock_x100,
            hf_graph_x100,
            hf_eager_x100,
            shrink_bps,
            verify_tokens,
            bench_tokens,
            stale,
            row_ts.as_deref(),
        );
        let cand = BenchmarkRecommendation {
            source_dtype: source_dtype.clone(),
            format_id,
            format_label,
            codec_name,
            model,
            verified: true,
            recommended: recommended && !stale,
            status: if stale { "stale".to_string() } else { "verified".to_string() },
            stale,
            reason,
            orig_bytes,
            quant_bytes,
            shrink_bps,
            flips,
            ties,
            verify_tokens,
            bench_tokens,
            bitlock_tok_per_sec_x100: bitlock_x100,
            vk_native_tok_per_sec_x100: vk_native_x100,
            hf_eager_tok_per_sec_x100: hf_eager_x100,
            hf_graph_tok_per_sec_x100: hf_graph_x100,
            timestamp: row_ts,
            notes,
        };

        let replace = match best_by_dtype.get(&source_dtype) {
            None => true,
            Some(prev) => {
                let cand_key = (
                    !cand.stale,
                    cand.verify_tokens >= 192,
                    cand.recommended,
                    cand.bitlock_tok_per_sec_x100.unwrap_or(0),
                    cand.shrink_bps,
                    cand.verify_tokens,
                    std::cmp::Reverse(cand.format_id),
                );
                let prev_key = (
                    !prev.stale,
                    prev.verify_tokens >= 192,
                    prev.recommended,
                    prev.bitlock_tok_per_sec_x100.unwrap_or(0),
                    prev.shrink_bps,
                    prev.verify_tokens,
                    std::cmp::Reverse(prev.format_id),
                );
                cand_key > prev_key
            }
        };
        if replace {
            best_by_dtype.insert(source_dtype, cand);
        }
    }

    // Mark the winning fresh entry per dtype as `recommended: true` even if the JSON omitted the flag.
    for rec in best_by_dtype.values_mut() {
        if !rec.stale {
            rec.recommended = true;
        }
    }

    if best_by_dtype.is_empty() {
        return CanonicalBenchmarkReport {
            status: "unbenchmarked".to_string(),
            source_path: source_path_owned,
            timestamp: top_timestamp,
            rocm_path_used,
            bench_tokens: top_bench_tokens,
            verify_tokens_min: top_verify_tokens_min,
            recommendations: best_by_dtype,
            note: "No verified 0-flip shrinking entries in benchmark JSON — run scripts/run_canonical_benchmark.py.".to_string(),
        };
    }

    let any_fresh = best_by_dtype.values().any(|r| !r.stale);
    let all_fresh = best_by_dtype.values().all(|r| !r.stale);
    let status = if all_fresh {
        "verified".to_string()
    } else {
        "stale".to_string()
    };
    let note = if all_fresh {
        format!(
            "Loaded {} verified dtype recommendations from {}.",
            best_by_dtype.len(),
            source_path.unwrap_or(CANONICAL_BENCHMARK_REL_PATH)
        )
    } else if any_fresh {
        format!(
            "Some benchmark entries are stale (> {} days) — re-run scripts/run_canonical_benchmark.py.",
            CANONICAL_BENCHMARK_MAX_AGE_SECS / 86_400
        )
    } else {
        format!(
            "All benchmark entries are stale (> {} days) — re-run scripts/run_canonical_benchmark.py.",
            CANONICAL_BENCHMARK_MAX_AGE_SECS / 86_400
        )
    };

    CanonicalBenchmarkReport {
        status,
        source_path: source_path_owned,
        timestamp: top_timestamp,
        rocm_path_used,
        bench_tokens: top_bench_tokens,
        verify_tokens_min: top_verify_tokens_min,
        recommendations: best_by_dtype,
        note,
    }
}

/// Locate `benchmarks/canonical_benchmark_results.json` from `BITLOCK_BENCHMARK_JSON`,
/// current working directory ancestors, or the `bitlock` executable ancestors.
pub fn resolve_canonical_benchmark_path() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BITLOCK_BENCHMARK_JSON") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
        }
    }
    for root in roots {
        let mut cur = Some(root.as_path());
        for _ in 0..5 {
            let Some(dir) = cur else { break };
            let cand = dir.join(CANONICAL_BENCHMARK_REL_PATH);
            if cand.is_file() {
                return Some(cand);
            }
            cur = dir.parent();
        }
    }
    None
}

/// Load and validate dynamic codec recommendations from `benchmarks/canonical_benchmark_results.json`.
///
/// Returns `status = "unbenchmarked"` with zero hardcoded claims whenever the file is absent.
pub fn load_canonical_benchmark_recommendations() -> CanonicalBenchmarkReport {
    let now_unix_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let Some(path) = resolve_canonical_benchmark_path() else {
        return CanonicalBenchmarkReport {
            status: "unbenchmarked".to_string(),
            source_path: None,
            timestamp: None,
            rocm_path_used: None,
            bench_tokens: None,
            verify_tokens_min: None,
            recommendations: BTreeMap::new(),
            note: format!(
                "Unbenchmarked: {} not found — run scripts/run_canonical_benchmark.py to populate recommendations.",
                CANONICAL_BENCHMARK_REL_PATH
            ),
        };
    };
    let path_str = path.to_string_lossy().into_owned();
    match fs::read_to_string(&path) {
        Ok(raw) => parse_canonical_benchmark_json(&raw, now_unix_secs, Some(&path_str)),
        Err(err) => CanonicalBenchmarkReport {
            status: "invalid".to_string(),
            source_path: Some(path_str),
            timestamp: None,
            rocm_path_used: None,
            bench_tokens: None,
            verify_tokens_min: None,
            recommendations: BTreeMap::new(),
            note: format!("Failed to read benchmark JSON: {}", err),
        },
    }
}
