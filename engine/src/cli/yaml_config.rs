// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Zero-dependency YAML loader for `bitlock.yaml` quantization, verification, and serving settings.
//!
//! Parses flat and two-level (`disable:`, `serve:`, `disable_dtypes:`) `bitlock.yaml` files without
//! adding external YAML crates so offline `cargo --offline` builds stay dependency-minimal.
//!
//! Used by: `crate::cli::args`, `crate::cli::commands_*`, `crate::config_yaml`, and CLI integration tests.
//! Calls: `crate::common::disable_flags::DisableConfig`, `crate::common::gpu_abi_layout::AccuracyMode`,
//! and standard library `std::fs`.

pub use crate::common::disable_flags::DisableConfig;
use crate::common::gpu_abi_layout::AccuracyMode;
use std::fs;
use std::path::Path;

/// Serving configuration section (`serve:` in `bitlock.yaml`) consumed by `bitlock emit-configs`.
///
/// Used by: `BitLockYamlConfig` and `crate::cli::commands_emit_configs::run_emit_configs`.
/// Calls: None (plain configuration struct).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServeConfig {
    pub out_dir: Option<String>,
    pub model_id: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub lemonade_port: Option<u16>,
    pub device: Option<String>,
    pub dtype: Option<String>,
}

/// Complete parsed representation of a `bitlock.yaml` configuration file.
///
/// Used by: `parse_yaml_str`, `load_yaml_config`, `crate::cli::args::CommonFlags::apply_yaml`, and CLI subcommands.
/// Calls: None (plain configuration struct).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BitLockYamlConfig {
    pub input: Option<String>,
    pub output: Option<String>,
    pub max_memory: Option<String>,
    pub vram_max: Option<String>,
    pub threads: Option<usize>,
    pub compute_units: Option<String>,
    pub target_arch: Option<String>,
    pub mode: Option<String>,
    pub bitwise_strict: Option<bool>,
    pub format: Option<String>,
    pub backend: Option<String>,
    pub rocm_path: Option<String>,
    pub report_out: Option<String>,
    pub max_tensors: Option<usize>,
    pub disable: DisableConfig,
    pub disable_dtypes: Vec<String>,
    pub enable: DisableConfig,
    pub enable_dtypes: Vec<String>,
    pub serve: ServeConfig,
}

/// Set the boolean toggle matching `key` on `target` ONLY when `val` is `true` (keeping `false` neutral).
///
/// Used by: `parse_yaml_str` (`disable:`, `enable:`, and top-level `<dtype>: true|false` keys).
/// Calls: None.
fn apply_dtype_toggle_if_true(target: &mut DisableConfig, key: &str, val: bool) -> bool {
    match key {
        "fp4" => {
            if val {
                target.fp4 = true;
            }
            true
        }
        "int4" => {
            if val {
                target.int4 = true;
            }
            true
        }
        "sparse_int4" => {
            if val {
                target.sparse_int4 = true;
            }
            true
        }
        "dense_int4" => {
            if val {
                target.dense_int4 = true;
            }
            true
        }
        "fp8" => {
            if val {
                target.fp8 = true;
            }
            true
        }
        "int8" => {
            if val {
                target.int8 = true;
            }
            true
        }
        "bf16" => {
            if val {
                target.bf16 = true;
            }
            true
        }
        "fp16" => {
            if val {
                target.fp16 = true;
            }
            true
        }
        "fp32" => {
            if val {
                target.fp32 = true;
            }
            true
        }
        "f64" | "fp64" => {
            if val {
                target.f64 = true;
            }
            true
        }
        _ => false,
    }
}

/// Strip unquoted `#` trailing comments from a single YAML line while preserving `#` inside quotes.
///
/// Used by: `parse_yaml_str`.
/// Calls: `str::as_bytes`.
fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let bytes = line.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'#' if !in_single && !in_double => {
                if idx == 0 || bytes[idx - 1].is_ascii_whitespace() {
                    return &line[..idx];
                }
            }
            _ => {}
        }
    }
    line
}

/// Trim surrounding whitespace and single/double quotes from a YAML scalar, mapping empty/`~`/`null` to `None`.
///
/// Used by: `parse_inline_list` and `parse_yaml_str`.
/// Calls: `str::trim`.
fn unquote_scalar(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() || s == "~" || s.eq_ignore_ascii_case("null") {
        return None;
    }
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
    {
        let inner = &s[1..s.len() - 1];
        if inner.is_empty() {
            return None;
        }
        return Some(inner.to_string());
    }
    Some(s.to_string())
}

/// Parse a YAML boolean literal (`true`/`yes`/`on`/`1` vs `false`/`no`/`off`/`0`).
///
/// Used by: `parse_yaml_str`.
/// Calls: `str::to_ascii_lowercase`.
fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        other => Err(format!("invalid boolean '{}' in config YAML", other)),
    }
}

/// Parse an inline YAML bracketed list (`[fp4, int8]`) or single scalar value into a `Vec<String>`.
///
/// Used by: `parse_yaml_str`.
/// Calls: `unquote_scalar`.
fn parse_inline_list(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() >= 2 {
        let inner = &trimmed[1..trimmed.len() - 1];
        return inner.split(',').filter_map(unquote_scalar).collect();
    }
    unquote_scalar(trimmed).into_iter().collect()
}

/// Parse a UTF-8 `bitlock.yaml` string into a validated `BitLockYamlConfig`.
///
/// Used by: `load_yaml_config` and unit tests.
/// Calls: `strip_yaml_comment`, `unquote_scalar`, `parse_bool`, `parse_inline_list`.
pub fn parse_yaml_str(content: &str) -> Result<BitLockYamlConfig, String> {
    let mut cfg = BitLockYamlConfig::default();
    let mut section: Option<String> = None;
    let mut section_indent: usize = 0;

    for (line_no, raw_line) in content.lines().enumerate() {
        let clean = strip_yaml_comment(raw_line);
        let trimmed = clean.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = clean.len() - clean.trim_start().len();
        if indent <= section_indent && !trimmed.starts_with('-') {
            section = None;
        }

        if trimmed.starts_with('-') && section.as_deref() == Some("disable_dtypes") {
            let item = trimmed[1..].trim();
            if let Some(val) = unquote_scalar(item) {
                cfg.disable_dtypes.push(val);
            }
            continue;
        }
        if trimmed.starts_with('-') && section.as_deref() == Some("enable_dtypes") {
            let item = trimmed[1..].trim();
            if let Some(val) = unquote_scalar(item) {
                cfg.enable_dtypes.push(val);
            }
            continue;
        }

        let Some(colon) = trimmed.find(':') else {
            return Err(format!("line {}: expected 'key: value' in YAML", line_no + 1));
        };
        let key = trimmed[..colon]
            .trim()
            .to_ascii_lowercase()
            .replace('-', "_");
        let val_raw = trimmed[colon + 1..].trim();

        match section.as_deref() {
            Some("disable") if indent > section_indent => {
                let b = parse_bool(val_raw)?;
                if !apply_dtype_toggle_if_true(&mut cfg.disable, key.as_str(), b) {
                    return Err(format!("line {}: unknown disable key '{}'", line_no + 1, key));
                }
                continue;
            }
            Some("enable") if indent > section_indent => {
                let b = parse_bool(val_raw)?;
                if !apply_dtype_toggle_if_true(&mut cfg.enable, key.as_str(), b) {
                    return Err(format!("line {}: unknown enable key '{}'", line_no + 1, key));
                }
                continue;
            }
            Some("serve") if indent > section_indent => {
                match key.as_str() {
                    "out_dir" => cfg.serve.out_dir = unquote_scalar(val_raw),
                    "model_id" => cfg.serve.model_id = unquote_scalar(val_raw),
                    "host" => cfg.serve.host = unquote_scalar(val_raw),
                    "port" => {
                        if let Some(s) = unquote_scalar(val_raw) {
                            cfg.serve.port = Some(
                                s.parse::<u16>().map_err(|_| {
                                    format!("line {}: invalid serve.port '{}'", line_no + 1, s)
                                })?,
                            );
                        }
                    }
                    "lemonade_port" => {
                        if let Some(s) = unquote_scalar(val_raw) {
                            cfg.serve.lemonade_port = Some(s.parse::<u16>().map_err(|_| {
                                format!("line {}: invalid serve.lemonade_port '{}'", line_no + 1, s)
                            })?);
                        }
                    }
                    "device" => cfg.serve.device = unquote_scalar(val_raw),
                    "dtype" => cfg.serve.dtype = unquote_scalar(val_raw),
                    other => {
                        return Err(format!("line {}: unknown serve key '{}'", line_no + 1, other))
                    }
                }
                continue;
            }
            _ => {}
        }

        if val_raw.is_empty()
            && matches!(
                key.as_str(),
                "disable" | "enable" | "serve" | "disable_dtypes" | "enable_dtypes"
            )
        {
            section = Some(key);
            section_indent = indent;
            continue;
        }

        match key.as_str() {
            "input" | "model_dir" => cfg.input = unquote_scalar(val_raw),
            "output" | "out_dir" => cfg.output = unquote_scalar(val_raw),
            "max_memory" | "mem_max" => cfg.max_memory = unquote_scalar(val_raw),
            "vram_max" => cfg.vram_max = unquote_scalar(val_raw),
            "threads" => {
                if let Some(s) = unquote_scalar(val_raw) {
                    cfg.threads = crate::common::memory_budget::parse_threads_spec(&s)
                        .map_err(|e| format!("line {}: {}", line_no + 1, e))?;
                } else {
                    cfg.threads = None;
                }
            }
            "compute_units" | "vulkan_compute_units" | "gpu_compute_units" => {
                if let Some(s) = unquote_scalar(val_raw) {
                    crate::common::hardware_specs::parse_compute_units_spec(&s)
                        .map_err(|e| format!("line {}: {}", line_no + 1, e))?;
                    cfg.compute_units = Some(s);
                } else {
                    cfg.compute_units = None;
                }
            }
            "target_arch" | "arch" => cfg.target_arch = unquote_scalar(val_raw),
            "mode" | "accuracy_mode" => {
                if let Some(s) = unquote_scalar(val_raw) {
                    AccuracyMode::parse_str(&s)
                        .map_err(|e| format!("line {}: {}", line_no + 1, e))?;
                    cfg.mode = Some(s);
                } else {
                    cfg.mode = None;
                }
            }
            "bitwise_strict" => cfg.bitwise_strict = Some(parse_bool(val_raw)?),
            "format" => cfg.format = unquote_scalar(val_raw),
            "backend" => cfg.backend = unquote_scalar(val_raw),
            "rocm_path" => cfg.rocm_path = unquote_scalar(val_raw),
            "report_out" => cfg.report_out = unquote_scalar(val_raw),
            "max_tensors" => {
                if let Some(s) = unquote_scalar(val_raw) {
                    cfg.max_tensors = Some(
                        s.parse::<usize>().map_err(|_| {
                            format!("line {}: invalid max_tensors '{}'", line_no + 1, s)
                        })?,
                    );
                }
            }
            "disable_dtypes" => {
                cfg.disable_dtypes.extend(parse_inline_list(val_raw));
            }
            "enable_dtypes" => {
                cfg.enable_dtypes.extend(parse_inline_list(val_raw));
            }
            "fp4" | "int4" | "sparse_int4" | "dense_int4" | "fp8" | "int8" | "bf16" | "fp16"
            | "fp32" | "f64" | "fp64" => {
                let b = parse_bool(val_raw)?;
                if b {
                    apply_dtype_toggle_if_true(&mut cfg.enable, key.as_str(), true);
                } else {
                    apply_dtype_toggle_if_true(&mut cfg.disable, key.as_str(), true);
                }
            }
            other => {
                return Err(format!("line {}: unknown config key '{}'", line_no + 1, other));
            }
        }
    }
    Ok(cfg)
}

/// Read a `bitlock.yaml` file from `path` on disk and parse it into `BitLockYamlConfig`.
///
/// Used by: `crate::cli::args::load_optional_config`.
/// Calls: `fs::read_to_string`, `parse_yaml_str`.
pub fn load_yaml_config<P: AsRef<Path>>(path: P) -> Result<BitLockYamlConfig, String> {
    let path_ref = path.as_ref();
    let content = fs::read_to_string(path_ref)
        .map_err(|e| format!("failed reading config '{}': {}", path_ref.display(), e))?;
    parse_yaml_str(&content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_bitlock_yaml() {
        let sample = r#"
input: "./models/qwen3-4b"
output: ./models/qwen3-4b-bitlock
max_memory: 12G
vram_max: auto
mode: compact
format: safetensors
backend: auto
rocm_path: ""
disable:
  fp4: true
  sparse_int4: false
  fp8: true
disable_dtypes: [int8]
serve:
  port: 8096
  host: 127.0.0.1
"#;
        let cfg = parse_yaml_str(sample).expect("parse valid bitlock.yaml");
        assert_eq!(cfg.input.as_deref(), Some("./models/qwen3-4b"));
        assert_eq!(cfg.output.as_deref(), Some("./models/qwen3-4b-bitlock"));
        assert_eq!(cfg.max_memory.as_deref(), Some("12G"));
        assert_eq!(cfg.mode.as_deref(), Some("compact"));
        assert_eq!(cfg.rocm_path, None);
        assert!(cfg.disable.fp4);
        assert!(cfg.disable.fp8);
        assert!(!cfg.disable.sparse_int4);
        assert_eq!(cfg.serve.port, Some(8096));
        assert_eq!(
            cfg.disable.to_disabled_tokens(&cfg.disable_dtypes),
            vec!["fp4", "fp8", "int8"]
        );

        for valid_lossless in ["compact", "output_referred", "bh7", "strict", "lossless"] {
            let ok_cfg = parse_yaml_str(&format!("mode: {}\n", valid_lossless))
                .expect("parse lossless mode in bitlock.yaml");
            assert_eq!(ok_cfg.mode.as_deref(), Some(valid_lossless));
        }
        for rejected in ["invalid_mode", "h64-dual-int4", "h64-sparse-fine"] {
            assert!(
                parse_yaml_str(&format!("mode: {}\n", rejected)).is_err(),
                "expected non-lossless/unknown mode '{}' to be rejected",
                rejected
            );
        }

        let enable_cfg = parse_yaml_str(
            "target_arch: gfx1201\ndisable:\n  fp4: false\nenable:\n  fp4: true\nenable_dtypes: [fp8]\n",
        )
        .expect("parse enable section in bitlock.yaml");
        assert_eq!(enable_cfg.target_arch.as_deref(), Some("gfx1201"));
        assert!(!enable_cfg.disable.fp4);
        assert!(enable_cfg.enable.fp4);
        assert_eq!(enable_cfg.enable_dtypes, vec!["fp8"]);

        let top_fp4_true = parse_yaml_str("fp4: true\n").expect("top-level fp4: true");
        assert!(top_fp4_true.enable.fp4 && !top_fp4_true.disable.fp4);
        let top_fp4_false = parse_yaml_str("fp4: false\n").expect("top-level fp4: false");
        assert!(top_fp4_false.disable.fp4 && !top_fp4_false.enable.fp4);

        let threads_cfg = parse_yaml_str("threads: 6\n").expect("parse threads: 6");
        assert_eq!(threads_cfg.threads, Some(6));
        let threads_auto = parse_yaml_str("threads: auto\n").expect("parse threads: auto");
        assert_eq!(threads_auto.threads, None);
        assert!(parse_yaml_str("threads: 0\n").is_err());

        let cu_cfg = parse_yaml_str("compute_units: 84\n").expect("parse compute_units: 84");
        assert_eq!(cu_cfg.compute_units.as_deref(), Some("84"));
        let cu_auto = parse_yaml_str("compute_units: auto\n").expect("parse compute_units: auto");
        assert_eq!(cu_auto.compute_units.as_deref(), Some("auto"));
        let cu_zero = parse_yaml_str("compute_units: 0\n").expect("parse compute_units: 0");
        assert_eq!(cu_zero.compute_units.as_deref(), Some("0"));
        assert!(parse_yaml_str("compute_units: 99999\n").is_err());
        assert!(parse_yaml_str("compute_units: invalid\n").is_err());
    }
}
