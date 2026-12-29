// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI configuration parsing, backend/KV-dtype validation, and browser launch helpers for `bitlock --serve`.
//!
//! Ordered chronologically: configuration struct (`ServeCliConfig`) -> argument parser
//! (`parse_serve_args`) -> flag validators (`validate_kv_dtype_flag`, `resolve_backend_code`) ->
//! optional OS browser launcher (`open_url_in_browser`).
//!
//! Used by: `crate::cli::serve::{mod, engine}`.
//! Calls: `crate::cli::args::print_usage`, `crate::cli::yaml_config::load_yaml_config`,
//! `crate::common::gpu_abi_layout::{BITLOCK_BACKEND_HIP, BITLOCK_BACKEND_VULKAN}`, and
//! `crate::serve::kv_disk_cache::{default_ckpt_dir, DEFAULT_*}`.

use crate::cli::args::print_usage;
use crate::common::gpu_abi_layout::{BITLOCK_BACKEND_HIP, BITLOCK_BACKEND_VULKAN};
use crate::serve::kv_disk_cache::{
    default_ckpt_dir, DEFAULT_MAX_SLOTS, DEFAULT_MIN_TOKENS, DEFAULT_RESTORE_THREADS,
    DEFAULT_VERIFY_RESTORE,
};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Parsed CLI configuration for `bitlock --serve` / `bitlock serve`.
///
/// Used by: `parse_serve_args`, `crate::cli::serve::engine::BitLockServeEngine`, and `crate::cli::serve::run_serve`.
/// Calls: `default_ckpt_dir`.
#[derive(Debug, Clone)]
pub struct ServeCliConfig {
    pub host: String,
    pub port: u16,
    pub lan: bool,
    pub model: Option<PathBuf>,
    pub models_dirs: Vec<PathBuf>,
    pub max_seq_len: Option<u32>,
    pub kv_dtype: String,
    pub backend: String,
    /// Explicit `--compute-units <N|auto>` override (`None` = unspecified -> honor persisted prefs,
    /// `Some(None)` = explicit `auto`, `Some(Some(n))` = explicit custom CU count).
    pub compute_units: Option<Option<u32>>,
    pub ckpt_dir: PathBuf,
    pub max_slots: usize,
    pub min_tokens: usize,
    pub restore_threads: usize,
    pub verify_restore: bool,
    pub password: Option<String>,
    pub open_browser: bool,
    pub report_out: Option<String>,
}

impl Default for ServeCliConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8096,
            lan: false,
            model: None,
            models_dirs: Vec::new(),
            max_seq_len: None,
            kv_dtype: "auto".to_string(),
            backend: "auto".to_string(),
            compute_units: None,
            ckpt_dir: default_ckpt_dir(),
            max_slots: DEFAULT_MAX_SLOTS,
            min_tokens: DEFAULT_MIN_TOKENS,
            restore_threads: DEFAULT_RESTORE_THREADS,
            verify_restore: DEFAULT_VERIFY_RESTORE,
            password: None,
            open_browser: false,
            report_out: None,
        }
    }
}

/// Parse CLI arguments for `bitlock --serve`, returning `Ok(None)` when `--help` was printed.
///
/// Used by: `crate::cli::serve::run_serve` and unit tests.
/// Calls: `crate::cli::yaml_config::load_yaml_config`, `validate_kv_dtype_flag`, `print_usage`.
pub fn parse_serve_args(args: &[String]) -> Result<Option<ServeCliConfig>, String> {
    let mut cfg = ServeCliConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some(val) = arg.strip_prefix("--verify-restore=") {
            cfg.verify_restore = match val.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => true,
                "false" | "0" | "no" | "off" => false,
                other => return Err(format!("invalid --verify-restore value '{}'", other)),
            };
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--compute-units=") {
            cfg.compute_units = Some(crate::common::hardware_specs::parse_compute_units_spec(val)?);
            i += 1;
            continue;
        }
        match arg {
            "--serve" => {}
            "--config" => {
                i += 1;
                let cfg_path = args.get(i).ok_or("missing --config path")?;
                let yaml_cfg = crate::cli::yaml_config::load_yaml_config(Path::new(cfg_path))?;
                if let Some(host) = yaml_cfg.serve.host {
                    cfg.host = host;
                }
                if let Some(port) = yaml_cfg.serve.port {
                    cfg.port = port;
                }
                if let Some(backend) = yaml_cfg.backend {
                    cfg.backend = backend.to_ascii_lowercase();
                }
                if let Some(ref cu_str) = yaml_cfg.compute_units {
                    cfg.compute_units = Some(
                        crate::common::hardware_specs::parse_compute_units_spec(cu_str)
                            .map_err(|e| format!("{} in config YAML compute_units", e))?,
                    );
                }
                if let Some(out_dir) = yaml_cfg.output {
                    let out_path = PathBuf::from(&out_dir);
                    if out_path.is_dir() && !cfg.models_dirs.contains(&out_path) {
                        cfg.models_dirs.push(out_path);
                    }
                }
            }
            "--host" => {
                i += 1;
                cfg.host = args.get(i).ok_or("missing --host value")?.clone();
            }
            "--port" => {
                i += 1;
                cfg.port = args
                    .get(i)
                    .ok_or("missing --port value")?
                    .parse::<u16>()
                    .map_err(|_| "invalid --port value")?;
            }
            "--lan" => {
                cfg.lan = true;
            }
            "--model" | "-m" => {
                i += 1;
                cfg.model = Some(PathBuf::from(args.get(i).ok_or("missing --model path")?));
            }
            "--models-dir" => {
                i += 1;
                cfg.models_dirs
                    .push(PathBuf::from(args.get(i).ok_or("missing --models-dir path")?));
            }
            "--max-seq-len" => {
                i += 1;
                let max_seq = args
                    .get(i)
                    .ok_or("missing --max-seq-len value")?
                    .parse::<u32>()
                    .map_err(|_| "invalid --max-seq-len value")?;
                if max_seq < 16 {
                    return Err("--max-seq-len must be >= 16".to_string());
                }
                cfg.max_seq_len = Some(max_seq);
            }
            "--kv-dtype" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing --kv-dtype value")?
                    .to_ascii_lowercase();
                validate_kv_dtype_flag(&raw)?;
                cfg.kv_dtype = raw;
            }
            "--backend" => {
                i += 1;
                cfg.backend = args
                    .get(i)
                    .ok_or("missing --backend value")?
                    .to_ascii_lowercase();
            }
            "--compute-units" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing --compute-units value (expected <N|auto>)")?;
                cfg.compute_units =
                    Some(crate::common::hardware_specs::parse_compute_units_spec(raw)?);
            }
            "--ckpt-dir" => {
                i += 1;
                cfg.ckpt_dir = PathBuf::from(args.get(i).ok_or("missing --ckpt-dir path")?);
            }
            "--max-slots" => {
                i += 1;
                cfg.max_slots = args
                    .get(i)
                    .ok_or("missing --max-slots value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --max-slots value")?;
            }
            "--min-tokens" => {
                i += 1;
                cfg.min_tokens = args
                    .get(i)
                    .ok_or("missing --min-tokens value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --min-tokens value")?;
            }
            "--restore-threads" => {
                i += 1;
                cfg.restore_threads = args
                    .get(i)
                    .ok_or("missing --restore-threads value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --restore-threads value")?
                    .max(1);
            }
            "--verify-restore" => {
                cfg.verify_restore = true;
            }
            "--no-verify-restore" => {
                cfg.verify_restore = false;
            }
            "--password" | "--api-key" => {
                i += 1;
                let secret = args
                    .get(i)
                    .ok_or("missing --password value")?
                    .trim()
                    .to_string();
                cfg.password = if secret.is_empty() {
                    None
                } else {
                    Some(secret)
                };
            }
            "--open" => {
                cfg.open_browser = true;
            }
            "--report-out" => {
                i += 1;
                cfg.report_out = Some(args.get(i).ok_or("missing --report-out path")?.clone());
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            other => return Err(format!("unknown flag '{}' for --serve", other)),
        }
        i += 1;
    }

    if cfg.lan {
        cfg.host = "0.0.0.0".to_string();
    }
    Ok(Some(cfg))
}

/// Validate a `--kv-dtype` option (`auto`, `bf16`, `fp16`, `fp32`), rejecting unenabled quantized KV cache modes.
///
/// Used by: `parse_serve_args` and `crate::cli::serve::engine::BitLockServeEngine::load_path`.
/// Calls: None.
pub(super) fn validate_kv_dtype_flag(raw: &str) -> Result<(), String> {
    match raw {
        "auto" | "bf16" | "fp16" | "fp32" => Ok(()),
        "fp8" | "int8" | "int4" => Err(format!(
            "KV cache dtype '{}' is not yet enabled (Roadmap #2); use auto, bf16, fp16, or fp32",
            raw
        )),
        other => Err(format!(
            "invalid --kv-dtype '{}' (expected auto|bf16|fp16|fp32)",
            other
        )),
    }
}

/// Map a CLI `--backend` string to the canonical `BITLOCK_BACKEND_*` ABI preference code.
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine::new`.
/// Calls: None.
pub(super) fn resolve_backend_code(backend: &str) -> Result<u32, String> {
    match backend {
        "auto" | "vulkan" => Ok(BITLOCK_BACKEND_VULKAN as u32),
        "hip" => Ok(BITLOCK_BACKEND_HIP as u32),
        other => Err(format!(
            "unsupported --backend '{}' (expected auto|vulkan|hip)",
            other
        )),
    }
}

/// Best-effort open `url` in the platform's default web browser when `--open` is passed.
///
/// Used by: `crate::cli::serve::run_serve`.
/// Calls: `std::process::Command::spawn`.
pub(super) fn open_url_in_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let res = Command::new("open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let res = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(target_os = "android")]
    let res = Command::new("termux-open-url").arg(url).spawn().or_else(|_| {
        Command::new("am")
            .args(["start", "-a", "android.intent.action.VIEW", "-d", url])
            .spawn()
    });
    #[cfg(all(unix, not(any(target_os = "macos", target_os = "android"))))]
    let res = Command::new("xdg-open").arg(url).spawn();
    if let Err(err) = res {
        eprintln!("[bitlock serve] could not open browser for {}: {}", url, err);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_serve_flags_and_lan_override() {
        let args: Vec<String> = [
            "--lan",
            "--port",
            "9100",
            "--models-dir",
            "/models/a",
            "--models-dir",
            "/models/b",
            "--max-seq-len",
            "2048",
            "--kv-dtype",
            "bf16",
            "--max-slots",
            "4",
            "--min-tokens",
            "1024",
            "--restore-threads",
            "3",
            "--verify-restore=false",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_serve_args(&args).unwrap().unwrap();
        assert!(cfg.lan);
        assert_eq!(cfg.host, "0.0.0.0");
        assert_eq!(cfg.port, 9100);
        assert_eq!(cfg.models_dirs.len(), 2);
        assert_eq!(cfg.max_seq_len, Some(2048));
        assert_eq!(cfg.kv_dtype, "bf16");
        assert_eq!(cfg.max_slots, 4);
        assert_eq!(cfg.min_tokens, 1024);
        assert_eq!(cfg.restore_threads, 3);
        assert!(!cfg.verify_restore);
    }

    #[test]
    fn rejects_phase_g_quantized_kv_dtypes() {
        let args = vec!["--kv-dtype".to_string(), "fp8".to_string()];
        let err = parse_serve_args(&args).unwrap_err();
        assert!(err.contains("Roadmap #2"));
    }

    #[test]
    fn parses_serve_compute_units_flags() {
        let default_cfg = parse_serve_args(&[]).unwrap().unwrap();
        assert_eq!(default_cfg.compute_units, None);

        let custom_args = vec!["--compute-units".to_string(), "84".to_string()];
        let custom_cfg = parse_serve_args(&custom_args).unwrap().unwrap();
        assert_eq!(custom_cfg.compute_units, Some(Some(84)));

        let eq_args = vec!["--compute-units=128".to_string()];
        let eq_cfg = parse_serve_args(&eq_args).unwrap().unwrap();
        assert_eq!(eq_cfg.compute_units, Some(Some(128)));

        let auto_args = vec!["--compute-units=auto".to_string()];
        let auto_cfg = parse_serve_args(&auto_args).unwrap().unwrap();
        assert_eq!(auto_cfg.compute_units, Some(None));

        let zero_args = vec!["--compute-units".to_string(), "0".to_string()];
        let zero_cfg = parse_serve_args(&zero_args).unwrap().unwrap();
        assert_eq!(zero_cfg.compute_units, Some(None));

        let bad_args = vec!["--compute-units".to_string(), "99999".to_string()];
        assert!(parse_serve_args(&bad_args).is_err());
    }
}
