// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Shared CLI usage text, common option flags (`CommonFlags`), `--config` loader, and JSON report emitter.
//!
//! Centralizes parsing of `--max-memory` / `--mem-max`, `--vram-max`, `--bitwise-strict`,
//! `--accuracy-mode`, `--disable-*` / `--disable-dtypes`, `--config`, and `--report-out` so every
//! `bitlock` subcommand applies identical YAML -> CLI precedence and environment propagation.
//!
//! Used by: `crate::cli::{mod, commands_quantize, commands_verify_inspect, commands_emit_configs, commands_bench}`.
//! Calls: `crate::common::disable_flags::{CANONICAL_DTYPE_FLAG_BITS, DisableConfig, DisabledDtypesMask,
//! disabled_dtypes_names, resolve_disabled_mask_for_arch}`, `crate::common::hardware_specs::detect_host_gpu_arch`,
//! `crate::common::gpu_abi_layout::AccuracyMode`, `crate::cli::yaml_config::{BitLockYamlConfig, load_yaml_config}`,
//! `serde_json`, `std::env`, and `std::fs`.

use crate::cli::yaml_config::{load_yaml_config, BitLockYamlConfig};
use crate::common::disable_flags::{
    disabled_dtypes_names, resolve_disabled_mask_for_arch, DisableConfig, DisabledDtypesMask,
    CANONICAL_DTYPE_FLAG_BITS,
};
use crate::common::gpu_abi_layout::AccuracyMode;
use crate::common::hardware_specs::{
    detect_host_gpu_arch, parse_compute_units_spec, set_vulkan_compute_units_override,
};
use crate::common::memory_budget::parse_threads_spec;
use std::env;
use std::fs;

/// Look up the `DISABLE_*` bitmask for one of the 10 canonical CLI dtype tokens (`fp4`, `int4`,
/// `sparse-int4`, `dense-int4`, `fp8`, `int8`, `bf16`, `fp16`, `fp32`, `f64`/`fp64`).
///
/// Used by: `CommonFlags::try_consume` (`--disable-<dtype>`, `--enable-<dtype>`, `--<dtype>=true|false`).
/// Calls: `str::to_ascii_lowercase`, `str::replace`.
fn lookup_cli_dtype_bit(raw_name: &str) -> Option<u32> {
    let norm = raw_name.trim().to_ascii_lowercase().replace('_', "-");
    let canonical = if norm == "fp64" { "f64" } else { norm.as_str() };
    CANONICAL_DTYPE_FLAG_BITS
        .iter()
        .find(|&&(k, _)| k == canonical)
        .map(|&(_, bit)| bit)
}

/// Parse a CLI boolean value (`true|1|yes|on` vs `false|0|no|off`) for `--<dtype>=<bool>` / `--<dtype> <bool>`.
///
/// Used by: `CommonFlags::try_consume`.
/// Calls: `str::to_ascii_lowercase`.
fn parse_cli_bool(raw: &str, flag_label: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(format!(
            "invalid boolean '{}' for {} (expected true|false)",
            other, flag_label
        )),
    }
}

/// Print the full command-line usage banner for `bitlock` to standard error (`stderr`).
///
/// Used by: `crate::cli::run_cli_from_args` and `--help` branches in all CLI subcommands.
/// Calls: `eprintln!`.
pub fn print_usage() {
    eprintln!(
        "BitLock {} - Universal Lossless Safetensors Compressor & Vulkan 1.3+ Runtime (Greedy & Stochastic)",
        crate::serve::BITLOCK_VERSION
    );
    eprintln!(
        "Copyright (c) 2026 BitLock Maintainers & Contributors (Apache-2.0)

USAGE:
  bitlock --config bitlock.yaml
  bitlock quantize-model [--config bitlock.yaml] --input <model_dir|in.safetensors> --output <out_dir|out.safetensors>
                      [--max-memory <SIZE|auto>] [--vram-max <SIZE|auto>] [--threads <N|auto>]
                      [--roofline-passthrough] [DTYPE_DISABLE_FLAGS] [--report-out <json>]
  bitlock quantize       [--config bitlock.yaml] --input <in.safetensors> --output <out.safetensors>
                      [--max-memory <SIZE|auto>] [--vram-max <SIZE|auto>] [--threads <N|auto>]
                      [DTYPE_DISABLE_FLAGS] [--report-out <json>]
  bitlock dequantize     [--config bitlock.yaml] --input <in.safetensors|in_dir|-> --output <out.safetensors|out_dir|-> [--max-memory <SIZE|auto>] [--threads <N|auto>] [--report-out <json>]
  bitlock verify         [--config bitlock.yaml] --input <in.safetensors|in_dir|-> --original <orig.safetensors|orig_dir> [--with-inspect] [--max-memory <SIZE|auto>] [--threads <N|auto>] [--report-out <json>]
  bitlock inspect        [--config bitlock.yaml] --input <in.safetensors|in_dir|-> [--max-memory <SIZE|auto>] [--report-out <json>]
  bitlock roundtrip      --input <model_dir|in.safetensors> [--mode format10]
  bitlock generate       --model <model_dir> [--prompt <text> | --prompt-ids 1,2,3] [--tokens 64]
                      [--temperature <dec>] [--top-p <dec>] [--top-k <u32>] [--min-p <dec>]
                      [--repetition-penalty <dec>] [--frequency-penalty <dec>] [--presence-penalty <dec>]
                      [--seed <u64>] [--greedy] [--ignore-eos] [--max-seq-len 512] [--max-batch-n 64]
                      [--mode auto|eager|direct|spec] [--compute-units <N|auto>] [--compare-native <orig_dir>] [--report-out <json>]
  bitlock bench          --model <model_dir> [--native <orig_dir>] [--prompt-ids 1,2,3] [--tokens 64]
                      [--warmup 4] [--iters 3] [--max-seq-len 512] [--max-batch-n 64] [--compute-units <N|auto>] [--report-out <json>]
  bitlock model-bench    --model <model_dir> [--backend vulkan] [--graph] [--prompt <text> | --prompt-ids 1,2,3,4]
                      [--gen-tokens 32] [--iters 8] [--warmup-ms 250] [--max-seq-len 256] [--compute-units <N|auto>] [--report-out <json>]
  bitlock gpu-verify     [--backend vulkan] [--compute-units <N|auto>] [--max-memory <SIZE|auto>] [--vram-max <SIZE|auto>] [DTYPE_DISABLE_FLAGS] [--report-out <json>]
  bitlock emit-configs   [--config bitlock.yaml] [--model <quant_dir>] [--out-dir runtime_configs] [--model-id <name>]
                      [--host 127.0.0.1] [--port 8096] [--lemonade-port 13306] [--device auto] [--dtype auto]
                      [--backend auto|vulkan] [--native-serve] [--compute-units <N|auto>] [--max-memory <SIZE|auto>] [--vram-max <SIZE|auto>]
                      [DTYPE_DISABLE_FLAGS] [--report-out <json>]
  bitlock --serve        [--model <model_dir>] [--models-dir <dir>]... [--host 127.0.0.1] [--port 8096] [--lan]
                      [--max-seq-len <N>] [--kv-dtype auto|bf16|fp16|fp32] [--backend auto|vulkan]
                      [--compute-units <N|auto>] [--ckpt-dir <dir>] [--max-slots 8] [--min-tokens 4096] [--restore-threads 5]
                      [--verify-restore[=true|false] | --no-verify-restore] [--password <secret>] [--open] [--report-out <json>]
                      (Note: --lan binds 0.0.0.0 with no password required and prints http://<lan-ip>:<port> for phones; both can also be toggled live in the Web UI.)
  bitlock --update       [--check] [--yes|-y]
  bitlock slice-safetensors --input <in.safetensors> --output <out.safetensors> --max-tensors <K>
  (Note: --mem-max is an alias for --max-memory; --threads auto uses <=80% CPU threads capped by RAM budget; BITLOCK_* env vars also honored.)

>>> IMPORTANT: GPU COMPUTE UNITS (--compute-units <N|auto>  |  env: BITLOCK_COMPUTE_UNITS) <<<
  Vulkan cannot query your GPU's Compute Unit (AMD CU / NVIDIA SM / Intel Xe-Core) count directly,
  so BitLock falls back to an estimate (64 discrete / 16 integrated) unless set.
  Look up your GPU's Compute Unit / SM / Xe-Core count and pass --compute-units <N> (1..=4096, or auto)
  for optimal decode throughput — or update it live in the Web UI Settings drawer without unloading the model.

DTYPE_DISABLE_FLAGS (also honors env BITLOCK_DISABLE_DTYPES and BITLOCK_ENABLE_DTYPES):
  --disable-fp4  --disable-int4  --disable-sparse-int4  --disable-dense-int4
  --disable-fp8  --disable-int8  --disable-bf16  --disable-fp16  --disable-fp32  --disable-f64
  --disable-dtypes <csv>  --enable-dtypes <csv>  --enable-fp4  --fp4=true|false  --target-arch <arch>
  (Note: FP4/NVFP4 output is disabled by default on gfx120x, gfx942, CPU, and Vulkan; pass --fp4=true or enable.fp4: true in bitlock.yaml to override.)
"
    );
}

/// Shared memory, accuracy-mode, data-type disable, and report-path flags accepted across CLI subcommands.
///
/// Initialized from `BITLOCK_*` environment variables, optionally overlaid by `bitlock.yaml`,
/// and finally overridden by explicit command-line flags.
///
/// Used by: All handlers in `commands_quantize`, `commands_verify_inspect`, `commands_emit_configs`, and `commands_bench`.
/// Calls: `DisableConfig::as_flag_pairs`, `parse_disabled_dtypes_flags`, `disabled_dtypes_names`.
#[derive(Default)]
pub struct CommonFlags {
    pub mem_max: String,
    pub vram_max: String,
    pub threads: Option<usize>,
    /// Explicit `--compute-units <N|auto>` override (`None` = unspecified, `Some(None)` = `auto`, `Some(Some(n))` = custom).
    pub compute_units: Option<Option<u32>>,
    pub target_arch: Option<String>,
    pub bitwise_strict: bool,
    explicit_bitwise_strict: bool,
    pub roofline_passthrough: bool,
    pub accuracy_mode: Option<u8>,
    pub disable: DisableConfig,
    yaml_disable_mask: u32,
    yaml_enable_mask: u32,
    cli_ops: Vec<(bool, u32)>,
    pub report_out: Option<String>,
}

impl CommonFlags {
    /// Initialize `CommonFlags` honoring `BITLOCK_MAX_MEMORY`/`BITLOCK_MEM_MAX`
    /// and `BITLOCK_VRAM_MAX` (defaulting to `"auto"`).
    ///
    /// Used by: Every CLI subcommand handler.
    /// Calls: `env::var`.
    pub fn new() -> Self {
        let env_threads = env::var("BITLOCK_THREADS")
            .ok()
            .and_then(|v| parse_threads_spec(&v).ok().flatten());
        Self {
            mem_max: env::var("BITLOCK_MAX_MEMORY")
                .or_else(|_| env::var("BITLOCK_MEM_MAX"))
                .unwrap_or_else(|_| "auto".to_string()),
            vram_max: env::var("BITLOCK_VRAM_MAX")
                .unwrap_or_else(|_| "auto".to_string()),
            threads: env_threads,
            ..Default::default()
        }
    }

    /// Apply settings from a loaded `BitLockYamlConfig` before command-line overrides are processed.
    ///
    /// Used by: Subcommand handlers when `--config` / `-c` is present.
    /// Calls: `env::set_var`.
    pub fn apply_yaml(&mut self, cfg: &BitLockYamlConfig) -> Result<(), String> {
        if let Some(ref rocm_path) = cfg.rocm_path {
            if !rocm_path.is_empty() {
                env::set_var("ROCM_PATH", rocm_path);
            }
        }
        if let Some(ref max_memory) = cfg.max_memory {
            self.mem_max = max_memory.clone();
        }
        if let Some(ref vram_max) = cfg.vram_max {
            self.vram_max = vram_max.clone();
        }
        if let Some(t) = cfg.threads {
            self.threads = Some(t);
        }
        if let Some(ref cu_str) = cfg.compute_units {
            let parsed = parse_compute_units_spec(cu_str)
                .map_err(|e| format!("{} in config YAML compute_units", e))?;
            self.compute_units = Some(parsed);
        }
        if let Some(ref r) = cfg.report_out {
            self.report_out = Some(r.clone());
        }
        if let Some(bs) = cfg.bitwise_strict {
            self.bitwise_strict = bs;
            self.explicit_bitwise_strict = bs;
        }
        if let Some(ref mode_str) = cfg.mode {
            let parsed = AccuracyMode::parse_str(mode_str)
                .map_err(|e| format!("{} in config YAML", e))?;
            self.accuracy_mode = Some(parsed as u8);
            if parsed == AccuracyMode::StrictBitwise {
                if cfg.bitwise_strict.is_none()
                    || mode_str.trim().eq_ignore_ascii_case("bitwise_strict")
                    || mode_str.trim().eq_ignore_ascii_case("bitwise-strict")
                {
                    self.bitwise_strict = true;
                }
            } else if cfg.bitwise_strict.is_none() {
                self.bitwise_strict = false;
            }
        }
        if let Some(ref ta) = cfg.target_arch {
            self.target_arch = Some(ta.clone());
        }
        self.yaml_disable_mask |= cfg.disable.to_mask();
        for item in &cfg.disable_dtypes {
            self.yaml_disable_mask |= DisabledDtypesMask::from_csv(item)
                .map_err(|e| format!("{} in config YAML disable_dtypes", e))?
                .0;
        }
        self.yaml_enable_mask |= cfg.enable.to_mask();
        for item in &cfg.enable_dtypes {
            self.yaml_enable_mask |= DisabledDtypesMask::from_csv(item)
                .map_err(|e| format!("{} in config YAML enable_dtypes", e))?
                .0;
        }
        Ok(())
    }

    /// Attempt to consume `flag` (and its value argument from `rest` advancing `*i` when applicable).
    ///
    /// Returns `Ok(true)` if `flag` was recognized as a common option, `Ok(false)` if caller-specific.
    ///
    /// Used by: Argument loops in all subcommands.
    /// Calls: `lookup_cli_dtype_bit`, `parse_cli_bool`, `DisabledDtypesMask::from_csv`, `AccuracyMode::parse_str`.
    pub fn try_consume(
        &mut self,
        flag: &str,
        rest: &[String],
        i: &mut usize,
    ) -> Result<bool, String> {
        if flag.starts_with("--config=") {
            return Ok(true);
        }
        if let Some(val) = flag.strip_prefix("--target-arch=") {
            self.target_arch = Some(val.trim().to_string());
            return Ok(true);
        }
        if let Some(val) = flag.strip_prefix("--threads=") {
            self.threads = parse_threads_spec(val)?;
            return Ok(true);
        }
        if let Some(val) = flag.strip_prefix("--compute-units=") {
            self.compute_units = Some(parse_compute_units_spec(val)?);
            return Ok(true);
        }
        if let Some(val) = flag.strip_prefix("--disable-dtypes=") {
            let bits = DisabledDtypesMask::from_csv(val)?.0;
            self.cli_ops.push((false, bits));
            return Ok(true);
        }
        if let Some(val) = flag.strip_prefix("--enable-dtypes=") {
            let bits = DisabledDtypesMask::from_csv(val)?.0;
            self.cli_ops.push((true, bits));
            return Ok(true);
        }
        if let Some(dname) = flag.strip_prefix("--disable-") {
            if let Some(bit) = lookup_cli_dtype_bit(dname) {
                self.cli_ops.push((false, bit));
                return Ok(true);
            }
        }
        if let Some(dname) = flag.strip_prefix("--enable-") {
            if let Some(bit) = lookup_cli_dtype_bit(dname) {
                self.cli_ops.push((true, bit));
                return Ok(true);
            }
        }
        if let Some(stripped) = flag.strip_prefix("--") {
            if let Some((k, v)) = stripped.split_once('=') {
                if let Some(bit) = lookup_cli_dtype_bit(k) {
                    let is_en = parse_cli_bool(v, flag)?;
                    self.cli_ops.push((is_en, bit));
                    return Ok(true);
                }
            } else if let Some(bit) = lookup_cli_dtype_bit(stripped) {
                *i += 1;
                let v = rest
                    .get(*i)
                    .ok_or_else(|| format!("missing boolean value (true|false) after {}", flag))?;
                let is_en = parse_cli_bool(v, flag)?;
                self.cli_ops.push((is_en, bit));
                return Ok(true);
            }
        }
        match flag {
            "-c" | "--config" => {
                *i += 1;
                if rest.get(*i).is_none() {
                    return Err(format!("missing {} path", flag));
                }
            }
            "--target-arch" => {
                *i += 1;
                self.target_arch = Some(
                    rest.get(*i)
                        .ok_or("missing --target-arch value")?
                        .trim()
                        .to_string(),
                );
            }
            "--max-memory" | "--mem-max" => {
                *i += 1;
                self.mem_max = rest
                    .get(*i)
                    .ok_or_else(|| format!("missing {} value", flag))?
                    .clone();
            }
            "--vram-max" => {
                *i += 1;
                self.vram_max = rest.get(*i).ok_or("missing --vram-max value")?.clone();
            }
            "--threads" => {
                *i += 1;
                let v = rest.get(*i).ok_or("missing --threads value")?;
                self.threads = parse_threads_spec(v)?;
            }
            "--compute-units" => {
                *i += 1;
                let v = rest
                    .get(*i)
                    .ok_or("missing --compute-units value (expected <N|auto>)")?;
                self.compute_units = Some(parse_compute_units_spec(v)?);
            }
            "--bitwise-strict" => {
                self.bitwise_strict = true;
                self.explicit_bitwise_strict = true;
            }
            "--roofline-passthrough" => {
                self.roofline_passthrough = true;
            }
            "--accuracy-mode" => {
                *i += 1;
                let v = rest.get(*i).ok_or("missing --accuracy-mode value")?;
                let parsed = AccuracyMode::parse_str(v)?;
                self.accuracy_mode = Some(parsed as u8);
                if parsed == AccuracyMode::StrictBitwise {
                    self.bitwise_strict = true;
                } else if !self.explicit_bitwise_strict {
                    self.bitwise_strict = false;
                }
            }
            "--disable-dtypes" => {
                *i += 1;
                let v = rest.get(*i).ok_or("missing --disable-dtypes csv value")?;
                let bits = DisabledDtypesMask::from_csv(v)?.0;
                self.cli_ops.push((false, bits));
            }
            "--enable-dtypes" => {
                *i += 1;
                let v = rest.get(*i).ok_or("missing --enable-dtypes csv value")?;
                let bits = DisabledDtypesMask::from_csv(v)?.0;
                self.cli_ops.push((true, bits));
            }
            "--report-out" => {
                *i += 1;
                self.report_out = Some(rest.get(*i).ok_or("missing --report-out path")?.clone());
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Return `true` if any explicit environment, YAML, or CLI data-type enable/disable override is set.
    ///
    /// Used by: `crate::cli::commands_emit_configs::run_emit_configs`.
    /// Calls: `DisabledDtypesMask::from_env`, `DisabledDtypesMask::from_enable_env`.
    pub fn has_explicit_dtype_overrides(&self) -> bool {
        let env_dis = DisabledDtypesMask::from_env().map(|m| m.0).unwrap_or(0);
        let env_en = DisabledDtypesMask::from_enable_env().map(|m| m.0).unwrap_or(0);
        env_dis != 0
            || env_en != 0
            || self.yaml_disable_mask != 0
            || self.yaml_enable_mask != 0
            || !self.cli_ops.is_empty()
            || self.disable.to_mask() != 0
    }

    /// Resolve the combined `u32` disabled-dtype bitmask from target architecture defaults (`DISABLE_FP4` on
    /// `gfx120x`, `gfx942`, CPU, and Vulkan; `0` on native-`FP4` targets `gfx950`, `gfx1250`, `sm_100`),
    /// overlaid in increasing precedence by environment variables, `bitlock.yaml`, and left-to-right CLI flags.
    ///
    /// Used by: Subcommand handlers prior to quantization, verification, config emission, or benchmarking.
    /// Calls: `detect_host_gpu_arch`, `DisabledDtypesMask::{from_env, from_enable_env, from_csv}`,
    /// `resolve_disabled_mask_for_arch`.
    pub fn resolve_disabled_mask(&self) -> Result<u32, String> {
        if let Ok(b_env) = env::var("BITLOCK_DISABLE_DTYPES") {
            if !b_env.trim().is_empty()
                && env::var("BITLOCK_DISABLE_DTYPES")
                    .map(|s| s.trim().is_empty())
                    .unwrap_or(true)
            {
                env::set_var("BITLOCK_DISABLE_DTYPES", b_env);
            }
        }
        let env_disable = DisabledDtypesMask::from_env()?.0;
        let env_enable = DisabledDtypesMask::from_enable_env()?.0;
        let mut cli_disable = self.disable.to_mask();
        let mut cli_enable = 0u32;
        for &(is_enable, bit) in &self.cli_ops {
            if is_enable {
                cli_enable |= bit;
                cli_disable &= !bit;
            } else {
                cli_disable |= bit;
                cli_enable &= !bit;
            }
        }
        let detected_arch = match self.target_arch {
            Some(ref a) => Some(a.clone()),
            None => detect_host_gpu_arch(),
        };
        Ok(resolve_disabled_mask_for_arch(
            detected_arch.as_deref(),
            env_disable,
            env_enable,
            self.yaml_disable_mask,
            self.yaml_enable_mask,
            cli_disable,
            cli_enable,
        ))
    }

    /// Return the effective numeric lossless accuracy mode (`0` = `StrictBitwise`, `1` = `OutputReferred`).
    ///
    /// Used by: `run_quantize_model` and `run_quantize`.
    /// Calls: None.
    #[inline]
    pub fn effective_accuracy_mode(&self) -> u8 {
        if self.bitwise_strict {
            0
        } else {
            self.accuracy_mode.unwrap_or(0)
        }
    }

    /// Export resolved disable flags and memory budgets into `BITLOCK_*` environment variables
    /// for downstream auto-dispatch helpers (`dequantize_auto`, `verify_auto`, `inspect_auto`, `gpu-verify`).
    ///
    /// Used by: `commands_quantize::run_dequantize`, `commands_verify_inspect`, and `commands_bench`.
    /// Calls: `disabled_dtypes_names`, `env::set_var`.
    pub fn propagate_runtime_env(&self, mask: u32) {
        let names = disabled_dtypes_names(mask);
        if !names.is_empty() {
            let csv = names.join(",");
            env::set_var("BITLOCK_DISABLE_DTYPES", &csv);
        }
        if self.mem_max != "auto" {
            env::set_var("BITLOCK_MAX_MEMORY", &self.mem_max);
            env::set_var("BITLOCK_MEM_MAX", &self.mem_max);
        }
        if self.vram_max != "auto" {
            env::set_var("BITLOCK_VRAM_MAX", &self.vram_max);
        }
        if let Some(t) = self.threads {
            let s = t.to_string();
            env::set_var("BITLOCK_THREADS", &s);
        }
        if let Some(cu_opt) = self.compute_units {
            set_vulkan_compute_units_override(cu_opt);
            match cu_opt {
                Some(n) => env::set_var("BITLOCK_COMPUTE_UNITS", n.to_string()),
                None => env::set_var("BITLOCK_COMPUTE_UNITS", "auto"),
            }
        }
    }
}

/// Scan `rest` for `--config <path>`, `-c <path>`, or `--config=<path>` and load the YAML file if specified.
///
/// Used by: All YAML-aware CLI subcommands so YAML defaults load before CLI flag overrides run.
/// Calls: `load_yaml_config`.
pub fn load_optional_config(rest: &[String]) -> Result<Option<BitLockYamlConfig>, String> {
    let mut cfg_path: Option<String> = None;
    let mut i = 0;
    while i < rest.len() {
        let a = rest[i].as_str();
        if a == "--config" || a == "-c" {
            let p = rest
                .get(i + 1)
                .ok_or_else(|| format!("missing path after {}", a))?;
            cfg_path = Some(p.clone());
            i += 2;
            continue;
        }
        if let Some(val) = a.strip_prefix("--config=") {
            cfg_path = Some(val.to_string());
        }
        i += 1;
    }
    match cfg_path {
        Some(p) => Ok(Some(load_yaml_config(&p)?)),
        None => Ok(None),
    }
}

/// Serialize `val` as pretty-printed JSON, writing to `report_out` if provided and printing to `stderr`
/// (when `stdout` carries binary stream output `-`) or `stdout`.
///
/// Used by: Every CLI subcommand upon completion.
/// Calls: `serde_json::to_string_pretty`, `fs::write`.
pub fn emit_json(
    val: &impl serde::Serialize,
    report_out: &Option<String>,
    stdout_is_binary: bool,
) -> Result<(), String> {
    let txt = serde_json::to_string_pretty(val).map_err(|e| e.to_string())?;
    if let Some(ref p) = report_out {
        fs::write(p, &txt).map_err(|e| format!("failed writing report '{}': {}", p, e))?;
    }
    if stdout_is_binary {
        eprintln!("{}", txt);
    } else {
        println!("{}", txt);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_flags_parse_compute_units_and_yaml_precedence() {
        let yaml = crate::cli::yaml_config::parse_yaml_str("compute_units: 84\n")
            .expect("parse YAML compute_units");
        let mut flags = CommonFlags::new();
        flags.apply_yaml(&yaml).expect("apply YAML compute_units");
        assert_eq!(flags.compute_units, Some(Some(84)));

        // CLI `--compute-units auto` overrides YAML `84`.
        let args = vec!["--compute-units".to_string(), "auto".to_string()];
        let mut idx = 0;
        assert!(flags.try_consume(&args[0], &args, &mut idx).unwrap());
        assert_eq!(idx, 1);
        assert_eq!(flags.compute_units, Some(None));

        // `--compute-units=128` form overrides again.
        let eq_args = vec!["--compute-units=128".to_string()];
        let mut eq_idx = 0;
        assert!(flags
            .try_consume(&eq_args[0], &eq_args, &mut eq_idx)
            .unwrap());
        assert_eq!(eq_idx, 0);
        assert_eq!(flags.compute_units, Some(Some(128)));

        // Out-of-range and non-numeric values are rejected.
        let bad_args = vec!["--compute-units=99999".to_string()];
        let mut bad_idx = 0;
        assert!(flags
            .try_consume(&bad_args[0], &bad_args, &mut bad_idx)
            .is_err());
    }
}
