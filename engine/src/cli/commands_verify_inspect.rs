// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI handlers for `verify` and `inspect` subcommands.
//!
//! Validates quantized BitLock `.safetensors` checkpoints against original `.safetensors`
//! references and emits detailed per-tensor inspection reports.
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::cli::args::{CommonFlags, emit_json, load_optional_config, print_usage}` and
//! `crate::next_gen_codec::{inspect_and_dequantize, safetensors_io, verify_lossless}`.

use crate::cli::args::{emit_json, load_optional_config, print_usage, CommonFlags};
use crate::common::memory_budget::MemBudget;
use crate::next_gen_codec::inspect_and_dequantize::inspect_safetensors_path;
use crate::next_gen_codec::safetensors_io::is_next_gen_quantized_checkpoint;
use crate::next_gen_codec::verify_lossless::{
    verify_quantized_dir_with_budget, verify_quantized_safetensors,
};
use serde_json::json;
use std::path::Path;

/// Execute `bitlock verify` to compare a quantized file or directory against an original `.safetensors` checkpoint.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `MemBudget::resolve_with_threads`,
/// `verify_quantized_dir_with_budget`, `verify_quantized_safetensors`, `emit_json`.
pub fn run_verify(rest: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut orig: Option<String> = None;
    let mut with_inspect = false;
    let mut common = CommonFlags::new();
    let mut pos = Vec::new();
    if let Some(yaml_cfg) = load_optional_config(rest)? {
        common.apply_yaml(&yaml_cfg)?;
        if let Some(ref outp) = yaml_cfg.output {
            input = Some(outp.clone());
        }
        if let Some(ref inp) = yaml_cfg.input {
            orig = Some(inp.clone());
        }
    }
    let mut i = 0;
    while i < rest.len() {
        let arg = rest[i].as_str();
        if common.try_consume(arg, rest, &mut i)? {
            i += 1;
            continue;
        }
        match arg {
            "-i" | "--input" | "--bitlock" => {
                i += 1;
                input = rest.get(i).cloned();
            }
            "-r" | "--original" | "--safetensors" | "--ref" => {
                i += 1;
                orig = rest.get(i).cloned();
            }
            "--with-inspect" => with_inspect = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if !other.starts_with("--") => pos.push(other.to_string()),
            other => return Err(format!("unknown flag '{}' for verify", other)),
        }
        i += 1;
    }
    if input.is_none() && !pos.is_empty() {
        input = Some(pos.remove(0));
    }
    if orig.is_none() && !pos.is_empty() {
        orig = Some(pos.remove(0));
    }
    let in_p = input.ok_or("verify requires --input <in.bitlock|in.safetensors|in_dir|->")?;
    let orig_p = orig.ok_or("verify requires --original <orig.safetensors|orig_dir>")?;
    let mask = common.resolve_disabled_mask()?;
    let budget = MemBudget::resolve_with_threads(&common.mem_max, common.threads)?;
    common.propagate_runtime_env(mask);
    let in_path = Path::new(&in_p);
    let orig_path = Path::new(&orig_p);
    let _ = with_inspect;
    if is_next_gen_quantized_checkpoint(in_path) {
        let rep = if orig_path.is_dir() && in_path.is_dir() {
            verify_quantized_dir_with_budget(orig_path, in_path, &budget)?
        } else {
            budget.install_in_pool(|| verify_quantized_safetensors(orig_path, in_path))??
        };
        let strict_shrink_ok = rep.quantized_bytes < rep.original_bytes;
        let payload = json!({
            "command": "verify",
            "codec_family": "lossless_dyadic_integer_v1",
            "mem_max": budget.spec,
            "ram_limit_bytes": budget.limit_bytes,
            "resolved_threads": budget.resolved_threads,
            "outcome_lossless_match": rep.outcome_lossless_match,
            "bit_exact_match": rep.outcome_lossless_match,
            "aligned_256_ok": rep.aligned_256_ok,
            "original_bytes": rep.original_bytes,
            "quantized_bytes": rep.quantized_bytes,
            "strict_shrink_ok": strict_shrink_ok,
            "total_original_tensors": rep.total_original_tensors,
            "encoded_tensors": rep.encoded_tensors,
            "passthrough_tensors": rep.passthrough_tensors,
            "mismatches": rep.mismatches,
        });
        emit_json(&payload, &common.report_out, false)?;
        if !rep.outcome_lossless_match || !strict_shrink_ok {
            return Err(format!(
                "verify FAILED (match={}, shrink={}, mismatches={})",
                rep.outcome_lossless_match,
                strict_shrink_ok,
                rep.mismatches.len()
            ));
        }
        return Ok(());
    }
    Err(format!(
        "unsupported input '{}' for verify: legacy pre-v0.6.0 .bitlock containers are retired; expected a BitLock v0.6.0 quantized .safetensors file or checkpoint directory",
        in_p
    ))
}

/// Execute `bitlock inspect` to emit JSON metadata, compression ratios, and format summaries for a checkpoint.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `inspect_safetensors_path`, `emit_json`.
pub fn run_inspect(rest: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut common = CommonFlags::new();
    let mut pos = Vec::new();
    if let Some(yaml_cfg) = load_optional_config(rest)? {
        common.apply_yaml(&yaml_cfg)?;
        if let Some(ref outp) = yaml_cfg.output {
            input = Some(outp.clone());
        }
    }
    let mut i = 0;
    while i < rest.len() {
        let arg = rest[i].as_str();
        if common.try_consume(arg, rest, &mut i)? {
            i += 1;
            continue;
        }
        match arg {
            "-i" | "--input" => {
                i += 1;
                input = rest.get(i).cloned();
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if !other.starts_with("--") => pos.push(other.to_string()),
            other => return Err(format!("unknown flag '{}' for inspect", other)),
        }
        i += 1;
    }
    if input.is_none() && !pos.is_empty() {
        input = Some(pos.remove(0));
    }
    let in_p = input.ok_or("inspect requires --input <in.safetensors|in_dir>")?;
    let mask = common.resolve_disabled_mask()?;
    let _budget = MemBudget::resolve_with_threads(&common.mem_max, common.threads)?;
    common.propagate_runtime_env(mask);
    let in_path = Path::new(&in_p);
    let is_safetensors_target = is_next_gen_quantized_checkpoint(in_path)
        || in_path.extension().and_then(|e| e.to_str()) == Some("safetensors")
        || in_path.is_dir();
    let rep = if is_safetensors_target {
        inspect_safetensors_path(in_path)?
    } else {
        return Err(format!(
            "unsupported input '{}' for inspect: legacy pre-v0.6.0 .bitlock containers are retired; expected a .safetensors file or checkpoint directory",
            in_p
        ));
    };
    emit_json(&rep, &common.report_out, false)
}
