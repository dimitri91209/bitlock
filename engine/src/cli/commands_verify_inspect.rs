// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI handlers for `verify` and `inspect` subcommands.
//!
//! Validates quantized `.lsi4` or BitLock `.safetensors` checkpoints against original `.safetensors`
//! references and emits detailed per-tensor/tier inspection reports.
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::cli::args::{CommonFlags, emit_json, load_optional_config, print_usage}` and
//! `crate::packaging::checkpoint_packager::{inspect_auto, verify_auto}`.

use crate::cli::args::{emit_json, load_optional_config, print_usage, CommonFlags};
use crate::next_gen_codec::safetensors_io::is_next_gen_quantized_checkpoint;
use crate::next_gen_codec::verify_lossless::{verify_quantized_dir, verify_quantized_safetensors};
use crate::packaging::checkpoint_packager::{inspect_auto, verify_auto_with_budget};
use serde_json::json;
use std::path::Path;

/// Execute `bitlock verify` to compare a quantized file or directory against an original `.safetensors` checkpoint.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `verify_auto`, `emit_json`.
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
            "-i" | "--input" | "--lsi4" => {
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
    let in_p = input.ok_or("verify requires --input <in.lsi4|in.safetensors|in_dir|->")?;
    let orig_p = orig.ok_or("verify requires --original <orig.safetensors|orig_dir>")?;
    let mask = common.resolve_disabled_mask()?;
    common.propagate_runtime_env(mask);
    let in_path = Path::new(&in_p);
    let orig_path = Path::new(&orig_p);
    if is_next_gen_quantized_checkpoint(in_path) {
        let rep = if orig_path.is_dir() && in_path.is_dir() {
            verify_quantized_dir(orig_path, in_path)?
        } else {
            verify_quantized_safetensors(orig_path, in_path)?
        };
        let strict_shrink_ok = rep.quantized_bytes < rep.original_bytes;
        let payload = json!({
            "command": "verify",
            "codec_family": "lossless_dyadic_integer_v1",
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
                "verify (next_gen BF16) FAILED (match={}, shrink={}, mismatches={})",
                rep.outcome_lossless_match,
                strict_shrink_ok,
                rep.mismatches.len()
            ));
        }
        return Ok(());
    }
    let rep = verify_auto_with_budget(&in_p, &orig_p, with_inspect, &common.mem_max, common.threads)?;
    emit_json(&rep, &common.report_out, false)
}

/// Execute `bitlock inspect` to emit JSON metadata, compression ratios, and tier histograms for a quantized checkpoint.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `inspect_auto`, `emit_json`.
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
    let in_p = input.ok_or("inspect requires --input <in.lsi4|in.safetensors|in_dir|->")?;
    let mask = common.resolve_disabled_mask()?;
    common.propagate_runtime_env(mask);
    let rep = inspect_auto(&in_p)?;
    emit_json(&rep, &common.report_out, false)
}
