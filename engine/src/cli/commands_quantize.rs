// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI handlers for `quantize-model`, `quantize`, `dequantize`, and `slice-safetensors`.
//!
//! Parses subcommand-specific input/output paths, container format selectors, chunk sizes, and
//! tensor count caps, delegating streaming execution to `crate::packaging`.
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::cli::args::{CommonFlags, emit_json, load_optional_config, print_usage}`,
//! `crate::common::binary_io::read_proc_self_rss_kib`, and `crate::packaging`.

use crate::cli::args::{emit_json, load_optional_config, print_usage, CommonFlags};
use crate::common::binary_io::read_proc_self_rss_kib;
use crate::packaging::{
    dequantize_auto_with_budget, quantize_model_streaming_with_options,
    quantize_safetensors_streaming, quantize_safetensors_streaming_v3_with_threads,
    slice_safetensors_streaming, Lsi4V3StreamOpts, ModelOutputFormat, QuantizeModelOpts,
    DEFAULT_CHUNK_ELEMS,
};
use serde_json::json;

/// Execute `bitlock quantize-model` (or bare `bitlock --config ...`) to package a HuggingFace directory or shard.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `ModelOutputFormat::from_str`, `quantize_model_streaming`, `emit_json`.
pub fn run_quantize_model(rest: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut format = ModelOutputFormat::Safetensors;
    let mut max_tensors: Option<usize> = None;
    let mut common = CommonFlags::new();
    let mut pos = Vec::new();

    if let Some(yaml_cfg) = load_optional_config(rest)? {
        common.apply_yaml(&yaml_cfg)?;
        if let Some(ref inp) = yaml_cfg.input {
            input = Some(inp.clone());
        }
        if let Some(ref outp) = yaml_cfg.output {
            output = Some(outp.clone());
        }
        if let Some(ref fmt) = yaml_cfg.format {
            format = ModelOutputFormat::from_str(fmt)?;
        }
        if yaml_cfg.max_tensors.is_some() {
            max_tensors = yaml_cfg.max_tensors;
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
            "-o" | "--output" => {
                i += 1;
                output = rest.get(i).cloned();
            }
            "--format" => {
                i += 1;
                let s = rest.get(i).ok_or("missing --format value")?;
                format = ModelOutputFormat::from_str(s)?;
            }
            "--max-tensors" => {
                i += 1;
                let k: usize = rest
                    .get(i)
                    .ok_or("missing --max-tensors value")?
                    .parse()
                    .map_err(|_| "invalid --max-tensors integer")?;
                max_tensors = Some(k);
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if !other.starts_with("--") => pos.push(other.to_string()),
            other => return Err(format!("unknown flag '{}' for quantize-model", other)),
        }
        i += 1;
    }
    if input.is_none() && !pos.is_empty() {
        input = Some(pos.remove(0));
    }
    if output.is_none() && !pos.is_empty() {
        output = Some(pos.remove(0));
    }
    let in_p = input.ok_or("quantize-model requires --input <model_dir|in.safetensors>")?;
    let out_p = output.ok_or("quantize-model requires --output <out_dir|out.lsi4>")?;
    let disabled_mask = common.resolve_disabled_mask()?;
    let acc_mode = common.effective_accuracy_mode();
    let in_path = std::path::Path::new(&in_p);
    let out_path = std::path::Path::new(&out_p);
    let explicit_strict = common.bitwise_strict || common.accuracy_mode == Some(0);
    // Note: FP4 is disabled by default (bit 0 = DISABLE_FP4), and next_gen BF16 FormatId 10
    // never emits FP4 planes, so ignore the default FP4-disable bit during BF16 auto-routing.
    let non_fp4_disabled_mask = disabled_mask & !crate::common::disable_flags::DISABLE_FP4;
    if matches!(format, ModelOutputFormat::Safetensors)
        && non_fp4_disabled_mask == 0
        && !explicit_strict
        && !common.roofline_passthrough
        && max_tensors.is_none()
        && out_p != "-"
        && crate::next_gen_codec::safetensors_io::is_pure_bf16_checkpoint(in_path)
    {
        let cfg = crate::next_gen_codec::quantize_model::QuantizeConfig::default();
        let mode_str = cfg.speculative_mode.as_str();
        let summary = if in_path.is_dir() {
            crate::next_gen_codec::quantize_model::quantize_bf16_checkpoint_dir(
                in_path, out_path, cfg,
            )?
        } else {
            crate::next_gen_codec::quantize_model::quantize_bf16_safetensors_file(
                in_path, out_path, &cfg,
            )?
        };
        if in_path.is_dir() {
            let out_cfg_path = out_path.join("config.json");
            if out_cfg_path.is_file() {
                if let Ok(raw_txt) = std::fs::read_to_string(&out_cfg_path) {
                    if let Ok(mut cfg_val) = serde_json::from_str::<serde_json::Value>(&raw_txt) {
                        if let Some(m) = cfg_val.as_object_mut() {
                            let upstream_qc = m.remove("quantization_config");
                            let upstream_cc = m.remove("compression_config");
                            let disabled_list =
                                crate::common::disable_flags::disabled_dtypes_names(disabled_mask);
                            let mut qc = serde_json::Map::new();
                            qc.insert("quant_method".to_string(), json!("lsi4"));
                            qc.insert("format_version".to_string(), json!("0.3"));
                            qc.insert("codec_family".to_string(), json!("lossless_dyadic_integer_v1"));
                            qc.insert("speculative_mode".to_string(), json!(mode_str));
                            qc.insert("accuracy_mode".to_string(), json!("compact"));
                            qc.insert("lossless".to_string(), json!(true));
                            qc.insert("activation_dtype".to_string(), json!("BF16"));
                            qc.insert("bitwise_strict".to_string(), json!(false));
                            qc.insert("disabled_dtypes".to_string(), json!(disabled_list));
                            qc.insert("disabled_dtypes_mask".to_string(), json!(disabled_mask));
                            if let Some(up) = upstream_qc {
                                qc.insert("upstream_quantization_config".to_string(), up);
                            }
                            if let Some(cc) = upstream_cc {
                                qc.insert("upstream_compression_config".to_string(), cc);
                            }
                            m.insert(
                                "quantization_config".to_string(),
                                serde_json::Value::Object(qc),
                            );
                            let pretty = serde_json::to_string_pretty(&cfg_val)
                                .map_err(|e| format!("failed serializing config.json: {e}"))?;
                            std::fs::write(&out_cfg_path, pretty)
                                .map_err(|e| format!("failed writing config.json: {e}"))?;
                        }
                    }
                }
            }
        }
        let payload = json!({
            "command": "quantize-model",
            "codec_family": "lossless_dyadic_integer_v1",
            "speculative_mode": mode_str,
            "disabled_dtypes_mask": disabled_mask,
            "orig_bytes": summary.original_bytes,
            "out_safetensors_bytes": summary.quantized_bytes,
            "size_le_native": summary.quantized_bytes < summary.original_bytes,
            "encoded_count": summary.encoded_count,
            "passthrough_count": summary.passthrough_count,
            "fused_moe_slabs": summary.fused_moe_slabs,
            "conv_lowered_count": summary.conv_lowered_count,
        });
        return emit_json(&payload, &common.report_out, false);
    }
    let opts = QuantizeModelOpts {
        input: in_p,
        output: out_p.clone(),
        format,
        mem_max: common.mem_max,
        vram_max: common.vram_max,
        bitwise_strict: common.bitwise_strict,
        accuracy_mode: acc_mode,
        disabled_dtypes_mask: disabled_mask,
        max_tensors,
    };
    let summary = quantize_model_streaming_with_options(
        &opts,
        common.roofline_passthrough,
        common.threads,
    )?;
    emit_json(&summary, &common.report_out, out_p == "-")
}

/// Execute `bitlock quantize` to stream a single `.safetensors` file into `.lsi4` (`v3` or `v2`).
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `quantize_safetensors_streaming`, `quantize_safetensors_streaming_v3`, `emit_json`.
pub fn run_quantize(rest: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut chunk_elems = DEFAULT_CHUNK_ELEMS;
    let mut explicit_chunk_elems = false;
    let mut format_ver = "v3".to_string();
    let mut max_tensors: Option<usize> = None;
    let mut common = CommonFlags::new();
    let mut pos = Vec::new();

    if let Some(yaml_cfg) = load_optional_config(rest)? {
        common.apply_yaml(&yaml_cfg)?;
        if let Some(ref inp) = yaml_cfg.input {
            input = Some(inp.clone());
        }
        if let Some(ref outp) = yaml_cfg.output {
            output = Some(outp.clone());
        }
        if let Some(ref fmt) = yaml_cfg.format {
            if fmt == "v2" || fmt == "v3" {
                format_ver = fmt.clone();
            }
        }
        if yaml_cfg.max_tensors.is_some() {
            max_tensors = yaml_cfg.max_tensors;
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
            "-o" | "--output" => {
                i += 1;
                output = rest.get(i).cloned();
            }
            "--format" => {
                i += 1;
                format_ver = rest
                    .get(i)
                    .ok_or("missing --format value")?
                    .to_ascii_lowercase();
            }
            "--chunk-elems" => {
                i += 1;
                chunk_elems = rest
                    .get(i)
                    .ok_or("missing --chunk-elems value")?
                    .parse()
                    .map_err(|_| "invalid --chunk-elems integer")?;
                explicit_chunk_elems = true;
            }
            "--max-tensors" => {
                i += 1;
                let k: usize = rest
                    .get(i)
                    .ok_or("missing --max-tensors value")?
                    .parse()
                    .map_err(|_| "invalid --max-tensors integer")?;
                max_tensors = Some(k);
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if !other.starts_with("--") => pos.push(other.to_string()),
            other => return Err(format!("unknown flag '{}' for quantize", other)),
        }
        i += 1;
    }
    if input.is_none() && !pos.is_empty() {
        input = Some(pos.remove(0));
    }
    if output.is_none() && !pos.is_empty() {
        output = Some(pos.remove(0));
    }
    let in_p = input.ok_or("quantize requires --input <in.safetensors>")?;
    let out_p = output.ok_or("quantize requires --output <out.lsi4|->")?;
    let disabled_mask = common.resolve_disabled_mask()?;

    if format_ver == "v2"
        || (explicit_chunk_elems
            && disabled_mask == 0
            && common.mem_max == "auto"
            && common.accuracy_mode.is_none())
    {
        let summary = quantize_safetensors_streaming(
            &in_p,
            &out_p,
            common.bitwise_strict,
            chunk_elems,
            max_tensors,
        )?;
        emit_json(&summary, &common.report_out, out_p == "-")
    } else if format_ver == "v3" {
        let acc_mode = common.effective_accuracy_mode();
        let opts = Lsi4V3StreamOpts {
            mem_max: common.mem_max,
            vram_max: common.vram_max,
            bitwise_strict: common.bitwise_strict,
            accuracy_mode: acc_mode,
            disabled_dtypes_mask: disabled_mask,
            max_tensors,
        };
        let summary =
            quantize_safetensors_streaming_v3_with_threads(&in_p, &out_p, &opts, common.threads)?;
        emit_json(&summary, &common.report_out, out_p == "-")
    } else {
        Err(format!(
            "unknown quantize --format '{}' (expected v3|v2)",
            format_ver
        ))
    }
}

/// Execute `bitlock dequantize` to reconstruct standard `.safetensors` files or directories from `.lsi4` or BitLock shards.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `dequantize_auto`, `emit_json`.
pub fn run_dequantize(rest: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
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
            "-o" | "--output" => {
                i += 1;
                output = rest.get(i).cloned();
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if !other.starts_with("--") => pos.push(other.to_string()),
            other => return Err(format!("unknown flag '{}' for dequantize", other)),
        }
        i += 1;
    }
    if input.is_none() && !pos.is_empty() {
        input = Some(pos.remove(0));
    }
    if output.is_none() && !pos.is_empty() {
        output = Some(pos.remove(0));
    }
    let in_p = input.ok_or("dequantize requires --input <in.lsi4|in.safetensors|in_dir|->")?;
    let out_p = output.ok_or("dequantize requires --output <out.safetensors|out_dir|->")?;
    let mask = common.resolve_disabled_mask()?;
    common.propagate_runtime_env(mask);
    let summary = dequantize_auto_with_budget(&in_p, &out_p, &common.mem_max, common.threads)?;
    emit_json(&summary, &common.report_out, out_p == "-")
}

/// Execute `bitlock slice-safetensors` to stream the first `max_tensors` tensors of a `.safetensors` file into a smaller shard.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `slice_safetensors_streaming`, `read_proc_self_rss_kib`, `emit_json`.
pub fn run_slice_safetensors(rest: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut max_tensors: Option<usize> = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "-i" | "--input" => {
                i += 1;
                input = rest.get(i).cloned();
            }
            "-o" | "--output" => {
                i += 1;
                output = rest.get(i).cloned();
            }
            "--max-tensors" => {
                i += 1;
                max_tensors = Some(
                    rest.get(i)
                        .ok_or("missing --max-tensors")?
                        .parse()
                        .map_err(|_| "invalid --max-tensors")?,
                );
            }
            other => return Err(format!("unknown flag '{}' for slice-safetensors", other)),
        }
        i += 1;
    }
    let in_p = input.ok_or("slice-safetensors requires --input")?;
    let out_p = output.ok_or("slice-safetensors requires --output")?;
    let max_k = max_tensors.ok_or("slice-safetensors requires --max-tensors")?;
    let (written, sha) = slice_safetensors_streaming(&in_p, &out_p, max_k)?;
    let (hwm_kib, _) = read_proc_self_rss_kib();
    emit_json(
        &json!({
            "input_path": in_p,
            "output_path": out_p,
            "max_tensors": max_k,
            "output_bytes": written,
            "sha256": sha,
            "peak_rss_kib": hwm_kib
        }),
        &None,
        out_p == "-",
    )
}
