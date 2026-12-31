// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI handlers for `quantize-model`, `quantize`, `dequantize`, and `slice-safetensors`.
//!
//! Parses subcommand-specific input/output paths, container format selectors, and tensor count
//! caps, delegating lossless `u32` execution directly to `crate::next_gen_codec`.
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::cli::args::{CommonFlags, emit_json, load_optional_config, print_usage}`,
//! `crate::common::binary_io::read_proc_self_rss_kib`, `crate::common::memory_budget::MemBudget`,
//! and `crate::next_gen_codec`.

use crate::cli::args::{emit_json, load_optional_config, print_usage, CommonFlags};
use crate::common::binary_io::read_proc_self_rss_kib;
use crate::common::memory_budget::MemBudget;
use crate::next_gen_codec::inspect_and_dequantize::{
    dequantize_safetensors_path, slice_safetensors_file,
};
use crate::next_gen_codec::safetensors_io::is_next_gen_quantized_checkpoint;
use crate::serve::model_metadata::NativeKvDtype;
use serde_json::json;

/// Validate `--format` / YAML `format:` values under BitLock `v0.6.0` (canonical lossless `u32` `.safetensors` only).
///
/// Used by: `run_quantize_model`.
/// Calls: `str::to_ascii_lowercase`.
fn validate_quantize_format(raw: &str) -> Result<(), String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "safetensors" | "st" | "auto" => Ok(()),
        other => Err(format!(
            "unsupported --format '{}': BitLock v0.6.0 emits canonical lossless u32 .safetensors only (legacy .bitlock containers are retired)",
            other
        )),
    }
}

/// Execute `bitlock quantize-model` (or bare `bitlock --config ...`) to quantize a HuggingFace directory or shard.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `validate_quantize_format`, `quantize_next_gen_path`, `emit_json`.
pub fn run_quantize_model(rest: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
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
            validate_quantize_format(fmt)?;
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
                validate_quantize_format(s)?;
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
    let out_p = output.ok_or("quantize-model requires --output <out_dir|out.safetensors>")?;
    let disabled_mask = common.resolve_disabled_mask()?;
    let budget = MemBudget::resolve_with_threads(&common.mem_max, common.threads)?;
    common.propagate_runtime_env(disabled_mask);
    let _ = max_tensors;
    let in_path = std::path::Path::new(&in_p);
    let out_path = std::path::Path::new(&out_p);
    quantize_next_gen_path(
        in_path,
        out_path,
        disabled_mask,
        &budget,
        "quantize-model",
        &common.report_out,
    )
}

fn quantize_next_gen_path(
    in_path: &std::path::Path,
    out_path: &std::path::Path,
    disabled_mask: u32,
    budget: &MemBudget,
    command_name: &str,
    report_out: &Option<String>,
) -> Result<(), String> {
    let is_pure_bf16 = crate::next_gen_codec::safetensors_io::is_pure_bf16_checkpoint(in_path);
    let is_pure_fp16 =
        !is_pure_bf16 && crate::next_gen_codec::safetensors_io::is_pure_fp16_checkpoint(in_path);
    let is_pure_fp32 = !is_pure_bf16
        && !is_pure_fp16
        && crate::next_gen_codec::safetensors_io::is_pure_fp32_checkpoint(in_path);
    let is_gptq_int4 = !is_pure_bf16
        && !is_pure_fp16
        && !is_pure_fp32
        && crate::next_gen_codec::gptq_int4_split_three_bit_core::is_gptq_int4_checkpoint(in_path);
    let is_w8a8_int8 = !is_pure_bf16
        && !is_pure_fp16
        && !is_pure_fp32
        && !is_gptq_int4
        && crate::next_gen_codec::safetensors_io::is_w8a8_int8_checkpoint(in_path);
    let is_nvfp4 = !is_pure_bf16
        && !is_pure_fp16
        && !is_pure_fp32
        && !is_gptq_int4
        && !is_w8a8_int8
        && crate::next_gen_codec::nvfp4_e2m1_delta4_scales::is_nvfp4_checkpoint(in_path);
    let is_fp8_e4m3 = !is_pure_bf16
        && !is_pure_fp16
        && !is_pure_fp32
        && !is_gptq_int4
        && !is_w8a8_int8
        && !is_nvfp4
        && crate::next_gen_codec::fp8_seven_octave::is_fp8_e4m3_checkpoint(in_path);

    if !(is_pure_bf16
        || is_pure_fp16
        || is_pure_fp32
        || is_gptq_int4
        || is_w8a8_int8
        || is_fp8_e4m3
        || is_nvfp4)
    {
        return Err(format!(
            "unsupported checkpoint weight dtype at '{}' (expected BF16, FP16, FP32, FP8, INT8, GPTQ INT4, or NVFP4 .safetensors)",
            in_path.display()
        ));
    }

    let cfg = if is_pure_fp32 {
        crate::next_gen_codec::quantize_model::QuantizeConfig::default_fp32()
    } else if is_pure_fp16 {
        crate::next_gen_codec::quantize_model::QuantizeConfig::default_fp16()
    } else if is_w8a8_int8 {
        crate::next_gen_codec::quantize_model::QuantizeConfig::default_int8()
    } else {
        crate::next_gen_codec::quantize_model::QuantizeConfig::default()
    };
    let mode_str = if is_nvfp4 {
        "nvfp4_e2m1_delta4_scales"
    } else if is_gptq_int4 {
        "gptq_int4_split_three_bit_core"
    } else if is_fp8_e4m3 {
        "fp8_seven_octave"
    } else {
        cfg.speculative_mode.as_str()
    };
    let pure_weight_act_dtype = if is_pure_fp32 {
        Some("F32")
    } else if is_pure_fp16 {
        Some("F16")
    } else if is_pure_bf16 {
        Some("BF16")
    } else {
        None
    };
    let summary = budget.install_in_pool(|| -> Result<_, String> {
        Ok(if is_nvfp4 {
            if in_path.is_dir() {
                crate::next_gen_codec::nvfp4_e2m1_delta4_scales::quantize_nvfp4_checkpoint_dir(
                    in_path, out_path,
                )?
            } else {
                crate::next_gen_codec::nvfp4_e2m1_delta4_scales::quantize_nvfp4_safetensors_file(
                    in_path, out_path,
                )?
            }
        } else if is_fp8_e4m3 {
            if in_path.is_dir() {
                crate::next_gen_codec::fp8_seven_octave::quantize_fp8_checkpoint_dir(
                    in_path, out_path, &cfg,
                )?
            } else {
                crate::next_gen_codec::fp8_seven_octave::quantize_fp8_safetensors_file(
                    in_path, out_path, &cfg,
                )?
            }
        } else if is_gptq_int4 {
            if in_path.is_dir() {
                crate::next_gen_codec::gptq_int4_split_three_bit_core::quantize_gptq_int4_checkpoint_dir(
                    in_path, out_path,
                )?
            } else {
                crate::next_gen_codec::gptq_int4_split_three_bit_core::quantize_gptq_int4_safetensors_file(
                    in_path, out_path,
                )?
            }
        } else if is_pure_fp32 {
            if in_path.is_dir() {
                crate::next_gen_codec::quantize_model::quantize_fp32_checkpoint_dir(
                    in_path, out_path, cfg,
                )?
            } else {
                crate::next_gen_codec::quantize_model::quantize_fp32_safetensors_file(
                    in_path, out_path, &cfg,
                )?
            }
        } else if is_pure_fp16 {
            if in_path.is_dir() {
                crate::next_gen_codec::quantize_model::quantize_fp16_checkpoint_dir(
                    in_path, out_path, cfg,
                )?
            } else {
                crate::next_gen_codec::quantize_model::quantize_fp16_safetensors_file(
                    in_path, out_path, &cfg,
                )?
            }
        } else if in_path.is_dir() {
            crate::next_gen_codec::quantize_model::quantize_bf16_checkpoint_dir(
                in_path, out_path, cfg,
            )?
        } else {
            crate::next_gen_codec::quantize_model::quantize_bf16_safetensors_file(
                in_path, out_path, &cfg,
            )?
        })
    })??;
    if in_path.is_dir() {
        stamp_bitlock_quantization_config(
            &out_path.join("config.json"),
            mode_str,
            pure_weight_act_dtype,
            disabled_mask,
        )?;
    }
    let payload = json!({
        "command": command_name,
        "codec_family": "lossless_dyadic_integer_v1",
        "speculative_mode": mode_str,
        "mem_max": budget.spec,
        "max_memory": budget.spec,
        "ram_limit_bytes": budget.limit_bytes,
        "effective_ram_budget_bytes": budget.effective_ram_budget_bytes,
        "resolved_threads": budget.resolved_threads,
        "cpu_thread_cap": budget.cpu_thread_cap,
        "ram_thread_cap": budget.ram_thread_cap,
        "disabled_dtypes_mask": disabled_mask,
        "orig_bytes": summary.original_bytes,
        "out_safetensors_bytes": summary.quantized_bytes,
        "size_le_native": summary.quantized_bytes < summary.original_bytes,
        "encoded_count": summary.encoded_count,
        "passthrough_count": summary.passthrough_count,
        "fused_moe_slabs": summary.fused_moe_slabs,
        "conv_lowered_count": summary.conv_lowered_count,
    });
    emit_json(&payload, report_out, false)
}

/// Execute `bitlock quantize` to quantize a single `.safetensors` file into canonical lossless `u32` `.safetensors`.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `quantize_next_gen_path`, `emit_json`.
pub fn run_quantize(rest: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut chunk_elems: Option<usize> = None;
    let mut format_ver: Option<String> = None;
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
            format_ver = Some(fmt.clone());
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
                format_ver = Some(
                    rest.get(i)
                        .ok_or("missing --format value")?
                        .to_ascii_lowercase(),
                );
            }
            "--chunk-elems" => {
                i += 1;
                let parsed: usize = rest
                    .get(i)
                    .ok_or("missing --chunk-elems value")?
                    .parse()
                    .map_err(|_| "invalid --chunk-elems integer")?;
                chunk_elems = Some(parsed);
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
    let out_p = output.ok_or("quantize requires --output <out.safetensors>")?;
    let disabled_mask = common.resolve_disabled_mask()?;
    let budget = MemBudget::resolve_with_threads(&common.mem_max, common.threads)?;
    common.propagate_runtime_env(disabled_mask);
    let _ = (chunk_elems, format_ver, max_tensors);
    quantize_next_gen_path(
        std::path::Path::new(&in_p),
        std::path::Path::new(&out_p),
        disabled_mask,
        &budget,
        "quantize",
        &common.report_out,
    )
}

/// Execute `bitlock dequantize` to reconstruct standard `.safetensors` files or directories from BitLock `v0.6.0` shards.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `dequantize_safetensors_path`, `emit_json`.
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
    let in_p = input.ok_or("dequantize requires --input <in.bitlock|in.safetensors|in_dir|->")?;
    let out_p = output.ok_or("dequantize requires --output <out.safetensors|out_dir|->")?;
    let mask = common.resolve_disabled_mask()?;
    let budget = MemBudget::resolve_with_threads(&common.mem_max, common.threads)?;
    common.propagate_runtime_env(mask);
    let in_path = std::path::Path::new(&in_p);
    let out_path = std::path::Path::new(&out_p);
    let summary = if is_next_gen_quantized_checkpoint(in_path) {
        budget.install_in_pool(|| dequantize_safetensors_path(in_path, out_path))??
    } else {
        return Err(format!(
            "unsupported input '{}' for dequantize: legacy pre-v0.6.0 .bitlock containers are retired; expected a BitLock v0.6.0 quantized .safetensors file or checkpoint directory",
            in_p
        ));
    };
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
    let (written, sha) = slice_safetensors_file(
        std::path::Path::new(&in_p),
        std::path::Path::new(&out_p),
        max_k,
    )?;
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

/// Resolve the checkpoint's activation dtype label (`"BF16"`, `"F16"`, or `"F32"`) for
/// `config.json["quantization_config"]["activation_dtype"]`.
///
/// Pure float checkpoints use their detected weight dtype directly; pre-quantized checkpoints
/// (`FP8`, `INT8`, `GPTQ INT4`, `NVFP4`) read `text_config.{torch_dtype,dtype}` before root
/// `{torch_dtype,dtype}` (matching `NextGenModelConfig::from_model_dir_with_json`), defaulting
/// to `"BF16"` when omitted.
///
/// Used by: `stamp_bitlock_quantization_config`.
/// Calls: `NativeKvDtype::from_str_lossy`.
fn resolve_quantization_activation_dtype(
    config_json: &serde_json::Value,
    pure_weight_act_dtype: Option<&'static str>,
) -> &'static str {
    if let Some(pure_dtype) = pure_weight_act_dtype {
        return pure_dtype;
    }
    let text_cfg = config_json.get("text_config");
    let raw_dtype = text_cfg
        .and_then(|tc| tc.get("torch_dtype").or_else(|| tc.get("dtype")))
        .or_else(|| {
            config_json
                .get("torch_dtype")
                .or_else(|| config_json.get("dtype"))
        })
        .and_then(serde_json::Value::as_str);
    match raw_dtype.and_then(NativeKvDtype::from_str_lossy) {
        Some(NativeKvDtype::Fp16) => "F16",
        Some(NativeKvDtype::Fp32) => "F32",
        Some(NativeKvDtype::Bf16) | None => "BF16",
    }
}

/// Update a quantized checkpoint's copied `config.json` with BitLock's `quantization_config`
/// block while preserving any upstream `quantization_config` / `compression_config`.
///
/// Used by: `quantize_next_gen_path`.
/// Calls: `resolve_quantization_activation_dtype`, `crate::common::disable_flags::disabled_dtypes_names`.
fn stamp_bitlock_quantization_config(
    out_cfg_path: &std::path::Path,
    mode_str: &str,
    pure_weight_act_dtype: Option<&'static str>,
    disabled_mask: u32,
) -> Result<(), String> {
    if !out_cfg_path.is_file() {
        return Ok(());
    }
    let Ok(raw_txt) = std::fs::read_to_string(out_cfg_path) else {
        return Ok(());
    };
    let Ok(mut cfg_val) = serde_json::from_str::<serde_json::Value>(&raw_txt) else {
        return Ok(());
    };
    let act_dtype_str = resolve_quantization_activation_dtype(&cfg_val, pure_weight_act_dtype);
    let Some(m) = cfg_val.as_object_mut() else {
        return Ok(());
    };
    let upstream_qc = m.remove("quantization_config");
    let upstream_cc = m.remove("compression_config");
    let disabled_list = crate::common::disable_flags::disabled_dtypes_names(disabled_mask);
    let mut qc = serde_json::Map::new();
    qc.insert("quant_method".to_string(), json!("bitlock"));
    qc.insert(
        "codec_family".to_string(),
        json!("lossless_dyadic_integer_v1"),
    );
    qc.insert("speculative_mode".to_string(), json!(mode_str));
    qc.insert("lossless".to_string(), json!(true));
    qc.insert("activation_dtype".to_string(), json!(act_dtype_str));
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
    std::fs::write(out_cfg_path, pretty)
        .map_err(|e| format!("failed writing config.json: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        quantize_next_gen_path, resolve_quantization_activation_dtype,
        stamp_bitlock_quantization_config,
    };
    use crate::common::memory_budget::MemBudget;
    use crate::next_gen_codec::safetensors_io::{
        write_aligned_safetensors, OutputTensor, SafetensorsHeaderIndex,
    };
    use serde_json::json;
    use std::collections::BTreeMap;

    #[test]
    fn resolve_activation_dtype_reads_config_for_prequantized_checkpoints() {
        assert_eq!(
            resolve_quantization_activation_dtype(&json!({"torch_dtype": "float16"}), None),
            "F16"
        );
        assert_eq!(
            resolve_quantization_activation_dtype(&json!({"dtype": "float32"}), None),
            "F32"
        );
        assert_eq!(
            resolve_quantization_activation_dtype(&json!({"torch_dtype": "bfloat16"}), None),
            "BF16"
        );
        assert_eq!(
            resolve_quantization_activation_dtype(
                &json!({
                    "torch_dtype": "bfloat16",
                    "text_config": { "torch_dtype": "torch.float16" }
                }),
                None
            ),
            "F16"
        );
        assert_eq!(
            resolve_quantization_activation_dtype(&json!({}), None),
            "BF16"
        );
        assert_eq!(
            resolve_quantization_activation_dtype(
                &json!({"torch_dtype": "bfloat16"}),
                Some("F16")
            ),
            "F16"
        );
    }

    #[test]
    fn stamp_bitlock_quantization_config_preserves_prequant_fp16_activation_dtype() {
        let dir = std::env::temp_dir().join(format!(
            "bitlock_quant_cfg_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let cfg_path = dir.join("config.json");
        std::fs::write(
            &cfg_path,
            serde_json::to_string_pretty(&json!({
                "model_type": "llama",
                "torch_dtype": "float16",
                "quantization_config": { "quant_method": "gptq", "bits": 4 }
            }))
            .unwrap(),
        )
        .expect("write config");

        stamp_bitlock_quantization_config(
            &cfg_path,
            "gptq_int4_split_three_bit_core",
            None,
            0,
        )
        .expect("stamp config");

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(
            parsed["quantization_config"]["activation_dtype"],
            json!("F16")
        );
        assert_eq!(
            parsed["quantization_config"]["upstream_quantization_config"]["quant_method"],
            json!("gptq")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct EphemeralDirGuard(std::path::PathBuf);

    impl Drop for EphemeralDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn w8a8_int8_checkpoint_speculative_mode_matches_across_safetensors_and_config() {
        let base_dir = std::path::PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_w8a8_meta_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        let _guard = EphemeralDirGuard(base_dir.clone());
        let in_dir = base_dir.join("in_model");
        let out_dir = base_dir.join("out_model");
        let report_path = base_dir.join("report.json");
        std::fs::create_dir_all(&in_dir).expect("mkdir in_dir");

        std::fs::write(
            in_dir.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "model_type": "llama",
                "torch_dtype": "bfloat16"
            }))
            .unwrap(),
        )
        .expect("write config.json");

        // Satisfies `is_w8a8_int8_checkpoint` (`safetensors_io.rs:1043-1085`):
        // (a) >= 1 2D+ `I8` weight matrix, (b) a `.weight_scale` tensor, (c) zero 2D+ `F16`/`F32` tensors.
        let i8_weights: Vec<u8> = (0..(64 * 64))
            .map(|idx| (((idx * 17) % 127) as i8 - 63) as u8)
            .collect();
        let weight_scale_bytes: Vec<u8> = (0..64)
            .flat_map(|_| 0x3C00_0000u32.to_le_bytes())
            .collect();
        let norm_bf16_bytes: Vec<u8> = (0..64)
            .flat_map(|_| 0x3F80u16.to_le_bytes())
            .collect();
        let tensors = vec![
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                dtype: "I8".to_string(),
                shape: vec![64, 64],
                data: i8_weights,
            },
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.weight_scale".to_string(),
                dtype: "F32".to_string(),
                shape: vec![64],
                data: weight_scale_bytes,
            },
            OutputTensor {
                name: "model.norm.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![64],
                data: norm_bf16_bytes,
            },
        ];
        write_aligned_safetensors(&in_dir.join("model.safetensors"), &BTreeMap::new(), &tensors)
            .expect("write synthetic W8A8 INT8 shard");

        let budget = MemBudget::resolve_with_threads("auto", Some(1)).expect("resolve MemBudget");
        quantize_next_gen_path(
            &in_dir,
            &out_dir,
            0,
            &budget,
            "quantize-model",
            &Some(report_path.to_string_lossy().to_string()),
        )
        .expect("quantize synthetic W8A8 INT8 checkpoint");

        let shard_header =
            SafetensorsHeaderIndex::open_header_only(&out_dir.join("model.safetensors"))
                .expect("read quantized shard header");
        let shard_mode = shard_header
            .metadata
            .get("speculative_mode")
            .map(String::as_str);
        assert_eq!(shard_mode, Some("int8_split_draft"));

        let out_cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out_dir.join("config.json")).unwrap())
                .expect("parse output config.json");
        assert_eq!(
            out_cfg["quantization_config"]["speculative_mode"],
            json!("int8_split_draft")
        );

        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap())
                .expect("parse report.json");
        assert_eq!(report["speculative_mode"], json!("int8_split_draft"));
        assert_eq!(report["mem_max"], json!(budget.spec));
        assert_eq!(report["resolved_threads"], json!(1));
    }
}
