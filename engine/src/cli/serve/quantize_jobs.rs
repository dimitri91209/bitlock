// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Web UI quantization catalog, benchmark recommendation payload builder, and background
//! `bitlock quantize-model` subprocess manager.
//!
//! Ordered chronologically: dtype/format UI metadata helpers (`dtype_flag_tooltip`, `format_id_meta`) ->
//! quantization options snapshot (`build_quant_options_snapshot`) -> background job lifecycle
//! (`QuantizeJobManager::{new, snapshot, start, cancel}`).
//!
//! Used by: `crate::cli::serve::engine::BitLockServeEngine`.
//! Calls: `crate::cli::serve::preferences_and_vram::format_short_drive_dir`,
//! `crate::common::{disable_flags, hardware_specs}`, `crate::next_gen_codec::{binary_format, safetensors_io}`,
//! `crate::serve::model_metadata`, and `std::process::Command`.

use super::preferences_and_vram::format_short_drive_dir;
use crate::common::disable_flags::CANONICAL_DTYPE_FLAG_BITS;
use crate::common::hardware_specs::{arch_has_native_fp4_tensor_cores, detect_host_gpu_arch};
use crate::next_gen_codec::binary_format::FormatId;
use crate::next_gen_codec::safetensors_io::{
    is_next_gen_quantized_checkpoint, is_pure_bf16_checkpoint,
};
use crate::serve::model_metadata::{
    format_x100, json_number_x100, load_canonical_benchmark_recommendations, ModelMetadata,
    CANONICAL_SOURCE_DTYPES,
};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Plain-English UI tooltip text for each canonical CLI dtype flag.
///
/// Used by: `build_quant_options_snapshot`.
/// Calls: None.
fn dtype_flag_tooltip(flag_name: &str) -> &'static str {
    match flag_name {
        "fp4" => "4-bit floating-point (NVFP4/E2M1/NF4). Disabled by default on architectures without native FP4 tensor cores (e.g. RDNA 4 / Vulkan).",
        "int4" => "Combined toggle for all 4-bit integer tiers (both Sparse-INT4 and Dense-INT4).",
        "sparse-int4" => "Structured 2-of-4 sparse 4-bit signed integer tiles for sparsity-capable matrix paths.",
        "dense-int4" => "Dense/dual 4-bit integer tiles for compact lossless/exact-funnel weight storage.",
        "fp8" => "8-bit floating-point (E4M3 / E5M2) output encodings.",
        "int8" => "8-bit integer (I8 / U8) weight planes and dot-product tiles.",
        "bf16" => "16-bit Brain Float (BF16) encodings and passthrough planes.",
        "fp16" => "16-bit IEEE-754 Half Float (FP16) encodings and passthrough planes.",
        "fp32" => "32-bit IEEE-754 Single Precision (FP32) encodings and passthrough planes.",
        "f64" => "64-bit IEEE-754 Double Precision (FP64) encodings and passthrough planes.",
        _ => "Registered output dtype flag from canonical disable_flags registry.",
    }
}

/// Return `(label, tooltip, target_kind)` UI metadata for each registered next-gen `FormatId`.
///
/// Used by: `build_quant_options_snapshot`.
/// Calls: None.
fn format_id_meta(fmt: FormatId) -> (&'static str, &'static str, &'static str) {
    match fmt {
        FormatId::Passthrough => ("Passthrough", "Verbatim unmodified weight storage (used when compression cannot shrink bytes & beat native latency).", "any"),
        FormatId::Bf16ChainedPopcount12OctSplitDraft => ("BF16 Chained Popcount 12-Oct (Split Draft)", "Lossless BF16 split-draft 2-buffer layout with 12-state exponent delta chain (0..10 + 0).", "bf16"),
        FormatId::Bf16ChainedPopcount12OctDirect => ("BF16 Chained Popcount 12-Oct (Direct)", "Lossless BF16 direct single-stream 12-state exponent delta chain.", "bf16"),
        FormatId::Bf16ChainedPopcount20OctDirect => ("BF16 Chained Popcount 20-Oct (Direct)", "Lossless BF16 wide-span 20-state exponent delta chain (0..18 + 0).", "bf16"),
        FormatId::Bf16Swar4Lane12OctDirect => ("BF16 SWAR 4-Lane 12-Oct (Direct)", "Lossless BF16 4-lane SWAR packed 12-state layout (default Mode B).", "bf16"),
        FormatId::Fp16ChainedPopcount10OctDirect => ("FP16 Chained Popcount 10-Oct (Direct)", "Lossless FP16 10-state exponent delta chain (0..9 + 0).", "fp16"),
        FormatId::Fp32ChainedPopcount11OctDirect => ("FP32 Chained Popcount 11-Oct (Direct)", "Lossless FP32 11-state exponent delta chain (0..10 + 0).", "fp32"),
        FormatId::Int8Centered7BitSwarTile => ("INT8 Centered 7-Bit SWAR Tile", "Lossless centered 7-bit INT8 tile encoding for integer checkpoints.", "int8"),
        FormatId::Fp8E4M3Modal2BitTile => ("FP8 E4M3 Modal 2-Bit Tile", "Lossless FP8 E4M3 modal 2-bit exponent tile encoding.", "fp8"),
        FormatId::Nvfp4E2M1Delta4Scales => ("NVFP4 E2M1 Delta-4 Scales", "Lossless NVFP4 E2M1 block encoding with delta-4 scales.", "nvfp4"),
        FormatId::Bf16SubtractiveSevenOctave => ("BF16 Subtractive 7-Octave", "Strict 3-pass same-sign subtractive 7-octave + ctz BF16 codec (zero Tail16, zero finite Row-CSR).", "bf16"),
        FormatId::Fp16SubtractiveFourOctave => ("FP16 Subtractive 4-Octave", "Strict 3-pass same-sign subtractive 4-octave + ctz FP16 codec (DualDense 8-octave, zero Tail16, zero finite Row-CSR).", "fp16"),
        FormatId::Fp32SevenOctaveSplitDraft => ("FP32 7-Octave Split-Draft", "Lossless 8+19-bit 7-octave / DualDense 14-octave split-draft FP32 codec with StickySuperAccI128 exact Verify.", "fp32"),
        FormatId::GptqInt4SplitThreeBitCore => ("GPTQ INT4 Split 3-Bit Core", "Lossless 3-bit centered core Draft + 3-bit sparse escape Verify with offline g_idx column permutation.", "gptq_int4"),
        FormatId::Fp8E4M3SevenOctaveSplitDraft => ("FP8 E4M3 7-Octave Split-Draft", "Lossless 5.0625 bpw fixed-stride Buffer 1 Draft + exact 2-band SINT8 CoopMat Verify.", "fp8"),
    }
}

/// Build the JSON payload describing available source models, canonical output dtype toggles,
/// registered `FormatId` codecs, and verified benchmark recommendations for the browser UI.
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine::quant_options_snapshot`.
/// Calls: `load_canonical_benchmark_recommendations`, `ModelMetadata::scan_models`,
/// `detect_host_gpu_arch`, `dtype_flag_tooltip`, `format_id_meta`.
pub(super) fn build_quant_options_snapshot(
    catalog: &[ModelMetadata],
    model_id: Option<&str>,
    source_dir: Option<&str>,
) -> Value {
    let bench_report = load_canonical_benchmark_recommendations();

    let scanned: Vec<ModelMetadata> = if let Some(sd) = source_dir.filter(|s| !s.trim().is_empty()) {
        let p = PathBuf::from(sd.trim());
        if p.is_dir() {
            ModelMetadata::scan_models(&[p], None)
        } else {
            Vec::new()
        }
    } else {
        catalog.to_vec()
    };

    // Exclude already BitLock-quantized models from quantization sources.
    let source_models: Vec<Value> = scanned
        .iter()
        .filter(|m| !m.quant.is_quantized && !is_next_gen_quantized_checkpoint(&m.path))
        .map(|m| {
            json!({
                "id": m.id,
                "display_name": m.display_name,
                "display_location": format_short_drive_dir(&m.path),
                "path": m.path.to_string_lossy(),
                "native_dtype": m.native_kv_dtype.as_str(),
                "source_dtype": m.source_dtype,
                "disk_bytes": m.disk_bytes,
                "is_pure_bf16": is_pure_bf16_checkpoint(&m.path),
            })
        })
        .collect();

    let selected_meta = model_id
        .filter(|s| !s.trim().is_empty())
        .and_then(|id| scanned.iter().find(|m| m.id == id))
        .or_else(|| {
            scanned
                .iter()
                .find(|m| !m.quant.is_quantized && !is_next_gen_quantized_checkpoint(&m.path))
        });
    let src_dtype = selected_meta
        .map(|m| m.source_dtype.to_ascii_lowercase())
        .unwrap_or_default();
    let src_pure_bf16 = selected_meta
        .map(|m| is_pure_bf16_checkpoint(&m.path))
        .unwrap_or(false);
    let host_arch = detect_host_gpu_arch();
    let has_native_fp4 = arch_has_native_fp4_tensor_cores(host_arch.as_deref());

    // Dynamically build output dtype options straight from CANONICAL_DTYPE_FLAG_BITS.
    let mut dtype_options: Vec<Value> = Vec::new();
    for &(name, _bit) in CANONICAL_DTYPE_FLAG_BITS.iter() {
        let (applicable, reason, default_checked) = if selected_meta.is_none() {
            (true, String::new(), name != "fp4" || has_native_fp4)
        } else {
            match name {
                "fp4" => (
                    true,
                    if has_native_fp4 {
                        String::new()
                    } else {
                        "Off by default on this GPU arch (no native FP4 tensor cores); check to force --fp4=true.".to_string()
                    },
                    has_native_fp4,
                ),
                "fp16" if src_pure_bf16 => (
                    false,
                    "Source checkpoint is pure BF16; FP16 output planes do not apply.".to_string(),
                    false,
                ),
                "fp32" if src_pure_bf16 => (
                    false,
                    "Source checkpoint is pure BF16; FP32 weight codec does not apply.".to_string(),
                    false,
                ),
                "f64" if src_pure_bf16 => (
                    false,
                    "Source checkpoint is pure BF16; FP64 output does not apply.".to_string(),
                    false,
                ),
                _ => (true, String::new(), true),
            }
        };
        dtype_options.push(json!({
            "id": format!("dtype:{}", name),
            "flag_name": name,
            "label": name.to_uppercase(),
            "tooltip": dtype_flag_tooltip(name),
            "applicable": applicable,
            "reason": reason,
            "default_checked": default_checked,
        }));
    }

    // Dynamically enumerate all registered FormatIds (`0..=64`).
    let mut format_options: Vec<Value> = Vec::new();
    for raw_id in 0u32..=64u32 {
        let Some(fmt) = FormatId::from_u32(raw_id) else {
            break;
        };
        if raw_id == 0 {
            continue;
        }
        let (label, tip, target_kind) = format_id_meta(fmt);
        let (applicable, reason) = if selected_meta.is_none() {
            (true, String::new())
        } else {
            match target_kind {
                "bf16" if src_dtype == "bf16" || src_pure_bf16 => (true, String::new()),
                "bf16" => (
                    false,
                    format!(
                        "Requires BF16 source model (selected model is {}).",
                        src_dtype.to_uppercase()
                    ),
                ),
                "fp16" if src_dtype == "fp16" => (true, String::new()),
                "fp16" => (
                    false,
                    format!(
                        "Requires FP16 source model (selected model is {}).",
                        src_dtype.to_uppercase()
                    ),
                ),
                "fp32" if src_dtype == "fp32" => (true, String::new()),
                "fp32" => (
                    false,
                    format!(
                        "Requires FP32 source model (selected model is {}).",
                        src_dtype.to_uppercase()
                    ),
                ),
                "int8" if src_dtype == "i8" || src_dtype == "int8" => (true, String::new()),
                "int8" => (
                    false,
                    format!(
                        "Requires INT8 source model (selected model is {}).",
                        src_dtype.to_uppercase()
                    ),
                ),
                "fp8" if src_dtype.contains("f8") || src_dtype.contains("fp8") => {
                    (true, String::new())
                }
                "fp8" => (
                    false,
                    format!(
                        "Requires FP8 source model (selected model is {}).",
                        src_dtype.to_uppercase()
                    ),
                ),
                "gptq_int4" if src_dtype == "gptq_int4" => (true, String::new()),
                "gptq_int4" => (
                    false,
                    format!(
                        "Requires GPTQ INT4 source model (selected model is {}).",
                        src_dtype.to_uppercase()
                    ),
                ),
                "nvfp4" if src_dtype == "nvfp4" || has_native_fp4 => (true, String::new()),
                "nvfp4" => (
                    false,
                    "Requires NVFP4 source model (or native FP4 tensor cores).".to_string(),
                ),
                _ => (true, String::new()),
            }
        };
        let bench_rec = bench_report.recommendations.get(target_kind);
        let is_recommended =
            bench_rec.is_some_and(|r| r.format_id == raw_id && r.recommended && !r.stale);
        let rec_status = match bench_rec {
            Some(r) if r.format_id == raw_id && r.stale => "stale",
            Some(r) if r.format_id == raw_id && r.recommended => "verified",
            _ => "unbenchmarked",
        };
        let rec_reason = bench_rec
            .filter(|r| r.format_id == raw_id)
            .map(|r| r.reason.clone())
            .unwrap_or_default();
        let (selectable, display_reason) = if !applicable {
            (false, reason)
        } else if is_recommended {
            (false, format!("Recommended from verified benchmark: {}", rec_reason))
        } else if rec_status == "stale" {
            (false, rec_reason.clone())
        } else {
            (
                false,
                "Not exposed as a CLI override in quantize-model yet.".to_string(),
            )
        };
        format_options.push(json!({
            "id": format!("format_id:{}", raw_id),
            "format_id": raw_id,
            "label": format!("{} (ID {})", label, raw_id),
            "tooltip": tip,
            "target_kind": target_kind,
            "applicable": applicable,
            "selectable": selectable,
            "recommended": is_recommended,
            "recommendation_status": rec_status,
            "recommendation_reason": rec_reason,
            "reason": display_reason,
            "default_checked": is_recommended && applicable,
        }));
    }
    // Order codecs by target dtype, then alphabetically by label within each dtype.
    format_options.sort_by(|a, b| {
        let ka = a
            .get("target_kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let kb = b
            .get("target_kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        ka.cmp(&kb)
            .then_with(|| {
                let la = a
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let lb = b
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                la.cmp(&lb)
            })
            .then_with(|| {
                let ia = a.get("format_id").and_then(Value::as_u64).unwrap_or(0);
                let ib = b.get("format_id").and_then(Value::as_u64).unwrap_or(0);
                ia.cmp(&ib)
            })
    });

    let mode_options = vec![
        json!({
            "id": "mode:lossless_u32",
            "label": "Lossless u32 (canonical)",
            "tooltip": "Bit-exact lossless u32 encoding with native IEEE-754 NaN/Inf handling across all dtypes.",
            "applicable": true,
            "reason": "",
            "default_checked": true,
        }),
        json!({
            "id": "mode:roofline_passthrough",
            "label": "Roofline passthrough gate",
            "tooltip": "Keeps tensors verbatim as Passthrough when compression cannot shrink bytes and beat native latency.",
            "applicable": true,
            "reason": "",
            "default_checked": false,
        }),
    ];

    let recommended_formats: Vec<Value> = CANONICAL_SOURCE_DTYPES
        .iter()
        .map(|&dt| {
            if let Some(rec) = bench_report.recommendations.get(dt) {
                let format_label = FormatId::from_u32(rec.format_id)
                    .map(|f| format!("{} (ID {})", format_id_meta(f).0, rec.format_id))
                    .unwrap_or_else(|| format!("{} (ID {})", rec.format_label, rec.format_id));
                json!({
                    "input_dtype": dt.to_uppercase(),
                    "source_dtype": dt,
                    "format_id": rec.format_id,
                    "format_label": format_label,
                    "codec_name": rec.codec_name,
                    "model": rec.model,
                    "status": rec.status,
                    "recommended": rec.recommended,
                    "stale": rec.stale,
                    "shrink_pct": json_number_x100(Some(rec.shrink_bps as u64)),
                    "shrink_display": format!("-{}%", format_x100(rec.shrink_bps as u64)),
                    "tok_per_sec": {
                        "bitlock": json_number_x100(rec.bitlock_tok_per_sec_x100),
                        "vk_native": json_number_x100(rec.vk_native_tok_per_sec_x100),
                        "hf_eager": json_number_x100(rec.hf_eager_tok_per_sec_x100),
                        "hf_graph": json_number_x100(rec.hf_graph_tok_per_sec_x100),
                    },
                    "flips": rec.flips,
                    "ties": rec.ties,
                    "verify_tokens": rec.verify_tokens,
                    "bench_tokens": rec.bench_tokens,
                    "timestamp": rec.timestamp,
                    "reason": rec.reason,
                })
            } else {
                json!({
                    "input_dtype": dt.to_uppercase(),
                    "source_dtype": dt,
                    "format_id": Value::Null,
                    "format_label": "Unbenchmarked",
                    "codec_name": "",
                    "model": "",
                    "status": "unbenchmarked",
                    "recommended": false,
                    "stale": false,
                    "reason": format!(
                        "Unbenchmarked — run scripts/run_canonical_benchmark.py to populate a verified recommendation for {}.",
                        dt.to_uppercase()
                    ),
                })
            }
        })
        .collect();

    json!({
        "source_models": source_models,
        "host_arch": host_arch,
        "has_native_fp4": has_native_fp4,
        "benchmark_status": bench_report.status,
        "benchmark_path": bench_report.source_path,
        "benchmark_timestamp": bench_report.timestamp,
        "benchmark_note": bench_report.note,
        "rocm_path_used": bench_report.rocm_path_used,
        "selected_model": selected_meta.map(|m| json!({
            "id": m.id,
            "path": m.path.to_string_lossy(),
            "native_dtype": m.native_kv_dtype.as_str(),
            "source_dtype": m.source_dtype,
            "is_pure_bf16": src_pure_bf16,
        })),
        "recommended_formats": recommended_formats,
        "groups": [
            { "id": "dtypes", "title": "Output Data Types", "options": dtype_options },
            { "id": "formats", "title": "Codec Formats", "options": format_options },
            { "id": "modes", "title": "Quantization Modes", "options": mode_options },
        ],
    })
}

#[derive(Debug, Default)]
struct QuantizeJobStatus {
    running: bool,
    input: String,
    output: String,
    exit_code: Option<i32>,
    error: Option<String>,
    logs: Vec<String>,
    summary: Option<Value>,
}

/// Manages at most one asynchronous `bitlock quantize-model` background subprocess for the Web UI.
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine`.
/// Calls: `std::env::current_exe`, `std::process::Command`, `std::thread::spawn`.
pub(super) struct QuantizeJobManager {
    status: Arc<std::sync::Mutex<QuantizeJobStatus>>,
    cancel: Arc<AtomicBool>,
}

impl QuantizeJobManager {
    pub(super) fn new() -> Self {
        Self {
            status: Arc::new(std::sync::Mutex::new(QuantizeJobStatus::default())),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Return a JSON snapshot of the active or most recent quantization job.
    ///
    /// Used by: `crate::cli::serve::engine::BitLockServeEngine::{start_quantize_job, quantize_job_status}`.
    /// Calls: `Mutex::lock`.
    pub(super) fn snapshot(&self) -> Value {
        let Ok(st) = self.status.lock() else {
            return json!({ "running": false, "error": "quantize status lock poisoned" });
        };
        json!({
            "running": st.running,
            "input": st.input,
            "output": st.output,
            "exit_code": st.exit_code,
            "error": st.error,
            "logs": st.logs,
            "summary": st.summary,
        })
    }

    /// Validate a Web UI quantization request and spawn a background `bitlock quantize-model` subprocess.
    ///
    /// Used by: `crate::cli::serve::engine::BitLockServeEngine::start_quantize_job`.
    /// Calls: `is_next_gen_quantized_checkpoint`, `std::env::current_exe`, `std::process::Command::spawn`.
    pub(super) fn start(&self, req: &Value) -> Result<Value, String> {
        {
            let st = self
                .status
                .lock()
                .map_err(|_| "quantize lock poisoned".to_string())?;
            if st.running {
                return Err("a quantization job is already running".to_string());
            }
        }
        let input_raw = req
            .get("input")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing source model path ('input')".to_string())?;
        let output_raw = req
            .get("output")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing output directory path ('output')".to_string())?;
        let input_path = PathBuf::from(input_raw);
        let output_path = PathBuf::from(output_raw);
        if !input_path.exists() {
            return Err(format!("source path does not exist: '{}'", input_path.display()));
        }
        if is_next_gen_quantized_checkpoint(&input_path) {
            return Err("source checkpoint is already BitLock-quantized".to_string());
        }
        if let (Ok(ci), Ok(co)) = (
            std::fs::canonicalize(&input_path),
            std::fs::canonicalize(&output_path),
        ) {
            if ci == co {
                return Err("output path must differ from source model path".to_string());
            }
        }

        let mut args: Vec<String> = vec![
            "quantize-model".to_string(),
            "--input".to_string(),
            input_raw.to_string(),
            "--output".to_string(),
            output_raw.to_string(),
        ];
        if let Some(fmt) = req
            .get("format")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            args.push("--format".to_string());
            args.push(fmt.trim().to_string());
        }
        if let Some(mem) = req
            .get("max_memory")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            args.push("--max-memory".to_string());
            args.push(mem.trim().to_string());
        }
        if req.get("roofline_passthrough").and_then(Value::as_bool) == Some(true) {
            args.push("--roofline-passthrough".to_string());
        }
        if let Some(disabled) = req.get("disabled_dtypes").and_then(Value::as_array) {
            let names: Vec<String> = disabled
                .iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !names.is_empty() {
                args.push("--disable-dtypes".to_string());
                args.push(names.join(","));
            }
        }
        if let Some(enabled) = req.get("enabled_dtypes").and_then(Value::as_array) {
            let names: Vec<String> = enabled
                .iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !names.is_empty() {
                args.push("--enable-dtypes".to_string());
                args.push(names.join(","));
            }
        }

        let exe = std::env::current_exe()
            .map_err(|e| format!("failed to locate bitlock executable: {}", e))?;
        let status_arc = Arc::clone(&self.status);
        let cancel_arc = Arc::clone(&self.cancel);
        cancel_arc.store(false, Ordering::Release);
        {
            let mut st = status_arc
                .lock()
                .map_err(|_| "quantize lock poisoned".to_string())?;
            st.running = true;
            st.input = input_raw.to_string();
            st.output = output_raw.to_string();
            st.exit_code = None;
            st.error = None;
            st.logs = vec![format!("$ {} {}", exe.display(), args.join(" "))];
            st.summary = None;
        }

        std::thread::spawn(move || {
            let mut cmd = Command::new(&exe);
            cmd.args(&args)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    if let Ok(mut st) = status_arc.lock() {
                        st.running = false;
                        st.error = Some(format!("failed to spawn quantize-model: {}", e));
                    }
                    return;
                }
            };
            let stdout_buf = Arc::new(std::sync::Mutex::new(String::new()));
            let out_handle = child.stdout.take().map(|out| {
                let status_clone = Arc::clone(&status_arc);
                let sb = Arc::clone(&stdout_buf);
                std::thread::spawn(move || {
                    use std::io::BufRead;
                    for line in std::io::BufReader::new(out).lines().flatten() {
                        if let Ok(mut b) = sb.lock() {
                            b.push_str(&line);
                            b.push('\n');
                        }
                        if let Ok(mut st) = status_clone.lock() {
                            if st.logs.len() >= 120 {
                                st.logs.remove(0);
                            }
                            st.logs.push(line);
                        }
                    }
                })
            });
            let err_handle = child.stderr.take().map(|err| {
                let status_clone = Arc::clone(&status_arc);
                std::thread::spawn(move || {
                    use std::io::BufRead;
                    for line in std::io::BufReader::new(err).lines().flatten() {
                        if let Ok(mut st) = status_clone.lock() {
                            if st.logs.len() >= 120 {
                                st.logs.remove(0);
                            }
                            st.logs.push(line);
                        }
                    }
                })
            });

            let exit_status = loop {
                if cancel_arc.load(Ordering::Acquire) {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                match child.try_wait() {
                    Ok(Some(es)) => break Some(es),
                    Ok(None) => std::thread::sleep(std::time::Duration::from_millis(120)),
                    Err(_) => break None,
                }
            };
            if let Some(h) = out_handle {
                let _ = h.join();
            }
            if let Some(h) = err_handle {
                let _ = h.join();
            }
            let parsed_summary = stdout_buf
                .lock()
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(s.trim()).ok());
            if let Ok(mut st) = status_arc.lock() {
                st.running = false;
                st.summary = parsed_summary;
                match exit_status {
                    Some(es) => {
                        st.exit_code = es.code();
                        if !es.success() {
                            st.error = Some(format!("quantize-model exited with status {}", es));
                        }
                    }
                    None if cancel_arc.load(Ordering::Acquire) => {
                        st.error = Some("quantization cancelled".to_string());
                    }
                    None => {
                        st.error = Some("quantize-model terminated unexpectedly".to_string());
                    }
                }
            }
        });

        Ok(self.snapshot())
    }

    /// Signal the running quantization subprocess (if any) to terminate.
    ///
    /// Used by: `crate::cli::serve::engine::BitLockServeEngine::cancel_quantize_job`.
    /// Calls: `AtomicBool::store`.
    pub(super) fn cancel(&self) -> Value {
        self.cancel.store(true, Ordering::Release);
        json!({ "cancelling": true })
    }
}
