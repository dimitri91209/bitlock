// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unit tests for checkpoint metadata scanning, KV VRAM math, and canonical benchmarks.
//!
//! Used by: unit test runner (`serve::model_metadata::tests`).
//! Calls: `crate::serve::model_metadata::*`.

use super::benchmark_catalog::parse_iso8601_utc_to_unix_secs;
use super::capabilities::extract_native_effort_levels;
use super::*;
use crate::common::sampling_config::{CheckpointSamplingDefaults, SamplingDecimal};

#[test]
fn kv_vram_integer_calculator_exact() {
    // TinyLlama: 22 layers, 4 kv heads, head_dim 64, BF16 (2 B) => 2 * 22 * 4 * 64 * 2 = 22528 B/tok
    assert_eq!(compute_kv_bytes_per_token(22, 4, 64, NativeKvDtype::Bf16), 22_528);
    // Qwen3-8B: 36 layers, 8 kv heads, head_dim 128, BF16 (2 B) => 2 * 36 * 8 * 128 * 2 = 147456 B/tok
    assert_eq!(compute_kv_bytes_per_token(36, 8, 128, NativeKvDtype::Bf16), 147_456);
    // Pythia-410M: 24 layers, 16 kv heads, head_dim 64, FP16 (2 B) => 2 * 24 * 16 * 64 * 2 = 98304 B/tok
    assert_eq!(compute_kv_bytes_per_token(24, 16, 64, NativeKvDtype::Fp16), 98_304);
    // OLMoE-1B-7B: 16 layers, 16 kv heads, head_dim 128, BF16 (2 B) => 2 * 16 * 16 * 128 * 2 = 131072 B/tok
    assert_eq!(compute_kv_bytes_per_token(16, 16, 128, NativeKvDtype::Bf16), 131_072);
    // FP32 doubles bytes vs BF16/FP16
    assert_eq!(compute_kv_bytes_per_token(16, 16, 128, NativeKvDtype::Fp32), 262_144);
}

#[test]
fn defaults_precedence_and_eos_array() {
    let gen = serde_json::json!({
        "eos_token_id": [151645, 151643],
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
        "do_sample": true
    });
    let mut meta = serde_json::Map::new();
    meta.insert("temperature".to_string(), Value::String("0.2".to_string()));
    meta.insert("min_p".to_string(), Value::String("0.05".to_string()));
    let cfg = serde_json::json!({
        "eos_token_id": 999,
        "bos_token_id": 151643,
        "repetition_penalty": 1.1
    });
    let defs = CheckpointSamplingDefaults::resolve_from_sources(
        Some(&gen),
        &[meta],
        Some(&cfg),
        None,
        40960,
    );
    assert_eq!(defs.temperature, SamplingDecimal::new(6, 1));
    assert_eq!(defs.sources.get("temperature").map(String::as_str), Some("generation_config.json"));
    assert_eq!(defs.min_p, SamplingDecimal::new(5, 2));
    assert_eq!(defs.sources.get("min_p").map(String::as_str), Some("safetensors.__metadata__"));
    assert_eq!(defs.repetition_penalty, SamplingDecimal::new(11, 1));
    assert_eq!(defs.sources.get("repetition_penalty").map(String::as_str), Some("config.json"));
    assert_eq!(defs.eos_token_ids, vec![151645, 151643]);
    assert_eq!(defs.bos_token_id, Some(151643));
    assert!(defs.do_sample);
}

#[test]
fn inspect_approved_local_checkpoints() {
    let tiny = Path::new("../test_models/tinyllama_1_1b_bf16");
    if tiny.is_dir() {
        let m = ModelMetadata::inspect_checkpoint(tiny).expect("inspect tinyllama");
        assert_eq!(m.model_type, "llama");
        assert_eq!(m.native_kv_dtype, NativeKvDtype::Bf16);
        assert_eq!(m.kv_bytes_per_token, 22_528);
        assert_eq!(m.defaults.eos_token_ids, vec![2]);
        assert!(!m.multimodal.vision && !m.multimodal.audio);
        assert!(m.template.has_chat_template);
    }
    let pythia = Path::new("../test_models/pythia_410m_fp16");
    if pythia.is_dir() {
        let m = ModelMetadata::inspect_checkpoint(pythia).expect("inspect pythia");
        assert_eq!(m.model_type, "gpt_neox");
        assert_eq!(m.native_kv_dtype, NativeKvDtype::Fp16);
        assert_eq!(m.kv_bytes_per_token, 98_304);
        assert!(!m.template.has_chat_template);
    }
    let models_root = std::env::var_os("BITLOCK_MODELS_DIR").map(PathBuf::from);
    if let Some(qwen) = models_root.as_ref().map(|r| r.join("Qwen--Qwen3-8B")).filter(|p| p.is_dir()) {
        let m = ModelMetadata::inspect_checkpoint(&qwen).expect("inspect qwen3-8b");
        assert_eq!(m.model_type, "qwen3");
        assert_eq!(m.kv_bytes_per_token, 147_456);
        assert_eq!(m.defaults.eos_token_ids, vec![151645, 151643]);
        assert_eq!(m.defaults.temperature, SamplingDecimal::new(6, 1));
        assert_eq!(m.defaults.top_k, 20);
        assert_eq!(m.defaults.top_p, SamplingDecimal::new(95, 2));
        // Qwen3-8B has reserved <|image_pad|> tokens but NO vision encoder!
        assert!(!m.multimodal.vision && !m.multimodal.audio);
        assert!(m.template.supports_thinking);
        assert!(m.template.supports_tools);
        assert_eq!(m.template.tool_format_hint.as_deref(), Some("qwen3_xml"));
    }
    if let Some(olmoe) = models_root
        .as_ref()
        .map(|r| r.join("allenai--OLMoE-1B-7B-0924-Instruct"))
        .filter(|p| p.is_dir())
    {
        let m = ModelMetadata::inspect_checkpoint(&olmoe).expect("inspect olmoe");
        assert_eq!(m.model_type, "olmoe");
        assert_eq!(m.kv_bytes_per_token, 131_072);
        assert_eq!(m.defaults.eos_token_ids, vec![50279]);
        assert!(m.template.has_chat_template);
        assert!(!m.multimodal.vision && !m.multimodal.audio);
    }
}

#[test]
fn extract_native_effort_levels_reads_config_and_jinja() {
    let mut st_meta = serde_json::Map::new();
    st_meta.insert(
        "reasoning_effort_levels".to_string(),
        Value::String("[\"off\", \"low\", \"medium\", \"high\", \"xhigh\"]".to_string()),
    );
    assert_eq!(
        extract_native_effort_levels("", &[st_meta], None, None),
        vec!["off", "low", "medium", "high", "xhigh"]
    );

    let mut st_csv = serde_json::Map::new();
    st_csv.insert(
        "effort_levels".to_string(),
        Value::String("low, medium, high".to_string()),
    );
    assert_eq!(
        extract_native_effort_levels("", &[st_csv], None, None),
        vec!["low", "medium", "high"]
    );

    let cfg = serde_json::json!({
        "reasoning_effort_levels": ["minimal", "low", "medium", "high", "xhigh"]
    });
    assert_eq!(
        extract_native_effort_levels("", &[], None, Some(&cfg)),
        vec!["minimal", "low", "medium", "high", "xhigh"]
    );

    let tpl_in = "{% if reasoning_effort in ['low', 'medium', 'high'] %}x{% endif %}";
    assert_eq!(
        extract_native_effort_levels(tpl_in, &[], None, None),
        vec!["low", "medium", "high"]
    );

    let tpl_not_in = "{% if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}err{% endif %}";
    assert_eq!(
        extract_native_effort_levels(tpl_not_in, &[], None, None),
        vec!["xhigh", "medium", "low"]
    );

    let tpl_eq = "{% if reasoning_effort == \"fast\" %}a{% elif reasoning_effort == 'deep' %}b{% endif %}";
    assert_eq!(
        extract_native_effort_levels(tpl_eq, &[], None, None),
        vec!["fast", "deep"]
    );

    assert!(extract_native_effort_levels("{% if enable_thinking %}t{% endif %}", &[], None, None).is_empty());
}

#[test]
fn parse_canonical_benchmark_json_enforces_rule1_and_staleness() {
    let now = parse_iso8601_utc_to_unix_secs("2026-12-23T12:00:00Z").expect("valid iso8601");
    let raw = r#"{
        "schema_version": 1,
        "timestamp": "2026-12-23T08:00:00Z",
        "rocm_path_used": "rocm_sdk_devel",
        "bench_tokens": 256,
        "verify_tokens_min": 192,
        "results": [
            {
                "source_dtype": "bf16",
                "format_id": 1,
                "codec_name": "bf16_old",
                "model": "tinyllama_1_1b_bf16",
                "tok_per_sec": { "bitlock": 999.99, "vk_native": 70.0, "hf_eager": 100.0, "hf_graph": 110.0 },
                "orig_bytes": 1000,
                "quant_bytes": 800,
                "flips": 1,
                "ties": 0,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "bf16",
                "format_id": 2,
                "codec_name": "bf16_no_shrink",
                "model": "tinyllama_1_1b_bf16",
                "tok_per_sec": { "bitlock": 500.0, "vk_native": 70.0, "hf_eager": null, "hf_graph": null },
                "orig_bytes": 1000,
                "quant_bytes": 1000,
                "flips": 0,
                "ties": 0,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "bf16",
                "format_id": 3,
                "codec_name": "bf16_slower_than_vk_native",
                "model": "tinyllama_1_1b_bf16",
                "tok_per_sec": { "bitlock": 65.00, "vk_native": 70.00, "hf_eager": null, "hf_graph": null },
                "orig_bytes": 1000,
                "quant_bytes": 800,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 192,
                "bench_tokens": 256,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "fp16",
                "format_id": 5,
                "codec_name": "fp16_short_horizon",
                "model": "pythia_410m_fp16",
                "tok_per_sec": { "bitlock": 300.00, "vk_native": 90.00, "hf_eager": null, "hf_graph": null },
                "orig_bytes": 1000,
                "quant_bytes": 800,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 32,
                "bench_tokens": 32,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "bf16",
                "format_id": 10,
                "codec_name": "bf16_subtractive_seven_octave",
                "model": "tinyllama_1_1b_bf16",
                "tok_per_sec": { "bitlock": 142.63, "vk_native": 70.10, "hf_eager": 126.17, "hf_graph": 128.27 },
                "orig_bytes": 10000,
                "quant_bytes": 7250,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 256,
                "bench_tokens": 256,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "fp16",
                "format_id": 11,
                "codec_name": "fp16_subtractive_four_octave",
                "model": "pythia_410m_fp16",
                "tok_per_sec": { "bitlock": 258.95, "vk_native": 91.68, "hf_eager": 150.81, "hf_graph": 248.81 },
                "orig_bytes": 911373632,
                "quant_bytes": 879972352,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 192,
                "bench_tokens": 256,
                "verified": true,
                "recommended": false
            },
            {
                "source_dtype": "fp32",
                "format_id": 12,
                "codec_name": "fp32_seven_octave_split_draft",
                "model": "tinyllama_1_1b_fp32",
                "tok_per_sec": { "bitlock": 64.40, "vk_native": 34.24, "hf_eager": 38.22, "hf_graph": 39.16 },
                "orig_bytes": 10000,
                "quant_bytes": 8857,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 192,
                "bench_tokens": 256,
                "verified": true,
                "recommended": true,
                "timestamp": "2026-10-01T00:00:00Z"
            }
        ]
    }"#;
    let report = parse_canonical_benchmark_json(raw, now, Some("benchmarks/canonical_benchmark_results.json"));
    // fp32 entry is >30d old so aggregate status reports "stale"
    assert_eq!(report.status, "stale");
    let bf16 = report.recommendations.get("bf16").expect("bf16 rec");
    assert_eq!(bf16.format_id, 10);
    assert!(bf16.recommended && !bf16.stale);
    assert_eq!(bf16.shrink_bps, 2750);
    assert_eq!(bf16.bitlock_tok_per_sec_x100, Some(14263));
    assert!(bf16.reason.contains("1.11x vs HF Graph"));
    assert!(!bf16.reason.contains("VK Native"));
    assert!(bf16.reason.contains("-27.50% smaller"));

    // fp16 had recommended:false in JSON, still selected as sole verified winner
    let fp16 = report.recommendations.get("fp16").expect("fp16 rec");
    assert_eq!(fp16.format_id, 11);
    assert!(fp16.recommended && !fp16.stale);
    assert_eq!(fp16.bitlock_tok_per_sec_x100, Some(25895));
    assert!(fp16.reason.contains("1.04x vs HF Graph"));
    assert!(!fp16.reason.contains("VK Native"));

    // fp32 is stale -> recommended must be false!
    let fp32 = report.recommendations.get("fp32").expect("fp32 rec");
    assert_eq!(fp32.format_id, 12);
    assert!(fp32.stale && !fp32.recommended);
    assert_eq!(fp32.status, "stale");

    // Missing or malformed JSON never invents hardcoded claims.
    let bad = parse_canonical_benchmark_json("{not json", now, None);
    assert_eq!(bad.status, "invalid");
    assert!(bad.recommendations.is_empty());

    let empty = parse_canonical_benchmark_json(r#"{"results":[]}"#, now, None);
    assert_eq!(empty.status, "unbenchmarked");
    assert!(empty.recommendations.is_empty());

    // Regression test: compressed-tensors `format: "float-quantized"` with 4-bit float weights MUST map to nvfp4, not fp8.
    let nvfp4_cfg: serde_json::Value = serde_json::json!({
        "quantization_config": {
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "weights": { "type": "float", "num_bits": 4 }
                }
            }
        }
    });
    assert_eq!(
        detect_source_weight_dtype(None, nvfp4_cfg.as_object(), None, NativeKvDtype::Bf16),
        "nvfp4"
    );

    let hf_direct = serde_json::json!({
        "producer": { "name": "modelopt" },
        "quantization": { "quant_algo": "NVFP4" }
    });
    assert_eq!(
        detect_source_weight_dtype(Some(&hf_direct), None, Some("BF16"), NativeKvDtype::Bf16),
        "nvfp4"
    );

    let hf_mixed = serde_json::json!({
        "producer": { "name": "modelopt" },
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "layers.0.experts": { "quant_algo": "NVFP4" },
                "layers.1.experts": { "quant_algo": "NVFP4" },
                "mtp.0.experts": { "quant_algo": "FP8_BLOCK_SCALES" }
            }
        }
    });
    assert_eq!(
        detect_source_weight_dtype(Some(&hf_mixed), None, Some("BF16"), NativeKvDtype::Bf16),
        "nvfp4"
    );
    assert_eq!(
        detect_source_weight_dtypes(Some(&hf_mixed), None, Some("BF16"), NativeKvDtype::Bf16),
        vec!["nvfp4".to_string(), "fp8".to_string()]
    );
}

#[test]
fn parse_canonical_benchmark_json_gates_hf_speed_and_na_formats() {
    let now = parse_iso8601_utc_to_unix_secs("2026-12-29T12:00:00Z").expect("valid iso8601");
    let raw = r#"{
        "schema_version": 1,
        "timestamp": "2026-12-29T08:00:00Z",
        "bench_tokens": 256,
        "verify_tokens_min": 192,
        "results": [
            {
                "source_dtype": "fp16",
                "format_id": 11,
                "codec_name": "fp16_slower_than_hf_graph",
                "model": "pythia_410m_fp16",
                "tok_per_sec": { "bitlock": 192.70, "vk_native": 91.68, "hf_eager": 150.81, "hf_graph": 247.98 },
                "detail": { "beats_hf_eager": true, "beats_hf_graph": false },
                "orig_bytes": 911373632,
                "quant_bytes": 879972352,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 192,
                "bench_tokens": 256,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "fp8",
                "format_id": 14,
                "codec_name": "fp8_detail_flag_false",
                "model": "tinyllama_1_1b_fp8",
                "tok_per_sec": { "bitlock": 140.00, "vk_native": 80.00, "hf_eager": null, "hf_graph": null },
                "detail": { "beats_hf_eager": false, "beats_hf_graph": null },
                "orig_bytes": 10000,
                "quant_bytes": 8692,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 192,
                "bench_tokens": 256,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "bf16",
                "format_id": 10,
                "codec_name": "bf16_hf_eager_only",
                "model": "olmoe_1b_7b",
                "tok_per_sec": { "bitlock": 120.68, "vk_native": 60.00, "hf_eager": 63.79, "hf_graph": null },
                "detail": { "beats_hf_eager": true, "beats_hf_graph": null },
                "orig_bytes": 10000,
                "quant_bytes": 7188,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 192,
                "bench_tokens": 256,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "nvfp4",
                "format_id": 9,
                "codec_name": "nvfp4_dual_plane_sparse",
                "model": "tinyllama_1_1b_nvfp4",
                "tok_per_sec": { "bitlock": 210.78, "vk_native": 90.00, "hf_eager": null, "hf_graph": null },
                "detail": { "beats_hf_eager": null, "beats_hf_graph": null },
                "orig_bytes": 10000,
                "quant_bytes": 9009,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 192,
                "bench_tokens": 256,
                "verified": true,
                "recommended": true
            },
            {
                "source_dtype": "gptq_int4",
                "format_id": 13,
                "codec_name": "gptq_int4_exact",
                "model": "tinyllama_1_1b_gptq_int4",
                "tok_per_sec": { "bitlock": 138.70, "vk_native": 85.00, "hf_eager": null, "hf_graph": null },
                "detail": { "beats_hf_eager": null, "beats_hf_graph": null },
                "orig_bytes": 10000,
                "quant_bytes": 8825,
                "flips": 0,
                "ties": 0,
                "verify_tokens": 192,
                "bench_tokens": 256,
                "verified": true,
                "recommended": true
            }
        ]
    }"#;
    let report = parse_canonical_benchmark_json(
        raw,
        now,
        Some("benchmarks/canonical_benchmark_results.json"),
    );
    assert_eq!(report.status, "verified");

    // Stale pythia (192.70 < hf_graph 247.98) and detail.beats_hf_eager=false MUST be rejected.
    assert!(report.recommendations.get("fp16").is_none());
    assert!(report.recommendations.get("fp8").is_none());

    // HF Eager-only model (hf_graph = null) passes and formats vs HF Eager.
    let bf16 = report.recommendations.get("bf16").expect("bf16 rec");
    assert!(bf16.recommended && !bf16.stale);
    assert!(bf16.reason.contains("120.68 tok/s (1.89x vs HF Eager)"));
    assert!(!bf16.reason.contains("VK Native"));

    // HF N/A formats (nvfp4 & gptq_int4) pass and format bare tok/s without VK Native ratio.
    let nvfp4 = report.recommendations.get("nvfp4").expect("nvfp4 rec");
    assert_eq!(nvfp4.format_id, 9);
    assert!(nvfp4.recommended && !nvfp4.stale);
    assert!(nvfp4.reason.contains("210.78 tok/s, -9.91% smaller"));
    assert!(!nvfp4.reason.contains("VK Native"));
    assert!(!nvfp4.reason.contains("x vs"));

    let gptq = report.recommendations.get("gptq_int4").expect("gptq_int4 rec");
    assert_eq!(gptq.format_id, 13);
    assert!(gptq.recommended && !gptq.stale);
    assert!(gptq.reason.contains("138.70 tok/s, -11.75% smaller"));
    assert!(!gptq.reason.contains("VK Native"));
    assert!(!gptq.reason.contains("x vs"));
}

#[test]
fn detect_source_weight_dtype_reads_quant_configs() {
    let cases = [
        ("tinyllama_1_1b_bf16", "bf16"),
        ("pythia_410m_fp16", "fp16"),
        ("tinyllama_1_1b_fp32", "fp32"),
        ("tinyllama_1_1b_fp8", "fp8"),
        ("tinyllama_1_1b_w8a8_i8", "int8"),
        ("tinyllama_1_1b_gptq_int4", "gptq_int4"),
        ("tinyllama_1_1b_nvfp4", "nvfp4"),
    ];
    for (dir_name, expected) in cases {
        let p = Path::new("../test_models").join(dir_name);
        if p.is_dir() {
            let m = ModelMetadata::inspect_checkpoint(&p).expect("inspect test model");
            assert_eq!(m.source_dtype, expected, "mismatch for {}", dir_name);
        }
    }
}

#[test]
fn media_preprocessor_parses_qwen3_vl_and_fallbacks() {
    let mm_vis = MultimodalCapabilities {
        text: true,
        vision: true,
        audio: false,
        display_only_multimodal: true,
        detected_markers: vec!["vision_config".to_string()],
    };
    let preproc = serde_json::json!({
        "size": { "longest_edge": 16777216, "shortest_edge": 65536 },
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor"
    });
    let video_preproc = serde_json::json!({
        "size": { "longest_edge": 25165824, "shortest_edge": 4096 },
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    });
    let proc_cfg = serde_json::json!({
        "image_processor": { "rescale_factor": 0.003921569, "do_rescale": true, "do_normalize": true },
        "video_processor": { "min_frames": 4, "max_frames": 768, "fps": 2 }
    });
    let spec = MediaPreprocessorSpec::from_json_values(
        Some(&preproc),
        Some(&video_preproc),
        Some(&proc_cfg),
        None,
        &mm_vis,
    );
    let v = spec.vision.expect("vision spec");
    assert_eq!(v.patch_size, 16);
    assert_eq!(v.temporal_patch_size, 2);
    assert_eq!(v.merge_size, 2);
    assert_eq!(v.image_mean, [0.5, 0.5, 0.5]);
    assert_eq!(v.image_std, [0.5, 0.5, 0.5]);
    assert_eq!(v.shortest_edge, Some(65_536));
    assert_eq!(v.longest_edge, Some(16_777_216));
    assert_eq!(v.video_shortest_edge, Some(4_096));
    assert_eq!(v.video_longest_edge, Some(25_165_824));
    assert_eq!(v.video_min_frames, Some(4));
    assert_eq!(v.video_max_frames, Some(768));
    assert_eq!(v.processor_class.as_deref(), Some("Qwen3VLProcessor"));
    assert_eq!(v.source, "preprocessor_config.json");
    assert!(spec.audio.is_none());

    // Fallback to config.json when preprocessor files are absent.
    let cfg_fallback = serde_json::json!({
        "vision_patch_size": 14,
        "video_temporal_patch_size": 2,
        "vision_image_size": 56,
        "num_mel_bins": 80,
        "audio_input_frames": 70
    });
    let mm_both = MultimodalCapabilities {
        text: true,
        vision: true,
        audio: true,
        display_only_multimodal: true,
        detected_markers: vec![],
    };
    let fb = MediaPreprocessorSpec::from_json_values(
        None,
        None,
        None,
        cfg_fallback.as_object(),
        &mm_both,
    );
    let fv = fb.vision.expect("fallback vision");
    assert_eq!(fv.patch_size, 14);
    assert_eq!(fv.fixed_height, Some(56));
    assert_eq!(fv.fixed_width, Some(56));
    assert_eq!(fv.source, "config.json");
    let fa = fb.audio.expect("fallback audio");
    assert_eq!(fa.n_mels, 80);
    assert_eq!(fa.audio_input_frames, Some(70));
    assert_eq!(fa.source, "config.json");

    // Text-only checkpoint without preprocessor files emits empty spec.
    let mm_text = MultimodalCapabilities {
        text: true,
        vision: false,
        audio: false,
        display_only_multimodal: false,
        detected_markers: vec![],
    };
    let empty = MediaPreprocessorSpec::from_json_values(None, None, None, None, &mm_text);
    assert!(empty.vision.is_none() && empty.audio.is_none());
}
