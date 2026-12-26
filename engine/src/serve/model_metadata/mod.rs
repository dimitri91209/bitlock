// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal HuggingFace `.safetensors` checkpoint metadata scanner and KV VRAM calculator.
//!
//! Reads only small JSON configuration files (`config.json`, `generation_config.json`,
//! `tokenizer_config.json`, optional `chat_template.jinja`) and `.safetensors` header
//! `__metadata__` via `crate::common::safetensors_header::read_safetensors_header_from_file`
//! (zero tensor payload reads). Computes native KV cache byte requirements strictly in
//! exact `u64` integer arithmetic (`Core Rule 14`).
//!
//! Used by: `crate::serve::{http, openai_api, tokenizer}` and `crate::cli::serve`.
//! Calls: `crate::common::safetensors_header::read_safetensors_header_from_file`,
//! `crate::next_gen_codec::binary_format::FormatId`, and `serde_json`.

use crate::common::safetensors_header::read_safetensors_header_from_file;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};


mod benchmark_catalog;
mod capabilities;

#[cfg(test)]
mod tests;

pub use benchmark_catalog::{
    format_x100, json_number_x100, load_canonical_benchmark_recommendations,
    parse_canonical_benchmark_json, resolve_canonical_benchmark_path, BenchmarkRecommendation,
    CanonicalBenchmarkReport, CANONICAL_BENCHMARK_MAX_AGE_SECS, CANONICAL_BENCHMARK_REL_PATH,
    CANONICAL_SOURCE_DTYPES,
};
pub use capabilities::format_id_label;

use capabilities::{
    detect_multimodal_capabilities, detect_quant_format, detect_template_capabilities,
    resolve_generation_defaults, sanitize_model_id,
};

/// Default fallback `max_new_tokens` when neither checkpoint metadata nor caller specifies one.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 2048;

/// Active native (unquantized) KV-cache element dtype supported by the runtime.
///
/// Quantized KV dtypes (`FP8`/`INT8`/`INT4`) remain out of scope until Roadmap #3 lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NativeKvDtype {
    Bf16,
    Fp16,
    Fp32,
}

impl NativeKvDtype {
    /// Exact element width in bytes (`2` for `BF16`/`FP16`, `4` for `FP32`).
    #[inline]
    pub const fn bytes_per_elem(self) -> u64 {
        match self {
            Self::Bf16 | Self::Fp16 => 2,
            Self::Fp32 => 4,
        }
    }

    /// Lowercase canonical identifier used in JSON APIs and CLI flags (`"bf16"`, `"fp16"`, `"fp32"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
        }
    }

    /// Uppercase display label used in the embedded UI and status logs.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Fp16 => "FP16",
            Self::Fp32 => "FP32",
        }
    }

    /// Parse HuggingFace `torch_dtype` / `.safetensors` dtype strings into `NativeKvDtype`.
    pub fn from_str_lossy(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "bf16" | "bfloat16" | "torch.bfloat16" => Some(Self::Bf16),
            "fp16" | "f16" | "float16" | "half" | "torch.float16" => Some(Self::Fp16),
            "fp32" | "f32" | "float32" | "float" | "torch.float32" => Some(Self::Fp32),
            _ => None,
        }
    }
}

/// Auto-filled sampling and token-ID defaults resolved in precedence order:
/// `generation_config.json` -> `.safetensors` `__metadata__` -> `config.json` -> safe defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationDefaults {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub min_p: f64,
    pub repetition_penalty: f64,
    pub max_new_tokens: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub do_sample: bool,
    /// Provenance map recording which file supplied each resolved field.
    pub sources: BTreeMap<String, String>,
}

/// Display-only multimodal capability flags detected from `config.json` architecture markers.
///
/// NOTE: Deliberately inspects `config.json` (not reserved tokens in `tokenizer_config.json`),
/// because text-only checkpoints such as `Qwen3-8B` include reserved `<|image_pad|>` tokens
/// without any vision encoder or projector.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalCapabilities {
    pub text: bool,
    pub vision: bool,
    pub audio: bool,
    pub display_only_multimodal: bool,
    pub detected_markers: Vec<String>,
}

/// Chat-template, reasoning (`<think>` / `reasoning_effort`), and tool-call capability flags.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemplateCapabilities {
    pub has_chat_template: bool,
    pub chat_template_source: Option<String>,
    pub supports_thinking: bool,
    /// `"none"`, `"boolean"` (`enable_thinking`), or `"effort"` (`reasoning_effort` levels from model data).
    pub thinking_mode: String,
    /// Native effort level labels extracted directly from the checkpoint's template/metadata (empty if boolean/none).
    pub effort_levels: Vec<String>,
    pub supports_tools: bool,
    pub tool_format_hint: Option<String>,
}

/// Detected checkpoint quantization format summary from `.safetensors` headers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantFormatInfo {
    /// One of `"bitlock_nextgen"`, `"bitlock_legacy"`, `"native"`, or `"mixed"`.
    pub kind: String,
    pub summary: String,
    pub format_ids: Vec<u32>,
    pub format_names: Vec<String>,
    pub is_quantized: bool,
    pub orig_bytes_estimate: Option<u64>,
}


/// Complete lightweight metadata record for a discovered model checkpoint directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub id: String,
    pub display_name: String,
    pub path: PathBuf,
    pub architectures: Vec<String>,
    pub model_type: String,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub hidden_size: u64,
    pub vocab_size: u64,
    pub max_position_embeddings: u64,
    pub tie_word_embeddings: bool,
    pub native_kv_dtype: NativeKvDtype,
    /// Canonical lowercase weight source dtype (`"bf16"`, `"fp16"`, `"fp32"`, `"fp8"`, `"int8"`, `"gptq_int4"`, `"nvfp4"`).
    pub source_dtype: String,
    pub supported_kv_dtypes: Vec<String>,
    pub kv_bytes_per_token: u64,
    pub disk_bytes: u64,
    pub shard_count: usize,
    pub quant: QuantFormatInfo,
    pub defaults: GenerationDefaults,
    pub multimodal: MultimodalCapabilities,
    pub template: TemplateCapabilities,
    pub has_tokenizer_json: bool,
}

/// Compute exact native KV-cache bytes per token in pure `u64` integer arithmetic:
/// `2 * num_layers * num_kv_heads * head_dim * kv_dtype.bytes_per_elem()`.
#[inline]
pub fn compute_kv_bytes_per_token(
    num_layers: u64,
    num_kv_heads: u64,
    head_dim: u64,
    kv_dtype: NativeKvDtype,
) -> u64 {
    2u64.saturating_mul(num_layers)
        .saturating_mul(num_kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(kv_dtype.bytes_per_elem())
}

impl ModelMetadata {
    /// Exact native KV-cache VRAM bytes required for `seq_len` tokens at this model's native dtype.
    #[inline]
    pub fn kv_vram_bytes_for_seq_len(&self, seq_len: u64) -> u64 {
        self.kv_bytes_per_token.saturating_mul(seq_len)
    }

    /// Exact KV-cache VRAM bytes required for `seq_len` tokens at an explicit `NativeKvDtype`.
    #[inline]
    pub fn kv_vram_bytes_for_dtype(&self, seq_len: u64, dtype: NativeKvDtype) -> u64 {
        compute_kv_bytes_per_token(
            self.num_hidden_layers,
            self.num_key_value_heads,
            self.head_dim,
            dtype,
        )
        .saturating_mul(seq_len)
    }

    /// Inspect a single checkpoint directory without reading any `.safetensors` tensor payloads.
    pub fn inspect_checkpoint(dir: &Path) -> Result<Self, String> {
        let abs_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        if !abs_dir.is_dir() {
            return Err(format!("checkpoint path '{}' is not a directory", dir.display()));
        }

        let shard_paths = collect_safetensors_shards(&abs_dir)?;
        if shard_paths.is_empty() {
            return Err(format!("no .safetensors shards found in '{}'", dir.display()));
        }

        let config_val = read_json_optional(&abs_dir.join("config.json"));
        let gen_config_val = read_json_optional(&abs_dir.join("generation_config.json"));
        let tok_config_val = read_json_optional(&abs_dir.join("tokenizer_config.json"));
        let has_tokenizer_json = abs_dir.join("tokenizer.json").is_file();
        let has_chat_template_file = abs_dir.join("chat_template.jinja").is_file();

        // Read shard file sizes and header metadata only (zero payload reads).
        let mut disk_bytes: u64 = 0;
        let mut header_meta_list: Vec<serde_json::Map<String, Value>> = Vec::new();
        let mut first_weight_dtype: Option<NativeKvDtype> = None;
        let mut first_weight_dtype_raw: Option<String> = None;
        let mut has_bitlock_tensors = false;

        for (idx, shard) in shard_paths.iter().enumerate() {
            if let Ok(meta) = fs::metadata(shard) {
                disk_bytes = disk_bytes.saturating_add(meta.len());
            }
            if let Ok((_hdr_len, _raw, tensors, meta_opt)) = read_safetensors_header_from_file(shard) {
                if !has_bitlock_tensors
                    && tensors
                        .iter()
                        .any(|t| t.name.ends_with(".bitlock_desc") || t.name.ends_with(".bitlock_planes"))
                {
                    has_bitlock_tensors = true;
                }
                if first_weight_dtype_raw.is_none() {
                    if let Some(t) = tensors.iter().find(|t| {
                        !t.name.ends_with(".bitlock_desc")
                            && !t.name.ends_with(".bitlock_planes")
                            && !t.name.ends_with("_scale")
                    }) {
                        first_weight_dtype_raw = Some(t.dtype.clone());
                        first_weight_dtype = NativeKvDtype::from_str_lossy(&t.dtype);
                    }
                }
                if let Some(Value::Object(map)) = meta_opt {
                    // Always keep shard 0 metadata; on later shards keep only if it carries quant descriptors.
                    if idx == 0
                        || map.contains_key("tensor_descriptors_json")
                        || map.contains_key("bitlock_tensor_specs")
                    {
                        header_meta_list.push(map);
                    }
                }
            }
        }

        // For multimodal configs (e.g. LLaVA / Qwen2-VL / Gemma3), backbone geometry may live under `text_config`.
        let root_cfg = config_val.as_ref().and_then(|v| v.as_object());
        let text_cfg = root_cfg
            .and_then(|m| m.get("text_config"))
            .and_then(|v| v.as_object());

        let architectures: Vec<String> = root_cfg
            .and_then(|m| m.get("architectures"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        let model_type = get_str_cfg(root_cfg, text_cfg, "model_type")
            .unwrap_or_else(|| "unknown".to_string());

        let num_hidden_layers = get_u64_cfg(root_cfg, text_cfg, &["num_hidden_layers", "n_layer", "num_layers"])
            .unwrap_or(0);
        let num_attention_heads = get_u64_cfg(root_cfg, text_cfg, &["num_attention_heads", "n_head", "num_heads"])
            .unwrap_or(0);
        let num_key_value_heads = get_u64_cfg(
            root_cfg,
            text_cfg,
            &["num_key_value_heads", "n_kv_head", "num_kv_heads"],
        )
        .unwrap_or(num_attention_heads);
        let hidden_size = get_u64_cfg(root_cfg, text_cfg, &["hidden_size", "n_embd", "d_model"])
            .unwrap_or(0);
        let head_dim = get_u64_cfg(root_cfg, text_cfg, &["head_dim", "kv_channels"])
            .filter(|&d| d > 0)
            .unwrap_or_else(|| {
                if num_attention_heads > 0 {
                    hidden_size / num_attention_heads
                } else {
                    0
                }
            });
        let vocab_size = get_u64_cfg(root_cfg, text_cfg, &["vocab_size"]).unwrap_or(0);
        let max_position_embeddings = get_u64_cfg(
            root_cfg,
            text_cfg,
            &["max_position_embeddings", "n_positions", "max_seq_len"],
        )
        .unwrap_or(2048);
        let tie_word_embeddings = root_cfg
            .and_then(|m| m.get("tie_word_embeddings"))
            .or_else(|| text_cfg.and_then(|m| m.get("tie_word_embeddings")))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let dtype_from_cfg = get_str_cfg(root_cfg, text_cfg, "torch_dtype")
            .or_else(|| get_str_cfg(root_cfg, text_cfg, "dtype"))
            .and_then(|s| NativeKvDtype::from_str_lossy(&s));
        let native_kv_dtype = dtype_from_cfg
            .or(first_weight_dtype)
            .unwrap_or(NativeKvDtype::Bf16);
        let source_dtype = detect_source_weight_dtype(
            root_cfg,
            first_weight_dtype_raw.as_deref(),
            native_kv_dtype,
        );
        let supported_kv_dtypes = vec![native_kv_dtype.as_str().to_string()];
        let kv_bytes_per_token = compute_kv_bytes_per_token(
            num_hidden_layers,
            num_key_value_heads,
            head_dim,
            native_kv_dtype,
        );

        let quant = detect_quant_format(&header_meta_list, has_bitlock_tensors, native_kv_dtype);
        let multimodal = detect_multimodal_capabilities(root_cfg, &architectures, &model_type);
        let template = detect_template_capabilities(
            &abs_dir,
            has_chat_template_file,
            &header_meta_list,
            tok_config_val.as_ref(),
            config_val.as_ref(),
            &model_type,
        );
        let defaults = resolve_generation_defaults(
            gen_config_val.as_ref(),
            &header_meta_list,
            config_val.as_ref(),
            max_position_embeddings,
        );

        let raw_name = abs_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model")
            .to_string();
        let display_name = raw_name.replace("--", "/");
        let id = sanitize_model_id(&raw_name);

        Ok(Self {
            id,
            display_name,
            path: abs_dir,
            architectures,
            model_type,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            hidden_size,
            vocab_size,
            max_position_embeddings,
            tie_word_embeddings,
            native_kv_dtype,
            source_dtype,
            supported_kv_dtypes,
            kv_bytes_per_token,
            disk_bytes,
            shard_count: shard_paths.len(),
            quant,
            defaults,
            multimodal,
            template,
            has_tokenizer_json,
        })
    }

    /// Scan zero or more model directories (checking each dir itself and its immediate child dirs)
    /// plus an optional explicit `--model <dir>`. Deduplicates by canonical path and disambiguates
    /// duplicate `id` slugs deterministically.
    pub fn scan_models(models_dirs: &[PathBuf], explicit_model: Option<&Path>) -> Vec<Self> {
        let mut seen_paths: BTreeSet<PathBuf> = BTreeSet::new();
        let mut candidates: Vec<PathBuf> = Vec::new();

        let mut push_candidate = |p: PathBuf| {
            let canon = crate::serve::fs_browser::strip_windows_verbatim_prefix(
                &fs::canonicalize(&p).unwrap_or(p),
            );
            if seen_paths.insert(canon.clone()) {
                candidates.push(canon);
            }
        };

        if let Some(m) = explicit_model {
            push_candidate(m.to_path_buf());
        }
        for dir in models_dirs {
            if !dir.is_dir() {
                continue;
            }
            if dir_has_safetensors(dir) {
                push_candidate(dir.clone());
                continue;
            }
            if let Ok(rd) = fs::read_dir(dir) {
                let mut children: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok().map(|ent| ent.path()))
                    .filter(|p| p.is_dir() && dir_has_safetensors(p))
                    .collect();
                children.sort();
                for child in children {
                    push_candidate(child);
                }
            }
        }

        let mut results = Vec::new();
        let mut id_counts: BTreeMap<String, usize> = BTreeMap::new();
        for cand in candidates {
            if let Ok(mut meta) = Self::inspect_checkpoint(&cand) {
                let count = id_counts.entry(meta.id.clone()).or_insert(0);
                *count += 1;
                if *count > 1 {
                    meta.id = format!("{}-{}", meta.id, count);
                }
                results.push(meta);
            }
        }
        results
    }
}

fn dir_has_safetensors(dir: &Path) -> bool {
    fs::read_dir(dir)
        .ok()
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .any(|ent| ent.path().extension().and_then(|x| x.to_str()) == Some("safetensors"))
        })
        .unwrap_or(false)
}

fn collect_safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut shards = Vec::new();
    let rd = fs::read_dir(dir)
        .map_err(|e| format!("failed reading directory '{}': {}", dir.display(), e))?;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|x| x.to_str()) == Some("safetensors") {
            shards.push(p);
        }
    }
    shards.sort();
    Ok(shards)
}

fn read_json_optional(path: &Path) -> Option<Value> {
    let data = fs::read_to_string(path).ok()?;
    serde_json::from_str(&data).ok()
}

fn get_str_cfg(
    root: Option<&serde_json::Map<String, Value>>,
    text: Option<&serde_json::Map<String, Value>>,
    key: &str,
) -> Option<String> {
    text.and_then(|m| m.get(key))
        .or_else(|| root.and_then(|m| m.get(key)))
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

fn get_u64_cfg(
    root: Option<&serde_json::Map<String, Value>>,
    text: Option<&serde_json::Map<String, Value>>,
    keys: &[&str],
) -> Option<u64> {
    for &key in keys {
        if let Some(n) = text
            .and_then(|m| m.get(key))
            .or_else(|| root.and_then(|m| m.get(key)))
            .and_then(|v| v.as_u64())
        {
            return Some(n);
        }
    }
    None
}

fn detect_source_weight_dtype(
    root_cfg: Option<&serde_json::Map<String, Value>>,
    first_weight_dtype_raw: Option<&str>,
    native_kv_dtype: NativeKvDtype,
) -> String {
    if let Some(cfg) = root_cfg {
        for qkey in ["quantization_config", "compression_config"] {
            if let Some(qobj) = cfg.get(qkey).and_then(Value::as_object) {
                let qmethod = qobj
                    .get("quant_method")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if qmethod.contains("gptq") {
                    return "gptq_int4".to_string();
                }
                if qmethod.contains("nvfp4") {
                    return "nvfp4".to_string();
                }
                if qmethod == "fp8" {
                    return "fp8".to_string();
                }
                if let Some(groups) = qobj.get("config_groups").and_then(Value::as_object) {
                    for grp in groups.values() {
                        if let Some(w) = grp.get("weights").and_then(Value::as_object) {
                            let wtype = w
                                .get("type")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_ascii_lowercase();
                            let nbits = w.get("num_bits").and_then(Value::as_u64).unwrap_or(0);
                            if wtype == "float" && nbits == 4 {
                                return "nvfp4".to_string();
                            }
                            if wtype == "float" && nbits == 8 {
                                return "fp8".to_string();
                            }
                            if wtype == "int" && nbits == 8 {
                                return "int8".to_string();
                            }
                        }
                    }
                }
                let qformat = qobj
                    .get("format")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if qformat.contains("nvfp4") {
                    return "nvfp4".to_string();
                }
                if qformat.contains("fp8") || qformat.contains("float-quantized") {
                    return "fp8".to_string();
                }
                if qformat.contains("int8") || qformat.contains("int-quantized") {
                    return "int8".to_string();
                }
            }
        }
    }

    if let Some(raw) = first_weight_dtype_raw {
        let up = raw.trim().to_ascii_uppercase();
        if up.starts_with("F8_") || up.contains("FP8") {
            return "fp8".to_string();
        }
        if up == "I8" || up == "U8" || up == "INT8" {
            return "int8".to_string();
        }
    }

    native_kv_dtype.as_str().to_string()
}

