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
//! Used by: `crate::serve::{http, openai_api, tokenizer}` and `crate::cli::commands_serve`.
//! Calls: `crate::common::safetensors_header::read_safetensors_header_from_file`,
//! `crate::next_gen_codec::binary_format::FormatId`, and `serde_json`.

use crate::common::safetensors_header::read_safetensors_header_from_file;
use crate::next_gen_codec::binary_format::FormatId;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Default fallback `max_new_tokens` when neither checkpoint metadata nor caller specifies one.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 2048;

/// Active native (unquantized) KV-cache element dtype supported by the runtime.
///
/// Quantized KV dtypes (`FP8`/`INT8`/`INT4`) remain out of scope until Roadmap #2 lands.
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
        let mut has_lsi4_tensors = false;

        for (idx, shard) in shard_paths.iter().enumerate() {
            if let Ok(meta) = fs::metadata(shard) {
                disk_bytes = disk_bytes.saturating_add(meta.len());
            }
            if let Ok((_hdr_len, _raw, tensors, meta_opt)) = read_safetensors_header_from_file(shard) {
                if !has_lsi4_tensors
                    && tensors
                        .iter()
                        .any(|t| t.name.ends_with(".lsi4_desc") || t.name.ends_with(".lsi4_planes"))
                {
                    has_lsi4_tensors = true;
                }
                if first_weight_dtype.is_none() {
                    first_weight_dtype = tensors
                        .iter()
                        .find(|t| {
                            !t.name.ends_with(".lsi4_desc")
                                && !t.name.ends_with(".lsi4_planes")
                                && !t.name.ends_with("_scale")
                        })
                        .and_then(|t| NativeKvDtype::from_str_lossy(&t.dtype));
                }
                if let Some(Value::Object(map)) = meta_opt {
                    // Always keep shard 0 metadata; on later shards keep only if it carries quant descriptors.
                    if idx == 0
                        || map.contains_key("tensor_descriptors_json")
                        || map.contains_key("lsi4_tensor_specs")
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
        let supported_kv_dtypes = vec![native_kv_dtype.as_str().to_string()];
        let kv_bytes_per_token = compute_kv_bytes_per_token(
            num_hidden_layers,
            num_key_value_heads,
            head_dim,
            native_kv_dtype,
        );

        let quant = detect_quant_format(&header_meta_list, has_lsi4_tensors, native_kv_dtype);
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
            let canon = fs::canonicalize(&p).unwrap_or(p);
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

fn format_id_label(id: u32) -> String {
    match FormatId::from_u32(id) {
        Some(FormatId::Passthrough) => "Passthrough".to_string(),
        Some(FormatId::Bf16ChainedPopcount12OctSplitDraft) => {
            "Bf16ChainedPopcount12OctSplitDraft".to_string()
        }
        Some(FormatId::Bf16ChainedPopcount12OctDirect) => "Bf16ChainedPopcount12OctDirect".to_string(),
        Some(FormatId::Bf16ChainedPopcount20OctDirect) => "Bf16ChainedPopcount20OctDirect".to_string(),
        Some(FormatId::Bf16Swar4Lane12OctDirect) => "Bf16Swar4Lane12OctDirect".to_string(),
        Some(FormatId::Fp16ChainedPopcount10OctDirect) => "Fp16ChainedPopcount10OctDirect".to_string(),
        Some(FormatId::Fp32ChainedPopcount11OctDirect) => "Fp32ChainedPopcount11OctDirect".to_string(),
        Some(FormatId::Int8Centered7BitSwarTile) => "Int8Centered7BitSwarTile".to_string(),
        Some(FormatId::Fp8E4M3Modal2BitTile) => "Fp8E4M3Modal2BitTile".to_string(),
        Some(FormatId::Nvfp4E2M1Delta4Scales) => "Nvfp4E2M1Delta4Scales".to_string(),
        Some(FormatId::Bf16SubtractiveSevenOctave) => "Bf16SubtractiveSevenOctave".to_string(),
        None => format!("FormatId({})", id),
    }
}

fn detect_quant_format(
    header_meta_list: &[serde_json::Map<String, Value>],
    has_lsi4_tensors: bool,
    native_dtype: NativeKvDtype,
) -> QuantFormatInfo {
    let mut format_ids_set: BTreeSet<u32> = BTreeSet::new();
    let mut has_nextgen = false;
    let mut has_legacy = has_lsi4_tensors;
    let mut orig_bytes_estimate: Option<u64> = None;

    for meta in header_meta_list {
        if let Some(raw_desc) = meta.get("tensor_descriptors_json").and_then(|v| v.as_str()) {
            has_nextgen = true;
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw_desc) {
                for desc in map.values() {
                    if let Some(fid) = desc.get("format_id").and_then(|v| v.as_u64()) {
                        format_ids_set.insert(fid as u32);
                    }
                }
            }
        }
        if meta.contains_key("lsi4_tensor_specs") || meta.contains_key("lsi4_accuracy_mode") {
            has_legacy = true;
        }
        if orig_bytes_estimate.is_none() {
            for k in ["orig_total_bytes", "lsi4_orig_total_bytes"] {
                if let Some(n) = meta.get(k).and_then(|v| match v {
                    Value::String(s) => s.parse::<u64>().ok(),
                    Value::Number(num) => num.as_u64(),
                    _ => None,
                }) {
                    orig_bytes_estimate = Some(n);
                    break;
                }
            }
        }
    }

    let format_ids: Vec<u32> = format_ids_set.into_iter().collect();
    let format_names: Vec<String> = format_ids.iter().map(|&id| format_id_label(id)).collect();
    let non_passthrough_ids: Vec<u32> = format_ids.iter().copied().filter(|&id| id != 0).collect();

    if has_nextgen && has_legacy {
        return QuantFormatInfo {
            kind: "mixed".to_string(),
            summary: format!("BitLock Mixed ({})", format_names.join(", ")),
            format_ids,
            format_names,
            is_quantized: true,
            orig_bytes_estimate,
        };
    }
    if has_nextgen {
        let is_quantized = !non_passthrough_ids.is_empty();
        let summary = if non_passthrough_ids.len() == 1 {
            let fid = non_passthrough_ids[0];
            format!("FormatId {} ({})", fid, format_id_label(fid))
        } else if non_passthrough_ids.is_empty() {
            format!("Native {} (NextGen Passthrough)", native_dtype.display_name())
        } else {
            let labels: Vec<String> = non_passthrough_ids
                .iter()
                .map(|&fid| format!("{}", fid))
                .collect();
            format!("BitLock NextGen (FormatIds {})", labels.join(", "))
        };
        return QuantFormatInfo {
            kind: "bitlock_nextgen".to_string(),
            summary,
            format_ids,
            format_names,
            is_quantized,
            orig_bytes_estimate,
        };
    }
    if has_legacy {
        return QuantFormatInfo {
            kind: "bitlock_legacy".to_string(),
            summary: "BitLock Legacy (lsi4)".to_string(),
            format_ids,
            format_names,
            is_quantized: true,
            orig_bytes_estimate,
        };
    }

    QuantFormatInfo {
        kind: "native".to_string(),
        summary: format!("Native {}", native_dtype.display_name()),
        format_ids: Vec::new(),
        format_names: Vec::new(),
        is_quantized: false,
        orig_bytes_estimate: None,
    }
}

fn detect_multimodal_capabilities(
    root_cfg: Option<&serde_json::Map<String, Value>>,
    architectures: &[String],
    model_type: &str,
) -> MultimodalCapabilities {
    let mut vision = false;
    let mut audio = false;
    let mut markers = Vec::new();

    if let Some(cfg) = root_cfg {
        for key in [
            "vision_tower",
            "vision_config",
            "visual",
            "image_token_id",
            "image_token_index",
            "mm_projector",
            "mm_projector_type",
            "multi_modal_projector",
            "video_token_id",
            "vision_encoder",
        ] {
            if let Some(val) = cfg.get(key) {
                if !val.is_null() {
                    vision = true;
                    markers.push(key.to_string());
                }
            }
        }
        for key in [
            "audio_tower",
            "audio_config",
            "audio_token_id",
            "audio_token_index",
            "audio_encoder",
        ] {
            if let Some(val) = cfg.get(key) {
                if !val.is_null() {
                    audio = true;
                    markers.push(key.to_string());
                }
            }
        }
    }

    let mt = model_type.to_ascii_lowercase();
    if mt.contains("vl") || mt.contains("vision") || mt.contains("llava") {
        vision = true;
    }
    if mt.contains("audio") || mt.contains("whisper") {
        audio = true;
    }
    for arch in architectures {
        let al = arch.to_ascii_lowercase();
        if al.contains("vision") || al.contains("vl") || al.contains("llava") || al.contains("multimodal") {
            vision = true;
        }
        if al.contains("audio") || al.contains("whisper") {
            audio = true;
        }
    }

    MultimodalCapabilities {
        text: true,
        vision,
        audio,
        display_only_multimodal: vision || audio,
        detected_markers: markers,
    }
}

fn extract_primary_chat_template(tok_cfg: Option<&Value>) -> (Option<String>, Option<String>) {
    let Some(obj) = tok_cfg.and_then(|v| v.as_object()) else {
        return (None, None);
    };
    let Some(ct) = obj.get("chat_template") else {
        return (None, None);
    };
    match ct {
        Value::String(s) if !s.trim().is_empty() => {
            (Some(s.clone()), Some("tokenizer_config.json".to_string()))
        }
        Value::Array(arr) => {
            // Prefer entry named "default"; otherwise take the first valid entry.
            let mut first: Option<(String, String)> = None;
            for item in arr {
                let Some(entry) = item.as_object() else { continue };
                let name = entry.get("name").and_then(|v| v.as_str()).unwrap_or("unnamed");
                let tpl = entry.get("template").and_then(|v| v.as_str()).unwrap_or("");
                if tpl.trim().is_empty() {
                    continue;
                }
                if name == "default" {
                    return (
                        Some(tpl.to_string()),
                        Some("tokenizer_config.json[default]".to_string()),
                    );
                }
                if first.is_none() {
                    first = Some((tpl.to_string(), format!("tokenizer_config.json[{}]", name)));
                }
            }
            match first {
                Some((t, src)) => (Some(t), Some(src)),
                None => (None, None),
            }
        }
        _ => (None, None),
    }
}

fn detect_template_capabilities(
    model_dir: &Path,
    has_chat_template_file: bool,
    header_meta_list: &[serde_json::Map<String, Value>],
    tok_cfg: Option<&Value>,
    model_cfg: Option<&Value>,
    model_type: &str,
) -> TemplateCapabilities {
    let (template_text, template_source) = if has_chat_template_file {
        let text = fs::read_to_string(model_dir.join("chat_template.jinja")).ok();
        (text, Some("chat_template.jinja".to_string()))
    } else {
        extract_primary_chat_template(tok_cfg)
    };

    let has_chat_template = template_text.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false);
    let tpl_str = template_text.as_deref().unwrap_or("");

    let mut has_think_added = false;
    let mut has_tool_added = false;
    if let Some(dec) = tok_cfg
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("added_tokens_decoder"))
        .and_then(|v| v.as_object())
    {
        for entry in dec.values() {
            if let Some(content) = entry.get("content").and_then(|v| v.as_str()) {
                if content == "<think>" || content == "</think>" {
                    has_think_added = true;
                }
                if content == "<tool_call>" || content == "</tool_call>" {
                    has_tool_added = true;
                }
            }
        }
    }

    let effort_levels = extract_native_effort_levels(tpl_str, header_meta_list, tok_cfg, model_cfg);
    let supports_thinking = has_think_added
        || !effort_levels.is_empty()
        || tpl_str.contains("<think>")
        || tpl_str.contains("enable_thinking")
        || tpl_str.contains("reasoning_content")
        || tpl_str.contains("reasoning_effort");
    let thinking_mode = if !effort_levels.is_empty() {
        "effort".to_string()
    } else if supports_thinking {
        "boolean".to_string()
    } else {
        "none".to_string()
    };
    let supports_tools = has_tool_added
        || tpl_str.contains("<tool_call>")
        || tpl_str.contains("tool_calls")
        || tpl_str.contains("if tools");

    let tool_format_hint = if !supports_tools {
        None
    } else if tpl_str.contains("<tool_call>") || has_tool_added || model_type.to_ascii_lowercase().starts_with("qwen") {
        Some("qwen3_xml".to_string())
    } else {
        Some("json_block".to_string())
    };

    TemplateCapabilities {
        has_chat_template,
        chat_template_source: if has_chat_template { template_source } else { None },
        supports_thinking,
        thinking_mode,
        effort_levels,
        supports_tools,
        tool_format_hint,
    }
}

/// Extract valid `reasoning_effort` / `effort` level labels natively from `.safetensors`
/// `__metadata__`, `tokenizer_config.json`, `config.json`, or the Jinja chat template.
///
/// Passes the exact model-defined labels straight through with zero hardcoded cap or invented levels.
fn extract_native_effort_levels(
    tpl_str: &str,
    header_meta_list: &[serde_json::Map<String, Value>],
    tok_cfg: Option<&Value>,
    model_cfg: Option<&Value>,
) -> Vec<String> {
    let mut levels: Vec<String> = Vec::new();
    let push_unique = |out: &mut Vec<String>, s: &str| {
        let trimmed = s.trim();
        if !trimmed.is_empty()
            && trimmed.len() <= 32
            && trimmed
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            && !out.iter().any(|existing| existing == trimmed)
        {
            out.push(trimmed.to_string());
        }
    };
    let push_value = |out: &mut Vec<String>, val: &Value| match val {
        Value::Array(arr) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_unique(out, s);
                }
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('[') {
                if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed) {
                    for item in arr {
                        if let Some(lbl) = item.as_str() {
                            push_unique(out, lbl);
                        }
                    }
                    return;
                }
            }
            for part in trimmed.split(',') {
                push_unique(out, part.trim_matches(|c| c == '"' || c == '\''));
            }
        }
        _ => {}
    };

    let keys = ["reasoning_effort_levels", "effort_levels", "thinking_levels"];
    for meta in header_meta_list {
        for key in keys {
            if let Some(v) = meta.get(key) {
                push_value(&mut levels, v);
            }
        }
    }
    if !levels.is_empty() {
        return levels;
    }

    for src in [tok_cfg, model_cfg].into_iter().flatten() {
        for key in keys {
            if let Some(v) = src.get(key) {
                push_value(&mut levels, v);
            }
        }
    }
    if !levels.is_empty() {
        return levels;
    }

    // Parse quoted string lists in `<var> in [...]` / `<var> in (...)` inside chat template.
    for needle in [
        "reasoning_effort in [",
        "reasoning_effort in (",
        "thinking_effort in [",
        "thinking_effort in (",
    ] {
        let mut rest = tpl_str;
        while let Some(pos) = rest.find(needle) {
            let after = &rest[pos + needle.len()..];
            let close = if needle.ends_with('[') { ']' } else { ')' };
            if let Some(end) = after.find(close) {
                let inner = &after[..end];
                for part in inner.split(',') {
                    let p = part.trim().trim_matches(|c| c == '"' || c == '\'');
                    push_unique(&mut levels, p);
                }
            }
            rest = after;
        }
    }

    // Parse chained equality checks: `reasoning_effort == "low"` or `reasoning_effort == 'xhigh'`.
    for needle in [
        "reasoning_effort == \"",
        "reasoning_effort == '",
        "reasoning_effort==\"",
        "reasoning_effort=='",
    ] {
        let quote = needle.chars().last().unwrap_or('"');
        let mut rest = tpl_str;
        while let Some(pos) = rest.find(needle) {
            let after = &rest[pos + needle.len()..];
            if let Some(end) = after.find(quote) {
                push_unique(&mut levels, &after[..end]);
            }
            rest = after;
        }
    }

    levels
}

fn parse_token_id_list(val: &Value) -> Vec<u32> {
    let mut out = Vec::new();
    match val {
        Value::Number(n) => {
            if let Some(id) = n.as_u64().and_then(|x| u32::try_from(x).ok()) {
                out.push(id);
            }
        }
        Value::String(s) => {
            if let Ok(id) = s.trim().parse::<u32>() {
                out.push(id);
            } else if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                return parse_token_id_list(&parsed);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                if let Some(id) = item.as_u64().and_then(|x| u32::try_from(x).ok()) {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn parse_f64_val(val: &Value) -> Option<f64> {
    match val {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()),
        _ => None,
    }
}

fn parse_u64_val(val: &Value) -> Option<u64> {
    match val {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
}

fn parse_bool_val(val: &Value) -> Option<bool> {
    match val {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// Resolve generation defaults in strict precedence order:
/// `generation_config.json` -> `.safetensors` `__metadata__` -> `config.json` -> safe defaults.
fn resolve_generation_defaults(
    gen_cfg: Option<&Value>,
    header_meta_list: &[serde_json::Map<String, Value>],
    model_cfg: Option<&Value>,
    max_position_embeddings: u64,
) -> GenerationDefaults {
    let mut sources: BTreeMap<String, String> = BTreeMap::new();
    let gen_map = gen_cfg.and_then(|v| v.as_object());
    let cfg_map = model_cfg.and_then(|v| v.as_object());
    let meta_map = header_meta_list.first();

    let lookup = |keys: &[&str]| -> Option<(&Value, &'static str)> {
        for &k in keys {
            if let Some(v) = gen_map.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                return Some((v, "generation_config.json"));
            }
        }
        for &k in keys {
            if let Some(v) = meta_map.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                return Some((v, "safetensors.__metadata__"));
            }
        }
        for &k in keys {
            if let Some(v) = cfg_map.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                return Some((v, "config.json"));
            }
        }
        None
    };

    let do_sample_explicit = lookup(&["do_sample"]).and_then(|(v, src)| {
        parse_bool_val(v).map(|b| (b, src))
    });

    let temperature = match lookup(&["temperature"]) {
        Some((v, src)) => match parse_f64_val(v) {
            Some(t) if t >= 0.0 => {
                sources.insert("temperature".to_string(), src.to_string());
                t
            }
            _ => {
                sources.insert("temperature".to_string(), "default".to_string());
                0.0
            }
        },
        None => {
            sources.insert("temperature".to_string(), "default".to_string());
            0.0
        }
    };

    let do_sample = match do_sample_explicit {
        Some((b, src)) => {
            sources.insert("do_sample".to_string(), src.to_string());
            b
        }
        None => {
            sources.insert("do_sample".to_string(), "default".to_string());
            temperature > 0.0
        }
    };

    let top_p = match lookup(&["top_p"]).and_then(|(v, src)| parse_f64_val(v).map(|x| (x, src))) {
        Some((p, src)) if p > 0.0 && p <= 1.0 => {
            sources.insert("top_p".to_string(), src.to_string());
            p
        }
        _ => {
            sources.insert("top_p".to_string(), "default".to_string());
            1.0
        }
    };

    let top_k = match lookup(&["top_k"]).and_then(|(v, src)| parse_u64_val(v).map(|x| (x, src))) {
        Some((k, src)) => {
            sources.insert("top_k".to_string(), src.to_string());
            u32::try_from(k).unwrap_or(u32::MAX)
        }
        None => {
            sources.insert("top_k".to_string(), "default".to_string());
            0
        }
    };

    let min_p = match lookup(&["min_p"]).and_then(|(v, src)| parse_f64_val(v).map(|x| (x, src))) {
        Some((mp, src)) if (0.0..=1.0).contains(&mp) => {
            sources.insert("min_p".to_string(), src.to_string());
            mp
        }
        _ => {
            sources.insert("min_p".to_string(), "default".to_string());
            0.0
        }
    };

    let repetition_penalty = match lookup(&["repetition_penalty"])
        .and_then(|(v, src)| parse_f64_val(v).map(|x| (x, src)))
    {
        Some((rp, src)) if rp > 0.0 => {
            sources.insert("repetition_penalty".to_string(), src.to_string());
            rp
        }
        _ => {
            sources.insert("repetition_penalty".to_string(), "default".to_string());
            1.0
        }
    };

    let max_ctx = usize::try_from(max_position_embeddings.max(1)).unwrap_or(DEFAULT_MAX_NEW_TOKENS);
    let max_new_tokens = match lookup(&["max_new_tokens"])
        .and_then(|(v, src)| parse_u64_val(v).map(|x| (x, src)))
    {
        Some((m, src)) if m > 0 => {
            sources.insert("max_new_tokens".to_string(), src.to_string());
            usize::try_from(m).unwrap_or(DEFAULT_MAX_NEW_TOKENS).min(max_ctx)
        }
        _ => {
            sources.insert("max_new_tokens".to_string(), "default".to_string());
            DEFAULT_MAX_NEW_TOKENS.min(max_ctx)
        }
    };

    let bos_token_id = lookup(&["bos_token_id"]).and_then(|(v, src)| {
        let ids = parse_token_id_list(v);
        ids.first().copied().map(|id| {
            sources.insert("bos_token_id".to_string(), src.to_string());
            id
        })
    });

    let pad_token_id = lookup(&["pad_token_id"]).and_then(|(v, src)| {
        let ids = parse_token_id_list(v);
        ids.first().copied().map(|id| {
            sources.insert("pad_token_id".to_string(), src.to_string());
            id
        })
    });

    let eos_token_ids = match lookup(&["eos_token_id", "eos_token_ids"]) {
        Some((v, src)) => {
            let ids = parse_token_id_list(v);
            if !ids.is_empty() {
                sources.insert("eos_token_ids".to_string(), src.to_string());
            }
            ids
        }
        None => Vec::new(),
    };

    GenerationDefaults {
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        max_new_tokens,
        bos_token_id,
        eos_token_ids,
        pad_token_id,
        do_sample,
        sources,
    }
}

fn sanitize_model_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' {
            out.push(ch);
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let defs = resolve_generation_defaults(Some(&gen), &[meta], Some(&cfg), 40960);
        assert_eq!(defs.temperature, 0.6);
        assert_eq!(defs.sources.get("temperature").map(String::as_str), Some("generation_config.json"));
        assert_eq!(defs.min_p, 0.05);
        assert_eq!(defs.sources.get("min_p").map(String::as_str), Some("safetensors.__metadata__"));
        assert_eq!(defs.repetition_penalty, 1.1);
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
        let qwen = Path::new("/mnt/models/Qwen--Qwen3-8B");
        if qwen.is_dir() {
            let m = ModelMetadata::inspect_checkpoint(qwen).expect("inspect qwen3-8b");
            assert_eq!(m.model_type, "qwen3");
            assert_eq!(m.kv_bytes_per_token, 147_456);
            assert_eq!(m.defaults.eos_token_ids, vec![151645, 151643]);
            assert_eq!(m.defaults.temperature, 0.6);
            assert_eq!(m.defaults.top_k, 20);
            assert_eq!(m.defaults.top_p, 0.95);
            // Qwen3-8B has reserved <|image_pad|> tokens but NO vision encoder!
            assert!(!m.multimodal.vision && !m.multimodal.audio);
            assert!(m.template.supports_thinking);
            assert!(m.template.supports_tools);
            assert_eq!(m.template.tool_format_hint.as_deref(), Some("qwen3_xml"));
        }
        let olmoe = Path::new("/mnt/models/allenai--OLMoE-1B-7B-0924-Instruct");
        if olmoe.is_dir() {
            let m = ModelMetadata::inspect_checkpoint(olmoe).expect("inspect olmoe");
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

        let tpl_eq = "{% if reasoning_effort == \"fast\" %}a{% elif reasoning_effort == 'deep' %}b{% endif %}";
        assert_eq!(
            extract_native_effort_levels(tpl_eq, &[], None, None),
            vec!["fast", "deep"]
        );

        assert!(extract_native_effort_levels("{% if enable_thinking %}t{% endif %}", &[], None, None).is_empty());
    }
}
