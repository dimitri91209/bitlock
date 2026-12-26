// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Live `BitLockServeEngine` wiring `BitLockModelRunner`, `ModelTokenizer`, and `DiskCkptManager`
//! into the OpenAI-compatible HTTP server trait (`ServeEngine`).
//!
//! Ordered chronologically: active loaded model state (`ActiveLoadedModel`) -> request validation &
//! sampling parameter resolution -> engine initialization & model loading (`BitLockServeEngine`) ->
//! `ServeEngine` trait implementation (catalog, status, chat template, disk-cache config, quant jobs,
//! and streaming generation).
//!
//! Used by: `crate::cli::serve::run_serve`.
//! Calls: `crate::cli::serve::{cli_config, kv_checkpoint_bridge, preferences_and_vram, quantize_jobs}`,
//! `crate::runtime::model_runner::{BitLockModelRunner, FinishReason}`, and `crate::serve::*`.

use super::cli_config::{resolve_backend_code, validate_kv_dtype_flag, ServeCliConfig};
use super::kv_checkpoint_bridge::{build_turn_markers, RunnerKvAccess};
use super::preferences_and_vram::{
    compute_auto_kv_cache_size, default_serve_prefs_path, format_short_drive_dir,
    probe_gpu_vram_bytes, PersistedDiskCachePrefs,
};
use super::quantize_jobs::{build_quant_options_snapshot, QuantizeJobManager};
use crate::common::gpu_abi_layout::{BITLOCK_BACKEND_HIP, BITLOCK_BACKEND_VULKAN};
use crate::runtime::model_runner::{BitLockModelRunner, FinishReason};
use crate::serve::kv_disk_cache::{
    default_ckpt_dir, is_completed_assistant_turn, DiskCkptConfig, DiskCkptManager, KvCacheDtype,
    KvGeometry, NoExtraState, RopeFingerprintInput, TurnMarkers, DEFAULT_MAX_SLOTS,
};
use crate::serve::model_metadata::{GenerationDefaults, ModelMetadata, NativeKvDtype};
use crate::serve::openai_api::{
    CkptConfigSnapshot, EngineStatusSnapshot, GenerationParams, GenerationStats, LoadModelRequest,
    MediaPayload, NormalizedMessage, ServeEngine, UpdateCkptConfigRequest,
};
use crate::serve::tokenizer::{ChatMessage, ChatTemplateOptions, ModelTokenizer};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

struct ActiveLoadedModel {
    meta: ModelMetadata,
    tokenizer: ModelTokenizer,
    runner: BitLockModelRunner,
    ckpt: DiskCkptManager,
    ckpt_slot: Option<u64>,
    turn_markers: TurnMarkers,
    max_seq_len: u32,
    use_graph: bool,
    kv_geometry: KvGeometry,
}

/// Resolve per-request sampling parameters against the loaded model's `GenerationDefaults`.
///
/// When a request omits `temperature`, `top_p`, `top_k`, `min_p`, or `repetition_penalty`,
/// the model's `generation_config.json` defaults apply (defaulting to non-greedy whenever
/// `defaults.do_sample && defaults.temperature > 0.0`). An explicit `temperature: 0.0`
/// request stays strictly deterministic greedy even when the model specifies a non-unit
/// default `repetition_penalty`.
///
/// Used by: `BitLockServeEngine::generate_stream` and unit tests.
/// Calls: `std::time::SystemTime::now`.
fn resolve_sampling_params_with_defaults(
    params: &GenerationParams,
    defaults: &GenerationDefaults,
) -> crate::next_gen_runtime::qwen4_sampling_ops::StochasticSamplingParams {
    let default_temperature = if defaults.do_sample && defaults.temperature > 0.0 {
        defaults.temperature as f32
    } else {
        0.0
    };
    let explicit_greedy = params.temperature == Some(0.0);
    let repetition_penalty = if explicit_greedy && params.repetition_penalty.is_none() {
        1.0
    } else {
        params
            .repetition_penalty
            .unwrap_or(defaults.repetition_penalty as f32)
    };
    crate::next_gen_runtime::qwen4_sampling_ops::StochasticSamplingParams {
        temperature: params.temperature.unwrap_or(default_temperature),
        top_p: params.top_p.unwrap_or(defaults.top_p as f32),
        top_k: params.top_k.unwrap_or(defaults.top_k),
        min_p: params.min_p.unwrap_or(defaults.min_p as f32),
        repetition_penalty,
        seed: params.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15)
        }),
    }
}

/// Validate numeric multimodal tensors against the loaded runner backend and frontends.
///
/// Used by: `BitLockServeEngine::validate_media_payload` and `BitLockServeEngine::generate_stream`.
/// Calls: `MediaPayload::validate_numeric_media`, `BitLockModelRunner::multimodal_frontend_flags`.
fn validate_runner_media_payload(
    active: &ActiveLoadedModel,
    media: &MediaPayload,
) -> Result<(), String> {
    media.validate_numeric_media()?;
    let (supports_mm, has_vlm, has_aud) = active.runner.multimodal_frontend_flags();
    if !supports_mm {
        return Err("multimodal media inputs require the NextGenVulkan backend".to_string());
    }
    if media.has_vlm_tensor() && !has_vlm {
        return Err(
            "loaded model does not have a vision frontend for image/video 'pixel_values'"
                .to_string(),
        );
    }
    if media.has_audio_tensor() && !has_aud {
        return Err("loaded model does not have an audio frontend for 'mel' inputs".to_string());
    }
    Ok(())
}

/// Live `ServeEngine` backed by `BitLockModelRunner`, `ModelTokenizer`, and `DiskCkptManager`.
///
/// Used by: `crate::cli::serve::run_serve`.
/// Calls: `BitLockModelRunner`, `ModelMetadata`, `ModelTokenizer`, `DiskCkptManager`, `QuantizeJobManager`.
pub struct BitLockServeEngine {
    cli: ServeCliConfig,
    catalog: Vec<ModelMetadata>,
    active: Option<ActiveLoadedModel>,
    backend_code: u32,
    last_free_vram_bytes: u64,
    last_total_vram_bytes: u64,
    prefs_path: PathBuf,
    disk_cache_prefs: PersistedDiskCachePrefs,
    quantize_job: QuantizeJobManager,
}

impl BitLockServeEngine {
    /// Construct a `BitLockServeEngine`, scanning configured model directories and optionally
    /// preloading `cli.model`.
    ///
    /// Used by: `crate::cli::serve::run_serve`.
    /// Calls: `resolve_backend_code`, `probe_gpu_vram_bytes`, `PersistedDiskCachePrefs::load_from`,
    /// `ModelMetadata::scan_models`, `load_path`.
    pub fn new(cli: ServeCliConfig) -> Result<Self, String> {
        let backend_code = resolve_backend_code(&cli.backend)?;
        let (free_vram, total_vram) = probe_gpu_vram_bytes();
        let prefs_path = default_serve_prefs_path();
        let mut disk_cache_prefs = PersistedDiskCachePrefs::load_from(&prefs_path);
        // Merge CLI --models-dir entries with persisted model_dirs (deduplicating canonically).
        let mut merged_dirs: Vec<PathBuf> = Vec::new();
        for p in cli.models_dirs.iter().cloned().chain(
            disk_cache_prefs
                .model_dirs
                .iter()
                .filter(|s| !s.trim().is_empty())
                .map(|s| PathBuf::from(s.trim())),
        ) {
            if p.is_dir() && !merged_dirs.iter().any(|existing| existing == &p) {
                merged_dirs.push(p);
            }
        }
        let mut cli = cli;
        cli.models_dirs = merged_dirs;
        if let Some(first) = cli.models_dirs.first() {
            if disk_cache_prefs.last_model_dir.trim().is_empty() {
                disk_cache_prefs.last_model_dir = first.to_string_lossy().into_owned();
            }
        }
        disk_cache_prefs.model_dirs = cli
            .models_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let catalog = ModelMetadata::scan_models(&cli.models_dirs, cli.model.as_deref());
        if cli.ckpt_dir != default_ckpt_dir() {
            disk_cache_prefs.ckpt_dir = cli.ckpt_dir.to_string_lossy().into_owned();
        }
        if cli.max_slots != DEFAULT_MAX_SLOTS {
            disk_cache_prefs.max_slots = cli.max_slots;
        }
        cli.ckpt_dir = PathBuf::from(&disk_cache_prefs.ckpt_dir);
        cli.max_slots = disk_cache_prefs.max_slots;
        let mut engine = Self {
            cli,
            catalog,
            active: None,
            backend_code,
            last_free_vram_bytes: free_vram,
            last_total_vram_bytes: total_vram,
            prefs_path,
            disk_cache_prefs,
            quantize_job: QuantizeJobManager::new(),
        };
        if let Some(ref model_path) = engine.cli.model.clone() {
            let max_seq = engine.cli.max_seq_len;
            let kv_dtype = engine.cli.kv_dtype.clone();
            engine.load_path(model_path, max_seq, Some(&kv_dtype), None)?;
        }
        Ok(engine)
    }

    fn resolve_model_path(&self, requested: Option<&str>) -> Result<PathBuf, String> {
        match requested.filter(|s| !s.trim().is_empty()) {
            None => {
                if let Some(ref active) = self.active {
                    return Ok(active.meta.path.clone());
                }
                if let Some(first) = self.catalog.first() {
                    return Ok(first.path.clone());
                }
                Err("no model specified and catalog is empty".to_string())
            }
            Some(name) => {
                if let Some(entry) = self
                    .catalog
                    .iter()
                    .find(|m| m.id == name || m.display_name == name)
                {
                    return Ok(entry.path.clone());
                }
                let p = PathBuf::from(name);
                if p.is_dir() {
                    return Ok(p);
                }
                Err(format!("model '{}' not found in catalog or filesystem", name))
            }
        }
    }

    fn load_path(
        &mut self,
        model_dir: &Path,
        max_seq_override: Option<u32>,
        kv_dtype_override: Option<&str>,
        use_graph_override: Option<bool>,
    ) -> Result<EngineStatusSnapshot, String> {
        if let Some(dt) = kv_dtype_override {
            validate_kv_dtype_flag(&dt.to_ascii_lowercase())?;
        }
        let meta = ModelMetadata::inspect_checkpoint(model_dir)?;
        // Drop previous runner and flush its disk checkpoint worker BEFORE querying free VRAM & allocating new VRAM.
        if let Some(prev) = self.active.take() {
            prev.ckpt.flush();
            prev.ckpt.stop_worker();
            drop(prev);
        }

        let (free_vram, total_vram) = probe_gpu_vram_bytes();
        if total_vram > 0 {
            self.last_free_vram_bytes = free_vram;
            self.last_total_vram_bytes = total_vram;
        }
        let default_ctx = compute_auto_kv_cache_size(&meta, self.last_free_vram_bytes);
        let max_seq_len = max_seq_override
            .or(self.cli.max_seq_len)
            .unwrap_or(default_ctx)
            .max(16);

        let tokenizer = ModelTokenizer::load(model_dir, &meta.defaults.eos_token_ids)?;
        let runner = BitLockModelRunner::open(model_dir, self.backend_code, max_seq_len, 0)?;
        let geom = runner.kv_cache_geometry();
        let ckpt_dtype = KvCacheDtype::from_str_name(runner.active_kv_dtype_name())
            .unwrap_or_else(|| match meta.native_kv_dtype {
                NativeKvDtype::Bf16 => KvCacheDtype::Bf16,
                NativeKvDtype::Fp16 => KvCacheDtype::Fp16,
                NativeKvDtype::Fp32 => KvCacheDtype::Fp32,
            });
        let kv_geometry =
            KvGeometry::native(geom.num_layers, geom.num_kv_heads, geom.head_dim, ckpt_dtype);
        let turn_markers = build_turn_markers(&tokenizer);
        let ckpt_cfg = DiskCkptConfig {
            dir: self.cli.ckpt_dir.clone(),
            max_slots: self.cli.max_slots,
            min_tokens: self.cli.min_tokens,
            restore_threads: self.cli.restore_threads,
            verify_restore: self.cli.verify_restore,
            allow_sibling_models: crate::serve::kv_disk_cache::allow_sibling_models_from_env(),
        };
        let rope = RopeFingerprintInput::from_theta_f32_bits(geom.rope_theta_bits);
        let ckpt = DiskCkptManager::new(ckpt_cfg, model_dir, kv_geometry, rope, turn_markers.clone());
        ckpt.scan();
        ckpt.start_worker();

        let use_graph = use_graph_override.unwrap_or(true);
        if !self.catalog.iter().any(|m| m.path == meta.path) {
            self.catalog.push(meta.clone());
        }

        self.active = Some(ActiveLoadedModel {
            meta,
            tokenizer,
            runner,
            ckpt,
            ckpt_slot: None,
            turn_markers,
            max_seq_len,
            use_graph,
            kv_geometry,
        });
        Ok(self.status_snapshot())
    }

    /// Flush pending disk-cache writes and stop the background checkpoint worker thread.
    ///
    /// Used by: `Drop::drop`.
    /// Calls: `DiskCkptManager::{flush, stop_worker}`.
    pub fn flush_and_stop_ckpt(&mut self) {
        if let Some(ref active) = self.active {
            active.ckpt.flush();
            active.ckpt.stop_worker();
        }
    }
}

impl Drop for BitLockServeEngine {
    fn drop(&mut self) {
        self.flush_and_stop_ckpt();
    }
}

impl ServeEngine for BitLockServeEngine {
    fn list_models_rich(&self) -> Vec<Value> {
        self.catalog
            .iter()
            .map(|m| {
                json!({
                    "id": m.id,
                    "display_name": m.display_name,
                    "display_location": format_short_drive_dir(&m.path),
                    "path": m.path.to_string_lossy(),
                    "model_type": m.model_type,
                    "architectures": m.architectures,
                    "max_position_embeddings": m.max_position_embeddings,
                    "num_hidden_layers": m.num_hidden_layers,
                    "num_key_value_heads": m.num_key_value_heads,
                    "head_dim": m.head_dim,
                    "hidden_size": m.hidden_size,
                    "vocab_size": m.vocab_size,
                    "native_kv_dtype": m.native_kv_dtype.as_str(),
                    "supported_kv_dtypes": m.supported_kv_dtypes,
                    "kv_bytes_per_token": m.kv_bytes_per_token,
                    "disk_bytes": m.disk_bytes,
                    "shard_count": m.shard_count,
                    "quant": {
                        "kind": m.quant.kind,
                        "summary": m.quant.summary,
                        "is_quantized": m.quant.is_quantized,
                        "orig_bytes_estimate": m.quant.orig_bytes_estimate,
                    },
                    "defaults": {
                        "temperature": m.defaults.temperature,
                        "top_p": m.defaults.top_p,
                        "top_k": m.defaults.top_k,
                        "min_p": m.defaults.min_p,
                        "repetition_penalty": m.defaults.repetition_penalty,
                        "max_new_tokens": m.defaults.max_new_tokens,
                        "bos_token_id": m.defaults.bos_token_id,
                        "eos_token_ids": m.defaults.eos_token_ids,
                        "do_sample": m.defaults.do_sample,
                        "sources": m.defaults.sources,
                    },
                    "multimodal": {
                        "text": m.multimodal.text,
                        "vision": m.multimodal.vision,
                        "audio": m.multimodal.audio,
                        "display_only_multimodal": m.multimodal.display_only_multimodal,
                        "detected_markers": m.multimodal.detected_markers,
                    },
                    "template": {
                        "has_chat_template": m.template.has_chat_template,
                        "supports_thinking": m.template.supports_thinking,
                        "thinking_mode": m.template.thinking_mode,
                        "effort_levels": m.template.effort_levels,
                        "supports_tools": m.template.supports_tools,
                        "tool_format_hint": m.template.tool_format_hint,
                    },
                    "has_tokenizer_json": m.has_tokenizer_json,
                })
            })
            .collect()
    }

    fn list_models_openai(&self) -> Vec<Value> {
        self.catalog
            .iter()
            .map(|m| {
                json!({
                    "id": m.id,
                    "object": "model",
                    "owned_by": "bitlock",
                    "root": m.path.to_string_lossy(),
                })
            })
            .collect()
    }

    fn status_snapshot(&self) -> EngineStatusSnapshot {
        let Some(ref active) = self.active else {
            return EngineStatusSnapshot {
                loaded: false,
                supported_kv_dtypes: vec![
                    "bf16".to_string(),
                    "fp16".to_string(),
                    "fp32".to_string(),
                ],
                free_vram_bytes: self.last_free_vram_bytes,
                total_vram_bytes: self.last_total_vram_bytes,
                ..Default::default()
            };
        };
        let info = active.runner.info();
        let backend_name = match info.active_backend as u8 {
            BITLOCK_BACKEND_VULKAN => "vulkan",
            BITLOCK_BACKEND_HIP => "hip",
            _ => "unknown",
        };
        let kv_bytes_per_tok = active.kv_geometry.tok_record_bytes().unwrap_or(0) as u64;
        let est_kv = kv_bytes_per_tok.saturating_mul(active.max_seq_len as u64);
        let telem = active.runner.get_telemetry();
        EngineStatusSnapshot {
            loaded: true,
            model_id: Some(active.meta.id.clone()),
            model_path: Some(active.meta.path.to_string_lossy().into_owned()),
            backend: Some(backend_name.to_string()),
            max_seq_len: active.max_seq_len,
            kv_dtype: Some(active.runner.active_kv_dtype_name().to_string()),
            supported_kv_dtypes: active.meta.supported_kv_dtypes.clone(),
            kv_bytes_per_token: kv_bytes_per_tok,
            estimated_kv_vram_bytes: est_kv,
            weight_vram_bytes: info.weight_vram_bytes,
            free_vram_bytes: self.last_free_vram_bytes,
            total_vram_bytes: self.last_total_vram_bytes,
            default_max_new_tokens: active.meta.defaults.max_new_tokens.max(1) as u32,
            supports_thinking: active.meta.template.supports_thinking,
            supports_tools: active.meta.template.supports_tools,
            use_graph: active.use_graph,
            telemetry: json!({
                "stream_sync_calls": telem.stream_sync_calls,
                "scratch_unpack_launches": telem.scratch_unpack_launches,
                "ckpt_slots": active.ckpt.slot_count(),
                "self_spec": active.runner.use_self_spec(),
            }),
        }
    }

    fn render_chat_prompt(
        &self,
        messages: &[NormalizedMessage],
        tools: Option<&Value>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String, String> {
        let active = self
            .active
            .as_ref()
            .ok_or_else(|| "no model is currently loaded".to_string())?;
        let chat_msgs: Vec<ChatMessage> = messages
            .iter()
            .map(|m| ChatMessage {
                role: m.role.clone(),
                content: m.content.clone(),
                reasoning_content: None,
                tool_calls: m
                    .tool_calls
                    .as_ref()
                    .and_then(Value::as_array)
                    .cloned(),
                tool_call_id: m.tool_call_id.clone(),
                name: m.name.clone(),
            })
            .collect();
        let tool_slice = tools.and_then(Value::as_array).map(Vec::as_slice);
        let opts = ChatTemplateOptions {
            add_generation_prompt: true,
            tools: tool_slice,
            enable_thinking: Some(enable_thinking),
            reasoning_effort,
            template_name: None,
        };
        active.tokenizer.apply_chat_template(&chat_msgs, &opts)
    }

    fn ckpt_config_snapshot(&self) -> CkptConfigSnapshot {
        CkptConfigSnapshot {
            default_enabled: self.disk_cache_prefs.default_enabled,
            max_slots: self.disk_cache_prefs.max_slots,
            ckpt_dir: self.disk_cache_prefs.ckpt_dir.clone(),
            default_ckpt_dir: default_ckpt_dir().to_string_lossy().into_owned(),
            min_tokens: self.cli.min_tokens,
            restore_threads: self.cli.restore_threads,
            verify_restore: self.cli.verify_restore,
            active_slots: self.active.as_ref().map(|a| a.ckpt.slot_count()).unwrap_or(0),
            prefs_path: self.prefs_path.to_string_lossy().into_owned(),
        }
    }

    fn update_ckpt_config(
        &mut self,
        req: &UpdateCkptConfigRequest,
    ) -> Result<CkptConfigSnapshot, String> {
        let mut next = self.disk_cache_prefs.clone();
        if let Some(enabled) = req.default_enabled {
            next.default_enabled = enabled;
        }
        if let Some(slots) = req.max_slots {
            if slots > 1024 {
                return Err("max_slots must be <= 1024".to_string());
            }
            next.max_slots = slots;
        }
        if let Some(ref dir) = req.ckpt_dir {
            let trimmed = dir.trim();
            next.ckpt_dir = if trimmed.is_empty() {
                default_ckpt_dir().to_string_lossy().into_owned()
            } else {
                trimmed.to_string()
            };
        }
        next.save_to(&self.prefs_path)?;

        let dir_or_slots_changed = next.ckpt_dir != self.disk_cache_prefs.ckpt_dir
            || next.max_slots != self.disk_cache_prefs.max_slots;
        self.disk_cache_prefs = next;
        self.cli.ckpt_dir = PathBuf::from(&self.disk_cache_prefs.ckpt_dir);
        self.cli.max_slots = self.disk_cache_prefs.max_slots;

        if dir_or_slots_changed {
            if let Some(ref mut active) = self.active {
                active.ckpt.flush();
                active.ckpt.stop_worker();
                let ckpt_cfg = DiskCkptConfig {
                    dir: self.cli.ckpt_dir.clone(),
                    max_slots: self.cli.max_slots,
                    min_tokens: self.cli.min_tokens,
                    restore_threads: self.cli.restore_threads,
                    verify_restore: self.cli.verify_restore,
                    allow_sibling_models:
                        crate::serve::kv_disk_cache::allow_sibling_models_from_env(),
                };
                let geom = active.runner.kv_cache_geometry();
                let rope = RopeFingerprintInput::from_theta_f32_bits(geom.rope_theta_bits);
                let new_ckpt = DiskCkptManager::new(
                    ckpt_cfg,
                    &active.meta.path,
                    active.kv_geometry,
                    rope,
                    active.turn_markers.clone(),
                );
                new_ckpt.scan();
                new_ckpt.start_worker();
                active.ckpt = new_ckpt;
                active.ckpt_slot = None;
            }
        }
        Ok(self.ckpt_config_snapshot())
    }

    fn model_dirs_snapshot(&self) -> Value {
        let entries: Vec<Value> = self
            .cli
            .models_dirs
            .iter()
            .map(|p| {
                json!({
                    "path": p.to_string_lossy(),
                    "display": format_short_drive_dir(p),
                })
            })
            .collect();
        let last_dir = if !self.disk_cache_prefs.last_model_dir.trim().is_empty() {
            self.disk_cache_prefs.last_model_dir.clone()
        } else {
            self.cli
                .models_dirs
                .last()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
        };
        json!({
            "model_dirs": entries,
            "last_model_dir": last_dir,
            "last_model_dir_display": if last_dir.is_empty() { String::new() } else { format_short_drive_dir(Path::new(&last_dir)) },
            "default_output_dir": self.disk_cache_prefs.default_output_dir,
        })
    }

    fn update_model_dirs(&mut self, req: &Value) -> Result<Value, String> {
        if let Some(add_raw) = req.get("add_dir").and_then(Value::as_str) {
            let trimmed = add_raw.trim();
            if trimmed.is_empty() {
                return Err("directory path cannot be empty".to_string());
            }
            let p = PathBuf::from(trimmed);
            if !p.is_dir() {
                return Err(format!("directory does not exist: '{}'", p.display()));
            }
            let canon = crate::serve::fs_browser::strip_windows_verbatim_prefix(
                &std::fs::canonicalize(&p).unwrap_or(p),
            );
            if !self.cli.models_dirs.iter().any(|existing| {
                crate::serve::fs_browser::strip_windows_verbatim_prefix(
                    &std::fs::canonicalize(existing).unwrap_or_else(|_| existing.clone()),
                ) == canon
            }) {
                self.cli.models_dirs.push(canon.clone());
            }
            self.disk_cache_prefs.last_model_dir = canon.to_string_lossy().into_owned();
        }
        if let Some(rm_raw) = req.get("remove_dir").and_then(Value::as_str) {
            let trimmed = rm_raw.trim();
            self.cli
                .models_dirs
                .retain(|p| p.to_string_lossy() != trimmed);
            if self.disk_cache_prefs.last_model_dir == trimmed {
                self.disk_cache_prefs.last_model_dir = self
                    .cli
                    .models_dirs
                    .last()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
            }
        }
        if let Some(out_raw) = req.get("default_output_dir").and_then(Value::as_str) {
            self.disk_cache_prefs.default_output_dir = out_raw.trim().to_string();
        }
        self.disk_cache_prefs.model_dirs = self
            .cli
            .models_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let _ = self.disk_cache_prefs.save_to(&self.prefs_path);
        self.catalog = ModelMetadata::scan_models(&self.cli.models_dirs, self.cli.model.as_deref());
        let mut resp = self.model_dirs_snapshot();
        if let Some(obj) = resp.as_object_mut() {
            obj.insert("models".to_string(), Value::Array(self.list_models_rich()));
        }
        Ok(resp)
    }

    fn quant_options_snapshot(&self, model_id: Option<&str>, source_dir: Option<&str>) -> Value {
        build_quant_options_snapshot(&self.catalog, model_id, source_dir)
    }

    fn start_quantize_job(&mut self, req: &Value) -> Result<Value, String> {
        self.quantize_job.start(req)
    }

    fn quantize_job_status(&self) -> Value {
        self.quantize_job.snapshot()
    }

    fn cancel_quantize_job(&mut self) -> Value {
        self.quantize_job.cancel()
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let active = self
            .active
            .as_ref()
            .ok_or_else(|| "no model is currently loaded".to_string())?;
        active.tokenizer.encode(text, false)
    }

    fn validate_media_payload(&self, media: &MediaPayload) -> Result<(), String> {
        let Some(active) = self.active.as_ref() else {
            return media.validate_numeric_media();
        };
        validate_runner_media_payload(active, media)
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        params: &GenerationParams,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationStats, String> {
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| "no model is currently loaded".to_string())?;
        let (vlm_media, audio_mel) = if let Some(ref media) = params.media {
            validate_runner_media_payload(active, media)?;
            (media.to_vlm_media_input()?, media.to_audio_mel_input()?)
        } else {
            (None, None)
        };
        let has_media = vlm_media.is_some() || audio_mel.is_some();
        params.validate_sampling()?;
        let sampling = resolve_sampling_params_with_defaults(params, &active.meta.defaults);
        sampling.validate()?;

        let use_disk_cache = !has_media
            && params
                .use_disk_cache
                .unwrap_or(self.disk_cache_prefs.default_enabled);

        // Check persistent KV disk cache for an exact committed prefix (never double-step token M-1
        // and never reuse a diverged slot suffix on edited turns).
        let mut kv_prefix_len = 0u32;
        if use_disk_cache
            && active.ckpt.enabled()
            && prompt_ids.len() > active.ckpt.config().min_tokens
        {
            if let Some((slot, matched_len)) = active.ckpt.find_best_prefix(prompt_ids, &[]) {
                let exact_committed = active
                    .ckpt
                    .committed_ids_of(slot)
                    .map(|ids| ids.len() == matched_len)
                    .unwrap_or(false);
                if exact_committed && matched_len > 0 && matched_len < prompt_ids.len() {
                    let kv_access = RunnerKvAccess::new(&active.runner, &active.kv_geometry);
                    let mut no_state = NoExtraState;
                    if let Ok(outcome) = active.ckpt.restore(slot, &kv_access, &mut no_state) {
                        if outcome.reused_tokens == matched_len
                            && outcome.reused_tokens < prompt_ids.len()
                        {
                            kv_prefix_len = outcome.reused_tokens as u32;
                            active.ckpt_slot = Some(slot);
                        }
                    }
                }
            }
        }

        let eos_ids = active.tokenizer.eos_token_ids();
        let use_graph = params.use_graph.unwrap_or(active.use_graph);
        let mut stream_dec = active.tokenizer.new_streaming_decoder(true);
        let mut callback_aborted = false;

        let res = if sampling.is_pure_greedy() {
            active.runner.generate_greedy_stream_with_prefix_and_media(
                prompt_ids,
                kv_prefix_len,
                params.max_new_tokens,
                eos_ids,
                use_graph,
                vlm_media.as_ref(),
                audio_mel.as_ref(),
                None,
                Some(cancel),
                |tok| {
                    if eos_ids.contains(&tok) {
                        return true;
                    }
                    if let Ok(piece) = stream_dec.push(tok, &active.tokenizer) {
                        if !piece.is_empty() && !on_text(&piece) {
                            callback_aborted = true;
                            return false;
                        }
                    }
                    true
                },
            )?
        } else {
            active.runner.generate_sampled_stream_with_prefix_and_media(
                prompt_ids,
                kv_prefix_len,
                params.max_new_tokens,
                eos_ids,
                use_graph,
                &sampling,
                vlm_media.as_ref(),
                audio_mel.as_ref(),
                None,
                Some(cancel),
                |tok| {
                    if eos_ids.contains(&tok) {
                        return true;
                    }
                    if let Ok(piece) = stream_dec.push(tok, &active.tokenizer) {
                        if !piece.is_empty() && !on_text(&piece) {
                            callback_aborted = true;
                            return false;
                        }
                    }
                    true
                },
            )?
        };

        if !callback_aborted && !cancel.load(Ordering::Acquire) {
            if let Ok(tail) = stream_dec.flush(&active.tokenizer) {
                if !tail.is_empty() {
                    let _ = on_text(&tail);
                }
            }
        }

        let finish_reason = match res.finish_reason {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Abort => "abort",
        };

        // End-of-turn persistence guard: persist only clean completed turns, overwriting active slot in place.
        // Only [0 .. prompt_ids.len() + generated_tokens.len() - 1) have populated KV entries; the final
        // emitted token (e.g. EOS) is stored in `next_tok`, never gathered from an un-prefilled KV slot.
        if use_disk_cache
            && res.finish_reason == FinishReason::Stop
            && !callback_aborted
            && !cancel.load(Ordering::Acquire)
            && !res.generated_tokens.is_empty()
            && active.ckpt.enabled()
        {
            let mut history = Vec::with_capacity(prompt_ids.len() + res.generated_tokens.len());
            history.extend_from_slice(prompt_ids);
            history.extend_from_slice(&res.generated_tokens);
            let kv_populated_len = history.len().saturating_sub(1);
            let next_tok = res.generated_tokens.last().copied();
            if kv_populated_len >= active.ckpt.config().min_tokens
                && is_completed_assistant_turn(&history, prompt_ids.len(), true, &active.turn_markers)
            {
                let kv_access = RunnerKvAccess::new(&active.runner, &active.kv_geometry);
                let no_state = NoExtraState;
                active.ckpt_slot = active.ckpt.schedule_persist(
                    active.ckpt_slot,
                    &kv_access,
                    &no_state,
                    &history[..kv_populated_len],
                    next_tok,
                    &[],
                );
            }
        }

        Ok(GenerationStats {
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.completion_tokens,
            prefill_ms: res.prefill_ms,
            decode_tok_s: res.decode_tok_s,
            finish_reason: finish_reason.to_string(),
            kv_cache_hit_tokens: kv_prefix_len,
        })
    }

    fn load_model(&mut self, req: &LoadModelRequest) -> Result<EngineStatusSnapshot, String> {
        let path = self.resolve_model_path(req.model.as_deref())?;
        self.load_path(
            &path,
            req.max_seq_len,
            req.kv_dtype.as_deref(),
            req.use_graph,
        )
    }

    fn unload_model(&mut self) -> EngineStatusSnapshot {
        if let Some(prev) = self.active.take() {
            prev.ckpt.flush();
            prev.ckpt.stop_worker();
            drop(prev);
        }
        self.status_snapshot()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_sampling_params_autoloads_model_defaults_and_honors_explicit_greedy() {
        let qwen_defaults = GenerationDefaults {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.05,
            max_new_tokens: 512,
            bos_token_id: Some(248044),
            eos_token_ids: vec![248046, 248044],
            pad_token_id: Some(248044),
            do_sample: true,
            sources: Default::default(),
        };
        let empty_params = GenerationParams {
            max_new_tokens: 64,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            seed: None,
            use_graph: None,
            enable_thinking: false,
            reasoning_effort: None,
            use_disk_cache: None,
            media: None,
        };

        // Omitted fields inherit the loaded model's non-greedy defaults (1.0 / 0.95 / 20).
        let inherited = resolve_sampling_params_with_defaults(&empty_params, &qwen_defaults);
        assert!(!inherited.is_pure_greedy());
        assert_eq!(inherited.temperature, 1.0);
        assert_eq!(inherited.top_p, 0.95);
        assert_eq!(inherited.top_k, 20);
        assert_eq!(inherited.repetition_penalty, 1.05);
        assert!(inherited.validate().is_ok());

        // Explicit temperature=0.0 forces strictly deterministic pure greedy,
        // even when the model's defaults set repetition_penalty != 1.0.
        let mut greedy_params = empty_params.clone();
        greedy_params.temperature = Some(0.0);
        let greedy = resolve_sampling_params_with_defaults(&greedy_params, &qwen_defaults);
        assert!(greedy.is_pure_greedy());
        assert_eq!(greedy.temperature, 0.0);
        assert_eq!(greedy.repetition_penalty, 1.0);

        // Model with do_sample=false keeps omitted requests greedy even if temperature > 0.
        let mut non_sample_defaults = qwen_defaults.clone();
        non_sample_defaults.do_sample = false;
        let mut non_sample_rep = non_sample_defaults;
        non_sample_rep.repetition_penalty = 1.0;
        let stays_greedy = resolve_sampling_params_with_defaults(&empty_params, &non_sample_rep);
        assert!(stays_greedy.is_pure_greedy());
        assert_eq!(stays_greedy.temperature, 0.0);

        // Explicit request overrides take precedence over model defaults.
        let mut override_params = empty_params;
        override_params.temperature = Some(0.7);
        override_params.top_k = Some(40);
        override_params.seed = Some(42);
        let overridden = resolve_sampling_params_with_defaults(&override_params, &qwen_defaults);
        assert!(!overridden.is_pure_greedy());
        assert_eq!(overridden.temperature, 0.7);
        assert_eq!(overridden.top_p, 0.95);
        assert_eq!(overridden.top_k, 40);
        assert_eq!(overridden.seed, 42);
    }
}
