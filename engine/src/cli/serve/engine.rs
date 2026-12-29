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
use crate::common::prng::next_fallback_sampling_seed;
use crate::runtime::model_runner::{BitLockModelRunner, FinishReason};
use crate::serve::kv_disk_cache::{
    default_ckpt_dir, is_completed_assistant_turn, DiskCkptConfig, DiskCkptManager, KvCacheDtype,
    KvGeometry, NoExtraState, RopeFingerprintInput, TurnMarkers, DEFAULT_MAX_SLOTS,
};
use crate::serve::model_metadata::{ModelMetadata, NativeKvDtype};
use crate::serve::openai_api::{
    decode_media_for_spec, CkptConfigSnapshot, EngineStatusSnapshot, GenerationParams,
    GenerationStats, LoadModelRequest, MediaPayload, NormalizedMessage, RuntimeConfigSnapshot,
    ServeEngine, UpdateCkptConfigRequest, UpdateRuntimeConfigRequest,
};
use crate::serve::tokenizer::{ChatMessage, ChatTemplateOptions, ModelTokenizer};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

struct ActiveLoadedModel {
    meta: ModelMetadata,
    tokenizer: ModelTokenizer,
    runner: BitLockModelRunner,
    ckpt: Option<DiskCkptManager>,
    ckpt_slot: Option<u64>,
    turn_markers: TurnMarkers,
    max_seq_len: u32,
    use_graph: bool,
    kv_geometry: Option<KvGeometry>,
}

impl ActiveLoadedModel {
    fn flush_and_stop_ckpt(&self) {
        if let Some(ref ckpt) = self.ckpt {
            ckpt.flush();
            ckpt.stop_worker();
        }
    }
}

/// Validate `logit_bias` token IDs against `vocab_size` and test full checkpoint-default resolution.
fn validate_runner_sampling_params(
    active: &ActiveLoadedModel,
    params: &GenerationParams,
) -> Result<(), String> {
    params.validate_sampling()?;
    if let Some(ref biases) = params.logit_bias {
        for &(token_id, _) in biases {
            if u64::from(token_id) >= active.meta.vocab_size {
                return Err(format!(
                    "logit_bias token_id {} out of range (vocab_size = {})",
                    token_id, active.meta.vocab_size
                ));
            }
        }
    }
    let overrides = params.to_sampling_overrides();
    let _ = active.meta.defaults.resolve_sampling_params(&overrides, 0)?;
    Ok(())
}

/// Validate and decode multimodal payloads against the loaded runner backend, frontends,
/// and dynamic `MediaPreprocessorSpec` (fails fast instead of silently dropping encoded media).
///
/// Used by: `BitLockServeEngine::validate_media_payload` and `BitLockServeEngine::generate_stream`.
/// Calls: `decode_media_for_spec`, `BitLockModelRunner::multimodal_frontend_flags`.
fn decode_runner_media_payload(
    active: &ActiveLoadedModel,
    media: &MediaPayload,
) -> Result<
    (
        Option<crate::next_gen_runtime::multimodal_vlm::VlmMediaInput>,
        Option<crate::next_gen_runtime::multimodal_audio::AudioMelInput>,
    ),
    String,
> {
    let (supports_mm, has_vlm, has_aud) = active.runner.multimodal_frontend_flags();
    let has_any_vision = !media.images.is_empty() || !media.videos.is_empty();
    let has_any_audio = !media.audios.is_empty();
    if (has_any_vision || has_any_audio) && !supports_mm {
        return Err("multimodal media inputs require the NextGenVulkan backend".to_string());
    }
    if has_any_vision && !has_vlm {
        return Err(
            "loaded model does not have a vision frontend for image/video inputs".to_string(),
        );
    }
    if has_any_audio && !has_aud {
        return Err("loaded model does not have an audio frontend for audio inputs".to_string());
    }
    decode_media_for_spec(media, &active.meta.media_preprocessor)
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
    gpu_name: String,
    auto_compute_units: u32,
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
        let (gpu_name, auto_compute_units) =
            crate::next_gen_runtime::vulkan_context::probe_default_gpu_compute_unit_info();
        let prefs_path = default_serve_prefs_path();
        let mut disk_cache_prefs = PersistedDiskCachePrefs::load_from(&prefs_path);
        // Apply CLI --compute-units override when explicitly provided; otherwise apply persisted preference.
        match cli.compute_units {
            Some(cli_cu_override) => {
                disk_cache_prefs.compute_units = cli_cu_override;
                crate::common::hardware_specs::set_vulkan_compute_units_override(cli_cu_override);
            }
            None => {
                crate::common::hardware_specs::set_vulkan_compute_units_override(
                    disk_cache_prefs.compute_units,
                );
            }
        }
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
            gpu_name,
            auto_compute_units,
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
            prev.flush_and_stop_ckpt();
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
        let ckpt_dtype = KvCacheDtype::from_str_name(runner.active_kv_dtype_name())
            .unwrap_or_else(|| match meta.native_kv_dtype {
                NativeKvDtype::Bf16 => KvCacheDtype::Bf16,
                NativeKvDtype::Fp16 => KvCacheDtype::Fp16,
                NativeKvDtype::Fp32 => KvCacheDtype::Fp32,
            });
        let turn_markers = build_turn_markers(&tokenizer);
        let (kv_geometry, ckpt) = if let Some(geom) = runner.kv_cache_geometry() {
            let kv_geom =
                KvGeometry::native(geom.num_layers, geom.num_kv_heads, geom.head_dim, ckpt_dtype);
            let ckpt_cfg = DiskCkptConfig {
                dir: self.cli.ckpt_dir.clone(),
                max_slots: self.cli.max_slots,
                min_tokens: self.cli.min_tokens,
                restore_threads: self.cli.restore_threads,
                verify_restore: self.cli.verify_restore,
                allow_sibling_models: crate::serve::kv_disk_cache::allow_sibling_models_from_env(),
            };
            let rope = RopeFingerprintInput::from_theta_f32_bits(geom.rope_theta_bits);
            let mgr = DiskCkptManager::new(ckpt_cfg, model_dir, kv_geom, rope, turn_markers.clone());
            mgr.scan();
            mgr.start_worker();
            (Some(kv_geom), Some(mgr))
        } else {
            (None, None)
        };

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
            active.flush_and_stop_ckpt();
        }
    }

    fn canonical_dir_key(path: &Path) -> String {
        let canon = crate::serve::fs_browser::strip_windows_verbatim_prefix(
            &std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        );
        let raw = canon.to_string_lossy().into_owned();
        if cfg!(target_os = "windows") {
            raw.to_ascii_lowercase()
        } else {
            raw
        }
    }

    fn add_model_dir_entry(&mut self, raw: &str) -> Result<(), String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let p = PathBuf::from(trimmed);
        if !p.is_dir() {
            return Err(format!("directory does not exist: '{}'", p.display()));
        }
        let canon = crate::serve::fs_browser::strip_windows_verbatim_prefix(
            &std::fs::canonicalize(&p).unwrap_or(p),
        );
        let canon_key = Self::canonical_dir_key(&canon);
        if !self
            .cli
            .models_dirs
            .iter()
            .any(|existing| Self::canonical_dir_key(existing) == canon_key)
        {
            self.cli.models_dirs.push(canon.clone());
        }
        self.disk_cache_prefs.last_model_dir = canon.to_string_lossy().into_owned();
        Ok(())
    }
    fn chats_file_path(ckpt_dir: &str) -> PathBuf {
        let trimmed = ckpt_dir.trim();
        let base = if trimmed.is_empty() {
            default_ckpt_dir()
        } else {
            PathBuf::from(trimmed)
        };
        base.join("chats.json")
    }

    fn load_chats_from_path(path: &Path) -> Result<Value, String> {
        let path_str = path.to_string_lossy().into_owned();
        if !path.exists() {
            return Ok(json!({
                "version": 1,
                "threads": {},
                "activeThread": {},
                "exists": false,
                "path": path_str,
            }));
        }
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed reading chats file '{}': {}", path.display(), e))?;
        let val: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("failed parsing chats file '{}': {}", path.display(), e))?;
        let obj = val.as_object();
        let threads = obj
            .and_then(|o| o.get("threads"))
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));
        let active_thread = obj
            .and_then(|o| o.get("activeThread"))
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));
        Ok(json!({
            "version": 1,
            "threads": threads,
            "activeThread": active_thread,
            "exists": true,
            "path": path_str,
        }))
    }

    fn save_chats_to_path(path: &Path, payload: &Value) -> Result<Value, String> {
        let Some(obj) = payload.as_object() else {
            return Err("chats payload must be a JSON object".to_string());
        };
        let Some(threads) = obj.get("threads").filter(|v| v.is_object()) else {
            return Err("chats payload missing 'threads' object".to_string());
        };
        let active_thread = obj
            .get("activeThread")
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| format!("invalid chats file path '{}'", path.display()))?;
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating chats directory '{}': {}", parent.display(), e))?;
        let out_obj = json!({
            "version": 1,
            "threads": threads,
            "activeThread": active_thread,
        });
        let bytes = serde_json::to_vec(&out_obj)
            .map_err(|e| format!("failed serializing chats JSON: {}", e))?;
        let tmp_name = format!("chats.json.tmp.{}", std::process::id());
        let tmp_path = parent.join(tmp_name);
        std::fs::write(&tmp_path, &bytes)
            .map_err(|e| format!("failed writing temp chats file '{}': {}", tmp_path.display(), e))?;
        if let Err(err) = std::fs::rename(&tmp_path, path) {
            // Windows does not always overwrite existing targets via rename; retry after remove.
            let _ = std::fs::remove_file(path);
            if let Err(err2) = std::fs::rename(&tmp_path, path) {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(format!(
                    "failed saving chats file '{}' ({}; retry: {})",
                    path.display(),
                    err,
                    err2
                ));
            }
        }
        Ok(json!({
            "ok": true,
            "version": 1,
            "path": path.to_string_lossy(),
        }))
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
                    "source_dtype": m.source_dtype,
                    "source_dtypes": m.source_dtypes,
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
                        "frequency_penalty": m.defaults.frequency_penalty,
                        "presence_penalty": m.defaults.presence_penalty,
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
                    "media_preprocessor": m.media_preprocessor,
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
        let runtime_config = self.runtime_config_snapshot();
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
                runtime_config,
                ..Default::default()
            };
        };
        let info = active.runner.info();
        let backend_name = match info.active_backend as u8 {
            BITLOCK_BACKEND_VULKAN => "vulkan",
            BITLOCK_BACKEND_HIP => "hip",
            _ => "unknown",
        };
        let kv_bytes_per_tok = active
            .kv_geometry
            .and_then(|g| g.tok_record_bytes())
            .map(|b| b as u64)
            .unwrap_or(active.meta.kv_bytes_per_token);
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
                "ckpt_slots": active.ckpt.as_ref().map(|c| c.slot_count()).unwrap_or(0),
                "self_spec": active.runner.use_self_spec(),
            }),
            runtime_config,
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
            active_slots: self
                .active
                .as_ref()
                .and_then(|a| a.ckpt.as_ref())
                .map(|c| c.slot_count())
                .unwrap_or(0),
            prefs_path: self.prefs_path.to_string_lossy().into_owned(),
            chats_path: Self::chats_file_path(&self.disk_cache_prefs.ckpt_dir)
                .to_string_lossy()
                .into_owned(),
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
                active.flush_and_stop_ckpt();
                if let (Some(geom), Some(kv_geom)) =
                    (active.runner.kv_cache_geometry(), active.kv_geometry)
                {
                    let ckpt_cfg = DiskCkptConfig {
                        dir: self.cli.ckpt_dir.clone(),
                        max_slots: self.cli.max_slots,
                        min_tokens: self.cli.min_tokens,
                        restore_threads: self.cli.restore_threads,
                        verify_restore: self.cli.verify_restore,
                        allow_sibling_models:
                            crate::serve::kv_disk_cache::allow_sibling_models_from_env(),
                    };
                    let rope = RopeFingerprintInput::from_theta_f32_bits(geom.rope_theta_bits);
                    let new_ckpt = DiskCkptManager::new(
                        ckpt_cfg,
                        &active.meta.path,
                        kv_geom,
                        rope,
                        active.turn_markers.clone(),
                    );
                    new_ckpt.scan();
                    new_ckpt.start_worker();
                    active.ckpt = Some(new_ckpt);
                } else {
                    active.ckpt = None;
                }
                active.ckpt_slot = None;
            }
        }
        Ok(self.ckpt_config_snapshot())
    }

    fn runtime_config_snapshot(&self) -> RuntimeConfigSnapshot {
        let compute_units_override =
            crate::common::hardware_specs::vulkan_compute_units_override();
        let effective_compute_units =
            crate::common::hardware_specs::effective_vulkan_compute_units(self.auto_compute_units);
        RuntimeConfigSnapshot {
            compute_units_override,
            effective_compute_units,
            auto_compute_units: self.auto_compute_units,
            gpu_name: self.gpu_name.clone(),
        }
    }

    fn update_runtime_config(
        &mut self,
        req: &UpdateRuntimeConfigRequest,
    ) -> Result<RuntimeConfigSnapshot, String> {
        let parsed = req.parse_compute_units()?;
        let mut next = self.disk_cache_prefs.clone();
        next.compute_units = parsed;
        next.save_to(&self.prefs_path)?;
        self.disk_cache_prefs = next;
        crate::common::hardware_specs::set_vulkan_compute_units_override(parsed);
        if let Some(ref mut active) = self.active {
            active.runner.invalidate_cached_decode_graphs();
        }
        Ok(self.runtime_config_snapshot())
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
            if add_raw.trim().is_empty() {
                return Err("directory path cannot be empty".to_string());
            }
            self.add_model_dir_entry(add_raw)?;
        }
        if let Some(add_arr) = req.get("add_dirs").and_then(Value::as_array) {
            for item in add_arr {
                if let Some(raw) = item.as_str() {
                    self.add_model_dir_entry(raw)?;
                }
            }
        }
        if let Some(rm_raw) = req.get("remove_dir").and_then(Value::as_str) {
            let trimmed = rm_raw.trim();
            if !trimmed.is_empty() {
                let rm_key = Self::canonical_dir_key(Path::new(trimmed));
                self.cli.models_dirs.retain(|p| {
                    let p_raw = p.to_string_lossy();
                    if p_raw == trimmed {
                        return false;
                    }
                    Self::canonical_dir_key(p) != rm_key
                });
                let last_trimmed = self.disk_cache_prefs.last_model_dir.trim();
                let last_matches = !last_trimmed.is_empty()
                    && (last_trimmed == trimmed
                        || Self::canonical_dir_key(Path::new(last_trimmed)) == rm_key);
                if last_matches {
                    self.disk_cache_prefs.last_model_dir = self
                        .cli
                        .models_dirs
                        .last()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                }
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

    fn load_chats_json(&self) -> Result<Value, String> {
        let path = Self::chats_file_path(&self.disk_cache_prefs.ckpt_dir);
        Self::load_chats_from_path(&path)
    }

    fn save_chats_json(&mut self, payload: &Value) -> Result<Value, String> {
        let path = Self::chats_file_path(&self.disk_cache_prefs.ckpt_dir);
        Self::save_chats_to_path(&path, payload)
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
        let _ = decode_runner_media_payload(active, media)?;
        Ok(())
    }

    fn validate_sampling_params(&self, params: &GenerationParams) -> Result<(), String> {
        let Some(active) = self.active.as_ref() else {
            return params.validate_sampling();
        };
        validate_runner_sampling_params(active, params)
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
            decode_runner_media_payload(active, media)?
        } else {
            (None, None)
        };
        let has_media = vlm_media.is_some() || audio_mel.is_some();
        validate_runner_sampling_params(active, params)?;
        let overrides = params.to_sampling_overrides();
        let sampling = active
            .meta
            .defaults
            .resolve_sampling_params(&overrides, next_fallback_sampling_seed())?;

        let use_disk_cache = !has_media
            && params
                .use_disk_cache
                .unwrap_or(self.disk_cache_prefs.default_enabled);

        // Check persistent KV disk cache for an exact committed prefix (never double-step token M-1
        // and never reuse a diverged slot suffix on edited turns).
        let mut kv_prefix_len = 0u32;
        if use_disk_cache {
            if let (Some(ckpt), Some(kv_geom)) = (active.ckpt.as_ref(), active.kv_geometry) {
                if ckpt.enabled() && prompt_ids.len() > ckpt.config().min_tokens {
                    if let Some((slot, matched_len)) = ckpt.find_best_prefix(prompt_ids, &[]) {
                        let exact_committed = ckpt
                            .committed_ids_of(slot)
                            .map(|ids| ids.len() == matched_len)
                            .unwrap_or(false);
                        if exact_committed && matched_len > 0 && matched_len < prompt_ids.len() {
                            let kv_access = RunnerKvAccess::new(&active.runner, &kv_geom);
                            let mut no_state = NoExtraState;
                            if let Ok(outcome) = ckpt.restore(slot, &kv_access, &mut no_state) {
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
            }
        }

        let mut eos_ids: Vec<u32> = active.tokenizer.eos_token_ids().to_vec();
        for &stop_id in &params.stop_token_ids {
            if !eos_ids.contains(&stop_id) {
                eos_ids.push(stop_id);
            }
        }
        let use_graph = params.use_graph.unwrap_or(active.use_graph);
        let mut stream_dec = active.tokenizer.new_streaming_decoder(true);
        let mut callback_aborted = false;

        let res = active.runner.generate_with_sampling_stream(
            prompt_ids,
            kv_prefix_len,
            params.max_new_tokens,
            &eos_ids,
            use_graph,
            params.use_self_spec,
            &sampling,
            params.logit_bias.as_deref(),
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
        )?;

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
        {
            if let (Some(ckpt), Some(kv_geom)) = (active.ckpt.as_ref(), active.kv_geometry) {
                if ckpt.enabled() {
                    let mut history =
                        Vec::with_capacity(prompt_ids.len() + res.generated_tokens.len());
                    history.extend_from_slice(prompt_ids);
                    history.extend_from_slice(&res.generated_tokens);
                    let kv_populated_len = history.len().saturating_sub(1);
                    let next_tok = res.generated_tokens.last().copied();
                    if kv_populated_len >= ckpt.config().min_tokens
                        && is_completed_assistant_turn(
                            &history,
                            prompt_ids.len(),
                            true,
                            &active.turn_markers,
                        )
                    {
                        let kv_access = RunnerKvAccess::new(&active.runner, &kv_geom);
                        let no_state = NoExtraState;
                        active.ckpt_slot = ckpt.schedule_persist(
                            active.ckpt_slot,
                            &kv_access,
                            &no_state,
                            &history[..kv_populated_len],
                            next_tok,
                            &[],
                        );
                    }
                }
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
            prev.flush_and_stop_ckpt();
            drop(prev);
        }
        self.status_snapshot()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::sampling_config::{CheckpointSamplingDefaults, SamplingDecimal};

    #[test]
    fn resolve_sampling_params_autoloads_model_defaults_and_honors_explicit_greedy() {
        let qwen_defaults = CheckpointSamplingDefaults {
            temperature: SamplingDecimal::ONE,
            top_p: SamplingDecimal::new(95, 2),
            top_k: 20,
            min_p: SamplingDecimal::ZERO,
            repetition_penalty: SamplingDecimal::new(105, 2),
            frequency_penalty: SamplingDecimal::ZERO,
            presence_penalty: SamplingDecimal::new(15, 1),
            max_new_tokens: 512,
            bos_token_id: Some(248044),
            eos_token_ids: vec![248046, 248044],
            pad_token_id: Some(248044),
            do_sample: true,
            sources: Default::default(),
            source_tier_mask: 0,
        };
        let empty_params = GenerationParams {
            max_new_tokens: 64,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            stop_token_ids: Vec::new(),
            seed: None,
            use_graph: None,
            use_self_spec: None,
            enable_thinking: false,
            reasoning_effort: None,
            use_disk_cache: None,
            media: None,
        };

        // Omitted fields inherit the loaded model's non-greedy defaults (1.0 / 0.95 / 20 / pres=1.5).
        let inherited = qwen_defaults
            .resolve_sampling_params(&empty_params.to_sampling_overrides(), 99)
            .unwrap();
        assert!(!inherited.is_pure_greedy());
        assert_eq!(inherited.temperature, SamplingDecimal::ONE);
        assert_eq!(inherited.top_p, SamplingDecimal::new(95, 2));
        assert_eq!(inherited.top_k, 20);
        assert_eq!(inherited.repetition_penalty, SamplingDecimal::new(105, 2));
        assert_eq!(inherited.presence_penalty, SamplingDecimal::new(15, 1));
        assert_eq!(inherited.seed, 99);

        // Explicit temperature=0.0 forces strictly deterministic pure greedy, neutralizing
        // omitted checkpoint penalties (repetition_penalty=1.0, presence_penalty=0.0).
        let mut greedy_params = empty_params.clone();
        greedy_params.temperature = Some(SamplingDecimal::ZERO);
        let greedy = qwen_defaults
            .resolve_sampling_params(&greedy_params.to_sampling_overrides(), 99)
            .unwrap();
        assert!(greedy.is_pure_greedy());
        assert_eq!(greedy.temperature, SamplingDecimal::ZERO);
        assert_eq!(greedy.repetition_penalty, SamplingDecimal::ONE);
        assert_eq!(greedy.presence_penalty, SamplingDecimal::ZERO);

        // Model with do_sample=false keeps omitted requests greedy even if temperature > 0.
        let mut non_sample_defaults = qwen_defaults.clone();
        non_sample_defaults.do_sample = false;
        non_sample_defaults.repetition_penalty = SamplingDecimal::ONE;
        non_sample_defaults.presence_penalty = SamplingDecimal::ZERO;
        let stays_greedy = non_sample_defaults
            .resolve_sampling_params(&empty_params.to_sampling_overrides(), 99)
            .unwrap();
        assert!(stays_greedy.is_pure_greedy());
        assert_eq!(stays_greedy.temperature, SamplingDecimal::ZERO);

        // Explicit request overrides take precedence over model defaults.
        let mut override_params = empty_params;
        override_params.temperature = Some(SamplingDecimal::new(7, 1));
        override_params.top_k = Some(40);
        override_params.frequency_penalty = Some(SamplingDecimal::new(25, 2));
        override_params.seed = Some(42);
        let overridden = qwen_defaults
            .resolve_sampling_params(&override_params.to_sampling_overrides(), 99)
            .unwrap();
        assert!(!overridden.is_pure_greedy());
        assert_eq!(overridden.temperature, SamplingDecimal::new(7, 1));
        assert_eq!(overridden.top_p, SamplingDecimal::new(95, 2));
        assert_eq!(overridden.top_k, 40);
        assert_eq!(overridden.frequency_penalty, SamplingDecimal::new(25, 2));
        assert_eq!(overridden.seed, 42);
    }

    #[test]
    fn chats_json_roundtrip_missing_and_validation() {
        let base = std::env::temp_dir().join(format!(
            "bitlock_chats_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let path = BitLockServeEngine::chats_file_path(&base.to_string_lossy());
        let missing = BitLockServeEngine::load_chats_from_path(&path).expect("load missing");
        assert_eq!(missing["exists"], false);
        assert_eq!(missing["threads"], json!({}));

        assert!(BitLockServeEngine::save_chats_to_path(&path, &json!("bad")).is_err());
        assert!(BitLockServeEngine::save_chats_to_path(&path, &json!({})).is_err());

        let payload = json!({
            "threads": {
                "m1": [{ "id": "t1", "title": "Hello", "messages": [{ "role": "user", "content": "hi" }] }]
            },
            "activeThread": { "m1": "t1" }
        });
        let saved = BitLockServeEngine::save_chats_to_path(&path, &payload).expect("save chats");
        assert_eq!(saved["ok"], true);
        assert!(path.is_file());

        let loaded = BitLockServeEngine::load_chats_from_path(&path).expect("reload chats");
        assert_eq!(loaded["exists"], true);
        assert_eq!(loaded["threads"]["m1"][0]["title"], "Hello");
        assert_eq!(loaded["activeThread"]["m1"], "t1");

        let _ = std::fs::remove_dir_all(&base);
    }
}
