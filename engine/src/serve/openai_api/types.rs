// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Core request/response types and the [`ServeEngine`] backend trait for the HTTP server.
//!
//! Decouples HTTP/SSE request routing from the concrete GPU runner so all control-plane
//! and streaming endpoints can be unit-tested against a mock engine without live hardware.
//!
//! Used by: `crate::serve::openai_api::{router, completions, mod}`, `crate::cli::serve`.
//! Calls: `crate::serve::openai_api::media::{MediaPayload, NormalizedMessage}`, `serde_json`.

use super::media::{MediaPayload, NormalizedMessage};
use crate::common::sampling_config::{SamplingDecimal, SamplingParamOverrides};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::atomic::AtomicBool;

/// Sampling and generation parameters passed to [`ServeEngine::generate_stream`].
#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub max_new_tokens: u32,
    pub temperature: Option<SamplingDecimal>,
    pub top_p: Option<SamplingDecimal>,
    pub top_k: Option<u32>,
    pub min_p: Option<SamplingDecimal>,
    pub repetition_penalty: Option<SamplingDecimal>,
    pub frequency_penalty: Option<SamplingDecimal>,
    pub presence_penalty: Option<SamplingDecimal>,
    pub logit_bias: Option<Vec<(u32, f32)>>,
    pub stop_token_ids: Vec<u32>,
    pub seed: Option<u64>,
    pub use_graph: Option<bool>,
    pub use_self_spec: Option<bool>,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
    /// Per-request override for persistent KV disk cache (`None` = inherit server saved default).
    pub use_disk_cache: Option<bool>,
    /// Optional validated multimodal payloads (`image_url`, `video`, `audio`, `pixel_values`, `mel`).
    pub media: Option<MediaPayload>,
}

impl GenerationParams {
    /// Convert HTTP request overrides into canonical `SamplingParamOverrides` (`Core Rule 2`).
    #[inline]
    pub fn to_sampling_overrides(&self) -> SamplingParamOverrides {
        SamplingParamOverrides {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
        }
    }

    /// Validate optional sampling fields (`temperature`, `top_p`, `min_p`, `repetition_penalty`,
    /// `frequency_penalty`, `presence_penalty`, `logit_bias`) so out-of-range or non-finite values
    /// fail fast with HTTP `400 invalid_sampling`.
    pub fn validate_sampling(&self) -> Result<(), String> {
        self.to_sampling_overrides().validate()?;
        if let Some(ref biases) = self.logit_bias {
            for &(token_id, bias) in biases {
                if !bias.is_finite() || !(-100.0..=100.0).contains(&bias) {
                    return Err(format!(
                        "logit_bias for token_id {} must be a finite number in [-100.0, 100.0]",
                        token_id
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Snapshot of persistent server-wide disk cache settings (`GET`/`POST /api/ckpt-config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CkptConfigSnapshot {
    pub default_enabled: bool,
    pub max_slots: usize,
    pub ckpt_dir: String,
    pub default_ckpt_dir: String,
    pub min_tokens: usize,
    pub restore_threads: usize,
    pub verify_restore: bool,
    pub active_slots: usize,
    pub prefs_path: String,
    #[serde(default)]
    pub chats_path: String,
}

impl Default for CkptConfigSnapshot {
    fn default() -> Self {
        Self {
            default_enabled: false,
            max_slots: 8,
            ckpt_dir: String::new(),
            default_ckpt_dir: String::new(),
            min_tokens: 4096,
            restore_threads: 5,
            verify_restore: true,
            active_slots: 0,
            prefs_path: String::new(),
            chats_path: String::new(),
        }
    }
}

/// Request body accepted by `POST /api/ckpt-config`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct UpdateCkptConfigRequest {
    pub default_enabled: Option<bool>,
    pub max_slots: Option<usize>,
    pub ckpt_dir: Option<String>,
}

/// Snapshot of live GPU/runtime configuration (`GET`/`POST /api/runtime-config` and `GET /api/status`).
///
/// Used by: `crate::serve::openai_api::{router, types}`, `crate::cli::serve::{engine, mod}`.
/// Calls: `crate::common::hardware_specs::DEFAULT_DISCRETE_COMPUTE_UNITS`, `serde`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimeConfigSnapshot {
    pub compute_units_override: Option<u32>,
    pub effective_compute_units: u32,
    pub auto_compute_units: u32,
    pub gpu_name: String,
}

impl Default for RuntimeConfigSnapshot {
    fn default() -> Self {
        let default_cus = crate::common::hardware_specs::DEFAULT_DISCRETE_COMPUTE_UNITS;
        Self {
            compute_units_override: None,
            effective_compute_units: default_cus,
            auto_compute_units: default_cus,
            gpu_name: String::new(),
        }
    }
}

/// Request body accepted by `POST /api/runtime-config`.
///
/// Accepts `compute_units` as JSON `null`, `"auto"`, `0` (reset to auto), or an integer /
/// numeric string in `1..=4096`.
///
/// Used by: `crate::serve::openai_api::router::ServeState::handle_update_runtime_config`,
/// `crate::cli::serve::engine::BitLockServeEngine::update_runtime_config`.
/// Calls: `crate::common::hardware_specs::parse_compute_units_spec`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct UpdateRuntimeConfigRequest {
    #[serde(default)]
    pub compute_units: Option<Value>,
}

impl UpdateRuntimeConfigRequest {
    /// Parse and validate the requested `compute_units` value into `Ok(None)` (`auto`) or `Ok(Some(n))`.
    ///
    /// Used by: `crate::cli::serve::engine::BitLockServeEngine::update_runtime_config` and unit tests.
    /// Calls: `crate::common::hardware_specs::parse_compute_units_spec`.
    pub fn parse_compute_units(&self) -> Result<Option<u32>, String> {
        match &self.compute_units {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(raw)) => {
                crate::common::hardware_specs::parse_compute_units_spec(raw)
            }
            Some(Value::Number(num)) => {
                if let Some(u) = num.as_u64() {
                    crate::common::hardware_specs::parse_compute_units_spec(&u.to_string())
                } else {
                    Err(format!(
                        "compute_units must be an integer in 1..={} or \"auto\"",
                        crate::common::hardware_specs::MAX_CONFIGURABLE_COMPUTE_UNITS
                    ))
                }
            }
            Some(_) => Err(format!(
                "compute_units must be an integer in 1..={} or \"auto\"",
                crate::common::hardware_specs::MAX_CONFIGURABLE_COMPUTE_UNITS
            )),
        }
    }
}

/// Completion statistics returned after a generation call finishes or aborts.
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub prefill_ms: f64,
    pub decode_tok_s: f64,
    /// One of `"stop"`, `"length"`, or `"abort"`.
    pub finish_reason: String,
    pub kv_cache_hit_tokens: u32,
}

/// Lock-free snapshot of active engine metadata exposed by `/api/status` and `/v1/models`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct EngineStatusSnapshot {
    pub loaded: bool,
    pub model_id: Option<String>,
    pub model_path: Option<String>,
    pub backend: Option<String>,
    pub max_seq_len: u32,
    pub kv_dtype: Option<String>,
    pub supported_kv_dtypes: Vec<String>,
    pub kv_bytes_per_token: u64,
    pub estimated_kv_vram_bytes: u64,
    pub weight_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub total_vram_bytes: u64,
    pub default_max_new_tokens: u32,
    pub supports_thinking: bool,
    pub supports_tools: bool,
    pub use_graph: bool,
    pub telemetry: Value,
    pub runtime_config: RuntimeConfigSnapshot,
}

/// Hot-swap parameters accepted by `POST /api/load`.
#[derive(Debug, Clone, Deserialize)]
pub struct LoadModelRequest {
    pub model: Option<String>,
    pub max_seq_len: Option<u32>,
    pub kv_dtype: Option<String>,
    pub use_graph: Option<bool>,
}

/// Compile-time dependency version info exposed by `/api/status`.
#[derive(Debug, Clone, Serialize)]
pub struct ServerVersions {
    pub bitlock: String,
    pub tokenizers: String,
    pub minijinja: String,
}

impl Default for ServerVersions {
    fn default() -> Self {
        Self {
            bitlock: crate::serve::BITLOCK_VERSION.to_string(),
            tokenizers: "vendored".to_string(),
            minijinja: "vendored".to_string(),
        }
    }
}

/// Abstract serving backend implemented by the live `bitlock --serve` runner and unit-test mocks.
pub trait ServeEngine: Send {
    /// Return rich JSON metadata entries for all discovered models (`GET /api/models`).
    fn list_models_rich(&self) -> Vec<Value>;

    /// Return OpenAI-compatible model entries (`GET /v1/models`).
    fn list_models_openai(&self) -> Vec<Value>;

    /// Return a fresh status snapshot after load/unload/generation.
    fn status_snapshot(&self) -> EngineStatusSnapshot;

    /// Render normalized chat messages (and optional OpenAI `tools`) to a prompt string.
    fn render_chat_prompt(
        &self,
        messages: &[NormalizedMessage],
        tools: Option<&Value>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String, String>;

    /// Snapshot current persisted KV disk cache defaults (`GET /api/ckpt-config`).
    fn ckpt_config_snapshot(&self) -> CkptConfigSnapshot {
        CkptConfigSnapshot::default()
    }

    /// Persist and hot-apply updated KV disk cache defaults (`POST /api/ckpt-config`).
    fn update_ckpt_config(
        &mut self,
        _req: &UpdateCkptConfigRequest,
    ) -> Result<CkptConfigSnapshot, String> {
        Err("checkpoint config updates are not supported by this engine".to_string())
    }

    /// Snapshot live GPU/runtime configuration (`GET /api/runtime-config`).
    fn runtime_config_snapshot(&self) -> RuntimeConfigSnapshot {
        RuntimeConfigSnapshot::default()
    }

    /// Validate, persist, and hot-apply live runtime configuration updates (`POST /api/runtime-config`).
    fn update_runtime_config(
        &mut self,
        _req: &UpdateRuntimeConfigRequest,
    ) -> Result<RuntimeConfigSnapshot, String> {
        Err("runtime config updates are not supported by this engine".to_string())
    }

    /// Snapshot persisted model directories (`GET /api/model-dirs`).
    fn model_dirs_snapshot(&self) -> Value {
        json!({ "model_dirs": [], "last_model_dir": "", "default_output_dir": "" })
    }

    /// Load saved UI chat conversations from the active disk-cache checkpoint directory (`GET /api/chats`).
    fn load_chats_json(&self) -> Result<Value, String> {
        Ok(json!({
            "version": 1,
            "threads": {},
            "activeThread": {},
            "exists": false,
            "path": "",
        }))
    }

    /// Atomically persist UI chat conversations into the active disk-cache checkpoint directory (`POST /api/chats`).
    fn save_chats_json(&mut self, _payload: &Value) -> Result<Value, String> {
        Err("chat persistence is not supported by this engine".to_string())
    }

    /// Add/remove model directory, persist, and rescan catalog (`POST /api/model-dirs`).
    fn update_model_dirs(&mut self, _req: &Value) -> Result<Value, String> {
        Err("model directory management is not supported by this engine".to_string())
    }

    /// Dynamically enumerate registered quantization options and per-source applicability (`GET /api/quant-options`).
    fn quant_options_snapshot(&self, _model_id: Option<&str>, _source_dir: Option<&str>) -> Value {
        json!({
            "source_models": [],
            "benchmark_status": "unbenchmarked",
            "benchmark_note": "No benchmark report loaded.",
            "recommended_formats": [],
            "groups": [],
            "formats": []
        })
    }

    /// Start an offline background `bitlock quantize-model` job (`POST /api/quantize`).
    fn start_quantize_job(&mut self, _req: &Value) -> Result<Value, String> {
        Err("quantization is not supported by this engine".to_string())
    }

    /// Snapshot background quantization job status (`GET /api/quantize/status`).
    fn quantize_job_status(&self) -> Value {
        json!({ "running": false })
    }

    /// Cancel an active background quantization job (`POST /api/quantize/cancel`).
    fn cancel_quantize_job(&mut self) -> Value {
        json!({ "cancelled": false })
    }

    /// Tokenize `text` into model token IDs.
    fn encode(&self, text: &str) -> Result<Vec<u32>, String>;

    /// Validate an extracted multimodal payload against the active model and backend before
    /// starting generation or emitting SSE headers (returns HTTP `400 invalid_media` on error).
    fn validate_media_payload(&self, _media: &MediaPayload) -> Result<(), String> {
        Ok(())
    }

    /// Validate sampling parameters (including `logit_bias` `token_id < vocab_size` and
    /// checkpoint-default resolution) before starting generation or emitting SSE headers
    /// (returns HTTP `400 invalid_sampling` on error).
    fn validate_sampling_params(&self, params: &GenerationParams) -> Result<(), String> {
        params.validate_sampling()
    }

    /// Generate tokens autoregressively, invoking `on_text` with each incrementally decoded UTF-8 delta.
    ///
    /// Returning `false` from `on_text` or setting `cancel` to `true` stops generation cleanly.
    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        params: &GenerationParams,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationStats, String>;

    /// Hot-swap or reload the active model (must drop old runner before allocating new VRAM).
    fn load_model(&mut self, req: &LoadModelRequest) -> Result<EngineStatusSnapshot, String>;

    /// Unload the active model and release GPU VRAM.
    fn unload_model(&mut self) -> EngineStatusSnapshot;
}
