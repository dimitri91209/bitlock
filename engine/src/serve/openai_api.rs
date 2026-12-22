// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OpenAI-compatible HTTP/SSE request router and control-plane API (`bitlock --serve`).
//!
//! Decouples HTTP framing (`crate::serve::http`) and output framing (`crate::serve::tool_parser`)
//! from the concrete GPU runner behind the [`ServeEngine`] trait so every endpoint, normalization
//! rule, stop-sequence lookahead, `<think>` split, tool-call parse, context-overflow `400`,
//! lock-free `/api/stop`, and disconnect abort can be integration-tested over `127.0.0.1:0`
//! with or without a live GPU checkpoint.
//!
//! Used by: `crate::cli::commands_serve`.
//! Calls: `crate::serve::http`, `crate::serve::tool_parser`, `serde_json`.

use crate::serve::http::{check_api_key, HttpRequest, HttpResponse, SseWriter};
use crate::serve::tool_parser::{
    parse_tool_calls, StopSequenceBuffer, ThinkSplitter, ToolCallFamily,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_completion_id(prefix: &str) -> String {
    let seq = NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
    format!("{}-{}-{}", prefix, unix_timestamp_secs(), seq)
}

/// Normalized chat message ready to pass to `minijinja` chat templates.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NormalizedMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
}

/// Normalize one OpenAI `messages[i]` JSON object.
///
/// - Accepts `content` as plain string, `null`, or multimodal array of parts
///   (`[{"type":"text","text":"..."}]`, extracting text parts cleanly).
/// - Maps `"role": "developer"` to `"system"` for Jinja template compatibility.
/// - Preserves `"role": "tool"`, `tool_call_id`, `name`, and `assistant.tool_calls`.
pub fn normalize_messages(raw: &Value) -> Result<Vec<NormalizedMessage>, String> {
    let arr = raw
        .as_array()
        .ok_or_else(|| "'messages' must be an array".to_string())?;
    if arr.is_empty() {
        return Err("'messages' must not be empty".to_string());
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, msg) in arr.iter().enumerate() {
        let obj = msg
            .as_object()
            .ok_or_else(|| format!("messages[{}] must be an object", idx))?;
        let raw_role = obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("messages[{}] missing string 'role'", idx))?
            .trim();
        let role = if raw_role.eq_ignore_ascii_case("developer") {
            "system".to_string()
        } else {
            raw_role.to_ascii_lowercase()
        };

        let content = match obj.get("content") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut joined = String::new();
                for part in parts {
                    if let Some(pobj) = part.as_object() {
                        let ptype = pobj.get("type").and_then(Value::as_str).unwrap_or("text");
                        if ptype == "text" || ptype == "input_text" {
                            if let Some(txt) = pobj.get("text").and_then(Value::as_str) {
                                joined.push_str(txt);
                            }
                        }
                    } else if let Some(txt) = part.as_str() {
                        joined.push_str(txt);
                    }
                }
                joined
            }
            Some(other) => {
                return Err(format!(
                    "messages[{}].content must be string, array, or null (got {})",
                    idx, other
                ));
            }
        };

        let name = obj.get("name").and_then(Value::as_str).map(String::from);
        let tool_call_id = obj
            .get("tool_call_id")
            .and_then(Value::as_str)
            .map(String::from);
        let tool_calls = obj.get("tool_calls").cloned();

        out.push(NormalizedMessage {
            role,
            content,
            name,
            tool_call_id,
            tool_calls,
        });
    }
    Ok(out)
}

/// Extract stop sequences from OpenAI `stop` (string, array of strings, or null).
pub fn parse_stop_sequences(val: Option<&Value>) -> Result<Vec<String>, String> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            if s.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![s.clone()])
            }
        }
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item
                    .as_str()
                    .ok_or_else(|| "'stop' array elements must be strings".to_string())?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        Some(_) => Err("'stop' must be a string or array of strings".to_string()),
    }
}

/// Sampling and generation parameters passed to [`ServeEngine::generate_stream`].
#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub max_new_tokens: u32,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub use_graph: Option<bool>,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
    /// Per-request override for persistent KV disk cache (`None` = inherit server saved default).
    pub use_disk_cache: Option<bool>,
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
            bitlock: env!("CARGO_PKG_VERSION").to_string(),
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

    /// Snapshot persisted model directories (`GET /api/model-dirs`).
    fn model_dirs_snapshot(&self) -> Value {
        json!({ "model_dirs": [], "last_model_dir": "", "default_output_dir": "" })
    }

    /// Add/remove model directory, persist, and rescan catalog (`POST /api/model-dirs`).
    fn update_model_dirs(&mut self, _req: &Value) -> Result<Value, String> {
        Err("model directory management is not supported by this engine".to_string())
    }

    /// Dynamically enumerate registered quantization options and per-source applicability (`GET /api/quant-options`).
    fn quant_options_snapshot(&self, _model_id: Option<&str>, _source_dir: Option<&str>) -> Value {
        json!({ "source_models": [], "groups": [], "formats": [] })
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

/// Shared lock-free control plane + queued runner mutex passed to every HTTP handler thread.
pub struct ServeState {
    runner: Mutex<Box<dyn ServeEngine>>,
    status_cache: Mutex<EngineStatusSnapshot>,
    models_cache: Mutex<Vec<Value>>,
    openai_models_cache: Mutex<Vec<Value>>,
    cancel_flag: Arc<AtomicBool>,
    busy: AtomicBool,
    queue_depth: AtomicUsize,
    api_key: Option<String>,
    versions: ServerVersions,
    ui_html: &'static str,
}

impl ServeState {
    /// Construct shared server state around a `ServeEngine` implementation and embedded HTML UI.
    pub fn new(
        engine: Box<dyn ServeEngine>,
        api_key: Option<String>,
        versions: ServerVersions,
        ui_html: &'static str,
    ) -> Arc<Self> {
        let snap = engine.status_snapshot();
        let rich = engine.list_models_rich();
        let oai = engine.list_models_openai();
        Arc::new(Self {
            runner: Mutex::new(engine),
            status_cache: Mutex::new(snap),
            models_cache: Mutex::new(rich),
            openai_models_cache: Mutex::new(oai),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            busy: AtomicBool::new(false),
            queue_depth: AtomicUsize::new(0),
            api_key: api_key.filter(|s| !s.is_empty()),
            versions,
            ui_html,
        })
    }

    fn refresh_caches(&self, engine: &dyn ServeEngine) {
        let snap = engine.status_snapshot();
        let rich = engine.list_models_rich();
        let oai = engine.list_models_openai();
        if let Ok(mut g) = self.status_cache.lock() {
            *g = snap;
        }
        if let Ok(mut g) = self.models_cache.lock() {
            *g = rich;
        }
        if let Ok(mut g) = self.openai_models_cache.lock() {
            *g = oai;
        }
    }

    /// Trigger immediate lock-free cancellation of the active turn (never touches the runner mutex).
    pub fn request_stop(&self) -> bool {
        self.cancel_flag.store(true, Ordering::Release);
        self.busy.load(Ordering::Acquire)
    }

    /// Dispatch one parsed HTTP/1.1 request onto the open client `TcpStream`.
    pub fn handle_request(&self, req: HttpRequest, mut stream: TcpStream) {
        if req.method == "OPTIONS" {
            let _ = HttpResponse::cors_preflight().write_to(&mut stream);
            return;
        }

        // Public endpoints (never blocked by runner lock, never require API key).
        if req.method == "GET" && req.path == "/health" {
            let resp = HttpResponse::json(200, &json!({ "status": "ok" }));
            let _ = resp.write_to(&mut stream);
            return;
        }
        if req.method == "GET" && (req.path == "/" || req.path == "/index.html") {
            let resp = HttpResponse::html(200, self.ui_html);
            let _ = resp.write_to(&mut stream);
            return;
        }

        // Optional Bearer API-key check for all API endpoints.
        if !check_api_key(&req, self.api_key.as_deref()) {
            let resp = HttpResponse::openai_error(
                401,
                "invalid or missing Bearer API key",
                "authentication_error",
                Some("invalid_api_key"),
            );
            let _ = resp.write_to(&mut stream);
            return;
        }

        match (req.method.as_str(), req.path.as_str()) {
            ("POST", "/api/stop") => {
                let was_busy = self.request_stop();
                let resp = HttpResponse::json(
                    200,
                    &json!({
                        "status": "stopping",
                        "was_busy": was_busy,
                    }),
                );
                let _ = resp.write_to(&mut stream);
            }
            ("GET", "/api/status") => {
                let snap = self
                    .status_cache
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let payload = json!({
                    "loaded": snap.loaded,
                    "model_id": snap.model_id,
                    "model_path": snap.model_path,
                    "backend": snap.backend,
                    "max_seq_len": snap.max_seq_len,
                    "kv_dtype": snap.kv_dtype,
                    "supported_kv_dtypes": snap.supported_kv_dtypes,
                    "kv_bytes_per_token": snap.kv_bytes_per_token,
                    "estimated_kv_vram_bytes": snap.estimated_kv_vram_bytes,
                    "weight_vram_bytes": snap.weight_vram_bytes,
                    "default_max_new_tokens": snap.default_max_new_tokens,
                    "supports_thinking": snap.supports_thinking,
                    "supports_tools": snap.supports_tools,
                    "use_graph": snap.use_graph,
                    "telemetry": snap.telemetry,
                    "busy": self.busy.load(Ordering::Acquire),
                    "queue_depth": self.queue_depth.load(Ordering::Acquire),
                    "cancel_requested": self.cancel_flag.load(Ordering::Acquire),
                    "versions": self.versions,
                });
                let _ = HttpResponse::json(200, &payload).write_to(&mut stream);
            }
            ("GET", "/api/models") => {
                let models = self
                    .models_cache
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let _ = HttpResponse::json(200, &json!({ "models": models })).write_to(&mut stream);
            }
            ("GET", "/v1/models") => {
                let data = self
                    .openai_models_cache
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let _ = HttpResponse::json(
                    200,
                    &json!({
                        "object": "list",
                        "data": data,
                    }),
                )
                .write_to(&mut stream);
            }
            ("GET", path) if path.starts_with("/v1/models/") => {
                let raw_id = &path["/v1/models/".len()..];
                let decoded_id = percent_decode(raw_id);
                let data = self
                    .openai_models_cache
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                if let Some(entry) = data
                    .into_iter()
                    .find(|m| m.get("id").and_then(Value::as_str) == Some(decoded_id.as_str()))
                {
                    let _ = HttpResponse::json(200, &entry).write_to(&mut stream);
                } else {
                    let _ = HttpResponse::openai_error(
                        404,
                        &format!("model '{}' not found", decoded_id),
                        "invalid_request_error",
                        Some("model_not_found"),
                    )
                    .write_to(&mut stream);
                }
            }
            ("POST", "/api/load") => self.handle_load(&req, &mut stream),
            ("POST", "/api/unload") => self.handle_unload(&mut stream),
            ("GET", "/api/ckpt-config") => self.handle_get_ckpt_config(&mut stream),
            ("POST", "/api/ckpt-config") => self.handle_update_ckpt_config(&req, &mut stream),
            ("GET", "/api/model-dirs") => self.handle_get_model_dirs(&mut stream),
            ("POST", "/api/model-dirs") => self.handle_update_model_dirs(&req, &mut stream),
            ("GET", "/api/quant-options") => self.handle_get_quant_options(&req, &mut stream),
            ("POST", "/api/quantize") => self.handle_start_quantize(&req, &mut stream),
            ("GET", "/api/quantize/status") => self.handle_quantize_status(&mut stream),
            ("POST", "/api/quantize/cancel") => self.handle_quantize_cancel(&mut stream),
            ("POST", "/v1/chat/completions") => self.handle_chat_completions(&req, stream),
            ("POST", "/v1/completions") => self.handle_completions(&req, stream),
            _ => {
                let _ = HttpResponse::openai_error(
                    404,
                    &format!("route '{} {}' not found", req.method, req.path),
                    "invalid_request_error",
                    Some("not_found"),
                )
                .write_to(&mut stream);
            }
        }
    }

    fn handle_load(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let load_req: LoadModelRequest = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(e) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &format!("invalid /api/load JSON: {}", e),
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(stream);
                return;
            }
        };
        self.request_stop();
        let mut engine = match self.runner.lock() {
            Ok(g) => g,
            Err(_) => {
                let _ = HttpResponse::openai_error(
                    500,
                    "runner lock poisoned",
                    "server_error",
                    None,
                )
                .write_to(stream);
                return;
            }
        };
        match engine.load_model(&load_req) {
            Ok(snap) => {
                self.refresh_caches(&**engine);
                self.cancel_flag.store(false, Ordering::Release);
                let _ = HttpResponse::json(200, &json!({ "status": "loaded", "engine": snap }))
                    .write_to(stream);
            }
            Err(msg) => {
                self.refresh_caches(&**engine);
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("load_failed"),
                )
                .write_to(stream);
            }
        }
    }

    fn handle_get_ckpt_config(&self, stream: &mut TcpStream) {
        let Ok(engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        let snap_val = serde_json::to_value(engine.ckpt_config_snapshot()).unwrap_or(Value::Null);
        let _ = HttpResponse::json(200, &snap_val).write_to(stream);
    }

    fn handle_update_ckpt_config(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let upd: UpdateCkptConfigRequest = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(e) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &format!("invalid /api/ckpt-config JSON: {}", e),
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(stream);
                return;
            }
        };
        let Ok(mut engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        match engine.update_ckpt_config(&upd) {
            Ok(snap) => {
                self.refresh_caches(&**engine);
                let snap_val = serde_json::to_value(&snap).unwrap_or(Value::Null);
                let _ = HttpResponse::json(200, &snap_val).write_to(stream);
            }
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_ckpt_config"),
                )
                .write_to(stream);
            }
        }
    }

    fn query_param(query: Option<&str>, key: &str) -> Option<String> {
        let q = query?;
        for pair in q.split('&') {
            let (k, v) = pair.split_once('=')?;
            if k == key {
                return Some(percent_decode(&v.replace('+', " ")));
            }
        }
        None
    }

    fn handle_get_model_dirs(&self, stream: &mut TcpStream) {
        let Ok(engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        let _ = HttpResponse::json(200, &engine.model_dirs_snapshot()).write_to(stream);
    }

    fn handle_update_model_dirs(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let body: Value = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(e) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &format!("invalid /api/model-dirs JSON: {}", e),
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(stream);
                return;
            }
        };
        let Ok(mut engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        match engine.update_model_dirs(&body) {
            Ok(resp) => {
                self.refresh_caches(&**engine);
                let _ = HttpResponse::json(200, &resp).write_to(stream);
            }
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_model_dir"),
                )
                .write_to(stream);
            }
        }
    }

    fn handle_get_quant_options(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let model_id = Self::query_param(req.query.as_deref(), "model");
        let source_dir = Self::query_param(req.query.as_deref(), "source_dir");
        let Ok(engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        let snap = engine.quant_options_snapshot(model_id.as_deref(), source_dir.as_deref());
        let _ = HttpResponse::json(200, &snap).write_to(stream);
    }

    fn handle_start_quantize(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let body: Value = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(e) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &format!("invalid /api/quantize JSON: {}", e),
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(stream);
                return;
            }
        };
        let Ok(mut engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        match engine.start_quantize_job(&body) {
            Ok(resp) => {
                let _ = HttpResponse::json(202, &resp).write_to(stream);
            }
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_quantize_request"),
                )
                .write_to(stream);
            }
        }
    }

    fn handle_quantize_status(&self, stream: &mut TcpStream) {
        let Ok(engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        let _ = HttpResponse::json(200, &engine.quantize_job_status()).write_to(stream);
    }

    fn handle_quantize_cancel(&self, stream: &mut TcpStream) {
        let Ok(mut engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        let _ = HttpResponse::json(200, &engine.cancel_quantize_job()).write_to(stream);
    }

    fn handle_unload(&self, stream: &mut TcpStream) {
        self.request_stop();
        let mut engine = match self.runner.lock() {
            Ok(g) => g,
            Err(_) => {
                let _ = HttpResponse::openai_error(
                    500,
                    "runner lock poisoned",
                    "server_error",
                    None,
                )
                .write_to(stream);
                return;
            }
        };
        let snap = engine.unload_model();
        self.refresh_caches(&**engine);
        self.cancel_flag.store(false, Ordering::Release);
        let _ = HttpResponse::json(200, &json!({ "status": "unloaded", "engine": snap }))
            .write_to(stream);
    }

    fn handle_chat_completions(&self, req: &HttpRequest, mut stream: TcpStream) {
        let body = match req.json_body() {
            Ok(v) => v,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(&mut stream);
                return;
            }
        };

        let messages = match body.get("messages").ok_or_else(|| "missing 'messages'".to_string()).and_then(normalize_messages) {
            Ok(m) => m,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_messages"),
                )
                .write_to(&mut stream);
                return;
            }
        };

        let stops = match parse_stop_sequences(body.get("stop")) {
            Ok(s) => s,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_stop"),
                )
                .write_to(&mut stream);
                return;
            }
        };

        let stream_resp = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let include_usage = body
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let tools = body.get("tools").filter(|v| !v.is_null());
        let enable_thinking = body
            .get("enable_thinking")
            .and_then(Value::as_bool)
            .or_else(|| {
                body.get("chat_template_kwargs")
                    .and_then(|o| o.get("enable_thinking"))
                    .and_then(Value::as_bool)
            })
            .unwrap_or(true);
        let reasoning_effort = body
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .or_else(|| {
                body.get("chat_template_kwargs")
                    .and_then(|o| o.get("reasoning_effort"))
                    .and_then(Value::as_str)
            })
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let use_disk_cache = body
            .get("use_disk_cache")
            .and_then(Value::as_bool)
            .or_else(|| {
                body.get("bitlock_options")
                    .and_then(|o| o.get("use_disk_cache"))
                    .and_then(Value::as_bool)
            });
        let requested_max_tokens = body
            .get("max_tokens")
            .or_else(|| body.get("max_completion_tokens"))
            .and_then(Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32);
        let temperature = body.get("temperature").and_then(Value::as_f64).map(|v| v as f32);
        let top_p = body.get("top_p").and_then(Value::as_f64).map(|v| v as f32);
        let top_k = body.get("top_k").and_then(Value::as_u64).map(|n| n as u32);
        let min_p = body.get("min_p").and_then(Value::as_f64).map(|v| v as f32);
        let repetition_penalty = body
            .get("repetition_penalty")
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let seed = body.get("seed").and_then(Value::as_u64);
        let use_graph = body.get("use_graph").and_then(Value::as_bool);

        // Queue cleanly behind the single runner lock.
        self.queue_depth.fetch_add(1, Ordering::AcqRel);
        let mut engine = match self.runner.lock() {
            Ok(g) => g,
            Err(_) => {
                self.queue_depth.fetch_sub(1, Ordering::AcqRel);
                let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                    .write_to(&mut stream);
                return;
            }
        };
        struct BusyGuard<'a>(&'a ServeState);
        impl<'a> Drop for BusyGuard<'a> {
            fn drop(&mut self) {
                self.0.busy.store(false, Ordering::Release);
            }
        }
        self.queue_depth.fetch_sub(1, Ordering::AcqRel);
        self.busy.store(true, Ordering::Release);
        self.cancel_flag.store(false, Ordering::Release);
        let _busy_guard = BusyGuard(self);

        let snap = engine.status_snapshot();
        if !snap.loaded {
            let _ = HttpResponse::openai_error(
                503,
                "no model is currently loaded; POST /api/load first",
                "server_error",
                Some("model_not_loaded"),
            )
            .write_to(&mut stream);
            return;
        }
        let model_id = snap
            .model_id
            .clone()
            .unwrap_or_else(|| "bitlock-model".to_string());

        let prompt = match engine.render_chat_prompt(
            &messages,
            tools,
            enable_thinking,
            reasoning_effort.as_deref(),
        ) {
            Ok(p) => p,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("template_error"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let prompt_ids = match engine.encode(&prompt) {
            Ok(ids) => ids,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    500,
                    &msg,
                    "server_error",
                    Some("tokenize_error"),
                )
                .write_to(&mut stream);
                return;
            }
        };

        let prompt_len = prompt_ids.len() as u32;
        if prompt_len >= snap.max_seq_len {
            let _ = HttpResponse::openai_error(
                400,
                &format!(
                    "This model's maximum context length is {} tokens, however your messages resulted in {} tokens.",
                    snap.max_seq_len, prompt_len
                ),
                "invalid_request_error",
                Some("context_length_exceeded"),
            )
            .write_to(&mut stream);
            return;
        }
        let remaining_ctx = snap.max_seq_len - prompt_len;
        let default_max = snap.default_max_new_tokens.max(1);
        let max_new_tokens = match requested_max_tokens {
            Some(n) => n.min(remaining_ctx).max(1),
            None => remaining_ctx.min(default_max).max(1),
        };

        let params = GenerationParams {
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            seed,
            use_graph,
            enable_thinking,
            reasoning_effort,
            use_disk_cache,
        };

        let id = next_completion_id("chatcmpl");
        let created = unix_timestamp_secs();
        let think_enabled = snap.supports_thinking || enable_thinking;
        let mut stop_buf = StopSequenceBuffer::new(&stops);
        let mut think_splitter = ThinkSplitter::new(think_enabled, enable_thinking);
        let detect_tools = tools.is_some() || snap.supports_tools;
        let allow_json_block_tools = tools.is_some();
        let tool_family = if allow_json_block_tools {
            ToolCallFamily::Auto
        } else {
            ToolCallFamily::Qwen3
        };
        let mut tool_pending = String::new();
        let mut in_tool_buffer = false;

        if stream_resp {
            let mut sse = SseWriter::new(&mut stream);
            if sse.start().is_err() {
                return;
            }
            // Emit initial assistant role frame.
            let init_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": Value::Null,
                }]
            });
            if sse.send_json(&init_chunk).is_err() {
                return;
            }

            let mut write_err = false;
            let mut collected_for_tools = String::new();
            let gen_res = engine.generate_stream(
                &prompt_ids,
                &params,
                &self.cancel_flag,
                &mut |text_piece| {
                    let (safe_text, hit_stop) = stop_buf.push(text_piece);
                    if !safe_text.is_empty() {
                        let tc = think_splitter.push(&safe_text);
                        if !tc.reasoning.is_empty()
                            && !emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, &tc.reasoning, "")
                        {
                            return false;
                        }
                        if !tc.content.is_empty() {
                            if detect_tools {
                                tool_pending.push_str(&tc.content);
                                // Hold back content once `<tool_call` or ```` ```json ```` starts.
                                if in_tool_buffer {
                                    collected_for_tools.push_str(&tc.content);
                                    tool_pending.clear();
                                } else if let Some(pos) =
                                    find_potential_tool_start(&tool_pending, allow_json_block_tools)
                                {
                                    let prefix = &tool_pending[..pos];
                                    if !prefix.is_empty()
                                        && !emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", prefix)
                                    {
                                        return false;
                                    }
                                    collected_for_tools.push_str(&tool_pending[pos..]);
                                    tool_pending.clear();
                                    in_tool_buffer = true;
                                } else if let Some(hold) =
                                    partial_tool_open_hold(&tool_pending, allow_json_block_tools)
                                {
                                    let emit_len = tool_pending.len() - hold;
                                    if emit_len > 0
                                        && !emit_chat_delta(
                                            &mut sse,
                                            &mut write_err,
                                            &id,
                                            created,
                                            &model_id,
                                            "",
                                            &tool_pending[..emit_len],
                                        )
                                    {
                                        return false;
                                    }
                                    tool_pending.drain(..emit_len);
                                } else {
                                    let to_send = std::mem::take(&mut tool_pending);
                                    if !emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &to_send) {
                                        return false;
                                    }
                                }
                            } else if !emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &tc.content) {
                                return false;
                            }
                        }
                    }
                    if hit_stop.is_some() {
                        return false;
                    }
                    true
                },
            );

            self.refresh_caches(&**engine);
            let stats = match gen_res {
                Ok(s) => s,
                Err(msg) => {
                    let _ = sse.send_json(&json!({
                        "error": { "message": msg, "type": "server_error" }
                    }));
                    let _ = sse.send_done();
                    return;
                }
            };

            if !write_err {
                let tail_stop = stop_buf.flush();
                if !tail_stop.is_empty() {
                    let tc = think_splitter.push(&tail_stop);
                    let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, &tc.reasoning, "");
                    if detect_tools {
                        if in_tool_buffer {
                            collected_for_tools.push_str(&tc.content);
                        } else {
                            tool_pending.push_str(&tc.content);
                        }
                    } else {
                        let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &tc.content);
                    }
                }
                let final_tc = think_splitter.flush();
                let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, &final_tc.reasoning, "");
                if detect_tools {
                    if in_tool_buffer {
                        collected_for_tools.push_str(&final_tc.content);
                    } else {
                        tool_pending.push_str(&final_tc.content);
                    }
                } else {
                    let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &final_tc.content);
                }

                let mut emitted_tool_calls = false;
                if detect_tools && (!collected_for_tools.is_empty() || !tool_pending.is_empty()) {
                    let combined = format!("{}{}", tool_pending, collected_for_tools);
                    let (cleaned, parsed_calls) = parse_tool_calls(&combined, tool_family);
                    if !parsed_calls.is_empty() {
                        if !cleaned.is_empty() {
                            let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &cleaned);
                        }
                        let deltas: Vec<Value> = parsed_calls
                            .iter()
                            .enumerate()
                            .map(|(i, c)| c.to_openai_delta(i))
                            .collect();
                        let _ = sse.send_json(&json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": { "tool_calls": deltas },
                                "finish_reason": Value::Null,
                            }]
                        }));
                        emitted_tool_calls = true;
                    } else if !combined.is_empty() {
                        let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &combined);
                    }
                }

                let finish_reason = if emitted_tool_calls {
                    "tool_calls"
                } else if stop_buf.is_stopped() || stats.finish_reason == "stop" {
                    "stop"
                } else if stats.finish_reason == "length" {
                    "length"
                } else {
                    "stop"
                };

                let end_chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }],
                    "timings": {
                        "prefill_ms": stats.prefill_ms,
                        "decode_tok_s": stats.decode_tok_s,
                        "kv_cache_hit_tokens": stats.kv_cache_hit_tokens,
                        "aborted": stats.finish_reason == "abort",
                    }
                });
                let _ = sse.send_json(&end_chunk);
                if include_usage {
                    let usage_chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens.saturating_add(stats.completion_tokens),
                        }
                    });
                    let _ = sse.send_json(&usage_chunk);
                }
                let _ = sse.send_done();
            }
            return;
        }

        // Non-streaming chat completion.
        let mut raw_reasoning = String::new();
        let mut raw_content = String::new();
        let gen_res = engine.generate_stream(
            &prompt_ids,
            &params,
            &self.cancel_flag,
            &mut |text_piece| {
                let (safe_text, hit_stop) = stop_buf.push(text_piece);
                if !safe_text.is_empty() {
                    let tc = think_splitter.push(&safe_text);
                    raw_reasoning.push_str(&tc.reasoning);
                    raw_content.push_str(&tc.content);
                }
                hit_stop.is_none()
            },
        );
        self.refresh_caches(&**engine);
        let stats = match gen_res {
            Ok(s) => s,
            Err(msg) => {
                let _ = HttpResponse::openai_error(500, &msg, "server_error", None)
                    .write_to(&mut stream);
                return;
            }
        };
        let tail = stop_buf.flush();
        if !tail.is_empty() {
            let tc = think_splitter.push(&tail);
            raw_reasoning.push_str(&tc.reasoning);
            raw_content.push_str(&tc.content);
        }
        let final_tc = think_splitter.flush();
        raw_reasoning.push_str(&final_tc.reasoning);
        raw_content.push_str(&final_tc.content);

        let (final_content, parsed_calls) = if detect_tools {
            parse_tool_calls(&raw_content, tool_family)
        } else {
            (raw_content, Vec::new())
        };
        let finish_reason = if !parsed_calls.is_empty() {
            "tool_calls"
        } else if stop_buf.is_stopped() || stats.finish_reason == "stop" {
            "stop"
        } else if stats.finish_reason == "length" {
            "length"
        } else {
            "stop"
        };

        let mut msg = serde_json::Map::new();
        msg.insert("role".to_string(), Value::String("assistant".to_string()));
        if parsed_calls.is_empty() || !final_content.is_empty() {
            msg.insert("content".to_string(), Value::String(final_content));
        } else {
            msg.insert("content".to_string(), Value::Null);
        }
        if !raw_reasoning.is_empty() {
            msg.insert("reasoning_content".to_string(), Value::String(raw_reasoning));
        }
        if !parsed_calls.is_empty() {
            let vals: Vec<Value> = parsed_calls.iter().map(|c| c.to_openai_value()).collect();
            msg.insert("tool_calls".to_string(), Value::Array(vals));
        }

        let payload = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens.saturating_add(stats.completion_tokens),
            },
            "timings": {
                "prefill_ms": stats.prefill_ms,
                "decode_tok_s": stats.decode_tok_s,
                "kv_cache_hit_tokens": stats.kv_cache_hit_tokens,
                "aborted": stats.finish_reason == "abort",
            }
        });
        let _ = HttpResponse::json(200, &payload).write_to(&mut stream);
    }

    fn handle_completions(&self, req: &HttpRequest, mut stream: TcpStream) {
        let body = match req.json_body() {
            Ok(v) => v,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let prompt = match body.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .first()
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            _ => {
                let _ = HttpResponse::openai_error(
                    400,
                    "'prompt' must be a string",
                    "invalid_request_error",
                    Some("invalid_prompt"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let stops = match parse_stop_sequences(body.get("stop")) {
            Ok(s) => s,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_stop"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let stream_resp = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let include_usage = body
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let requested_max_tokens = body
            .get("max_tokens")
            .and_then(Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32);
        let temperature = body.get("temperature").and_then(Value::as_f64).map(|v| v as f32);
        let top_p = body.get("top_p").and_then(Value::as_f64).map(|v| v as f32);
        let top_k = body.get("top_k").and_then(Value::as_u64).map(|n| n as u32);
        let min_p = body.get("min_p").and_then(Value::as_f64).map(|v| v as f32);
        let repetition_penalty = body
            .get("repetition_penalty")
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let seed = body.get("seed").and_then(Value::as_u64);
        let use_graph = body.get("use_graph").and_then(Value::as_bool);

        self.queue_depth.fetch_add(1, Ordering::AcqRel);
        let mut engine = match self.runner.lock() {
            Ok(g) => g,
            Err(_) => {
                self.queue_depth.fetch_sub(1, Ordering::AcqRel);
                let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                    .write_to(&mut stream);
                return;
            }
        };
        struct BusyGuard<'a>(&'a ServeState);
        impl<'a> Drop for BusyGuard<'a> {
            fn drop(&mut self) {
                self.0.busy.store(false, Ordering::Release);
            }
        }
        self.queue_depth.fetch_sub(1, Ordering::AcqRel);
        self.busy.store(true, Ordering::Release);
        self.cancel_flag.store(false, Ordering::Release);
        let _busy_guard = BusyGuard(self);

        let snap = engine.status_snapshot();
        if !snap.loaded {
            let _ = HttpResponse::openai_error(
                503,
                "no model is currently loaded; POST /api/load first",
                "server_error",
                Some("model_not_loaded"),
            )
            .write_to(&mut stream);
            return;
        }
        let model_id = snap
            .model_id
            .clone()
            .unwrap_or_else(|| "bitlock-model".to_string());
        let prompt_ids = match engine.encode(&prompt) {
            Ok(ids) => ids,
            Err(msg) => {
                let _ = HttpResponse::openai_error(500, &msg, "server_error", Some("tokenize_error"))
                    .write_to(&mut stream);
                return;
            }
        };
        let prompt_len = prompt_ids.len() as u32;
        if prompt_len >= snap.max_seq_len {
            let _ = HttpResponse::openai_error(
                400,
                &format!(
                    "This model's maximum context length is {} tokens, however your prompt resulted in {} tokens.",
                    snap.max_seq_len, prompt_len
                ),
                "invalid_request_error",
                Some("context_length_exceeded"),
            )
            .write_to(&mut stream);
            return;
        }
        let remaining_ctx = snap.max_seq_len - prompt_len;
        let max_new_tokens = match requested_max_tokens {
            Some(n) => n.min(remaining_ctx).max(1),
            None => remaining_ctx.min(snap.default_max_new_tokens.max(1)).max(1),
        };
        let use_disk_cache = body
            .get("use_disk_cache")
            .and_then(Value::as_bool)
            .or_else(|| {
                body.get("bitlock_options")
                    .and_then(|o| o.get("use_disk_cache"))
                    .and_then(Value::as_bool)
            });
        let params = GenerationParams {
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            seed,
            use_graph,
            enable_thinking: false,
            reasoning_effort: None,
            use_disk_cache,
        };
        let id = next_completion_id("cmpl");
        let created = unix_timestamp_secs();
        let mut stop_buf = StopSequenceBuffer::new(&stops);

        if stream_resp {
            let mut sse = SseWriter::new(&mut stream);
            if sse.start().is_err() {
                return;
            }
            let mut write_err = false;
            let gen_res = engine.generate_stream(
                &prompt_ids,
                &params,
                &self.cancel_flag,
                &mut |text_piece| {
                    let (safe_text, hit_stop) = stop_buf.push(text_piece);
                    if !safe_text.is_empty() {
                        let chunk = json!({
                            "id": id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "text": safe_text,
                                "finish_reason": Value::Null,
                            }]
                        });
                        if sse.send_json(&chunk).is_err() {
                            write_err = true;
                            return false;
                        }
                    }
                    hit_stop.is_none()
                },
            );
            self.refresh_caches(&**engine);
            let stats = match gen_res {
                Ok(s) => s,
                Err(msg) => {
                    let _ = sse.send_json(&json!({ "error": { "message": msg, "type": "server_error" } }));
                    let _ = sse.send_done();
                    return;
                }
            };
            if !write_err {
                let tail = stop_buf.flush();
                if !tail.is_empty() {
                    let _ = sse.send_json(&json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "text": tail,
                            "finish_reason": Value::Null,
                        }]
                    }));
                }
                let finish_reason = if stop_buf.is_stopped() || stats.finish_reason == "stop" {
                    "stop"
                } else if stats.finish_reason == "length" {
                    "length"
                } else {
                    "stop"
                };
                let _ = sse.send_json(&json!({
                    "id": id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "finish_reason": finish_reason,
                    }],
                    "timings": {
                        "prefill_ms": stats.prefill_ms,
                        "decode_tok_s": stats.decode_tok_s,
                    }
                }));
                if include_usage {
                    let _ = sse.send_json(&json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens.saturating_add(stats.completion_tokens),
                        }
                    }));
                }
                let _ = sse.send_done();
            }
            return;
        }

        let mut text = String::new();
        let gen_res = engine.generate_stream(
            &prompt_ids,
            &params,
            &self.cancel_flag,
            &mut |text_piece| {
                let (safe_text, hit_stop) = stop_buf.push(text_piece);
                text.push_str(&safe_text);
                hit_stop.is_none()
            },
        );
        self.refresh_caches(&**engine);
        let stats = match gen_res {
            Ok(s) => s,
            Err(msg) => {
                let _ = HttpResponse::openai_error(500, &msg, "server_error", None)
                    .write_to(&mut stream);
                return;
            }
        };
        text.push_str(&stop_buf.flush());
        let finish_reason = if stop_buf.is_stopped() || stats.finish_reason == "stop" {
            "stop"
        } else if stats.finish_reason == "length" {
            "length"
        } else {
            "stop"
        };
        let payload = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens.saturating_add(stats.completion_tokens),
            },
            "timings": {
                "prefill_ms": stats.prefill_ms,
                "decode_tok_s": stats.decode_tok_s,
            }
        });
        let _ = HttpResponse::json(200, &payload).write_to(&mut stream);
    }
}

fn emit_chat_delta(
    sse: &mut SseWriter<'_>,
    write_err: &mut bool,
    id: &str,
    created: u64,
    model_id: &str,
    reasoning: &str,
    content: &str,
) -> bool {
    if *write_err {
        return false;
    }
    if reasoning.is_empty() && content.is_empty() {
        return true;
    }
    let mut delta = serde_json::Map::new();
    if !reasoning.is_empty() {
        delta.insert("reasoning_content".to_string(), Value::String(reasoning.to_string()));
    }
    if !content.is_empty() {
        delta.insert("content".to_string(), Value::String(content.to_string()));
    }
    let chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": Value::Null,
        }]
    });
    if sse.send_json(&chunk).is_err() {
        *write_err = true;
        return false;
    }
    true
}

fn find_potential_tool_start(text: &str, allow_json_block: bool) -> Option<usize> {
    let a = text.find("<tool_call>");
    let b = if allow_json_block {
        text.find("```json")
    } else {
        None
    };
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn partial_tool_open_hold(text: &str, allow_json_block: bool) -> Option<usize> {
    const TAGS_BOTH: &[&str] = &["<tool_call>", "```json"];
    const TAGS_XML: &[&str] = &["<tool_call>"];
    let tags = if allow_json_block { TAGS_BOTH } else { TAGS_XML };
    for (byte_idx, _) in text.char_indices() {
        let suffix = &text[byte_idx..];
        if tags.iter().any(|t| suffix.len() < t.len() && t.starts_with(suffix)) {
            return Some(suffix.len());
        }
    }
    None
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Bind `listener` (already bound to `addr`) and run the OpenAI-compatible HTTP/SSE server until `shutdown`.
pub fn run_http_server(
    listener: std::net::TcpListener,
    state: Arc<ServeState>,
    shutdown: Arc<AtomicBool>,
    max_connections: usize,
) -> io::Result<()> {
    crate::serve::http::serve_listener(listener, shutdown, max_connections, move |req, stream| {
        state.handle_request(req, stream);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    struct MockEngine {
        loaded: bool,
        model_id: String,
        max_seq_len: u32,
        chunks: Vec<String>,
        delay_ms: u64,
    }

    impl MockEngine {
        fn new(chunks: Vec<&str>) -> Self {
            Self {
                loaded: true,
                model_id: "mock-qwen3".to_string(),
                max_seq_len: 128,
                chunks: chunks.into_iter().map(String::from).collect(),
                delay_ms: 0,
            }
        }
    }

    impl ServeEngine for MockEngine {
        fn list_models_rich(&self) -> Vec<Value> {
            vec![json!({ "id": self.model_id, "max_seq_len": self.max_seq_len })]
        }

        fn list_models_openai(&self) -> Vec<Value> {
            vec![json!({ "id": self.model_id, "object": "model", "owned_by": "bitlock" })]
        }

        fn status_snapshot(&self) -> EngineStatusSnapshot {
            EngineStatusSnapshot {
                loaded: self.loaded,
                model_id: Some(self.model_id.clone()),
                max_seq_len: self.max_seq_len,
                kv_dtype: Some("bf16".to_string()),
                supported_kv_dtypes: vec!["bf16".to_string()],
                default_max_new_tokens: 64,
                supports_thinking: true,
                supports_tools: true,
                ..Default::default()
            }
        }

        fn render_chat_prompt(
            &self,
            messages: &[NormalizedMessage],
            _tools: Option<&Value>,
            _enable_thinking: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<String, String> {
            let mut out = String::new();
            for m in messages {
                out.push_str(&format!("<{}>: {}\n", m.role, m.content));
            }
            Ok(out)
        }

        fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
            Ok((0..text.split_whitespace().count().max(1))
                .map(|i| i as u32)
                .collect())
        }

        fn generate_stream(
            &mut self,
            prompt_ids: &[u32],
            _params: &GenerationParams,
            cancel: &AtomicBool,
            on_text: &mut dyn FnMut(&str) -> bool,
        ) -> Result<GenerationStats, String> {
            let mut emitted = 0u32;
            let mut finish_reason = "stop";
            for ch in &self.chunks {
                if cancel.load(Ordering::Acquire) {
                    finish_reason = "abort";
                    break;
                }
                if self.delay_ms > 0 {
                    thread::sleep(Duration::from_millis(self.delay_ms));
                }
                emitted += 1;
                if !on_text(ch) {
                    finish_reason = "stop";
                    break;
                }
            }
            Ok(GenerationStats {
                prompt_tokens: prompt_ids.len() as u32,
                completion_tokens: emitted,
                prefill_ms: 1.5,
                decode_tok_s: 100.0,
                finish_reason: finish_reason.to_string(),
                kv_cache_hit_tokens: 0,
            })
        }

        fn load_model(&mut self, req: &LoadModelRequest) -> Result<EngineStatusSnapshot, String> {
            if let Some(ref m) = req.model {
                self.model_id = m.clone();
            }
            if let Some(n) = req.max_seq_len {
                self.max_seq_len = n;
            }
            self.loaded = true;
            Ok(self.status_snapshot())
        }

        fn unload_model(&mut self) -> EngineStatusSnapshot {
            self.loaded = false;
            self.status_snapshot()
        }
    }

    fn send_raw(addr: std::net::SocketAddr, raw: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut buf = Vec::new();
        let _ = s.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn normalizes_developer_and_content_array_messages() {
        let val = json!([
            { "role": "developer", "content": "Be concise." },
            { "role": "user", "content": [
                { "type": "text", "text": "Hello " },
                { "type": "text", "text": "world!" }
            ]},
            { "role": "tool", "tool_call_id": "call_1", "name": "ls", "content": "a.rs" }
        ]);
        let norm = normalize_messages(&val).unwrap();
        assert_eq!(norm[0].role, "system");
        assert_eq!(norm[1].content, "Hello world!");
        assert_eq!(norm[2].role, "tool");
        assert_eq!(norm[2].tool_call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn integration_endpoints_sse_think_tools_overflow_and_stop() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let engine = MockEngine::new(vec![
            "<th",
            "ink>plan</thi",
            "nk>\n\nHello ",
            "<tool_call>{\"name\":\"ls\",\"arguments\":{\"dir\":\".\"}}</tool_call>",
            " STOP tail",
        ]);
        let state = ServeState::new(Box::new(engine), None, ServerVersions::default(), "<html>ok</html>");
        let shutdown = Arc::new(AtomicBool::new(false));
        let sd_cl = Arc::clone(&shutdown);
        let st_cl = Arc::clone(&state);
        let handle = thread::spawn(move || run_http_server(listener, st_cl, sd_cl, 8).unwrap());

        // 1. /health + / + /v1/models + /api/status
        assert!(send_raw(addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n").contains("\"ok\""));
        assert!(send_raw(addr, "GET / HTTP/1.1\r\nHost: x\r\n\r\n").contains("<html>ok</html>"));
        assert!(send_raw(addr, "GET /v1/models/mock-qwen3 HTTP/1.1\r\nHost: x\r\n\r\n").contains("mock-qwen3"));
        assert!(send_raw(addr, "GET /api/status HTTP/1.1\r\nHost: x\r\n\r\n").contains("\"busy\":false"));

        // 2. Non-streaming chat completion splits <think> + tool_calls + stop lookahead
        let body = json!({
            "messages": [
                { "role": "developer", "content": "sys" },
                { "role": "user", "content": [{ "type": "text", "text": "go" }] }
            ],
            "tools": [{ "type": "function", "function": { "name": "ls" } }],
            "stop": ["STOP"]
        })
        .to_string();
        let resp = send_raw(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        );
        assert!(resp.contains("200 OK"), "resp={}", resp);
        assert!(resp.contains("\"reasoning_content\":\"plan\""), "resp={}", resp);
        assert!(resp.contains("\"finish_reason\":\"tool_calls\""), "resp={}", resp);
        assert!(resp.contains("\"name\":\"ls\""), "resp={}", resp);
        assert!(!resp.contains("tail"), "resp={}", resp);

        // 3. Context overflow returns 400 context_length_exceeded
        let huge = (0..140).map(|_| "tok").collect::<Vec<_>>().join(" ");
        let ov_body = json!({ "prompt": huge }).to_string();
        let ov_resp = send_raw(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
                ov_body.len(),
                ov_body
            ),
        );
        assert!(ov_resp.contains("400 Bad Request"), "resp={}", ov_resp);
        assert!(ov_resp.contains("context_length_exceeded"), "resp={}", ov_resp);

        // 4. Streaming SSE chat completion with include_usage
        let sse_body = json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "function", "function": { "name": "ls" } }],
            "stream": true,
            "stream_options": { "include_usage": true },
            "stop": ["STOP"]
        })
        .to_string();
        let sse_resp = send_raw(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
                sse_body.len(),
                sse_body
            ),
        );
        assert!(sse_resp.contains("text/event-stream"), "resp={}", sse_resp);
        assert!(sse_resp.contains("\"reasoning_content\":\"plan\""), "resp={}", sse_resp);
        assert!(sse_resp.contains("\"tool_calls\""), "resp={}", sse_resp);
        assert!(sse_resp.contains("data: [DONE]"), "resp={}", sse_resp);

        // 5. /api/stop sets flag lock-free & /api/load hot-swaps
        let stop_resp = send_raw(addr, "POST /api/stop HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n");
        assert!(stop_resp.contains("\"stopping\""));
        let load_body = json!({ "model": "reloaded-model", "max_seq_len": 256 }).to_string();
        let load_resp = send_raw(
            addr,
            &format!(
                "POST /api/load HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
                load_body.len(),
                load_body
            ),
        );
        assert!(load_resp.contains("reloaded-model"), "resp={}", load_resp);

        // 6. Lock-free /api/status + /api/stop while a slow request holds the runner lock,
        //    plus queued request execution after stop releases the runner.
        let slow_engine = MockEngine {
            loaded: true,
            model_id: "slow-model".to_string(),
            max_seq_len: 128,
            chunks: (0..20).map(|i| format!("tok{} ", i)).collect(),
            delay_ms: 25,
        };
        let slow_state = ServeState::new(
            Box::new(slow_engine),
            None,
            ServerVersions::default(),
            "<html>slow</html>",
        );
        let slow_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let slow_addr = slow_listener.local_addr().unwrap();
        let slow_sd = Arc::new(AtomicBool::new(false));
        let slow_sd_cl = Arc::clone(&slow_sd);
        let slow_st_cl = Arc::clone(&slow_state);
        let slow_handle =
            thread::spawn(move || run_http_server(slow_listener, slow_st_cl, slow_sd_cl, 8).unwrap());

        let gen_body = json!({
            "messages": [{ "role": "user", "content": "count" }],
            "stream": false
        })
        .to_string();
        let gen_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            gen_body.len(),
            gen_body
        );
        let gen_thread = thread::spawn(move || send_raw(slow_addr, &gen_req));

        // Wait until slow generation holds the runner lock.
        let mut saw_busy = false;
        for _ in 0..40 {
            if slow_state.busy.load(Ordering::Acquire) {
                saw_busy = true;
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(saw_busy, "expected slow request to enter busy state");

        // /api/status and /api/stop must respond immediately without waiting for the 500ms run.
        let status_busy = send_raw(slow_addr, "GET /api/status HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(status_busy.contains("\"busy\":true"), "status={}", status_busy);

        let stop_busy = send_raw(
            slow_addr,
            "POST /api/stop HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(stop_busy.contains("\"was_busy\":true"), "stop={}", stop_busy);

        let aborted_resp = gen_thread.join().unwrap();
        assert!(aborted_resp.contains("\"aborted\":true"), "aborted={}", aborted_resp);

        // Server stays alive and serves subsequent requests normally.
        let health_after = send_raw(slow_addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(health_after.contains("\"ok\""));

        // 7. Disconnected SSE client aborts generation cleanly without crashing.
        {
            let mut s = TcpStream::connect(slow_addr).unwrap();
            let sse_req_body = json!({
                "messages": [{ "role": "user", "content": "count" }],
                "stream": true
            })
            .to_string();
            let sse_req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
                sse_req_body.len(),
                sse_req_body
            );
            s.write_all(sse_req.as_bytes()).unwrap();
            drop(s); // close socket immediately
        }
        thread::sleep(Duration::from_millis(100));
        let health_final = send_raw(slow_addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(health_final.contains("\"ok\""));

        slow_sd.store(true, Ordering::Release);
        slow_handle.join().unwrap();

        shutdown.store(true, Ordering::Release);
        handle.join().unwrap();
    }
}
