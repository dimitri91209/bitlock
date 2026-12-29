// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! HTTP/1.1 request router, lock-free control-plane endpoints, and TCP server loop.
//!
//! Handles `/health`, `/api/status`, `/api/models`, `/api/stop`, `/api/load`, `/api/unload`,
//! `/api/access` (live LAN toggle & server password), checkpoint/quantization configuration
//! routes, bearer server password checks, and dispatches `/v1/chat/completions` and
//! `/v1/completions` into [`super::completions`].
//!
//! Used by: `crate::serve::openai_api::mod`, `crate::cli::serve`.
//! Calls: `crate::serve::http`, `crate::serve::openai_api::{completions, types}`, `serde_json`.

use super::types::{
    EngineStatusSnapshot, LoadModelRequest, ServeEngine, ServerVersions, UpdateCkptConfigRequest,
    UpdateRuntimeConfigRequest,
};
use crate::serve::http::{
    check_password, detect_lan_ip, HttpRequest, HttpResponse, ListenerRebindRequest,
};
use serde_json::{json, Value};
use std::io;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::time::Duration;

/// Live access-control state (server password + LAN listener binding) updated without unloading models.
pub(super) struct ServerAccessControl {
    pub(super) password: RwLock<Option<String>>,
    pub(super) lan_enabled: AtomicBool,
    pub(super) bind_addr: RwLock<String>,
    pub(super) bind_port: u16,
    pub(super) rebind_tx: Option<Mutex<mpsc::Sender<ListenerRebindRequest>>>,
}

/// Shared lock-free control plane + queued runner mutex passed to every HTTP handler thread.
pub struct ServeState {
    pub(super) runner: Mutex<Box<dyn ServeEngine>>,
    pub(super) status_cache: Mutex<EngineStatusSnapshot>,
    pub(super) models_cache: Mutex<Vec<Value>>,
    pub(super) openai_models_cache: Mutex<Vec<Value>>,
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) busy: AtomicBool,
    pub(super) queue_depth: AtomicUsize,
    pub(super) access: ServerAccessControl,
    pub(super) versions: ServerVersions,
    pub(super) ui_html: &'static str,
}

impl ServeState {
    /// Construct shared server state around a `ServeEngine` implementation and embedded HTML UI.
    pub fn new(
        engine: Box<dyn ServeEngine>,
        password: Option<String>,
        versions: ServerVersions,
        ui_html: &'static str,
    ) -> Arc<Self> {
        Self::with_network(
            engine,
            password,
            false,
            "127.0.0.1:0".to_string(),
            0,
            None,
            versions,
            ui_html,
        )
    }

    /// Construct shared server state with live LAN listener rebind support.
    #[allow(clippy::too_many_arguments)]
    pub fn with_network(
        engine: Box<dyn ServeEngine>,
        password: Option<String>,
        lan_enabled: bool,
        bind_addr: String,
        bind_port: u16,
        rebind_tx: Option<mpsc::Sender<ListenerRebindRequest>>,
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
            access: ServerAccessControl {
                password: RwLock::new(password.filter(|s| !s.is_empty())),
                lan_enabled: AtomicBool::new(lan_enabled),
                bind_addr: RwLock::new(bind_addr),
                bind_port,
                rebind_tx: rebind_tx.map(Mutex::new),
            },
            versions,
            ui_html,
        })
    }

    fn access_snapshot_json(&self) -> Value {
        let lan = self.access.lan_enabled.load(Ordering::Acquire);
        let password_set = self
            .access
            .password
            .read()
            .map(|g| g.is_some())
            .unwrap_or(false);
        let bind_addr = self
            .access
            .bind_addr
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let port = self.access.bind_port;
        let local_url = if port > 0 {
            Some(format!("http://127.0.0.1:{}", port))
        } else {
            None
        };
        let lan_url = if lan && port > 0 {
            detect_lan_ip().map(|ip| format!("http://{}:{}", ip, port))
        } else {
            None
        };
        json!({
            "lan": lan,
            "bind_addr": bind_addr,
            "local_url": local_url,
            "lan_url": lan_url,
            "password_set": password_set,
            "live_lan_supported": self.access.rebind_tx.is_some(),
        })
    }

    pub(super) fn refresh_caches(&self, engine: &dyn ServeEngine) {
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
        if req.method == "GET"
            && (req.path == "/favicon.ico"
                || req.path == "/favicon.svg"
                || req.path == "/assets/bitlock-icon.svg")
        {
            const FAVICON_SVG: &[u8] = include_bytes!("../../../../assets/bitlock-icon.svg");
            let _ = HttpResponse::new(200, "image/svg+xml; charset=utf-8", FAVICON_SVG.to_vec())
                .write_to(&mut stream);
            return;
        }

        // Optional Bearer server password check for all API endpoints (fail-closed if lock poisoned).
        let current_password = match self.access.password.read() {
            Ok(g) => g.clone(),
            Err(_) => {
                let resp = HttpResponse::openai_error(
                    500,
                    "authentication state lock poisoned",
                    "server_error",
                    None,
                );
                let _ = resp.write_to(&mut stream);
                return;
            }
        };
        if !check_password(&req, current_password.as_deref()) {
            let resp = HttpResponse::openai_error(
                401,
                "invalid or missing server password",
                "authentication_error",
                Some("invalid_password"),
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
                let access_info = self.access_snapshot_json();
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
                    "access": access_info,
                    "runtime_config": snap.runtime_config,
                });
                let _ = HttpResponse::json(200, &payload).write_to(&mut stream);
            }
            ("GET", "/api/access") => {
                let _ = HttpResponse::json(200, &self.access_snapshot_json()).write_to(&mut stream);
            }
            ("POST", "/api/access") => self.handle_update_access(&req, &mut stream),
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
            ("GET", "/api/runtime-config") => self.handle_get_runtime_config(&mut stream),
            ("POST", "/api/runtime-config") => self.handle_update_runtime_config(&req, &mut stream),
            ("GET", "/api/chats") => self.handle_get_chats(&mut stream),
            ("POST", "/api/chats") => self.handle_save_chats(&req, &mut stream),
            ("GET", "/api/model-dirs") => self.handle_get_model_dirs(&mut stream),
            ("POST", "/api/model-dirs") => self.handle_update_model_dirs(&req, &mut stream),
            ("GET", "/api/browse-dirs") => self.handle_browse_dirs(&req, &mut stream),
            ("GET", "/api/scan-models") => self.handle_scan_models(&req, &mut stream),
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

    fn handle_get_runtime_config(&self, stream: &mut TcpStream) {
        let Ok(engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        let snap_val =
            serde_json::to_value(engine.runtime_config_snapshot()).unwrap_or(Value::Null);
        let _ = HttpResponse::json(200, &snap_val).write_to(stream);
    }

    fn handle_update_runtime_config(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let upd: UpdateRuntimeConfigRequest = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(e) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &format!("invalid /api/runtime-config JSON: {}", e),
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
        match engine.update_runtime_config(&upd) {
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
                    Some("invalid_runtime_config"),
                )
                .write_to(stream);
            }
        }
    }

    fn query_param(query: Option<&str>, key: &str) -> Option<String> {
        let q = query?;
        for pair in q.split('&') {
            let Some((k, v)) = pair.split_once('=') else {
                continue;
            };
            if k == key {
                return Some(percent_decode(&v.replace('+', " ")));
            }
        }
        None
    }

    fn handle_browse_dirs(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let path_param = Self::query_param(req.query.as_deref(), "path");
        let show_hidden = Self::query_param(req.query.as_deref(), "show_hidden")
            .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let exact = Self::query_param(req.query.as_deref(), "exact")
            .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        match crate::serve::fs_browser::browse_directories(
            path_param.as_deref(),
            show_hidden,
            exact,
        ) {
            Ok(payload) => {
                let _ = HttpResponse::json(200, &payload).write_to(stream);
            }
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_directory"),
                )
                .write_to(stream);
            }
        }
    }

    fn handle_scan_models(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let Some(path_param) = Self::query_param(req.query.as_deref(), "path")
            .filter(|s| !s.trim().is_empty())
        else {
            let _ = HttpResponse::openai_error(
                400,
                "missing 'path' query parameter",
                "invalid_request_error",
                Some("missing_path"),
            )
            .write_to(stream);
            return;
        };
        let show_hidden = Self::query_param(req.query.as_deref(), "show_hidden")
            .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        match crate::serve::fs_browser::scan_safetensors_recursive(&path_param, show_hidden) {
            Ok(payload) => {
                let _ = HttpResponse::json(200, &payload).write_to(stream);
            }
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_directory"),
                )
                .write_to(stream);
            }
        }
    }

    fn handle_get_chats(&self, stream: &mut TcpStream) {
        let Ok(engine) = self.runner.lock() else {
            let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                .write_to(stream);
            return;
        };
        match engine.load_chats_json() {
            Ok(payload) => {
                let _ = HttpResponse::json(200, &payload).write_to(stream);
            }
            Err(msg) => {
                let _ = HttpResponse::openai_error(500, &msg, "server_error", Some("chat_load_error"))
                    .write_to(stream);
            }
        }
    }

    fn handle_save_chats(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let body: Value = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(e) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &format!("invalid /api/chats JSON: {}", e),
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
        match engine.save_chats_json(&body) {
            Ok(resp) => {
                let _ = HttpResponse::json(200, &resp).write_to(stream);
            }
            Err(msg) => {
                let status = if msg.contains("must be") || msg.contains("missing") { 400 } else { 500 };
                let _ = HttpResponse::openai_error(
                    status,
                    &msg,
                    if status == 400 { "invalid_request_error" } else { "server_error" },
                    Some(if status == 400 { "invalid_chats" } else { "chat_save_error" }),
                )
                .write_to(stream);
            }
        }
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

    fn handle_update_access(&self, req: &HttpRequest, stream: &mut TcpStream) {
        let body = match req.json_body() {
            Ok(v) => v,
            Err(e) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &format!("invalid /api/access JSON: {}", e),
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(stream);
                return;
            }
        };

        // 1. Optional live LAN toggle (`127.0.0.1` <-> `0.0.0.0`) without unloading models.
        if let Some(want_lan) = body.get("lan").and_then(Value::as_bool) {
            let cur_lan = self.access.lan_enabled.load(Ordering::Acquire);
            if want_lan != cur_lan {
                let Some(ref tx_mutex) = self.access.rebind_tx else {
                    let _ = HttpResponse::openai_error(
                        400,
                        "live LAN toggling is not available on this server instance",
                        "invalid_request_error",
                        Some("live_lan_unsupported"),
                    )
                    .write_to(stream);
                    return;
                };
                let target_host = if want_lan { "0.0.0.0" } else { "127.0.0.1" }.to_string();
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                let send_ok = tx_mutex
                    .lock()
                    .map_err(|_| "rebind channel lock poisoned".to_string())
                    .and_then(|tx| {
                        tx.send(ListenerRebindRequest {
                            host: target_host,
                            reply: reply_tx,
                        })
                        .map_err(|_| "HTTP accept loop is no longer running".to_string())
                    });
                if let Err(err) = send_ok {
                    let _ = HttpResponse::openai_error(500, &err, "server_error", None)
                        .write_to(stream);
                    return;
                }
                match reply_rx.recv_timeout(Duration::from_secs(5)) {
                    Ok(Ok(new_addr)) => {
                        self.access.lan_enabled.store(want_lan, Ordering::Release);
                        if let Ok(mut g) = self.access.bind_addr.write() {
                            *g = new_addr.to_string();
                        }
                    }
                    Ok(Err(err)) => {
                        let _ = HttpResponse::openai_error(500, &err, "server_error", None)
                            .write_to(stream);
                        return;
                    }
                    Err(_) => {
                        let _ = HttpResponse::openai_error(
                            500,
                            "timed out waiting for HTTP listener rebind",
                            "server_error",
                            None,
                        )
                        .write_to(stream);
                        return;
                    }
                }
            }
        }

        // 2. Optional live password update (`""` clears the server password).
        if let Some(raw_pw) = body.get("password").and_then(Value::as_str) {
            let trimmed = raw_pw.trim();
            let next_pw = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
            match self.access.password.write() {
                Ok(mut g) => *g = next_pw,
                Err(_) => {
                    let _ = HttpResponse::openai_error(
                        500,
                        "password lock poisoned",
                        "server_error",
                        None,
                    )
                    .write_to(stream);
                    return;
                }
            }
        }

        let _ = HttpResponse::json(200, &self.access_snapshot_json()).write_to(stream);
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
    run_http_server_rebindable(listener, state, shutdown, None, max_connections)
}

/// Run the OpenAI-compatible HTTP/SSE server with live listener rebind support for LAN toggling.
pub fn run_http_server_rebindable(
    listener: std::net::TcpListener,
    state: Arc<ServeState>,
    shutdown: Arc<AtomicBool>,
    rebind_rx: Option<mpsc::Receiver<ListenerRebindRequest>>,
    max_connections: usize,
) -> io::Result<()> {
    crate::serve::http::serve_listener_rebindable(
        listener,
        shutdown,
        rebind_rx,
        max_connections,
        move |req, stream| {
            state.handle_request(req, stream);
        },
    )
}
