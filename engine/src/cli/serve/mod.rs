// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Modular CLI handler for `bitlock --serve` (and `bitlock serve`).
//!
//! Launches the zero-Python, offline-by-default OpenAI-compatible HTTP/1.1 + SSE server,
//! wiring `cli_config` (argument parsing), `preferences_and_vram` (persisted defaults and VRAM
//! auto-sizing), `kv_checkpoint_bridge` (persistent KV disk cache adapter), `quantize_jobs`
//! (Web UI quantization catalog and background subprocesses), and `engine` (`BitLockServeEngine`).
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::cli::args::emit_json`, `crate::serve::{http, openai_api}`, and `engine::BitLockServeEngine`.

pub mod cli_config;
pub mod engine;
pub mod kv_checkpoint_bridge;
pub mod preferences_and_vram;
pub mod quantize_jobs;

pub use cli_config::{parse_serve_args, ServeCliConfig};
pub use engine::BitLockServeEngine;
pub use preferences_and_vram::{
    compute_auto_kv_cache_size, default_serve_prefs_path, format_short_drive_dir,
    PersistedDiskCachePrefs,
};

use cli_config::open_url_in_browser;
use crate::cli::args::emit_json;
use crate::serve::http::{detect_lan_ip, ListenerRebindRequest};
use crate::serve::openai_api::{
    run_http_server_rebindable, ServeEngine, ServeState, ServerVersions,
};
use crate::serve::{BITLOCK_VERSION, EMBEDDED_UI_HTML, MINIJINJA_VERSION, TOKENIZERS_VERSION};
use serde_json::json;
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

#[cfg(unix)]
static GLOBAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(_sig: libc::c_int) {
    GLOBAL_SHUTDOWN.store(true, Ordering::Release);
}

#[cfg(unix)]
fn install_signal_handlers() {
    GLOBAL_SHUTDOWN.store(false, Ordering::Release);
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_shutdown_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_shutdown_signal as *const () as libc::sighandler_t,
        );
    }
}

#[cfg(not(unix))]
fn install_signal_handlers() {}

/// Entrypoint for `bitlock --serve` / `bitlock serve`: binds the HTTP listener, initializes
/// `BitLockServeEngine`, installs shutdown handlers, and runs the OpenAI-compatible server loop.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `parse_serve_args`, `TcpListener::bind`, `BitLockServeEngine::new`, `run_http_server`.
pub fn run_serve(args: &[String]) -> Result<(), String> {
    let Some(cfg) = parse_serve_args(args)? else {
        return Ok(());
    };
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("failed to bind HTTP server on {}: {}", bind_addr, e))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed to query bound address: {}", e))?;

    let password = cfg.password.clone();
    let lan_mode = cfg.lan || local_addr.ip().is_unspecified();
    let open_browser = cfg.open_browser;
    let report_out = cfg.report_out.clone();

    let engine = BitLockServeEngine::new(cfg)?;
    let ckpt_dir_display = engine.ckpt_config_snapshot().ckpt_dir;
    let runtime_cfg = engine.runtime_config_snapshot();
    let cu_display = match runtime_cfg.compute_units_override {
        Some(n) => format!("{} (custom)", n),
        None => format!("{} (auto estimate)", runtime_cfg.effective_compute_units),
    };
    let versions = ServerVersions {
        bitlock: BITLOCK_VERSION.to_string(),
        tokenizers: TOKENIZERS_VERSION.to_string(),
        minijinja: MINIJINJA_VERSION.to_string(),
    };
    let (rebind_tx, rebind_rx) = mpsc::channel::<ListenerRebindRequest>();
    let state = ServeState::with_network(
        Box::new(engine),
        password.clone(),
        lan_mode,
        local_addr.to_string(),
        local_addr.port(),
        Some(rebind_tx),
        versions,
        EMBEDDED_UI_HTML,
    );

    let local_url = format!("http://127.0.0.1:{}", local_addr.port());
    let lan_url = if lan_mode {
        detect_lan_ip().map(|ip| format!("http://{}:{}", ip, local_addr.port()))
    } else {
        None
    };

    eprintln!(
        "[bitlock serve] v{} (tokenizers {}, minijinja {}) listening on http://{}",
        BITLOCK_VERSION, TOKENIZERS_VERSION, MINIJINJA_VERSION, local_addr
    );
    eprintln!("[bitlock serve] Browser UI:  {}", local_url);
    eprintln!("[bitlock serve] OpenAI API:  {}/v1", local_url);
    if let Some(ref url) = lan_url {
        eprintln!("[bitlock serve] LAN / Phone: {}", url);
    } else if lan_mode {
        eprintln!(
            "[bitlock serve] LAN / Phone: bound to 0.0.0.0:{} (could not auto-detect LAN IP)",
            local_addr.port()
        );
    }
    if password.is_some() {
        eprintln!("[bitlock serve] Password:    enabled (required for API & Web UI)");
    }
    eprintln!(
        "[bitlock serve] GPU CUs:     {} — {}",
        cu_display, runtime_cfg.gpu_name
    );
    eprintln!("[bitlock serve] KV ckpt dir: {}", ckpt_dir_display);

    if let Some(ref rp) = report_out {
        let info = json!({
            "bind_addr": local_addr.to_string(),
            "local_url": local_url,
            "lan_url": lan_url,
            "ckpt_dir": ckpt_dir_display,
            "gpu_name": runtime_cfg.gpu_name,
            "compute_units": runtime_cfg.effective_compute_units,
            "compute_units_override": runtime_cfg.compute_units_override,
            "auto_compute_units": runtime_cfg.auto_compute_units,
            "bitlock_version": BITLOCK_VERSION,
            "tokenizers_version": TOKENIZERS_VERSION,
            "minijinja_version": MINIJINJA_VERSION,
        });
        let _ = emit_json(&info, &Some(rp.clone()), false);
    }

    if open_browser {
        open_url_in_browser(&local_url);
    }

    install_signal_handlers();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_watcher = Arc::clone(&shutdown);
    let state_watcher = Arc::clone(&state);

    #[cfg(unix)]
    let watcher_handle = Some(std::thread::spawn(move || {
        while !shutdown_watcher.load(Ordering::Acquire) {
            if GLOBAL_SHUTDOWN.load(Ordering::Acquire) {
                state_watcher.request_stop();
                shutdown_watcher.store(true, Ordering::Release);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }));
    #[cfg(not(unix))]
    let watcher_handle: Option<std::thread::JoinHandle<()>> = {
        let _ = (shutdown_watcher, state_watcher);
        None
    };

    let serve_res = run_http_server_rebindable(
        listener,
        Arc::clone(&state),
        Arc::clone(&shutdown),
        Some(rebind_rx),
        64,
    );
    shutdown.store(true, Ordering::Release);
    if let Some(h) = watcher_handle {
        let _ = h.join();
    }
    serve_res.map_err(|e| format!("HTTP server error: {}", e))
}
