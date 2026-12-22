// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI handler for `bitlock --serve` (and `bitlock serve`).
//!
//! Launches the zero-Python, offline-by-default OpenAI-compatible HTTP/1.1 + SSE server,
//! wires `ModelMetadata` + `ModelTokenizer` (P2), `Lsi4ModelRunner` streaming callbacks (P3),
//! `DiskCkptManager` persistent KV disk cache (P4b), and the embedded browser chat UI (P5).
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::serve::{http, kv_disk_cache, model_metadata, openai_api, tokenizer}`,
//! `crate::runtime::model_runner::{FinishReason, Lsi4ModelRunner}`.

use crate::cli::args::{emit_json, print_usage};
use crate::common::gpu_abi_layout::{LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN};
use crate::runtime::model_runner::{FinishReason, Lsi4ModelRunner};
use crate::serve::http::detect_lan_ip;
use crate::serve::kv_disk_cache::{
    default_ckpt_dir, is_completed_assistant_turn, CkptKvAccess, DiskCkptConfig, DiskCkptManager,
    KvCacheDtype, KvGeometry, NoExtraState, RopeFingerprintInput, TurnMarkers, DEFAULT_MAX_SLOTS,
    DEFAULT_MIN_TOKENS, DEFAULT_RESTORE_THREADS, DEFAULT_VERIFY_RESTORE,
};
use crate::serve::model_metadata::{ModelMetadata, NativeKvDtype};
use crate::serve::openai_api::{
    run_http_server, CkptConfigSnapshot, EngineStatusSnapshot, GenerationParams, GenerationStats,
    LoadModelRequest, NormalizedMessage, ServeEngine, ServeState, ServerVersions,
    UpdateCkptConfigRequest,
};
use crate::serve::tokenizer::{ChatMessage, ChatTemplateOptions, ModelTokenizer};
use crate::serve::{BITLOCK_VERSION, EMBEDDED_UI_HTML, MINIJINJA_VERSION, TOKENIZERS_VERSION};
use serde_json::{json, Value};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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

/// Parsed CLI configuration for `bitlock --serve`.
#[derive(Debug, Clone)]
pub struct ServeCliConfig {
    pub host: String,
    pub port: u16,
    pub lan: bool,
    pub model: Option<PathBuf>,
    pub models_dirs: Vec<PathBuf>,
    pub max_seq_len: Option<u32>,
    pub kv_dtype: String,
    pub backend: String,
    pub ckpt_dir: PathBuf,
    pub max_slots: usize,
    pub min_tokens: usize,
    pub restore_threads: usize,
    pub verify_restore: bool,
    pub api_key: Option<String>,
    pub open_browser: bool,
    pub report_out: Option<String>,
}

impl Default for ServeCliConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8096,
            lan: false,
            model: None,
            models_dirs: Vec::new(),
            max_seq_len: None,
            kv_dtype: "auto".to_string(),
            backend: "auto".to_string(),
            ckpt_dir: default_ckpt_dir(),
            max_slots: DEFAULT_MAX_SLOTS,
            min_tokens: DEFAULT_MIN_TOKENS,
            restore_threads: DEFAULT_RESTORE_THREADS,
            verify_restore: DEFAULT_VERIFY_RESTORE,
            api_key: None,
            open_browser: false,
            report_out: None,
        }
    }
}

/// Parse CLI arguments for `bitlock --serve`.
pub fn parse_serve_args(args: &[String]) -> Result<Option<ServeCliConfig>, String> {
    let mut cfg = ServeCliConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some(val) = arg.strip_prefix("--verify-restore=") {
            cfg.verify_restore = match val.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => true,
                "false" | "0" | "no" | "off" => false,
                other => return Err(format!("invalid --verify-restore value '{}'", other)),
            };
            i += 1;
            continue;
        }
        match arg {
            "--serve" => {}
            "--host" => {
                i += 1;
                cfg.host = args.get(i).ok_or("missing --host value")?.clone();
            }
            "--port" => {
                i += 1;
                cfg.port = args
                    .get(i)
                    .ok_or("missing --port value")?
                    .parse::<u16>()
                    .map_err(|_| "invalid --port value")?;
            }
            "--lan" => {
                cfg.lan = true;
            }
            "--model" | "-m" => {
                i += 1;
                cfg.model = Some(PathBuf::from(args.get(i).ok_or("missing --model path")?));
            }
            "--models-dir" => {
                i += 1;
                cfg.models_dirs
                    .push(PathBuf::from(args.get(i).ok_or("missing --models-dir path")?));
            }
            "--max-seq-len" => {
                i += 1;
                let n = args
                    .get(i)
                    .ok_or("missing --max-seq-len value")?
                    .parse::<u32>()
                    .map_err(|_| "invalid --max-seq-len value")?;
                if n < 16 {
                    return Err("--max-seq-len must be >= 16".to_string());
                }
                cfg.max_seq_len = Some(n);
            }
            "--kv-dtype" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing --kv-dtype value")?
                    .to_ascii_lowercase();
                validate_kv_dtype_flag(&raw)?;
                cfg.kv_dtype = raw;
            }
            "--backend" => {
                i += 1;
                cfg.backend = args
                    .get(i)
                    .ok_or("missing --backend value")?
                    .to_ascii_lowercase();
            }
            "--ckpt-dir" => {
                i += 1;
                cfg.ckpt_dir = PathBuf::from(args.get(i).ok_or("missing --ckpt-dir path")?);
            }
            "--max-slots" => {
                i += 1;
                cfg.max_slots = args
                    .get(i)
                    .ok_or("missing --max-slots value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --max-slots value")?;
            }
            "--min-tokens" => {
                i += 1;
                cfg.min_tokens = args
                    .get(i)
                    .ok_or("missing --min-tokens value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --min-tokens value")?;
            }
            "--restore-threads" => {
                i += 1;
                cfg.restore_threads = args
                    .get(i)
                    .ok_or("missing --restore-threads value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --restore-threads value")?
                    .max(1);
            }
            "--verify-restore" => {
                cfg.verify_restore = true;
            }
            "--no-verify-restore" => {
                cfg.verify_restore = false;
            }
            "--api-key" => {
                i += 1;
                let key = args.get(i).ok_or("missing --api-key value")?.clone();
                cfg.api_key = if key.is_empty() { None } else { Some(key) };
            }
            "--open" => {
                cfg.open_browser = true;
            }
            "--report-out" => {
                i += 1;
                cfg.report_out = Some(args.get(i).ok_or("missing --report-out path")?.clone());
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            other => return Err(format!("unknown flag '{}' for --serve", other)),
        }
        i += 1;
    }

    if cfg.lan {
        cfg.host = "0.0.0.0".to_string();
    }
    Ok(Some(cfg))
}

fn validate_kv_dtype_flag(raw: &str) -> Result<(), String> {
    match raw {
        "auto" | "bf16" | "fp16" | "fp32" => Ok(()),
        "fp8" | "int8" | "int4" => Err(format!(
            "KV cache dtype '{}' is not yet enabled (Roadmap #2); use auto, bf16, fp16, or fp32",
            raw
        )),
        other => Err(format!(
            "invalid --kv-dtype '{}' (expected auto|bf16|fp16|fp32)",
            other
        )),
    }
}

fn resolve_backend_code(backend: &str) -> Result<u32, String> {
    match backend {
        "auto" | "vulkan" => Ok(LSI4_BACKEND_VULKAN as u32),
        "hip" => Ok(LSI4_BACKEND_HIP as u32),
        other => Err(format!(
            "unsupported --backend '{}' (expected auto|vulkan|hip)",
            other
        )),
    }
}

fn open_url_in_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let res = Command::new("open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let res = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let res = Command::new("xdg-open").arg(url).spawn();
    if let Err(e) = res {
        eprintln!("[bitlock serve] could not open browser for {}: {}", url, e);
    }
}

/// Bulk KV buffer bridge over `Lsi4ModelRunner` for `DiskCkptManager`.
struct RunnerKvAccess<'a> {
    runner: &'a Lsi4ModelRunner,
    tok_record_bytes: usize,
    layer_bytes: usize,
    kv_each_bytes: usize,
    err: AtomicBool,
}

impl<'a> RunnerKvAccess<'a> {
    fn new(runner: &'a Lsi4ModelRunner, geometry: &KvGeometry) -> Self {
        Self {
            runner,
            tok_record_bytes: geometry.tok_record_bytes().unwrap_or(0),
            layer_bytes: geometry.layer_record_bytes().unwrap_or(0),
            kv_each_bytes: geometry.k_or_v_bytes_per_tok_layer().unwrap_or(0),
            err: AtomicBool::new(false),
        }
    }
}

impl<'a> CkptKvAccess for RunnerKvAccess<'a> {
    fn read_kv(&self, layer: usize, pos: usize, dst_k: &mut [u8], dst_v: &mut [u8]) {
        if self.tok_record_bytes == 0 || self.kv_each_bytes == 0 {
            self.err.store(true, Ordering::Relaxed);
            return;
        }
        let mut rec = vec![0u8; self.tok_record_bytes];
        if self
            .runner
            .gather_kv_range(pos as u32, (pos + 1) as u32, &mut rec)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
            return;
        }
        let base = layer * self.layer_bytes;
        let k_len = dst_k.len().min(self.kv_each_bytes);
        let v_len = dst_v.len().min(self.kv_each_bytes);
        dst_k[..k_len].copy_from_slice(&rec[base..base + k_len]);
        dst_v[..v_len].copy_from_slice(&rec[base + self.kv_each_bytes..base + self.kv_each_bytes + v_len]);
    }

    fn write_kv(&self, layer: usize, pos: usize, src_k: &[u8], src_v: &[u8]) {
        if self.tok_record_bytes == 0 || self.kv_each_bytes == 0 {
            self.err.store(true, Ordering::Relaxed);
            return;
        }
        let mut rec = vec![0u8; self.tok_record_bytes];
        if self
            .runner
            .gather_kv_range(pos as u32, (pos + 1) as u32, &mut rec)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
            return;
        }
        let base = layer * self.layer_bytes;
        let k_len = src_k.len().min(self.kv_each_bytes);
        let v_len = src_v.len().min(self.kv_each_bytes);
        rec[base..base + k_len].copy_from_slice(&src_k[..k_len]);
        rec[base + self.kv_each_bytes..base + self.kv_each_bytes + v_len]
            .copy_from_slice(&src_v[..v_len]);
        if self
            .runner
            .scatter_kv_range(pos as u32, (pos + 1) as u32, &rec)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
        }
    }

    fn gather_range(&self, lo: usize, hi: usize, dst: &mut [u8]) -> bool {
        if hi <= lo {
            return true;
        }
        if self
            .runner
            .gather_kv_range(lo as u32, hi as u32, dst)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
            return false;
        }
        true
    }

    fn scatter_range(&self, lo: usize, hi: usize, src: &[u8]) -> bool {
        if hi <= lo {
            return true;
        }
        if self
            .runner
            .scatter_kv_range(lo as u32, hi as u32, src)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
            return false;
        }
        true
    }

    fn ok(&self) -> bool {
        !self.err.load(Ordering::Relaxed)
    }
}

fn build_turn_markers(tok: &ModelTokenizer) -> TurnMarkers {
    let encode_single = |s: &str| -> Vec<u32> {
        tok.encode(s, false)
            .ok()
            .filter(|v| v.len() == 1)
            .unwrap_or_default()
    };
    let mut msg_start_ids = encode_single("<|im_start|>");
    if msg_start_ids.is_empty() {
        msg_start_ids = encode_single("<|start_header_id|>");
    }
    let mut msg_end_ids = encode_single("<|im_end|>");
    if msg_end_ids.is_empty() {
        msg_end_ids = encode_single("<|eot_id|>");
    }
    let system_id = encode_single("system").into_iter().next();
    let think_open_ids = encode_single("<think>");
    let think_close_ids = encode_single("</think>");
    let tool_call_open_ids = encode_single("<tool_call>");
    let tool_call_close_ids = encode_single("</tool_call>");
    let mut whitespace_ids = Vec::new();
    for ws in ["\n", "\n\n", " "] {
        for id in encode_single(ws) {
            if !whitespace_ids.contains(&id) {
                whitespace_ids.push(id);
            }
        }
    }
    TurnMarkers {
        msg_start_ids,
        msg_end_ids,
        system_id,
        think_open_ids,
        think_close_ids,
        tool_call_open_ids,
        tool_call_close_ids,
        whitespace_ids,
    }
}

struct ActiveLoadedModel {
    meta: ModelMetadata,
    tokenizer: ModelTokenizer,
    runner: Lsi4ModelRunner,
    ckpt: DiskCkptManager,
    ckpt_slot: Option<u64>,
    turn_markers: TurnMarkers,
    max_seq_len: u32,
    use_graph: bool,
    kv_geometry: KvGeometry,
}

/// Compute the largest KV cache size (in tokens) that fits in leftover GPU VRAM,
/// capped at the model's `max_position_embeddings` (`0` floats, pure `u64` integer math).
///
/// Reserves `max(512 MiB, free_vram / 16)` headroom for compute scratch and display/driver overhead,
/// subtracts `meta.disk_bytes` as a conservative weight bound, and aligns down to a multiple of `128`
/// tokens when `>= 128`.
pub fn compute_auto_kv_cache_size(meta: &ModelMetadata, free_vram_bytes: u64) -> u32 {
    let model_max = if meta.max_position_embeddings > 0 {
        meta.max_position_embeddings
    } else {
        4096
    };
    if free_vram_bytes == 0 || meta.kv_bytes_per_token == 0 {
        return model_max.clamp(16, 4096) as u32;
    }
    let headroom = (512u64 * 1024 * 1024).max(free_vram_bytes / 16);
    let avail_for_kv = free_vram_bytes
        .saturating_sub(meta.disk_bytes)
        .saturating_sub(headroom);
    let raw_fit = avail_for_kv / meta.kv_bytes_per_token;
    let aligned_fit = if raw_fit >= 128 {
        raw_fit & !127u64
    } else {
        raw_fit
    };
    aligned_fit.min(model_max).max(16).min(u32::MAX as u64) as u32
}

fn probe_gpu_vram_bytes() -> (u64, u64) {
    if let Ok(vk) = crate::backends::vulkan::VulkanBackend::new() {
        if let Ok((free, total)) = vk.mem_info() {
            return (free as u64, total as u64);
        }
    }
    (0, 0)
}

/// OS-universal path for persisted `bitlock --serve` disk cache defaults
/// (reused across restarts and automatically inherited by OpenCode / external harnesses).
pub fn default_serve_prefs_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            let trimmed = appdata.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("bitlock")
                    .join("serve_defaults.json");
            }
        }
        if let Ok(home) = std::env::var("USERPROFILE") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".config")
                    .join("bitlock")
                    .join("serve_defaults.json");
            }
        }
        return PathBuf::from("bitlock_serve_defaults.json");
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("Library")
                    .join("Application Support")
                    .join("bitlock")
                    .join("serve_defaults.json");
            }
        }
        return PathBuf::from("bitlock_serve_defaults.json");
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("bitlock")
                    .join("serve_defaults.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".config")
                    .join("bitlock")
                    .join("serve_defaults.json");
            }
        }
        PathBuf::from("bitlock_serve_defaults.json")
    }
}

/// Persisted server-wide preferences (`serve_defaults.json`, backwards-compatible via `#[serde(default)]`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PersistedDiskCachePrefs {
    pub default_enabled: bool,
    pub max_slots: usize,
    pub ckpt_dir: String,
    #[serde(default)]
    pub model_dirs: Vec<String>,
    #[serde(default)]
    pub last_model_dir: String,
    #[serde(default)]
    pub default_output_dir: String,
}

impl Default for PersistedDiskCachePrefs {
    fn default() -> Self {
        Self {
            default_enabled: false,
            max_slots: DEFAULT_MAX_SLOTS,
            ckpt_dir: default_ckpt_dir().to_string_lossy().into_owned(),
            model_dirs: Vec::new(),
            last_model_dir: String::new(),
            default_output_dir: String::new(),
        }
    }
}

/// Format an OS path concisely in `drive:.../parent/dir` style (works on Linux, macOS, and Windows).
pub fn format_short_drive_dir(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    let trimmed = raw.trim_end_matches('/');
    if trimmed.is_empty() {
        return raw;
    }
    // Windows drive letter path (e.g. `C:/Users/me/models/Qwen3-8B`).
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        let drive = &trimmed[..2];
        let rest = trimmed[2..].trim_start_matches('/');
        let parts: Vec<&str> = rest.split('/').filter(|p| !p.is_empty()).collect();
        if parts.len() <= 2 {
            return format!("{}/{}", drive, parts.join("/"));
        }
        return format!("{}/.../{}/{}", drive, parts[parts.len() - 2], parts[parts.len() - 1]);
    }
    // Relative path (e.g. `test_models` or `./models/qwen`) — keep as-is instead of faking a root drive.
    if !trimmed.starts_with('/') {
        return trimmed.to_string();
    }
    // POSIX absolute path (e.g. `/mnt/models/Qwen--Qwen3-8B` -> `mnt:/models/Qwen--Qwen3-8B`).
    let parts: Vec<&str> = trimmed.split('/').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return "/".to_string();
    }
    if parts.len() == 1 {
        return format!("{}:/", parts[0]);
    }
    if parts.len() == 2 {
        return format!("{}:/{}", parts[0], parts[1]);
    }
    if parts.len() == 3 {
        return format!("{}:/{}/{}", parts[0], parts[1], parts[2]);
    }
    format!(
        "{}:/.../{}/{}",
        parts[0],
        parts[parts.len() - 2],
        parts[parts.len() - 1]
    )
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

struct QuantizeJobManager {
    status: Arc<std::sync::Mutex<QuantizeJobStatus>>,
    cancel: Arc<AtomicBool>,
}

impl QuantizeJobManager {
    fn new() -> Self {
        Self {
            status: Arc::new(std::sync::Mutex::new(QuantizeJobStatus::default())),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    fn snapshot(&self) -> Value {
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
}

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

fn format_id_meta(fmt: crate::next_gen_codec::binary_format::FormatId) -> (&'static str, &'static str, &'static str) {
    use crate::next_gen_codec::binary_format::FormatId;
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
        FormatId::Bf16SubtractiveSevenOctave => ("BF16 Subtractive 7-Octave", "Repo default for BF16: strict 3-pass same-sign subtractive 7-octave + ctz codec (zero Tail16, zero finite Row-CSR).", "bf16"),
    }
}

impl PersistedDiskCachePrefs {
    pub fn load_from(path: &Path) -> Self {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str::<Self>(&raw).unwrap_or_default()
    }

    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create config dir '{}': {}", parent.display(), e))?;
            }
        }
        let body = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("serialize serve_defaults.json: {}", e))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, &body)
            .map_err(|e| format!("write '{}': {}", tmp.display(), e))?;
        #[cfg(windows)]
        if path.exists() {
            let _ = std::fs::remove_file(path);
        }
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("rename '{}' -> '{}': {}", tmp.display(), path.display(), e))?;
        Ok(())
    }
}

/// Live `ServeEngine` backed by `Lsi4ModelRunner`, `ModelTokenizer`, and `DiskCkptManager`.
pub struct BitLockServeEngine {
    cli: ServeCliConfig,
    catalog: Vec<ModelMetadata>,
    active: Option<ActiveLoadedModel>,
    backend_code: u32,
    warned_non_greedy: bool,
    last_free_vram_bytes: u64,
    last_total_vram_bytes: u64,
    prefs_path: PathBuf,
    disk_cache_prefs: PersistedDiskCachePrefs,
    quantize_job: QuantizeJobManager,
}

impl BitLockServeEngine {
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
        cli.models_dirs = merged_dirs.clone();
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
            warned_non_greedy: false,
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
        let runner = Lsi4ModelRunner::open(model_dir, self.backend_code, max_seq_len, 0)?;
        let geom = runner.kv_cache_geometry();
        let ckpt_dtype = KvCacheDtype::from_str_name(runner.active_kv_dtype_name())
            .unwrap_or_else(|| match meta.native_kv_dtype {
                NativeKvDtype::Bf16 => KvCacheDtype::Bf16,
                NativeKvDtype::Fp16 => KvCacheDtype::Fp16,
                NativeKvDtype::Fp32 => KvCacheDtype::Fp32,
            });
        let kv_geometry = KvGeometry::native(geom.num_layers, geom.num_kv_heads, geom.head_dim, ckpt_dtype);
        let turn_markers = build_turn_markers(&tokenizer);
        let ckpt_cfg = DiskCkptConfig {
            dir: self.cli.ckpt_dir.clone(),
            max_slots: self.cli.max_slots,
            min_tokens: self.cli.min_tokens,
            restore_threads: self.cli.restore_threads,
            verify_restore: self.cli.verify_restore,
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
                supported_kv_dtypes: vec!["bf16".to_string(), "fp16".to_string(), "fp32".to_string()],
                free_vram_bytes: self.last_free_vram_bytes,
                total_vram_bytes: self.last_total_vram_bytes,
                ..Default::default()
            };
        };
        let info = active.runner.info();
        let backend_name = match info.active_backend as u8 {
            LSI4_BACKEND_VULKAN => "vulkan",
            LSI4_BACKEND_HIP => "hip",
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
            let canon = std::fs::canonicalize(&p).unwrap_or(p);
            if !self.cli.models_dirs.iter().any(|existing| {
                std::fs::canonicalize(existing).unwrap_or_else(|_| existing.clone()) == canon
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
        use crate::common::disable_flags::CANONICAL_DTYPE_FLAG_BITS;
        use crate::common::hardware_specs::{arch_has_native_fp4_tensor_cores, detect_host_gpu_arch};
        use crate::next_gen_codec::binary_format::FormatId;
        use crate::next_gen_codec::safetensors_io::{
            is_next_gen_quantized_checkpoint, is_pure_bf16_checkpoint,
        };

        let scanned: Vec<ModelMetadata> = if let Some(sd) = source_dir.filter(|s| !s.trim().is_empty()) {
            let p = PathBuf::from(sd.trim());
            if p.is_dir() {
                ModelMetadata::scan_models(&[p], None)
            } else {
                Vec::new()
            }
        } else {
            self.catalog.clone()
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
            .map(|m| m.native_kv_dtype.as_str().to_ascii_lowercase())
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
                        format!("Requires BF16 source model (selected model is {}).", src_dtype.to_uppercase()),
                    ),
                    "fp16" if src_dtype == "fp16" => (true, String::new()),
                    "fp16" => (
                        false,
                        format!("Requires FP16 source model (selected model is {}).", src_dtype.to_uppercase()),
                    ),
                    "fp32" if src_dtype == "fp32" => (true, String::new()),
                    "fp32" => (
                        false,
                        format!("Requires FP32 source model (selected model is {}).", src_dtype.to_uppercase()),
                    ),
                    "int8" if src_dtype == "i8" || src_dtype == "int8" => (true, String::new()),
                    "int8" => (
                        false,
                        format!("Requires INT8 source model (selected model is {}).", src_dtype.to_uppercase()),
                    ),
                    "fp8" if src_dtype.contains("f8") || src_dtype.contains("fp8") => (true, String::new()),
                    "fp8" => (
                        false,
                        format!("Requires FP8 source model (selected model is {}).", src_dtype.to_uppercase()),
                    ),
                    "nvfp4" if has_native_fp4 => (true, String::new()),
                    "nvfp4" => (
                        false,
                        "Target hardware lacks native FP4 tensor cores for this NVFP4 layout.".to_string(),
                    ),
                    _ => (true, String::new()),
                }
            };
            let is_recommended = match (target_kind, raw_id) {
                ("bf16", 10) => true,
                ("fp16", 5) => true,
                ("fp32", 6) => true,
                ("int8", 7) => true,
                ("fp8", 8) => true,
                ("nvfp4", 9) => true,
                _ => false,
            };
            let (selectable, display_reason) = if !applicable {
                (false, reason)
            } else if is_recommended {
                (
                    false,
                    "Auto-selected by quantize-model (not individually overridable via CLI yet)."
                        .to_string(),
                )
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
                "id": "mode:compact",
                "label": "Compact mode (default)",
                "tooltip": "Selects smallest lossless/greedy-exact encoding per tile that beats native latency.",
                "applicable": true,
                "reason": "",
                "default_checked": true,
            }),
            json!({
                "id": "mode:bitwise_strict",
                "label": "Bitwise strict",
                "tooltip": "Forces strict bitwise-identical execution mode (--bitwise-strict / --accuracy-mode strict).",
                "applicable": true,
                "reason": "",
                "default_checked": false,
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

        let recommended_formats = vec![
            json!({
                "input_dtype": "BF16",
                "format_id": 10,
                "format_label": "BF16 Subtractive 7-Octave (ID 10)",
                "reason": "Current repo default: strict 3-pass same-sign subtractive 7-octave + ctz codec, zero Tail16, zero finite Row-CSR.",
            }),
            json!({
                "input_dtype": "FP16",
                "format_id": 5,
                "format_label": "FP16 Chained Popcount 10-Oct Direct (ID 5)",
                "reason": "Canonical lossless FP16 exponent-delta chain encoding.",
            }),
            json!({
                "input_dtype": "FP32",
                "format_id": 6,
                "format_label": "FP32 Chained Popcount 11-Oct Direct (ID 6)",
                "reason": "Canonical lossless FP32 exponent-delta chain encoding.",
            }),
            json!({
                "input_dtype": "INT8",
                "format_id": 7,
                "format_label": "INT8 Centered 7-Bit SWAR Tile (ID 7)",
                "reason": "Canonical lossless INT8 SWAR tile layout.",
            }),
            json!({
                "input_dtype": "FP8",
                "format_id": 8,
                "format_label": "FP8 E4M3 Modal 2-Bit Tile (ID 8)",
                "reason": "Canonical lossless FP8 modal exponent tile layout.",
            }),
            json!({
                "input_dtype": "NVFP4",
                "format_id": 9,
                "format_label": "NVFP4 E2M1 Delta-4 Scales (ID 9)",
                "reason": "Recommended only on GPUs with native FP4 tensor cores (disabled by default on RDNA 4 / Vulkan).",
            }),
        ];

        json!({
            "source_models": source_models,
            "host_arch": host_arch,
            "has_native_fp4": has_native_fp4,
            "selected_model": selected_meta.map(|m| json!({
                "id": m.id,
                "path": m.path.to_string_lossy(),
                "native_dtype": m.native_kv_dtype.as_str(),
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

    fn start_quantize_job(&mut self, req: &Value) -> Result<Value, String> {
        use crate::next_gen_codec::safetensors_io::is_next_gen_quantized_checkpoint;
        {
            let st = self
                .quantize_job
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
        if let (Ok(ci), Ok(co)) = (std::fs::canonicalize(&input_path), std::fs::canonicalize(&output_path)) {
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
        if let Some(fmt) = req.get("format").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
            args.push("--format".to_string());
            args.push(fmt.trim().to_string());
        }
        if let Some(mem) = req.get("max_memory").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
            args.push("--max-memory".to_string());
            args.push(mem.trim().to_string());
        }
        if req.get("bitwise_strict").and_then(Value::as_bool) == Some(true) {
            args.push("--bitwise-strict".to_string());
        } else {
            args.push("--accuracy-mode".to_string());
            args.push("compact".to_string());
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
        let status_arc = Arc::clone(&self.quantize_job.status);
        let cancel_arc = Arc::clone(&self.quantize_job.cancel);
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

        Ok(self.quantize_job.snapshot())
    }

    fn quantize_job_status(&self) -> Value {
        self.quantize_job.snapshot()
    }

    fn cancel_quantize_job(&mut self) -> Value {
        self.quantize_job.cancel.store(true, Ordering::Release);
        json!({ "cancelling": true })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let active = self
            .active
            .as_ref()
            .ok_or_else(|| "no model is currently loaded".to_string())?;
        active.tokenizer.encode(text, false)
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
        if let Some(temp) = params.temperature {
            if temp > 0.0 && !self.warned_non_greedy {
                eprintln!(
                    "[bitlock serve] note: temperature={} requested; non-greedy stochastic sampling \
                     awaits PLAN_STOCHASTIC_SPEC_DECODE — using exact greedy path for now.",
                    temp
                );
                self.warned_non_greedy = true;
            }
        }

        let use_disk_cache = params
            .use_disk_cache
            .unwrap_or(self.disk_cache_prefs.default_enabled);

        // Check persistent KV disk cache for an exact committed prefix (never double-step token M-1
        // and never reuse a diverged slot suffix on edited turns).
        let mut kv_prefix_len = 0u32;
        if use_disk_cache && active.ckpt.enabled() && prompt_ids.len() > active.ckpt.config().min_tokens {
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

        let res = active.runner.generate_greedy_stream_with_prefix(
            prompt_ids,
            kv_prefix_len,
            params.max_new_tokens,
            eos_ids,
            use_graph,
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

/// Entrypoint for `bitlock --serve` / `bitlock serve`.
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

    let api_key = cfg.api_key.clone();
    let lan_mode = cfg.lan;
    let open_browser = cfg.open_browser;
    let report_out = cfg.report_out.clone();

    let engine = BitLockServeEngine::new(cfg)?;
    let ckpt_dir_display = engine.ckpt_config_snapshot().ckpt_dir;
    let versions = ServerVersions {
        bitlock: BITLOCK_VERSION.to_string(),
        tokenizers: TOKENIZERS_VERSION.to_string(),
        minijinja: MINIJINJA_VERSION.to_string(),
    };
    let state = ServeState::new(Box::new(engine), api_key, versions, EMBEDDED_UI_HTML);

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
    eprintln!("[bitlock serve] KV ckpt dir: {}", ckpt_dir_display);

    if let Some(ref rp) = report_out {
        let info = json!({
            "bind_addr": local_addr.to_string(),
            "local_url": local_url,
            "lan_url": lan_url,
            "ckpt_dir": ckpt_dir_display,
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

    let serve_res = run_http_server(listener, Arc::clone(&state), Arc::clone(&shutdown), 64);
    shutdown.store(true, Ordering::Release);
    if let Some(h) = watcher_handle {
        let _ = h.join();
    }
    serve_res.map_err(|e| format!("HTTP server error: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_serve_flags_and_lan_override() {
        let args: Vec<String> = [
            "--lan",
            "--port",
            "9100",
            "--models-dir",
            "/models/a",
            "--models-dir",
            "/models/b",
            "--max-seq-len",
            "2048",
            "--kv-dtype",
            "bf16",
            "--max-slots",
            "4",
            "--min-tokens",
            "1024",
            "--restore-threads",
            "3",
            "--verify-restore=false",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_serve_args(&args).unwrap().unwrap();
        assert!(cfg.lan);
        assert_eq!(cfg.host, "0.0.0.0");
        assert_eq!(cfg.port, 9100);
        assert_eq!(cfg.models_dirs.len(), 2);
        assert_eq!(cfg.max_seq_len, Some(2048));
        assert_eq!(cfg.kv_dtype, "bf16");
        assert_eq!(cfg.max_slots, 4);
        assert_eq!(cfg.min_tokens, 1024);
        assert_eq!(cfg.restore_threads, 3);
        assert!(!cfg.verify_restore);
    }

    #[test]
    fn rejects_phase_g_quantized_kv_dtypes() {
        let args = vec!["--kv-dtype".to_string(), "fp8".to_string()];
        let err = parse_serve_args(&args).unwrap_err();
        assert!(err.contains("Roadmap #2"));
    }

    #[test]
    fn auto_kv_cache_size_respects_vram_and_model_max() {
        let mut meta = ModelMetadata {
            id: "test".to_string(),
            display_name: "test".to_string(),
            path: PathBuf::from("/tmp/test"),
            architectures: vec![],
            model_type: "llama".to_string(),
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            hidden_size: 4096,
            vocab_size: 151936,
            max_position_embeddings: 40960,
            tie_word_embeddings: false,
            native_kv_dtype: NativeKvDtype::Bf16,
            supported_kv_dtypes: vec!["bf16".to_string()],
            kv_bytes_per_token: 147456, // 144 KiB/tok
            disk_bytes: 12 * 1024 * 1024 * 1024,
            shard_count: 1,
            quant: Default::default(),
            defaults: crate::serve::model_metadata::GenerationDefaults {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                max_new_tokens: 512,
                bos_token_id: None,
                eos_token_ids: vec![],
                pad_token_id: None,
                do_sample: false,
                sources: Default::default(),
            },
            multimodal: Default::default(),
            template: Default::default(),
            has_tokenizer_json: true,
        };
        // 32 GiB free fits full 40,960 model max.
        assert_eq!(compute_auto_kv_cache_size(&meta, 32 * 1024 * 1024 * 1024), 40960);
        // 16 GiB free: 16 GiB - 12 GiB - 1 GiB headroom = 3 GiB -> 21,845 tok -> aligned down to 21,760.
        assert_eq!(compute_auto_kv_cache_size(&meta, 16 * 1024 * 1024 * 1024), 21760);
        // Smaller model max always caps.
        meta.max_position_embeddings = 2048;
        assert_eq!(compute_auto_kv_cache_size(&meta, 32 * 1024 * 1024 * 1024), 2048);
    }

    #[test]
    fn persisted_disk_cache_prefs_roundtrip_and_default_off() {
        let defaults = PersistedDiskCachePrefs::default();
        assert!(!defaults.default_enabled);
        assert_eq!(defaults.max_slots, DEFAULT_MAX_SLOTS);

        let tmp_path = std::env::temp_dir().join(format!(
            "bitlock_prefs_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let custom = PersistedDiskCachePrefs {
            default_enabled: true,
            max_slots: 12,
            ckpt_dir: "/mnt/nvme/bitlock-kv".to_string(),
            model_dirs: vec!["/mnt/models".to_string()],
            last_model_dir: "/mnt/models".to_string(),
            default_output_dir: "/mnt/quantized".to_string(),
        };
        custom.save_to(&tmp_path).expect("save prefs");
        let loaded = PersistedDiskCachePrefs::load_from(&tmp_path);
        let _ = std::fs::remove_file(&tmp_path);
        assert!(loaded.default_enabled);
        assert_eq!(loaded.max_slots, 12);
        assert_eq!(loaded.ckpt_dir, "/mnt/nvme/bitlock-kv");
    }

    #[test]
    fn format_short_drive_dir_handles_posix_and_windows() {
        assert_eq!(
            format_short_drive_dir(Path::new("/mnt/models/Qwen--Qwen3-8B")),
            "mnt:/models/Qwen--Qwen3-8B"
        );
        assert_eq!(
            format_short_drive_dir(Path::new("/home/no/Desktop/proj/models")),
            "home:/.../proj/models"
        );
        assert_eq!(
            format_short_drive_dir(Path::new("C:\\Users\\no\\models\\Qwen3-8B")),
            "C:/.../models/Qwen3-8B"
        );
        assert_eq!(
            format_short_drive_dir(Path::new("test_models")),
            "test_models"
        );
    }
}
