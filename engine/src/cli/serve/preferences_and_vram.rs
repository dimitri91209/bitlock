// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Persisted serve defaults, pure-integer KV VRAM sizing, GPU VRAM probing, and concise OS path formatting.
//!
//! Ordered chronologically: auto KV cache sizing (`compute_auto_kv_cache_size`, `probe_gpu_vram_bytes`) ->
//! persisted preferences (`default_serve_prefs_path`, `PersistedDiskCachePrefs`) -> concise UI path
//! display (`format_short_drive_dir`).
//!
//! Used by: `crate::cli::serve::{mod, engine, quantize_jobs}`.
//! Calls: `crate::backends::vulkan::device_caps::probe_default_vram_bytes`,
//! `crate::serve::kv_disk_cache::{default_ckpt_dir, DEFAULT_MAX_SLOTS}`, `serde_json`, and `std::fs`.

use crate::serve::kv_disk_cache::{default_ckpt_dir, DEFAULT_MAX_SLOTS};
use crate::serve::model_metadata::ModelMetadata;
use std::path::{Path, PathBuf};

/// Compute the largest KV cache size (in tokens) that fits in leftover GPU VRAM,
/// capped at the model's `max_position_embeddings` (`0` floats, pure `u64` integer math).
///
/// Reserves `max(512 MiB, free_vram / 16)` headroom for compute scratch and display/driver overhead,
/// subtracts `meta.disk_bytes` as a conservative weight bound, and aligns down to a multiple of `128`
/// tokens when `>= 128`.
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine::load_path` and unit tests.
/// Calls: Pure integer arithmetic only.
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

/// Query `(free_vram_bytes, total_vram_bytes)` from the default Vulkan device, falling back to `(0, 0)`.
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine::{new, load_path}`.
/// Calls: `crate::backends::vulkan::device_caps::probe_default_vram_bytes`.
pub(super) fn probe_gpu_vram_bytes() -> (u64, u64) {
    crate::backends::vulkan::device_caps::probe_default_vram_bytes().unwrap_or((0, 0))
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    let val = std::env::var_os(key)?;
    if val.is_empty() {
        return None;
    }
    Some(PathBuf::from(val))
}

/// OS-universal path for persisted `bitlock --serve` disk cache defaults
/// (reused across restarts and automatically inherited by OpenCode / external harnesses).
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine::new`.
/// Calls: `std::env::var_os`.
pub fn default_serve_prefs_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = non_empty_env_path("APPDATA") {
            return appdata.join("bitlock").join("serve_defaults.json");
        }
        if let Some(home) = non_empty_env_path("USERPROFILE") {
            return home
                .join(".config")
                .join("bitlock")
                .join("serve_defaults.json");
        }
        return PathBuf::from("bitlock_serve_defaults.json");
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = non_empty_env_path("HOME") {
            return home
                .join("Library")
                .join("Application Support")
                .join("bitlock")
                .join("serve_defaults.json");
        }
        return PathBuf::from("bitlock_serve_defaults.json");
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = non_empty_env_path("XDG_CONFIG_HOME") {
            return xdg.join("bitlock").join("serve_defaults.json");
        }
        if let Some(home) = non_empty_env_path("HOME") {
            return home
                .join(".config")
                .join("bitlock")
                .join("serve_defaults.json");
        }
        PathBuf::from("bitlock_serve_defaults.json")
    }
}

/// Persisted server-wide preferences (`serve_defaults.json`, backwards-compatible via `#[serde(default)]`).
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine`.
/// Calls: `default_ckpt_dir`, `serde_json`, and `std::fs`.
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
    /// Optional user-configured Vulkan GPU Compute Unit count (`None` = auto).
    #[serde(default)]
    pub compute_units: Option<u32>,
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
            compute_units: None,
        }
    }
}

impl PersistedDiskCachePrefs {
    /// Load persisted preferences from `path`, falling back cleanly to `Default` if missing or unreadable.
    ///
    /// Used by: `crate::cli::serve::engine::BitLockServeEngine::new` and unit tests.
    /// Calls: `std::fs::read_to_string`, `serde_json::from_str`.
    pub fn load_from(path: &Path) -> Self {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str::<Self>(&raw).unwrap_or_default()
    }

    /// Atomically write preferences as pretty JSON via a sibling `.json.tmp` file rename.
    ///
    /// Used by: `crate::cli::serve::engine::BitLockServeEngine::{update_ckpt_config, update_model_dirs, update_runtime_config}`.
    /// Calls: `std::fs::{create_dir_all, write, rename}`, `serde_json::to_vec_pretty`.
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

/// Format an OS path concisely in `drive:.../parent/dir` style (works on Linux, macOS, Windows, and Android).
///
/// Used by: `crate::cli::serve::{engine, quantize_jobs}` and unit tests.
/// Calls: `crate::serve::fs_browser::strip_windows_verbatim_str`, `Path::to_string_lossy`.
pub fn format_short_drive_dir(path: &Path) -> String {
    let clean = crate::serve::fs_browser::strip_windows_verbatim_str(&path.to_string_lossy());
    let raw = clean.replace('\\', "/");
    let trimmed = raw.trim_end_matches('/');
    if trimmed.is_empty() {
        return raw;
    }
    // Windows drive letter path (e.g. `C:/data/models/Qwen3-8B`).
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
    // POSIX absolute path (e.g. `/data/models/Qwen--Qwen3-8B` -> `data:/models/Qwen--Qwen3-8B`).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::model_metadata::NativeKvDtype;

    #[test]
    fn auto_kv_cache_size_respects_vram_and_model_max() {
        let mut meta = ModelMetadata {
            id: "test".to_string(),
            display_name: "test".to_string(),
            path: std::env::temp_dir().join("bitlock_test_model"),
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
            source_dtype: "bf16".to_string(),
            source_dtypes: vec!["bf16".to_string()],
            supported_kv_dtypes: vec!["bf16".to_string()],
            kv_bytes_per_token: 147456, // 144 KiB/tok
            disk_bytes: 12 * 1024 * 1024 * 1024,
            shard_count: 1,
            quant: Default::default(),
            defaults: crate::common::sampling_config::CheckpointSamplingDefaults {
                max_new_tokens: 512,
                ..Default::default()
            },
            multimodal: Default::default(),
            media_preprocessor: Default::default(),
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
            ckpt_dir: "/data/nvme/bitlock-kv".to_string(),
            model_dirs: vec!["/data/models".to_string()],
            last_model_dir: "/data/models".to_string(),
            default_output_dir: "/data/quantized".to_string(),
            compute_units: Some(84),
        };
        custom.save_to(&tmp_path).expect("save prefs");
        let loaded = PersistedDiskCachePrefs::load_from(&tmp_path);
        let _ = std::fs::remove_file(&tmp_path);
        assert!(loaded.default_enabled);
        assert_eq!(loaded.max_slots, 12);
        assert_eq!(loaded.ckpt_dir, "/data/nvme/bitlock-kv");
        assert_eq!(loaded.compute_units, Some(84));

        // Legacy JSON without `compute_units` must default cleanly to `None` (auto).
        let legacy: PersistedDiskCachePrefs = serde_json::from_str(
            r#"{"default_enabled":false,"max_slots":8,"ckpt_dir":"/tmp/kv"}"#,
        )
        .expect("deserialize legacy prefs");
        assert_eq!(legacy.compute_units, None);
    }

    #[test]
    fn format_short_drive_dir_handles_posix_and_windows() {
        assert_eq!(
            format_short_drive_dir(Path::new("/data/models/Qwen--Qwen3-8B")),
            "data:/models/Qwen--Qwen3-8B"
        );
        assert_eq!(
            format_short_drive_dir(Path::new("/srv/storage/workspace/proj/models")),
            "srv:/.../proj/models"
        );
        assert_eq!(
            format_short_drive_dir(Path::new("C:\\data\\work\\models\\Qwen3-8B")),
            "C:/.../models/Qwen3-8B"
        );
        assert_eq!(
            format_short_drive_dir(Path::new(r"\\?\D:\models\Qwen3-8B")),
            "D:/models/Qwen3-8B"
        );
        assert_eq!(
            format_short_drive_dir(Path::new("test_models")),
            "test_models"
        );
    }
}
