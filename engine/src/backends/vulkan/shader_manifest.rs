// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unified SPIR-V `1.6` shader discovery manifest (`engine/src/backends/vulkan/shader_manifest.rs`).
//!
//! Reads `gpu_vulkan/shader_manifest.json` once per process and resolves every live `.spv` stem
//! across `gpu_vulkan/bin/` and `gpu_vulkan/next_gen/*/bin/` through one single source of truth,
//! removing hardcoded per-dtype folder searches and preventing runtime calls to shaders that were
//! retired to `gpu_vulkan/dead_shaders/`.
//!
//! Used by: `crate::backends::vulkan::pipeline_cache`,
//!          `crate::next_gen_runtime::vulkan_context`.
//! Calls: `serde_json`, `std::fs`, `std::sync::OnceLock`.

use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Expected `schema` field in `gpu_vulkan/shader_manifest.json`.
pub const SHADER_MANIFEST_SCHEMA: &str = "bitlock_shader_manifest_v1";

#[derive(Debug, Deserialize)]
struct RawShaderManifest {
    schema: String,
    shaders: HashMap<String, RawShaderEntry>,
}

#[derive(Debug, Deserialize)]
struct RawShaderEntry {
    path: String,
    family: String,
    bytes: u64,
}

/// Single parsed entry inside [`ShaderManifest`].
#[derive(Clone, Debug)]
pub struct ShaderEntry {
    pub abs_path: PathBuf,
    pub rel_path: String,
    pub family: String,
    pub bytes: u64,
}

/// Loaded unified shader manifest mapping every live `.spv` stem to its resolved path on disk.
#[derive(Debug)]
pub struct ShaderManifest {
    gpu_vulkan_root: PathBuf,
    manifest_path: PathBuf,
    entries: HashMap<String, ShaderEntry>,
}

static GLOBAL_SHADER_MANIFEST: OnceLock<Result<ShaderManifest, String>> = OnceLock::new();

impl ShaderManifest {
    /// Locate `gpu_vulkan/shader_manifest.json` across `BITLOCK_SHADER_MANIFEST`,
    /// executable-relative install paths, `CARGO_MANIFEST_DIR`, and the current directory.
    pub fn find_manifest_path() -> Result<PathBuf, String> {
        if let Ok(env_path) = std::env::var("BITLOCK_SHADER_MANIFEST") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() {
                    return Ok(p);
                }
                return Err(format!(
                    "BITLOCK_SHADER_MANIFEST points to missing file '{}'",
                    p.display()
                ));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                for rel in [
                    PathBuf::from("gpu_vulkan").join("shader_manifest.json"),
                    PathBuf::from("..").join("gpu_vulkan").join("shader_manifest.json"),
                    PathBuf::from("..")
                        .join("share")
                        .join("bitlock")
                        .join("gpu_vulkan")
                        .join("shader_manifest.json"),
                    PathBuf::from("..")
                        .join("..")
                        .join("gpu_vulkan")
                        .join("shader_manifest.json"),
                    PathBuf::from("..")
                        .join("..")
                        .join("..")
                        .join("gpu_vulkan")
                        .join("shader_manifest.json"),
                ] {
                    let cand = exe_dir.join(rel);
                    if cand.is_file() {
                        return Ok(cand);
                    }
                }
            }
        }
        if let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).parent() {
            let p = repo_root.join("gpu_vulkan").join("shader_manifest.json");
            if p.is_file() {
                return Ok(p);
            }
        }
        let cwd_p = PathBuf::from("gpu_vulkan").join("shader_manifest.json");
        if cwd_p.is_file() {
            return Ok(cwd_p);
        }
        Err(
            "could not locate gpu_vulkan/shader_manifest.json (run python3 scripts/generate_shader_manifest.py or set BITLOCK_SHADER_MANIFEST)"
                .to_string(),
        )
    }

    /// Load and parse a `shader_manifest.json` file from disk.
    pub fn load_from_file(manifest_path: &Path) -> Result<Self, String> {
        let raw_text = std::fs::read_to_string(manifest_path).map_err(|e| {
            format!(
                "failed to read shader manifest '{}': {}",
                manifest_path.display(),
                e
            )
        })?;
        let parsed: RawShaderManifest = serde_json::from_str(&raw_text).map_err(|e| {
            format!(
                "failed to parse shader manifest '{}': {}",
                manifest_path.display(),
                e
            )
        })?;
        if parsed.schema != SHADER_MANIFEST_SCHEMA {
            return Err(format!(
                "unsupported shader manifest schema '{}' in '{}' (expected '{}')",
                parsed.schema,
                manifest_path.display(),
                SHADER_MANIFEST_SCHEMA
            ));
        }
        let gpu_vulkan_root = manifest_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("gpu_vulkan"));

        let mut entries = HashMap::with_capacity(parsed.shaders.len());
        for (stem, item) in parsed.shaders {
            let abs_path = gpu_vulkan_root.join(&item.path);
            entries.insert(
                stem,
                ShaderEntry {
                    abs_path,
                    rel_path: item.path,
                    family: item.family,
                    bytes: item.bytes,
                },
            );
        }
        Ok(Self {
            gpu_vulkan_root,
            manifest_path: manifest_path.to_path_buf(),
            entries,
        })
    }

    /// Return the process-wide cached [`ShaderManifest`], loading it once on first access.
    pub fn global() -> Result<&'static Self, String> {
        match GLOBAL_SHADER_MANIFEST.get_or_init(|| {
            let path = Self::find_manifest_path()?;
            Self::load_from_file(&path)
        }) {
            Ok(manifest) => Ok(manifest),
            Err(err) => Err(err.clone()),
        }
    }

    /// Return the resolved `gpu_vulkan/` root directory owning this manifest.
    #[inline]
    pub fn gpu_vulkan_root(&self) -> &Path {
        &self.gpu_vulkan_root
    }

    /// Return the file path this manifest was loaded from.
    #[inline]
    pub fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }

    /// Total number of live `.spv` shaders indexed in this manifest.
    #[inline]
    pub fn shader_count(&self) -> usize {
        self.entries.len()
    }

    /// Resolve a shader stem (without `.spv`) to its full path on disk if present.
    #[inline]
    pub fn resolve_shader_path(&self, stem: &str) -> Option<&Path> {
        self.entries.get(stem).map(|e| e.abs_path.as_path())
    }

    /// Resolve a shader stem to its full [`ShaderEntry`] metadata.
    #[inline]
    pub fn get(&self, stem: &str) -> Option<&ShaderEntry> {
        self.entries.get(stem)
    }

    /// Return `true` when `stem` is listed in the manifest and its `.spv` binary exists on disk.
    #[inline]
    pub fn has_shader(&self, stem: &str) -> bool {
        self.entries
            .get(stem)
            .is_some_and(|entry| entry.abs_path.is_file())
    }

    /// Return sorted shader stems belonging to `family` (e.g. `"bf16"`, `"fp16"`, `"nvfp4"`, `"legacy_bin"`).
    pub fn stems_in_family(&self, family: &str) -> Vec<&str> {
        let mut out: Vec<&str> = self
            .entries
            .iter()
            .filter_map(|(stem, entry)| {
                if entry.family == family {
                    Some(stem.as_str())
                } else {
                    None
                }
            })
            .collect();
        out.sort_unstable();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_shader_manifest_loads_all_live_families_and_excludes_dead_shaders() {
        let manifest = ShaderManifest::global().expect("load gpu_vulkan/shader_manifest.json");
        assert!(
            manifest.shader_count() >= 220,
            "expected >= 220 live shaders in manifest, got {}",
            manifest.shader_count()
        );
        // Live shaders across `gpu_vulkan/bin/` (conv + backbone) and `next_gen` dtype families
        // must resolve cleanly.
        for live_stem in [
            "backbone_rmsnorm_full",
            "conv3d_im2col_b16_full",
            "qwen4_gdn_fused_decode_full",
            "qsa_attn_g12_nvfp4_full",
            "lmhead_bf16_funnel_pass1_draft_core13",
            "gemv_nvfp4_direct_e2m1_delta4_sdot",
        ] {
            assert!(
                manifest.has_shader(live_stem),
                "expected live shader '{live_stem}' in unified manifest"
            );
        }
        // Retired / deleted legacy shaders must NEVER appear in the live manifest.
        for dead_stem in [
            "gemv_bf16_two_plane_fused_tier_b_full",
            "bf16_two_plane_cold_uvec2_full",
            "gemv_bf16_two_plane_fused_moe_tier_b_full",
            "gemv_bf16_two_plane_fused_moe_tier_c_full",
            "bf16_two_plane_cold_moe_uvec2_full",
            "gemm_bf16_two_plane_dense_moe_coop_full",
        ] {
            assert!(
                !manifest.has_shader(dead_stem),
                "dead shader '{dead_stem}' must not appear in unified manifest"
            );
        }
    }
}
