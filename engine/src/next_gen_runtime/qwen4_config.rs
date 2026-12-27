// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Canonical configuration parser for `qwen4_exp` multimodal checkpoints
//! (`Qwen3.8-Flash-Next-NVFP4`, both `nvidia--` `MIXED_PRECISION` and `dealignai--`
//! `ABLITERATED` `NVFP4` layouts).
//!
//! Used by: `S8` bring-up & `Rule #1` verification (`qwen4_runner`, CLI harnesses).
//! Calls: `std::fs`, `std::path::Path`, `serde_json::Value`.
//!
//! Verified schema invariants encoded here (`docs/QWEN4_EXP_NVFP4_IMPLEMENTATION_SPEC.md`):
//! - `text_config.ple_layer_ids` in `config.json` is 1-indexed (`[2]`), while all `138`
//!   safetensors tensors and runtime execution use 0-indexed `layers.1.ple.*`.
//! - `dealignai--` omits `text_config.norm_topk_prob` (defaults to `true` for `qwen4_exp`),
//!   omits `text_config.number_of_conv_states` (defaults to `linear_conv_kernel_dim - 1 = 3`),
//!   and sets `vision_config.model_type = "qwen4_exp"` instead of `"qwen4_exp_vision"`.
//! - `dealignai--` stores `mtp.layers.0.mlp.experts` as two fused `BF16` tensors
//!   (`down_proj` `[512, 2560, 640]`, `gate_up_proj` `[512, 1280, 2560]`), whereas `nvidia--`
//!   stores `512` per-expert `F8_E4M3` matrices with `BF16` `128x128` `weight_scale_inv`.
//! - Zero floating-point math is used for integer geometry, offsets, or token budgets;
//!   `rms_norm_eps`, `rope_theta`, and `partial_rotary_factor` are preserved as exact IEEE-754
//!   `f32` bit patterns for `backbone/` transcendental shaders (`Core Rule 14`).

use crate::common::sampling_config::{CheckpointSamplingDefaults, SamplingDecimal};
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::path::Path;

/// Attention mechanism for a single `qwen4_exp` decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    /// Gated DeltaNet (`linear_attention`).
    LinearAttentionGdn,
    /// Qwen Sparse Attention with Lightning Indexer (`full_attention`).
    FullAttentionQsa,
}

/// On-disk storage format of `mtp.layers.0.mlp.experts` across supported checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4MtpExpertLayout {
    /// `nvidia--`: per-expert `F8_E4M3` matrices with `BF16` `128x128` `weight_scale_inv`.
    PerExpertFp8Block128,
    /// `dealignai--`: fused `[512, 2560, 640]` `down_proj` and `[512, 1280, 2560]` `gate_up_proj` in `BF16`.
    FusedBf16,
    /// Present only in config; shard headers were not inspected or no MTP experts exist.
    Unknown,
}

/// Special token IDs loaded strictly from checkpoint `config.json` (never hardcoded at runtime).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4SpecialTokens {
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
}

/// Hyper-parameters for the `qwen4_exp_vision` ViT tower (`27` identical blocks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4VisionConfig {
    pub model_type: String,
    pub depth: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub in_channels: u32,
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub spatial_merge_size: u32,
    pub num_position_embeddings: u32,
    pub out_hidden_size: u32,
    pub hidden_act: String,
    pub has_deepstack_hooks: bool,
}

/// Complete parsed configuration for a `qwen4_exp` checkpoint (`nvidia--` or `dealignai--`).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpConfig {
    pub model_type: String,
    pub quant_algo: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub layer_types: Vec<Qwen4LayerKind>,
    pub tie_word_embeddings: bool,
    pub rms_norm_eps_f32_bits: u32,

    // Full attention (QSA + Lightning Indexer)
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub rope_theta_f32_bits: u32,
    pub mrope_interleaved: bool,
    pub mrope_section: [u32; 3],
    pub max_position_embeddings: u32,
    pub indexer_budget: u32,
    pub indexer_compress_ratio: u32,
    pub indexer_head_dim: u32,
    pub indexer_kv_heads: u32,
    pub indexer_n_heads: u32,

    // Linear attention (GDN)
    pub linear_conv_kernel_dim: u32,
    pub number_of_conv_states: u32,
    pub linear_num_key_heads: u32,
    pub linear_key_head_dim: u32,
    pub linear_num_value_heads: u32,
    pub linear_value_head_dim: u32,
    pub output_gate_is_sigmoid: bool,

    // MoE routing & shared expert
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: u32,
    pub norm_topk_prob: bool,

    // Hyper-Connections
    pub hc_count: u32,
    pub hc_lowrank: u32,

    // Per-Layer Embedding (PLE): converted from 1-indexed config IDs to 0-indexed layer indices.
    pub ple_layer_indices_zero_based: Vec<usize>,
    pub ple_embed_dim: u32,
    pub ple_conv_kernel_size: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub split_ngram_parts: u32,

    // Multi-Token Prediction (MTP)
    pub mtp_num_hidden_layers: u32,
    pub mtp_use_dedicated_embeddings: bool,
    pub mtp_expert_layout: Qwen4MtpExpertLayout,

    pub special_tokens: Qwen4SpecialTokens,
    pub vision: Option<Qwen4VisionConfig>,
    pub sampling_defaults: CheckpointSamplingDefaults,
}

/// One PLE n-gram embedding shard entry (supports both 1-file `nvidia--` and 10-file `dealignai--`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleShardLocation {
    pub file_name: String,
    pub data_offset_bytes: u64,
    pub byte_len: u64,
    pub rows: u64,
    pub row_width_bytes: u64,
}

impl Qwen4ExpConfig {
    /// Returns true if `config.json` in `model_dir` represents a `qwen4_exp` model.
    pub fn is_qwen4_exp_dir(model_dir: &Path) -> bool {
        let cfg_path = model_dir.join("config.json");
        let Ok(text) = std::fs::read_to_string(cfg_path) else {
            return false;
        };
        let Ok(root) = serde_json::from_str::<Value>(&text) else {
            return false;
        };
        root.get("model_type")
            .and_then(|value| value.as_str())
            .map(|model_type| model_type.eq_ignore_ascii_case("qwen4_exp"))
            .unwrap_or(false)
    }

    /// Parse `config.json` and optionally inspect `model.safetensors.index.json` to classify MTP experts.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|err| format!("failed to read {}: {err}", cfg_path.display()))?;
        let index_path = model_dir.join("model.safetensors.index.json");
        let index_json = if index_path.exists() {
            let idx_text = std::fs::read_to_string(&index_path)
                .map_err(|err| format!("failed to read {}: {err}", index_path.display()))?;
            Some(
                serde_json::from_str::<Value>(&idx_text)
                    .map_err(|err| format!("invalid JSON in {}: {err}", index_path.display()))?,
            )
        } else {
            None
        };
        let mut config = Self::from_json_str(&text, index_json.as_ref())?;
        config.sampling_defaults = CheckpointSamplingDefaults::resolve_from_dir(model_dir)?;
        if let Some(first_eos) = config.sampling_defaults.eos_token_ids.first().copied() {
            config.special_tokens.eos_token_id = first_eos;
        }
        Ok(config)
    }

    /// Parse from raw `config.json` text and optional parsed `model.safetensors.index.json`.
    pub fn from_json_str(
        config_text: &str,
        safetensors_index: Option<&Value>,
    ) -> Result<Self, String> {
        let root: Value = serde_json::from_str(config_text)
            .map_err(|err| format!("invalid qwen4_exp config.json: {err}"))?;
        let model_type = root
            .get("model_type")
            .and_then(|value| value.as_str())
            .ok_or_else(|| "config.json missing model_type".to_string())?
            .to_string();
        if !model_type.eq_ignore_ascii_case("qwen4_exp") {
            return Err(format!(
                "expected model_type='qwen4_exp', found '{}'",
                model_type
            ));
        }

        let text_cfg = root
            .get("text_config")
            .ok_or_else(|| "qwen4_exp config.json missing text_config".to_string())?;

        let quant_algo = root
            .get("quantization_config")
            .and_then(|qc| qc.get("quant_algo"))
            .and_then(|value| value.as_str())
            .unwrap_or("UNKNOWN")
            .to_string();

        let required_u32 = |obj: &Value, key: &str| -> Result<u32, String> {
            obj.get(key)
                .and_then(|value| value.as_u64())
                .and_then(|raw| u32::try_from(raw).ok())
                .ok_or_else(|| format!("qwen4_exp config missing/invalid integer '{key}'"))
        };
        let optional_u32 = |obj: &Value, key: &str, default_val: u32| -> u32 {
            obj.get(key)
                .and_then(|value| value.as_u64())
                .and_then(|raw| u32::try_from(raw).ok())
                .unwrap_or(default_val)
        };

        let num_hidden_layers = required_u32(text_cfg, "num_hidden_layers")?;
        let raw_layer_types = text_cfg
            .get("layer_types")
            .and_then(|value| value.as_array())
            .ok_or_else(|| "text_config missing layer_types array".to_string())?;
        if raw_layer_types.len() != num_hidden_layers as usize {
            return Err(format!(
                "layer_types len {} != num_hidden_layers {}",
                raw_layer_types.len(),
                num_hidden_layers
            ));
        }
        let mut layer_types = Vec::with_capacity(raw_layer_types.len());
        for (layer_idx, entry) in raw_layer_types.iter().enumerate() {
            let kind = match entry.as_str() {
                Some("linear_attention") => Qwen4LayerKind::LinearAttentionGdn,
                Some("full_attention") => Qwen4LayerKind::FullAttentionQsa,
                other => {
                    return Err(format!(
                        "unsupported layer_types[{layer_idx}] = {other:?}"
                    ));
                }
            };
            layer_types.push(kind);
        }

        let head_dim = required_u32(text_cfg, "head_dim")?;
        let rope_params = text_cfg.get("rope_parameters");
        let rope_theta_f32 = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| text_cfg.get("rope_theta"))
            .and_then(|value| value.as_f64())
            .unwrap_or(10_000_000.0) as f32;
        let partial_rotary_factor = text_cfg
            .get("partial_rotary_factor")
            .or_else(|| rope_params.and_then(|rp| rp.get("partial_rotary_factor")))
            .and_then(SamplingDecimal::from_json_value)
            .unwrap_or_else(|| SamplingDecimal::new(25, 2));
        let rotary_dim = compute_rotary_dim_exact(head_dim, partial_rotary_factor);
        let mrope_interleaved = rope_params
            .and_then(|rp| rp.get("mrope_interleaved"))
            .and_then(|value| value.as_bool())
            .unwrap_or(true);
        let mrope_section = rope_params
            .and_then(|rp| rp.get("mrope_section"))
            .and_then(|value| value.as_array())
            .map(|arr| {
                [
                    arr.first().and_then(|v| v.as_u64()).unwrap_or(11) as u32,
                    arr.get(1).and_then(|v| v.as_u64()).unwrap_or(11) as u32,
                    arr.get(2).and_then(|v| v.as_u64()).unwrap_or(10) as u32,
                ]
            })
            .unwrap_or([11, 11, 10]);

        let rms_norm_eps_f32 = text_cfg
            .get("rms_norm_eps")
            .and_then(|value| value.as_f64())
            .unwrap_or(1e-6) as f32;

        let linear_conv_kernel_dim = optional_u32(text_cfg, "linear_conv_kernel_dim", 4);
        let default_conv_states = linear_conv_kernel_dim.saturating_sub(1);
        let number_of_conv_states =
            optional_u32(text_cfg, "number_of_conv_states", default_conv_states);

        let output_gate_is_sigmoid = text_cfg
            .get("output_gate_type")
            .and_then(|value| value.as_str())
            .map(|gate| gate.eq_ignore_ascii_case("sigmoid"))
            .unwrap_or(true);

        // `dealignai--` omits `norm_topk_prob`; default is `true` for `qwen4_exp` (`nvidia--` sets `true`).
        let norm_topk_prob = text_cfg
            .get("norm_topk_prob")
            .and_then(|value| value.as_bool())
            .unwrap_or(true);

        // `config.json` `ple_layer_ids` is 1-indexed (`[2]`), while tensors & execution are 0-indexed (`1`).
        let mut ple_layer_indices_zero_based = Vec::new();
        if let Some(arr) = text_cfg.get("ple_layer_ids").and_then(|v| v.as_array()) {
            for entry in arr {
                let one_based = entry
                    .as_u64()
                    .ok_or_else(|| "invalid non-integer entry in ple_layer_ids".to_string())?;
                let zero_based = one_based.checked_sub(1).ok_or_else(|| {
                    "ple_layer_ids entry 0 cannot convert from 1-indexed to 0-indexed".to_string()
                })?;
                if zero_based >= num_hidden_layers as u64 {
                    return Err(format!(
                        "ple_layer_ids entry {one_based} exceeds num_hidden_layers {num_hidden_layers}"
                    ));
                }
                ple_layer_indices_zero_based.push(zero_based as usize);
            }
        }

        let mtp_expert_layout = detect_mtp_expert_layout(safetensors_index);

        let special_tokens = Qwen4SpecialTokens {
            bos_token_id: optional_u32(text_cfg, "bos_token_id", 248_044),
            eos_token_id: optional_u32(text_cfg, "eos_token_id", 248_044),
            vision_start_token_id: required_u32(&root, "vision_start_token_id")?,
            vision_end_token_id: required_u32(&root, "vision_end_token_id")?,
            image_token_id: required_u32(&root, "image_token_id")?,
            video_token_id: required_u32(&root, "video_token_id")?,
        };

        let vision = root.get("vision_config").and_then(|vc| {
            let vtype = vc.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
            // Accept both `nvidia--` (`"qwen4_exp_vision"`) and `dealignai--` (`"qwen4_exp"`).
            if vtype != "qwen4_exp_vision" && vtype != "qwen4_exp" {
                return None;
            }
            let v_hidden = optional_u32(vc, "hidden_size", 1152);
            let v_heads = optional_u32(vc, "num_heads", 16);
            let has_deepstack_hooks = vc
                .get("deepstack_visual_indexes")
                .and_then(|v| v.as_array())
                .map(|arr| !arr.is_empty())
                .unwrap_or(false);
            Some(Qwen4VisionConfig {
                model_type: vtype.to_string(),
                depth: optional_u32(vc, "depth", 27),
                hidden_size: v_hidden,
                intermediate_size: optional_u32(vc, "intermediate_size", 4304),
                num_heads: v_heads,
                head_dim: v_hidden / v_heads.max(1),
                in_channels: optional_u32(vc, "in_channels", 3),
                patch_size: optional_u32(vc, "patch_size", 16),
                temporal_patch_size: optional_u32(vc, "temporal_patch_size", 2),
                spatial_merge_size: optional_u32(vc, "spatial_merge_size", 2),
                num_position_embeddings: optional_u32(vc, "num_position_embeddings", 2304),
                out_hidden_size: optional_u32(vc, "out_hidden_size", 2560),
                hidden_act: vc
                    .get("hidden_act")
                    .and_then(|v| v.as_str())
                    .unwrap_or("gelu_pytorch_tanh")
                    .to_string(),
                has_deepstack_hooks,
            })
        });

        let max_position_embeddings = required_u32(text_cfg, "max_position_embeddings")?;
        let sampling_defaults = CheckpointSamplingDefaults::resolve_from_sources(
            None,
            &[],
            Some(&root),
            None,
            max_position_embeddings as u64,
        );

        Ok(Self {
            model_type,
            quant_algo,
            vocab_size: required_u32(text_cfg, "vocab_size")?,
            hidden_size: required_u32(text_cfg, "hidden_size")?,
            num_hidden_layers,
            layer_types,
            tie_word_embeddings: text_cfg
                .get("tie_word_embeddings")
                .or_else(|| root.get("tie_word_embeddings"))
                .and_then(|value| value.as_bool())
                .unwrap_or(false),
            rms_norm_eps_f32_bits: rms_norm_eps_f32.to_bits(),

            num_attention_heads: required_u32(text_cfg, "num_attention_heads")?,
            num_key_value_heads: required_u32(text_cfg, "num_key_value_heads")?,
            head_dim,
            rotary_dim,
            rope_theta_f32_bits: rope_theta_f32.to_bits(),
            mrope_interleaved,
            mrope_section,
            max_position_embeddings,
            indexer_budget: optional_u32(text_cfg, "indexer_budget", 2048),
            indexer_compress_ratio: optional_u32(text_cfg, "indexer_compress_ratio", 4),
            indexer_head_dim: optional_u32(text_cfg, "indexer_head_dim", 128),
            indexer_kv_heads: optional_u32(text_cfg, "indexer_kv_heads", 1),
            indexer_n_heads: optional_u32(text_cfg, "indexer_n_heads", 4),

            linear_conv_kernel_dim,
            number_of_conv_states,
            linear_num_key_heads: optional_u32(text_cfg, "linear_num_key_heads", 16),
            linear_key_head_dim: optional_u32(text_cfg, "linear_key_head_dim", 128),
            linear_num_value_heads: optional_u32(text_cfg, "linear_num_value_heads", 48),
            linear_value_head_dim: optional_u32(text_cfg, "linear_value_head_dim", 128),
            output_gate_is_sigmoid,

            num_experts: required_u32(text_cfg, "num_experts")?,
            num_experts_per_tok: required_u32(text_cfg, "num_experts_per_tok")?,
            moe_intermediate_size: required_u32(text_cfg, "moe_intermediate_size")?,
            shared_expert_intermediate_size: optional_u32(
                text_cfg,
                "shared_expert_intermediate_size",
                640,
            ),
            norm_topk_prob,

            hc_count: optional_u32(text_cfg, "hc_count", 4),
            hc_lowrank: optional_u32(text_cfg, "hc_lowrank", 320),

            ple_layer_indices_zero_based,
            ple_embed_dim: optional_u32(text_cfg, "ple_embed_dim", 2560),
            ple_conv_kernel_size: optional_u32(text_cfg, "ple_conv_kernel_size", 4),
            ngram_size: optional_u32(text_cfg, "ngram_size", 3),
            heads_per_ngram: optional_u32(text_cfg, "heads_per_ngram", 8),
            split_ngram_parts: optional_u32(text_cfg, "split_ngram_parts", 128),

            mtp_num_hidden_layers: optional_u32(text_cfg, "mtp_num_hidden_layers", 0),
            mtp_use_dedicated_embeddings: text_cfg
                .get("mtp_use_dedicated_embeddings")
                .and_then(|value| value.as_bool())
                .unwrap_or(false),
            mtp_expert_layout,

            special_tokens,
            vision,
            sampling_defaults,
        })
    }

    /// Count of `linear_attention` (GDN) layers.
    pub fn gdn_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|kind| **kind == Qwen4LayerKind::LinearAttentionGdn)
            .count()
    }

    /// Count of `full_attention` (QSA) layers.
    pub fn qsa_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|kind| **kind == Qwen4LayerKind::FullAttentionQsa)
            .count()
    }

    /// Returns true if 0-indexed `layer_idx` executes Per-Layer Embedding (PLE).
    pub fn layer_has_ple(&self, layer_idx: usize) -> bool {
        self.ple_layer_indices_zero_based.contains(&layer_idx)
    }
}

/// Compute an even partial-RoPE dimension strictly in pure integer arithmetic (`Core Rule 14`):
/// rounds `head_dim * partial_rotary_factor` to nearest-even in `u128`, clamps to `head_dim`,
/// and clears bit 0 so rotary pairs remain even (`0` floating-point math).
pub fn compute_rotary_dim_exact(head_dim: u32, partial_rotary_factor: SamplingDecimal) -> u32 {
    let canonical = SamplingDecimal::new(
        partial_rotary_factor.mantissa,
        partial_rotary_factor.scale.min(SamplingDecimal::MAX_SCALE),
    );
    if head_dim == 0 || canonical.mantissa <= 0 {
        return 0;
    }
    // `head_dim <= u32::MAX < 4.3e9` and `mantissa <= 10^18`, so `head_dim * mantissa < 4.3e27`.
    // For `scale >= 29`, `head_dim * mantissa / 10^scale < 0.05 < 0.5`, which rounds strictly to 0.
    if canonical.scale >= 29 {
        return 0;
    }
    let denom = 10u128.pow(canonical.scale);
    let num = (head_dim as u128) * (canonical.mantissa as u128);
    let quot = num / denom;
    let rem = num % denom;
    let rounded = match rem.saturating_mul(2).cmp(&denom) {
        Ordering::Greater => quot.saturating_add(1),
        Ordering::Equal => quot.saturating_add(quot & 1),
        Ordering::Less => quot,
    };
    let clamped = rounded.min(head_dim as u128) as u32;
    clamped & !1u32
}

/// Detect whether `mtp.layers.0.mlp.experts` uses fused `BF16` (`dealignai--`) or
/// per-expert `F8_E4M3` block-128 (`nvidia--`).
fn detect_mtp_expert_layout(safetensors_index: Option<&Value>) -> Qwen4MtpExpertLayout {
    let Some(weight_map) = safetensors_index
        .and_then(|idx| idx.get("weight_map"))
        .and_then(|wm| wm.as_object())
    else {
        return Qwen4MtpExpertLayout::Unknown;
    };
    if weight_map.contains_key("mtp.layers.0.mlp.experts.gate_up_proj")
        && weight_map.contains_key("mtp.layers.0.mlp.experts.down_proj")
    {
        Qwen4MtpExpertLayout::FusedBf16
    } else if weight_map.contains_key("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv") {
        Qwen4MtpExpertLayout::PerExpertFp8Block128
    } else {
        Qwen4MtpExpertLayout::Unknown
    }
}

/// Compute exact standalone directory size (follows NO symlinks; flags any symlink found!).
pub fn audit_standalone_checkpoint_dir(dir: &Path) -> Result<(u64, Vec<String>), String> {
    let mut total_bytes: u64 = 0;
    let mut symlinks = Vec::new();
    let entries = std::fs::read_dir(dir)
        .map_err(|err| format!("failed to read {}: {err}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("dir entry error in {}: {err}", dir.display()))?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|err| format!("metadata error for {}: {err}", path.display()))?;
        if meta.file_type().is_symlink() {
            symlinks.push(path.display().to_string());
        } else if meta.is_file() {
            total_bytes = total_bytes
                .checked_add(meta.len())
                .ok_or_else(|| "byte sum overflow".to_string())?;
        }
    }
    Ok((total_bytes, symlinks))
}

/// Build a canonical per-shard file map from a `ple_manifest.json` or safetensors index.
pub fn parse_ple_shard_locations(
    shard_headers: &BTreeMap<String, Value>,
    header_byte_offsets: &BTreeMap<String, u64>,
) -> Result<Vec<PleShardLocation>, String> {
    let mut out = Vec::new();
    for part_idx in 0usize..128usize {
        let key = format!(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{part_idx}.weight"
        );
        let mut found: Option<PleShardLocation> = None;
        for (file_name, header) in shard_headers {
            if let Some(entry) = header.get(&key) {
                let offsets = entry
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("missing data_offsets for {key}"))?;
                let start = offsets
                    .first()
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("invalid start offset for {key}"))?;
                let end = offsets
                    .get(1)
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("invalid end offset for {key}"))?;
                let shape = entry
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("missing shape for {key}"))?;
                let rows = shape
                    .first()
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("invalid rows for {key}"))?;
                let row_width_bytes = shape
                    .get(1)
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("invalid row width for {key}"))?;
                let base = header_byte_offsets.get(file_name).copied().unwrap_or(0);
                found = Some(PleShardLocation {
                    file_name: file_name.clone(),
                    data_offset_bytes: base + start,
                    byte_len: end.saturating_sub(start),
                    rows,
                    row_width_bytes,
                });
                break;
            }
        }
        let loc = found.ok_or_else(|| format!("missing PLE shard key {key}"))?;
        out.push(loc);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parses_real_checkpoints_if_present() {
        let Some(models_root) = std::env::var_os("BITLOCK_MODELS_DIR").map(PathBuf::from) else {
            return;
        };
        let dealignai = models_root.join("dealignai--Qwen3.8-Flash-Next-ABLITERATED-NVFP4");
        if dealignai.exists() {
            assert!(Qwen4ExpConfig::is_qwen4_exp_dir(&dealignai));
            let cfg = Qwen4ExpConfig::from_model_dir(&dealignai).expect("dealignai config");
            assert_eq!(cfg.quant_algo, "NVFP4");
            assert_eq!(cfg.gdn_layer_count(), 36);
            assert_eq!(cfg.qsa_layer_count(), 12);
            assert!(cfg.norm_topk_prob);
            assert_eq!(cfg.number_of_conv_states, 3);
            assert_eq!(cfg.ple_layer_indices_zero_based, vec![1]);
            assert!(cfg.layer_has_ple(1));
            assert!(!cfg.layer_has_ple(2));
            assert_eq!(cfg.rotary_dim, 64);
            assert_eq!(cfg.mtp_expert_layout, Qwen4MtpExpertLayout::FusedBf16);
            let vis = cfg.vision.expect("vision config");
            assert_eq!(vis.model_type, "qwen4_exp");
            assert_eq!(vis.depth, 27);
            assert_eq!(vis.head_dim, 72);
            assert!(!vis.has_deepstack_hooks);
        }

        let nvidia = models_root.join("nvidia--Qwen3.8-Flash-Next-NVFP4");
        if nvidia.exists() {
            assert!(Qwen4ExpConfig::is_qwen4_exp_dir(&nvidia));
            let cfg = Qwen4ExpConfig::from_model_dir(&nvidia).expect("nvidia config");
            assert_eq!(cfg.quant_algo, "MIXED_PRECISION");
            assert_eq!(cfg.gdn_layer_count(), 36);
            assert_eq!(cfg.qsa_layer_count(), 12);
            assert!(cfg.norm_topk_prob);
            assert_eq!(cfg.number_of_conv_states, 3);
            assert_eq!(cfg.ple_layer_indices_zero_based, vec![1]);
            assert_eq!(cfg.rotary_dim, 64);
            assert_eq!(
                cfg.mtp_expert_layout,
                Qwen4MtpExpertLayout::PerExpertFp8Block128
            );
            let vis = cfg.vision.expect("vision config");
            assert_eq!(vis.model_type, "qwen4_exp_vision");
            assert_eq!(vis.depth, 27);
            assert_eq!(vis.head_dim, 72);
        }
    }

    #[test]
    fn compute_rotary_dim_exact_pure_integer_cases() {
        assert_eq!(compute_rotary_dim_exact(256, SamplingDecimal::new(25, 2)), 64);
        assert_eq!(compute_rotary_dim_exact(128, SamplingDecimal::new(5, 1)), 64);
        assert_eq!(compute_rotary_dim_exact(128, SamplingDecimal::ONE), 128);
        assert_eq!(compute_rotary_dim_exact(128, SamplingDecimal::new(15, 1)), 128);
        assert_eq!(
            compute_rotary_dim_exact(128, SamplingDecimal::parse_str("0.3333333333333333").unwrap()),
            42
        );
        // Exact tie `256 * 0.009765625 = 2.5` -> RNE rounds to even `2`, `& !1 = 2`.
        assert_eq!(
            compute_rotary_dim_exact(256, SamplingDecimal::parse_str("0.009765625").unwrap()),
            2
        );
        // Tiny subnormal-scale factor (`scale >= 29`) never overflows `u128`.
        assert_eq!(
            compute_rotary_dim_exact(256, SamplingDecimal::parse_str("1e-35").unwrap()),
            0
        );
        // Negative or zero factor clamps to 0.
        assert_eq!(compute_rotary_dim_exact(256, SamplingDecimal::new(-25, 2)), 0);
        assert_eq!(compute_rotary_dim_exact(256, SamplingDecimal::ZERO), 0);
    }

    #[test]
    fn rejects_invalid_zero_ple_layer_id() {
        let bad = r#"{
            "model_type": "qwen4_exp",
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 2560,
                "num_hidden_layers": 1,
                "layer_types": ["linear_attention"],
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 262144,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "ple_layer_ids": [0]
            }
        }"#;
        assert!(Qwen4ExpConfig::from_json_str(bad, None).is_err());
    }
}
