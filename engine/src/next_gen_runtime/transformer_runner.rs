// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! End-to-end `BF16` Causal LM, `3D` MoE, and Multimodal (`vlm` / `audio`) runner
//! (`engine/src/next_gen_runtime/transformer_runner.rs`).
//!
//! Resolves `config.json` + `.safetensors` weights across all `8` Wave-1 `BF16` families:
//! - Real checkpoints: `tinyllama_1_1b_bf16`, `Qwen3-8B`, `OLMoE-1B-7B-0924-Instruct`
//! - Synthetic fixtures: `vlm` (`Conv2d`/`Conv3d`, nested `language_model.*`), `audio` (`Conv1d`,
//!   `proj_out`), `diverse_moe`, `diverse_moe_3d_fused`, `diverse_moe_3d_separate`.
//!
//! Pre-allocates all KV cache, ping-pong hidden state, `MatrixDispatchScratch`, `ExactFunnelScratch`,
//! and `SpecControlBuffers` once at load time (`0` per-token allocations, `Core Rule 1`).
//!
//! Used by: `crate::next_gen_runtime::c_abi`, L3 verification harnesses.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, embed_and_lm_head,
//!        speculative_burst, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::backends::vulkan::pipeline_cache::VulkanDescriptorRing;
use crate::next_gen_codec::conv_lowering::classify_conv_lowering;
use crate::next_gen_runtime::abi::{
    clamp_burst_draft_k_for_remaining, FormatId, NextGenDtype, SpecControlState,
    SpecThresholdConfig, NEXTGEN_STORAGE_FLAG_COOP_MAT, SPEC_COOLDOWN_PROBE_ACTIVE,
};
use crate::next_gen_runtime::backbone_ops::{
    record_add2_rmsnorm_bf16, record_gqa_causal_attention_bf16, record_moe_topk_router_f32,
    record_rmsnorm_bf16, record_rmsnorm_bf16_pair, record_rmsnorm_bf16_pair_strided,
    record_rope_split_qkv_cache_bf16, record_rope_split_qkv_cache_bf16_with_layout,
    record_rope_split_qkv_qknorm_cache_bf16, record_rope_split_qkv_qknorm_cache_bf16_with_layout,
    record_swiglu_mul_bf16, record_swiglu_mul_bf16_packed, ROPE_FLAG_PACKED_QK,
    ROPE_FLAG_PACKED_QKV,
};
use crate::next_gen_runtime::buffer_arena::{LoadedNextGenWeight, NextGenModelArena};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_bf16, record_linear_bf16_siblings, record_moe_3d_bf16_mode,
    record_moe_3d_bf16_pair_mode, record_moe_3d_stage_a_prefetch_no_barrier,
    record_moe_combine_sticky_i64, record_moe_pack_routes_bf16, MatrixDispatchScratch,
    VerifyStageFilter,
};
use crate::next_gen_runtime::embed_and_lm_head::{
    record_embed_gather_bf16, record_lm_head_bitnest1r_flashprove_with_perm_bf16,
    record_lm_head_exact_funnel_bf16, ExactFunnelScratch,
};
use crate::next_gen_runtime::speculative_burst::{
    record_spec_verify_and_kv_rollback_with_cfg, SpecControlBuffers, SpeculativeBurstBank,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext, RecordedCommandGraph,
};
use crate::runtime::model_runner::FinishReason;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Unified model configuration parsed from `config.json` (flat or nested `text_config`).
#[derive(Clone, Debug)]
pub struct NextGenModelConfig {
    pub model_type: String,
    pub text_prefix: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub max_position_embeddings: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub norm_topk_prob: bool,
    pub tie_word_embeddings: bool,
    pub eos_token_id: u32,
    pub rms_norm_eps_bits: u32,
    pub rope_theta_bits: u32,
}

impl NextGenModelConfig {
    /// Load and normalize `config.json` from a checkpoint directory.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let root: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("invalid JSON in {}: {e}", cfg_path.display()))?;

        // Nested multimodal VLMs place causal LM fields under `text_config` and weights under `language_model.`.
        let (lm_cfg, text_prefix) = if let Some(tc) = root.get("text_config") {
            (tc, "language_model.".to_string())
        } else {
            (&root, String::new())
        };

        let model_type = lm_cfg
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();

        let get_u32 = |key: &str, default: u32| -> u32 {
            lm_cfg
                .get(key)
                .or_else(|| root.get(key))
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(default)
        };

        let hidden_size = get_u32("hidden_size", 2048);
        let num_attention_heads = get_u32("num_attention_heads", 16);
        let num_key_value_heads = get_u32("num_key_value_heads", num_attention_heads);
        let head_dim = get_u32(
            "head_dim",
            hidden_size / num_attention_heads.max(1),
        );
        let num_experts = get_u32(
            "num_experts",
            get_u32("num_local_experts", 0),
        );
        let num_experts_per_tok = get_u32("num_experts_per_tok", if num_experts > 0 { 2 } else { 0 });
        let norm_topk_prob = lm_cfg
            .get("norm_topk_prob")
            .or_else(|| root.get("norm_topk_prob"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let tie_word_embeddings = lm_cfg
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let eos_token_id = lm_cfg
            .get("eos_token_id")
            .or_else(|| root.get("eos_token_id"))
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64()))
            })
            .map(|v| v as u32)
            .unwrap_or(2);

        let rms_norm_eps = lm_cfg
            .get("rms_norm_eps")
            .or_else(|| root.get("rms_norm_eps"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32;
        let rope_theta = lm_cfg
            .get("rope_theta")
            .or_else(|| root.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;

        Ok(Self {
            model_type,
            text_prefix,
            vocab_size: get_u32("vocab_size", 32000),
            hidden_size,
            intermediate_size: get_u32("intermediate_size", hidden_size * 4),
            num_hidden_layers: get_u32("num_hidden_layers", 1),
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings: get_u32("max_position_embeddings", 2048),
            num_experts,
            num_experts_per_tok,
            norm_topk_prob,
            tie_word_embeddings,
            eos_token_id,
            rms_norm_eps_bits: rms_norm_eps.to_bits(),
            rope_theta_bits: rope_theta.to_bits(),
        })
    }
}

/// Resolved QKV projection layout for one transformer layer (`ZERO_TO_ONE_SPEC.md` §3.2 #3).
pub enum LayerQkvWeights {
    /// Load-time row-stacked `{Q, K, V}` (`M = M_q + M_k + M_v`, `1` launch, `0` extra VRAM).
    StackedQkv {
        qkv_proj: Arc<LoadedNextGenWeight>,
    },
    /// Load-time row-stacked `{Q, K}` + separate `V` (for `SplitQkOnly` layers).
    StackedQkSeparateV {
        qk_proj: Arc<LoadedNextGenWeight>,
        v_proj: Arc<LoadedNextGenWeight>,
    },
    /// Unstacked separate `Q`, `K`, `V` projections (passthrough or incompatible formats/shifts).
    Separate {
        q_proj: Arc<LoadedNextGenWeight>,
        k_proj: Arc<LoadedNextGenWeight>,
        v_proj: Arc<LoadedNextGenWeight>,
    },
}

/// Resolved MLP / MoE weight layout for a single transformer layer.
pub enum LayerFfnWeights {
    Dense {
        gate_up_stacked: Option<Arc<LoadedNextGenWeight>>,
        gate_proj: Option<Arc<LoadedNextGenWeight>>,
        up_proj: Option<Arc<LoadedNextGenWeight>>,
        down_proj: Arc<LoadedNextGenWeight>,
    },
    Moe3dSeparate {
        router: Arc<LoadedNextGenWeight>,
        gate_slab: Arc<LoadedNextGenWeight>,
        up_slab: Arc<LoadedNextGenWeight>,
        down_slab: Arc<LoadedNextGenWeight>,
        shared_gate_up_stacked: Option<Arc<LoadedNextGenWeight>>,
        shared_gate: Option<Arc<LoadedNextGenWeight>>,
        shared_up: Option<Arc<LoadedNextGenWeight>>,
        shared_down: Option<Arc<LoadedNextGenWeight>>,
    },
    Moe3dFused {
        router: Arc<LoadedNextGenWeight>,
        gate_up_slab: Arc<LoadedNextGenWeight>,
        down_slab: Arc<LoadedNextGenWeight>,
    },
}

/// Resolved attention + FFN weights for one transformer layer.
pub struct ResolvedLayerWeights {
    pub input_layernorm: Arc<LoadedNextGenWeight>,
    pub post_attention_layernorm: Arc<LoadedNextGenWeight>,
    pub qkv: LayerQkvWeights,
    pub o_proj: Arc<LoadedNextGenWeight>,
    pub q_norm: Option<Arc<LoadedNextGenWeight>>,
    pub k_norm: Option<Arc<LoadedNextGenWeight>>,
    pub ffn: LayerFfnWeights,
}

/// Complete resolved model weight handles for fast `0`-lookup runtime dispatch.
pub struct ResolvedModelWeights {
    pub embed_tokens: Arc<LoadedNextGenWeight>,
    pub final_norm: Arc<LoadedNextGenWeight>,
    pub lm_head: Arc<LoadedNextGenWeight>,
    pub layers: Vec<ResolvedLayerWeights>,
    /// Multimodal Conv1d/Conv2d/Conv3d weights (quantized Format 2 or unmodified native Format 0).
    pub conv_weights: Vec<Arc<LoadedNextGenWeight>>,
    pub supports_mode_a_speculative: bool,
}

impl ResolvedModelWeights {
    /// Resolve canonical tensor names across Llama, Qwen3, OLMoE, VLM (`language_model.*`),
    /// Audio (`proj_out`), and `3D` MoE (`fused` / `separate` / `shared_expert`) checkpoints.
    pub fn resolve(cfg: &NextGenModelConfig, arena: &NextGenModelArena) -> Result<Self, String> {
        let find = |candidates: &[String]| -> Option<Arc<LoadedNextGenWeight>> {
            for c in candidates {
                if let Some(w) = arena.weights.get(c) {
                    return Some(Arc::clone(w));
                }
            }
            None
        };
        let req = |label: &str, candidates: &[String]| -> Result<Arc<LoadedNextGenWeight>, String> {
            find(candidates)
                .ok_or_else(|| format!("missing weight '{label}' (tried {:?})", candidates))
        };

        let p = &cfg.text_prefix;
        let embed_tokens = req(
            "embed_tokens",
            &[
                format!("{p}model.embed_tokens.weight"),
                "model.embed_tokens.weight".to_string(),
                "model.decoder.embed_tokens.weight".to_string(),
                "embed_tokens.weight".to_string(),
            ],
        )?;
        let final_norm = req(
            "final_norm",
            &[
                format!("{p}model.norm.weight"),
                "model.norm.weight".to_string(),
                "model.decoder.norm.weight".to_string(),
                "norm.weight".to_string(),
            ],
        )?;
        let lm_head = find(&[
            format!("{p}lm_head.weight"),
            "lm_head.weight".to_string(),
            "proj_out.weight".to_string(),
            format!("{p}proj_out.weight"),
        ])
        .unwrap_or_else(|| Arc::clone(&embed_tokens));

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        let mut all_layers_mode_a = true;
        let mut any_mode_a_draft = false;
        let is_split_draft_format = |format_id: FormatId| {
            matches!(
                format_id,
                FormatId::Bf16ChainedPopcount12OctSplitDraft
                    | FormatId::Bf16SubtractiveSevenOctave
            )
        };
        let is_mode_a_or_pass = |w: &LoadedNextGenWeight| {
            is_split_draft_format(w.format_id) || w.format_id == FormatId::Passthrough
        };
        let is_moe_mode_a_or_pass = |w: &LoadedNextGenWeight| {
            w.format_id == FormatId::Bf16SubtractiveSevenOctave
                || w.format_id == FormatId::Passthrough
        };

        for idx in 0..cfg.num_hidden_layers {
            let lp = format!("{p}model.layers.{idx}");
            let input_layernorm = req(
                "input_layernorm",
                &[format!("{lp}.input_layernorm.weight")],
            )?;
            let post_attention_layernorm = req(
                "post_attention_layernorm",
                &[format!("{lp}.post_attention_layernorm.weight")],
            )?;
            let qkv = if let Some(qkv_proj) = find(&[format!("{lp}.self_attn.qkv_stacked.weight")]) {
                LayerQkvWeights::StackedQkv { qkv_proj }
            } else if let (Some(qk_proj), Some(v_proj)) = (
                find(&[format!("{lp}.self_attn.qk_stacked.weight")]),
                find(&[format!("{lp}.self_attn.v_proj.weight")]),
            ) {
                LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj }
            } else {
                let q_proj = req("q_proj", &[format!("{lp}.self_attn.q_proj.weight")])?;
                let k_proj = req("k_proj", &[format!("{lp}.self_attn.k_proj.weight")])?;
                let v_proj = req("v_proj", &[format!("{lp}.self_attn.v_proj.weight")])?;
                LayerQkvWeights::Separate {
                    q_proj,
                    k_proj,
                    v_proj,
                }
            };
            let o_proj = req("o_proj", &[format!("{lp}.self_attn.o_proj.weight")])?;
            let q_norm = find(&[format!("{lp}.self_attn.q_norm.weight")]);
            let k_norm = find(&[format!("{lp}.self_attn.k_norm.weight")]);

            let ffn = if let (Some(gate_up), Some(down)) = (
                find(&[format!("{lp}.mlp.gate_up_stacked.weight")]),
                find(&[format!("{lp}.mlp.down_proj.weight")]),
            ) {
                if !is_mode_a_or_pass(&gate_up) || !is_mode_a_or_pass(&down) {
                    all_layers_mode_a = false;
                }
                if is_split_draft_format(gate_up.format_id)
                    || is_split_draft_format(down.format_id)
                {
                    any_mode_a_draft = true;
                }
                LayerFfnWeights::Dense {
                    gate_up_stacked: Some(gate_up),
                    gate_proj: None,
                    up_proj: None,
                    down_proj: down,
                }
            } else if let (Some(gate), Some(up), Some(down)) = (
                find(&[format!("{lp}.mlp.gate_proj.weight")]),
                find(&[format!("{lp}.mlp.up_proj.weight")]),
                find(&[format!("{lp}.mlp.down_proj.weight")]),
            ) {
                if !is_mode_a_or_pass(&gate)
                    || !is_mode_a_or_pass(&up)
                    || !is_mode_a_or_pass(&down)
                {
                    all_layers_mode_a = false;
                }
                if is_split_draft_format(gate.format_id)
                    || is_split_draft_format(up.format_id)
                    || is_split_draft_format(down.format_id)
                {
                    any_mode_a_draft = true;
                }
                LayerFfnWeights::Dense {
                    gate_up_stacked: None,
                    gate_proj: Some(gate),
                    up_proj: Some(up),
                    down_proj: down,
                }
            } else if let (Some(router), Some(gate_up), Some(down)) = (
                find(&[
                    format!("{lp}.mlp.gate.weight"),
                    format!("{lp}.block_sparse_moe.gate.weight"),
                    format!("{lp}.mlp.router.weight"),
                ]),
                find(&[
                    format!("{lp}.mlp.experts.gate_up_proj"),
                    format!("{lp}.mlp.experts.gate_up_proj.weight"),
                ]),
                find(&[
                    format!("{lp}.mlp.experts.down_proj"),
                    format!("{lp}.mlp.experts.down_proj.weight"),
                ]),
            ) {
                if !is_mode_a_or_pass(&router)
                    || !is_moe_mode_a_or_pass(&gate_up)
                    || !is_moe_mode_a_or_pass(&down)
                {
                    all_layers_mode_a = false;
                }
                if gate_up.format_id == FormatId::Bf16SubtractiveSevenOctave
                    || down.format_id == FormatId::Bf16SubtractiveSevenOctave
                {
                    any_mode_a_draft = true;
                }
                LayerFfnWeights::Moe3dFused {
                    router,
                    gate_up_slab: gate_up,
                    down_slab: down,
                }
            } else {
                let router = req(
                    "moe_router",
                    &[
                        format!("{lp}.mlp.gate.weight"),
                        format!("{lp}.block_sparse_moe.gate.weight"),
                        format!("{lp}.mlp.router.weight"),
                    ],
                )?;
                let gate_slab = req(
                    "moe_gate_slab",
                    &[
                        format!("{lp}.mlp.gate_proj.moe_3d_slab"),
                        format!("{lp}.block_sparse_moe.w1.moe_3d_slab"),
                        format!("{lp}.mlp.gate_proj.native_3d_passthrough"),
                        format!("{lp}.block_sparse_moe.w1.native_3d_passthrough"),
                        format!("{lp}.mlp.experts.gate_proj.weight"),
                        format!("{lp}.mlp.experts.gate_proj"),
                        format!("{lp}.block_sparse_moe.experts.w1.weight"),
                    ],
                )?;
                let up_slab = req(
                    "moe_up_slab",
                    &[
                        format!("{lp}.mlp.up_proj.moe_3d_slab"),
                        format!("{lp}.block_sparse_moe.w3.moe_3d_slab"),
                        format!("{lp}.mlp.up_proj.native_3d_passthrough"),
                        format!("{lp}.block_sparse_moe.w3.native_3d_passthrough"),
                        format!("{lp}.mlp.experts.up_proj.weight"),
                        format!("{lp}.mlp.experts.up_proj"),
                        format!("{lp}.block_sparse_moe.experts.w3.weight"),
                    ],
                )?;
                let down_slab = req(
                    "moe_down_slab",
                    &[
                        format!("{lp}.mlp.down_proj.moe_3d_slab"),
                        format!("{lp}.block_sparse_moe.w2.moe_3d_slab"),
                        format!("{lp}.mlp.down_proj.native_3d_passthrough"),
                        format!("{lp}.block_sparse_moe.w2.native_3d_passthrough"),
                        format!("{lp}.mlp.experts.down_proj.weight"),
                        format!("{lp}.mlp.experts.down_proj"),
                        format!("{lp}.block_sparse_moe.experts.w2.weight"),
                    ],
                )?;
                let shared_gate_up_stacked = find(&[
                    format!("{lp}.mlp.shared_expert.gate_up_stacked.weight"),
                    format!("{lp}.block_sparse_moe.shared_expert.gate_up_stacked.weight"),
                ]);
                let shared_gate = find(&[
                    format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                    format!("{lp}.block_sparse_moe.shared_expert.gate_proj.weight"),
                ]);
                let shared_up = find(&[
                    format!("{lp}.mlp.shared_expert.up_proj.weight"),
                    format!("{lp}.block_sparse_moe.shared_expert.up_proj.weight"),
                ]);
                let shared_down = find(&[
                    format!("{lp}.mlp.shared_expert.down_proj.weight"),
                    format!("{lp}.block_sparse_moe.shared_expert.down_proj.weight"),
                ]);
                let shared_mode_a_ok = shared_gate_up_stacked
                    .as_ref()
                    .is_none_or(|w| is_mode_a_or_pass(w))
                    && shared_gate.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                    && shared_up.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                    && shared_down.as_ref().is_none_or(|w| is_mode_a_or_pass(w));
                if !is_mode_a_or_pass(&router)
                    || !is_moe_mode_a_or_pass(&gate_slab)
                    || !is_moe_mode_a_or_pass(&up_slab)
                    || !is_moe_mode_a_or_pass(&down_slab)
                    || !shared_mode_a_ok
                {
                    all_layers_mode_a = false;
                }
                if gate_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
                    || up_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
                    || down_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
                    || shared_gate_up_stacked
                        .as_ref()
                        .is_some_and(|w| is_split_draft_format(w.format_id))
                    || shared_gate
                        .as_ref()
                        .is_some_and(|w| is_split_draft_format(w.format_id))
                    || shared_up
                        .as_ref()
                        .is_some_and(|w| is_split_draft_format(w.format_id))
                    || shared_down
                        .as_ref()
                        .is_some_and(|w| is_split_draft_format(w.format_id))
                {
                    any_mode_a_draft = true;
                }
                LayerFfnWeights::Moe3dSeparate {
                    router,
                    gate_slab,
                    up_slab,
                    down_slab,
                    shared_gate_up_stacked,
                    shared_gate,
                    shared_up,
                    shared_down,
                }
            };

            let qkv_mode_a_ok = match &qkv {
                LayerQkvWeights::StackedQkv { qkv_proj } => is_mode_a_or_pass(qkv_proj),
                LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                    is_mode_a_or_pass(qk_proj) && is_mode_a_or_pass(v_proj)
                }
                LayerQkvWeights::Separate {
                    q_proj,
                    k_proj,
                    v_proj,
                } => is_mode_a_or_pass(q_proj) && is_mode_a_or_pass(k_proj) && is_mode_a_or_pass(v_proj),
            };
            if !qkv_mode_a_ok || !is_mode_a_or_pass(&o_proj) {
                all_layers_mode_a = false;
            }
            let qkv_any_draft = match &qkv {
                LayerQkvWeights::StackedQkv { qkv_proj } => {
                    is_split_draft_format(qkv_proj.format_id)
                }
                LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                    is_split_draft_format(qk_proj.format_id)
                        || is_split_draft_format(v_proj.format_id)
                }
                LayerQkvWeights::Separate {
                    q_proj,
                    k_proj,
                    v_proj,
                } => {
                    is_split_draft_format(q_proj.format_id)
                        || is_split_draft_format(k_proj.format_id)
                        || is_split_draft_format(v_proj.format_id)
                }
            };
            if qkv_any_draft || is_split_draft_format(o_proj.format_id) {
                any_mode_a_draft = true;
            }

            layers.push(ResolvedLayerWeights {
                input_layernorm,
                post_attention_layernorm,
                qkv,
                o_proj,
                q_norm,
                k_norm,
                ffn,
            });
        }

        // Collect all multimodal Conv1d / Conv2d / Conv3d weights deterministically sorted by name.
        let mut conv_names: Vec<String> = arena
            .weights
            .iter()
            .filter_map(|(name, w)| {
                if w.orig_dtype == "BF16" && classify_conv_lowering(name, &w.orig_shape).is_some() {
                    Some(name.clone())
                } else {
                    None
                }
            })
            .collect();
        conv_names.sort();
        let conv_weights: Vec<Arc<LoadedNextGenWeight>> = conv_names
            .iter()
            .map(|n| Arc::clone(&arena.weights[n]))
            .collect();

        Ok(Self {
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            conv_weights,
            supports_mode_a_speculative: all_layers_mode_a
                && any_mode_a_draft
                && matches!(
                    arena.speculative_mode.as_str(),
                    "mode_a_split_draft" | "subtractive_seven_octave"
                ),
        })
    }
}

/// Startup-cached decode command graphs with their own dedicated non-wrapping descriptor ring (`D-10`).
pub enum CachedDecodeGraphs {
    DirectOnly {
        _desc_ring: Arc<VulkanDescriptorRing>,
        cmd_direct_n1: RecordedCommandGraph,
    },
    FullBank {
        _desc_ring: Arc<VulkanDescriptorRing>,
        bank: SpeculativeBurstBank,
    },
}

/// End-to-end next-generation Vulkan `1.3+` transformer runtime instance.
pub struct NextGenTransformerRunner {
    pub ctx: Arc<NextGenVulkanContext>,
    pub config: NextGenModelConfig,
    pub arena: NextGenModelArena,
    pub resolved: ResolvedModelWeights,
    pub mat_scratch: MatrixDispatchScratch,
    pub funnel_scratch: ExactFunnelScratch,
    pub spec_bufs: SpecControlBuffers,
    /// `4 B` GPU-resident draft position counter (`kv_len + d`) copied from `SpecControlState.kv_len`
    /// at burst start and incremented by `argmax_f32_rows` during Draft steps (`0` CPU syncs).
    pub draft_pos_buf: VulkanDeviceBuffer,
    pub hidden_a_buf: VulkanDeviceBuffer,
    pub hidden_b_buf: VulkanDeviceBuffer,
    pub q_buf: VulkanDeviceBuffer,
    pub k_buf: VulkanDeviceBuffer,
    pub v_buf: VulkanDeviceBuffer,
    pub qkv_packed_buf: VulkanDeviceBuffer,
    pub mlp_gate_buf: VulkanDeviceBuffer,
    pub mlp_up_buf: VulkanDeviceBuffer,
    pub mlp_gate_up_buf: VulkanDeviceBuffer,
    pub kv_cache_k: VulkanDeviceBuffer,
    pub kv_cache_v: VulkanDeviceBuffer,
    pub moe_router_logits_buf: VulkanDeviceBuffer,
    pub moe_topk_ids_buf: VulkanDeviceBuffer,
    pub moe_topk_vals_f32_buf: VulkanDeviceBuffer,
    pub moe_packed_routes_buf: VulkanDeviceBuffer,
    pub moe_expert_out_buf: VulkanDeviceBuffer,
    pub moe_shared_out_buf: VulkanDeviceBuffer,
    /// Optional base word offset inside `spec_bufs.device_buf` holding load-time GPU-copied
    /// `[q_norm_w(64 u32), k_norm_w(64 u32), rms_eps(1 u32), pad(3 u32)]` (132 words/layer)
    /// enabling single-wave fused `rope_split_qkv_cache` (`flags bit1=1`, `0` barriers, `0` LDS).
    pub qk_norm_tail_word_off: Option<u32>,
    pub cached_graphs: Option<CachedDecodeGraphs>,
    pub max_seq_len: u32,
    pub max_batch_n: u32,
}

impl NextGenTransformerRunner {
    /// Load a checkpoint directory (`config.json` + `.safetensors`), pre-allocate all static
    /// runtime buffers, and pre-record the startup decode graph bank ONCE (`D-10`, `0` per-prompt rebuilds).
    pub fn load(
        ctx: Arc<NextGenVulkanContext>,
        model_dir: &Path,
        max_seq_len: u32,
        max_batch_n: u32,
    ) -> Result<Self, String> {
        Self::load_with_eos_override(ctx, model_dir, max_seq_len, max_batch_n, None)
    }

    /// Same as [`Self::load`], optionally overriding `eos_token_id` before pre-recording decode
    /// command buffers (used by `Lsi4ModelRunner` for fixed-length parity verification).
    pub fn load_with_eos_override(
        ctx: Arc<NextGenVulkanContext>,
        model_dir: &Path,
        max_seq_len: u32,
        max_batch_n: u32,
        eos_override: Option<u32>,
    ) -> Result<Self, String> {
        let mut config = NextGenModelConfig::from_model_dir(model_dir)?;
        if let Some(eos) = eos_override {
            config.eos_token_id = eos;
        }
        let arena = NextGenModelArena::load_checkpoint(&ctx, model_dir)?;
        let mut resolved = ResolvedModelWeights::resolve(&config, &arena)?;
        // Drift 5 (§3.1 / §3.3): Self-speculative Mode-A Verify (`N = K + 1`) requires
        // `VK_KHR_cooperative_matrix` (`NEXTGEN_STORAGE_FLAG_COOP_MAT`) for 1x-weight-read Verify.
        if (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) == 0 {
            resolved.supports_mode_a_speculative = false;
        }

        // Ensure scratch buffers can always handle N = 16 full-tile CoopMat Verify when Mode-A speculative is enabled.
        let effective_max_batch_n = if resolved.supports_mode_a_speculative {
            max_batch_n.max(16)
        } else {
            max_batch_n.max(1)
        };
        let top_k_alloc = config.num_experts_per_tok.max(1);
        let max_moe_assign = effective_max_batch_n.saturating_mul(top_k_alloc);
        let has_fused_moe = resolved
            .layers
            .iter()
            .any(|l| matches!(l.ffn, LayerFfnWeights::Moe3dFused { .. }));
        let max_conv_k: u32 = resolved
            .conv_weights
            .iter()
            .map(|w| w.orig_shape[1..].iter().product::<usize>() as u32)
            .max()
            .unwrap_or(0);
        let max_conv_m: u32 = resolved
            .conv_weights
            .iter()
            .map(|w| w.orig_shape[0] as u32)
            .max()
            .unwrap_or(0);
        let max_k = config
            .hidden_size
            .max(config.intermediate_size)
            .max(config.num_attention_heads * config.head_dim)
            .max(max_conv_k);
        let max_m = config
            .vocab_size
            .max(config.intermediate_size * if has_fused_moe { 2 } else { 1 })
            .max(config.hidden_size)
            .max(config.num_experts)
            .max(max_conv_m);
        let mat_scratch = MatrixDispatchScratch::allocate(
            &ctx,
            max_moe_assign.max(effective_max_batch_n).max(4),
            max_k,
            max_m,
        )?;
        let funnel_scratch =
            ExactFunnelScratch::allocate(&ctx, config.vocab_size, effective_max_batch_n)?;
        let can_fuse_qknorm = ctx.pipeline_cache.storage_profile_suffix() == "full"
            && ctx.base_spec.subgroup_size == 32
            && config.head_dim == 128
            && !resolved.layers.is_empty()
            && resolved.layers.iter().all(|l| match (&l.q_norm, &l.k_norm) {
                (Some(qn), Some(kn)) => {
                    qn.orig_shape.first().copied() == Some(128)
                        && kn.orig_shape.first().copied() == Some(128)
                        && qn.weight_buf1.byte_len >= 256
                        && kn.weight_buf1.byte_len >= 256
                }
                _ => false,
            });
        let qk_tail_bytes = if can_fuse_qknorm {
            resolved.layers.len().saturating_mul(132 * 4)
        } else {
            0
        };
        let (spec_bufs, tail_word_off) =
            SpecControlBuffers::allocate_with_tail_bytes(&ctx, max_seq_len, qk_tail_bytes)?;
        let qk_norm_tail_word_off = if can_fuse_qknorm
            && (tail_word_off as usize)
                .saturating_add(resolved.layers.len().saturating_mul(132))
                <= 0xFFFF
        {
            let mut copy_rec = ctx.begin_recording(true)?;
            for (li, l) in resolved.layers.iter().enumerate() {
                let dst_base = ((tail_word_off as u64) + (li as u64) * 132) * 4;
                if let (Some(qn), Some(kn)) = (&l.q_norm, &l.k_norm) {
                    copy_rec.copy_buffer(
                        qn.weight_buf1.raw_buffer(),
                        spec_bufs.device_buf.raw_buffer(),
                        0,
                        dst_base,
                        256,
                    );
                    copy_rec.copy_buffer(
                        kn.weight_buf1.raw_buffer(),
                        spec_bufs.device_buf.raw_buffer(),
                        0,
                        dst_base + 256,
                        256,
                    );
                }
            }
            let copy_cmd = copy_rec.finish()?;
            ctx.submit_and_wait(&copy_cmd)?;
            let eps_bytes = config.rms_norm_eps_bits.to_le_bytes();
            for li in 0..resolved.layers.len() {
                let eps_off = ((tail_word_off as u64) + (li as u64) * 132 + 128) * 4;
                ctx.upload_into_device(&spec_bufs.device_buf, eps_off, &eps_bytes)?;
            }
            Some(tail_word_off)
        } else {
            None
        };
        let draft_pos_buf = ctx
            .allocator
            .alloc_device_buffer(256 + if qk_norm_tail_word_off.is_some() { qk_tail_bytes } else { 0 })?;
        if let Some(tail_off) = qk_norm_tail_word_off {
            if qk_tail_bytes > 0 {
                let mut dcopy = ctx.begin_recording(true)?;
                dcopy.copy_buffer(
                    spec_bufs.device_buf.raw_buffer(),
                    draft_pos_buf.raw_buffer(),
                    (tail_off as u64) * 4,
                    256,
                    qk_tail_bytes as u64,
                );
                let cmd = dcopy.finish()?;
                ctx.submit_and_wait(&cmd)?;
            }
        }

        let n_u = effective_max_batch_n as usize;
        let assign_u = max_moe_assign as usize;
        let h_bytes = (n_u * config.hidden_size as usize * 2).max(256);
        let q_bytes = (n_u * (config.num_attention_heads * config.head_dim) as usize * 2)
            .max(h_bytes)
            .max(256);
        let kv_step_bytes =
            (n_u * (config.num_key_value_heads * config.head_dim) as usize * 2).max(256);
        // Reserve 2x + 256 B alignment headroom when Moe3dFused [E, 2*inter, h] is present.
        let mlp_bytes = if has_fused_moe {
            (assign_u * config.intermediate_size as usize * 4 + 512).max(512)
        } else {
            (assign_u * config.intermediate_size as usize * 2).max(256)
        };
        let kv_total_bytes = (config.num_hidden_layers as usize)
            .saturating_mul(max_seq_len as usize)
            .saturating_mul((config.num_key_value_heads * config.head_dim) as usize)
            .saturating_mul(2)
            .max(4096);
        let moe_router_bytes = (n_u * config.num_experts.max(1) as usize * 4).max(256);
        let moe_ids_bytes = (assign_u * 4).max(256);
        let moe_packed_bytes = (assign_u * 20).max(256);
        let moe_exp_out_bytes = (assign_u * config.hidden_size as usize * 2).max(256);

        let hidden_a_buf = ctx.allocator.alloc_device_buffer(h_bytes)?;
        let hidden_b_buf = ctx.allocator.alloc_device_buffer(h_bytes)?;
        let q_buf = ctx.allocator.alloc_device_buffer(q_bytes)?;
        let k_buf = ctx.allocator.alloc_device_buffer(kv_step_bytes)?;
        let v_buf = ctx.allocator.alloc_device_buffer(kv_step_bytes)?;
        let qkv_packed_bytes = (n_u
            * ((config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim)
                as usize
            * 2)
        .max(256);
        let qkv_packed_buf = ctx.allocator.alloc_device_buffer(qkv_packed_bytes)?;
        let mlp_gate_buf = ctx.allocator.alloc_device_buffer(mlp_bytes)?;
        let mlp_up_buf = ctx.allocator.alloc_device_buffer(mlp_bytes)?;
        let mlp_gate_up_bytes = (n_u * config.intermediate_size as usize * 4).max(256);
        let mlp_gate_up_buf = ctx.allocator.alloc_device_buffer(mlp_gate_up_bytes)?;
        let kv_cache_k = ctx.allocator.alloc_device_buffer(kv_total_bytes)?;
        let kv_cache_v = ctx.allocator.alloc_device_buffer(kv_total_bytes)?;
        let moe_router_logits_buf = ctx.allocator.alloc_device_buffer(moe_router_bytes)?;
        let moe_topk_ids_buf = ctx.allocator.alloc_device_buffer(moe_ids_bytes)?;
        let moe_topk_vals_f32_buf = ctx.allocator.alloc_device_buffer(moe_ids_bytes)?;
        let moe_packed_routes_buf = ctx.allocator.alloc_device_buffer(moe_packed_bytes)?;
        let moe_expert_out_buf = ctx.allocator.alloc_device_buffer(moe_exp_out_bytes)?;
        let moe_shared_out_buf = ctx.allocator.alloc_device_buffer(h_bytes)?;

        let mut runner = Self {
            ctx,
            config,
            arena,
            resolved,
            mat_scratch,
            funnel_scratch,
            spec_bufs,
            draft_pos_buf,
            hidden_a_buf,
            hidden_b_buf,
            q_buf,
            k_buf,
            v_buf,
            qkv_packed_buf,
            mlp_gate_buf,
            mlp_up_buf,
            mlp_gate_up_buf,
            kv_cache_k,
            kv_cache_v,
            moe_router_logits_buf,
            moe_topk_ids_buf,
            moe_topk_vals_f32_buf,
            moe_packed_routes_buf,
            moe_expert_out_buf,
            moe_shared_out_buf,
            qk_norm_tail_word_off,
            cached_graphs: None,
            max_seq_len,
            max_batch_n: effective_max_batch_n,
        };
        runner.ensure_cached_decode_graphs()?;
        Ok(runner)
    }

    /// Record a complete, exact `BF16` forward pass for `n` tokens (`is_mode_a_draft` = Draft-only
    /// Buffer 1) inside an active command recorder.
    ///
    /// When `pos_override` is `None`, `rope_split_qkv_cache` and `gqa_causal_attention` read the
    /// exact GPU-resident `SpecControlState.kv_len` at word `0` of `spec_bufs.device_buf`
    /// (`0` host syncs, zero-copy GPU KV rollback!).
    pub fn record_forward_pass(
        &mut self,
        rec: &mut NextGenCommandRecorder<'_>,
        token_ids_buf: BufferBinding,
        aux_word_offset: u32,
        n: u32,
        is_mode_a_draft: bool,
        pos_override: Option<u32>,
    ) -> Result<(), String> {
        let h_dim = self.config.hidden_size;
        let n_q = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let eps = self.config.rms_norm_eps_bits;
        let theta = self.config.rope_theta_bits;
        let max_seq = self.max_seq_len;
        let kv_layer_bytes = (n_kv as u64) * (max_seq as u64) * (hd as u64) * 2;
        // Draft steps read/advance `draft_pos_buf` (`kv_len + d`); Verify/Direct read `SpecControlState.kv_len`.
        let seq_pos_binding = if is_mode_a_draft {
            BufferBinding::whole(&self.draft_pos_buf)
        } else {
            BufferBinding::whole(&self.spec_bufs.device_buf)
        };

        self.mat_scratch.clear_stage_a_cache();

        // 1. Token embedding gather (`embed_gather.comp`, always exact Buffer 1 + Buffer 2) -> hidden_a_buf.
        record_embed_gather_bf16(
            &self.ctx,
            rec,
            &self.resolved.embed_tokens,
            token_ids_buf,
            aux_word_offset,
            BufferBinding::whole(&self.hidden_a_buf),
            n,
        )?;

        // 2. Transformer layers:
        //    residual = hidden_a_buf
        //    normed   = RMSNorm(hidden_a_buf) -> hidden_b_buf
        //    Q,K,V    = Linear(hidden_b_buf) (deduplicated Stage A)
        //    optional q_norm / k_norm (Qwen3 / OLMoE)
        //    RoPE + StaticCache KV -> GQA Causal Attention -> o_proj -> q_buf (reused scratch)
        //    Fused Add2+RMSNorm: hidden_a_buf += attn_out; hidden_b_buf = RMSNorm(hidden_a_buf)
        //    MLP (Gate/Up -> SwiGLU -> Down) or 3D MoE -> mlp_up_buf/hidden_b_buf
        //    Residual Add2: hidden_a_buf += ffn_out
        // Match HuggingFace LlamaRMSNorm / Qwen3RMSNorm / OlmoeRMSNorm (`bit1 = 2`: cast normalized
        // state to BF16 before multiplying by weight, matching `engine/src/runtime/model_runner.rs:595`).
        let rms_flags: u32 = if matches!(
            self.config.model_type.as_str(),
            "llama" | "qwen3" | "olmoe" | "qwen3_moe" | "mistral"
        ) {
            2
        } else {
            0
        };
        let num_layers = self.resolved.layers.len();
        if let Some(first_layer) = self.resolved.layers.first() {
            record_rmsnorm_bf16(
                &self.ctx,
                rec,
                BufferBinding::whole(&self.hidden_a_buf),
                BufferBinding::whole(&first_layer.input_layernorm.weight_buf1),
                BufferBinding::whole(&self.hidden_b_buf),
                n,
                h_dim,
                eps,
                rms_flags,
            )?;
        } else {
            record_rmsnorm_bf16(
                &self.ctx,
                rec,
                BufferBinding::whole(&self.hidden_a_buf),
                BufferBinding::whole(&self.resolved.final_norm.weight_buf1),
                BufferBinding::whole(&self.hidden_b_buf),
                n,
                h_dim,
                eps,
                rms_flags,
            )?;
        }
        for (layer_idx, layer) in self.resolved.layers.iter().enumerate() {
            let layer_kv_off = (layer_idx as u64) * kv_layer_bytes;
            let kv_k_layer = BufferBinding::slice(&self.kv_cache_k, layer_kv_off, kv_layer_bytes);
            let kv_v_layer = BufferBinding::slice(&self.kv_cache_v, layer_kv_off, kv_layer_bytes);

            self.mat_scratch.clear_stage_a_cache();
            let norm_in = BufferBinding::whole(&self.hidden_b_buf);

            let (q_in_b, k_in_b, v_in_b, rope_packed_flag, qkv_row_stride) = match &layer.qkv {
                LayerQkvWeights::StackedQkv { qkv_proj } => {
                    record_linear_bf16(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        qkv_proj,
                        norm_in,
                        None,
                        BufferBinding::whole(&self.qkv_packed_buf),
                        n,
                        is_mode_a_draft,
                        NextGenDtype::Bf16,
                    )?;
                    let b = BufferBinding::whole(&self.qkv_packed_buf);
                    (b, b, b, ROPE_FLAG_PACKED_QKV, (n_q + 2 * n_kv) * hd)
                }
                LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                    record_linear_bf16_siblings(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        &[
                            (
                                qk_proj.as_ref(),
                                None,
                                BufferBinding::whole(&self.qkv_packed_buf),
                            ),
                            (v_proj.as_ref(), None, BufferBinding::whole(&self.v_buf)),
                        ],
                        norm_in,
                        n,
                        is_mode_a_draft,
                        NextGenDtype::Bf16,
                    )?;
                    let qk_b = BufferBinding::whole(&self.qkv_packed_buf);
                    (
                        qk_b,
                        qk_b,
                        BufferBinding::whole(&self.v_buf),
                        ROPE_FLAG_PACKED_QK,
                        (n_q + n_kv) * hd,
                    )
                }
                LayerQkvWeights::Separate {
                    q_proj,
                    k_proj,
                    v_proj,
                } => {
                    record_linear_bf16_siblings(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        &[
                            (q_proj.as_ref(), None, BufferBinding::whole(&self.q_buf)),
                            (k_proj.as_ref(), None, BufferBinding::whole(&self.k_buf)),
                            (v_proj.as_ref(), None, BufferBinding::whole(&self.v_buf)),
                        ],
                        norm_in,
                        n,
                        is_mode_a_draft,
                        NextGenDtype::Bf16,
                    )?;
                    (
                        BufferBinding::whole(&self.q_buf),
                        BufferBinding::whole(&self.k_buf),
                        BufferBinding::whole(&self.v_buf),
                        0u32,
                        0u32,
                    )
                }
            };

            if let (Some(tail_off), 2, 128) = (self.qk_norm_tail_word_off, rms_flags, hd) {
                let base_tail = if is_mode_a_draft { 64u32 } else { tail_off };
                let qk_w_word_off = base_tail + (layer_idx as u32) * 132;
                record_rope_split_qkv_qknorm_cache_bf16_with_layout(
                    &self.ctx,
                    rec,
                    q_in_b,
                    k_in_b,
                    v_in_b,
                    seq_pos_binding,
                    BufferBinding::whole(&self.q_buf),
                    kv_k_layer,
                    kv_v_layer,
                    qk_w_word_off,
                    n,
                    n_q,
                    n_kv,
                    hd,
                    max_seq,
                    theta,
                    pos_override,
                    rope_packed_flag,
                )?;
            } else {
                match (&layer.q_norm, &layer.k_norm) {
                    (Some(qn), Some(kn)) => {
                        let qn_dim = qn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                        let qn_rows = (n * n_q * hd) / qn_dim.max(1);
                        let kn_dim = kn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                        let kn_rows = (n * n_kv * hd) / kn_dim.max(1);
                        if rope_packed_flag != 0 {
                            let q_off_bytes = ((n_q * hd) as u64) * 2;
                            let total_packed_bytes = self.qkv_packed_buf.byte_len() as u64;
                            let k_slice = BufferBinding::slice(
                                &self.qkv_packed_buf,
                                q_off_bytes,
                                total_packed_bytes - q_off_bytes,
                            );
                            record_rmsnorm_bf16_pair_strided(
                                &self.ctx,
                                rec,
                                q_in_b,
                                BufferBinding::whole(&qn.weight_buf1),
                                q_in_b,
                                qn_rows,
                                qn_dim,
                                qkv_row_stride,
                                k_slice,
                                BufferBinding::whole(&kn.weight_buf1),
                                k_slice,
                                kn_rows,
                                kn_dim,
                                qkv_row_stride,
                                eps,
                                rms_flags,
                            )?;
                        } else {
                            record_rmsnorm_bf16_pair(
                                &self.ctx,
                                rec,
                                BufferBinding::whole(&self.q_buf),
                                BufferBinding::whole(&qn.weight_buf1),
                                BufferBinding::whole(&self.q_buf),
                                qn_rows,
                                qn_dim,
                                BufferBinding::whole(&self.k_buf),
                                BufferBinding::whole(&kn.weight_buf1),
                                BufferBinding::whole(&self.k_buf),
                                kn_rows,
                                kn_dim,
                                eps,
                                rms_flags,
                            )?;
                        }
                    }
                    (Some(qn), None) => {
                        let qn_dim = qn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                        let qn_rows = (n * n_q * hd) / qn_dim.max(1);
                        record_rmsnorm_bf16(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.q_buf),
                            BufferBinding::whole(&qn.weight_buf1),
                            BufferBinding::whole(&self.q_buf),
                            qn_rows,
                            qn_dim,
                            eps,
                            rms_flags,
                        )?;
                    }
                    (None, Some(kn)) => {
                        let kn_dim = kn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                        let kn_rows = (n * n_kv * hd) / kn_dim.max(1);
                        record_rmsnorm_bf16(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.k_buf),
                            BufferBinding::whole(&kn.weight_buf1),
                            BufferBinding::whole(&self.k_buf),
                            kn_rows,
                            kn_dim,
                            eps,
                            rms_flags,
                        )?;
                    }
                    (None, None) => {}
                }

                record_rope_split_qkv_cache_bf16_with_layout(
                    &self.ctx,
                    rec,
                    q_in_b,
                    k_in_b,
                    v_in_b,
                    seq_pos_binding,
                    BufferBinding::whole(&self.q_buf),
                    kv_k_layer,
                    kv_v_layer,
                    n,
                    n_q,
                    n_kv,
                    hd,
                    max_seq,
                    theta,
                    pos_override,
                    rope_packed_flag,
                )?;
            }

            record_gqa_causal_attention_bf16(
                &self.ctx,
                rec,
                BufferBinding::whole(&self.q_buf),
                kv_k_layer,
                kv_v_layer,
                seq_pos_binding,
                BufferBinding::whole(&self.hidden_b_buf),
                n,
                n_q,
                n_kv,
                hd,
                max_seq,
                pos_override,
            )?;

            // o_proj(attn_out) -> q_buf (temporary delta buffer of size [n, h_dim]).
            self.mat_scratch.clear_stage_a_cache();
            record_linear_bf16(
                &self.ctx,
                rec,
                &mut self.mat_scratch,
                &layer.o_proj,
                BufferBinding::whole(&self.hidden_b_buf),
                None,
                BufferBinding::whole(&self.q_buf),
                n,
                is_mode_a_draft,
                NextGenDtype::Bf16,
            )?;

            // Fused Residual Add2 + Post-Attention RMSNorm:
            //   hidden_a_buf += q_buf; hidden_b_buf = RMSNorm(hidden_a_buf).
            record_add2_rmsnorm_bf16(
                &self.ctx,
                rec,
                BufferBinding::whole(&self.hidden_a_buf),
                BufferBinding::whole(&self.q_buf),
                BufferBinding::whole(&layer.post_attention_layernorm.weight_buf1),
                BufferBinding::whole(&self.hidden_b_buf),
                n,
                h_dim,
                eps,
                rms_flags,
            )?;

            self.mat_scratch.clear_stage_a_cache();
            match &layer.ffn {
                LayerFfnWeights::Dense {
                    gate_up_stacked,
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    let ffn_in = BufferBinding::whole(&self.hidden_b_buf);
                    if let Some(gu) = gate_up_stacked {
                        record_linear_bf16(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            gu,
                            ffn_in,
                            None,
                            BufferBinding::whole(&self.mlp_gate_up_buf),
                            n,
                            is_mode_a_draft,
                            NextGenDtype::Bf16,
                        )?;
                        record_swiglu_mul_bf16_packed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_gate_up_buf),
                            BufferBinding::whole(&self.mlp_gate_buf),
                            n,
                            self.config.intermediate_size,
                        )?;
                    } else if let (Some(gate), Some(up)) = (gate_proj, up_proj) {
                        record_linear_bf16_siblings(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            &[
                                (gate.as_ref(), None, BufferBinding::whole(&self.mlp_gate_buf)),
                                (up.as_ref(), None, BufferBinding::whole(&self.mlp_up_buf)),
                            ],
                            ffn_in,
                            n,
                            is_mode_a_draft,
                            NextGenDtype::Bf16,
                        )?;
                        record_swiglu_mul_bf16(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            BufferBinding::whole(&self.mlp_up_buf),
                            BufferBinding::whole(&self.mlp_gate_buf),
                            n,
                            self.config.intermediate_size,
                        )?;
                    }
                    self.mat_scratch.clear_stage_a_cache();
                    record_linear_bf16(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        down_proj,
                        BufferBinding::whole(&self.mlp_gate_buf),
                        None,
                        BufferBinding::whole(&self.q_buf),
                        n,
                        is_mode_a_draft,
                        NextGenDtype::Bf16,
                    )?;
                }
                LayerFfnWeights::Moe3dSeparate {
                    router,
                    gate_slab,
                    up_slab,
                    down_slab,
                    shared_gate_up_stacked,
                    shared_gate,
                    shared_up,
                    shared_down,
                } => {
                    let ffn_in = BufferBinding::whole(&self.hidden_b_buf);
                    let top_k = self.config.num_experts_per_tok.max(1);
                    let n_assign = n * top_k;
                    let num_exp = self.config.num_experts.max(1);
                    let moe_inter = gate_slab
                        .buf1_header
                        .as_ref()
                        .map_or(self.config.intermediate_size, |h| h.orig_m);

                    // 1. Router logits -> exact StickyAccI64 Top-K softmax -> pack {tok, eid} + BF16 weights.
                    record_linear_bf16(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        router,
                        ffn_in,
                        None,
                        BufferBinding::whole(&self.moe_router_logits_buf),
                        n,
                        is_mode_a_draft,
                        NextGenDtype::Fp32,
                    )?;
                    // Overlap gate/up Stage A concurrently with moe_topk_router_f32 behind its trailing barrier.
                    record_moe_3d_stage_a_prefetch_no_barrier(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        gate_slab,
                        ffn_in,
                        n,
                        is_mode_a_draft,
                    )?;
                    record_moe_topk_router_f32(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.moe_router_logits_buf),
                        BufferBinding::whole(&self.moe_topk_ids_buf),
                        BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                        n,
                        num_exp,
                        top_k,
                        self.config.norm_topk_prob,
                    )?;
                    record_moe_pack_routes_bf16(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.moe_topk_ids_buf),
                        BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                        BufferBinding::whole(&self.moe_packed_routes_buf),
                        n,
                        top_k,
                    )?;

                    // 2. 3D MoE gate & up slabs (Stage A deduplicated + overlapped with 1 trailing barrier).
                    let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                    record_moe_3d_bf16_pair_mode(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        gate_slab,
                        up_slab,
                        ffn_in,
                        packed_routes,
                        0,
                        BufferBinding::whole(&self.mlp_gate_buf),
                        BufferBinding::whole(&self.mlp_up_buf),
                        n,
                        n_assign,
                        is_mode_a_draft,
                        NextGenDtype::Bf16,
                    )?;
                    record_swiglu_mul_bf16(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.mlp_gate_buf),
                        BufferBinding::whole(&self.mlp_up_buf),
                        BufferBinding::whole(&self.mlp_gate_buf),
                        n_assign,
                        moe_inter,
                    )?;

                    // 3. 3D MoE down slab (`n*top_k` intermediate tokens -> `moe_expert_out_buf`).
                    self.mat_scratch.clear_stage_a_cache();
                    record_moe_3d_bf16_mode(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        down_slab,
                        BufferBinding::whole(&self.mlp_gate_buf),
                        packed_routes,
                        2 * n_assign,
                        BufferBinding::whole(&self.moe_expert_out_buf),
                        n_assign,
                        n_assign,
                        is_mode_a_draft,
                        NextGenDtype::Bf16,
                    )?;

                    // 4. Optional shared expert (`diverse_moe` / Qwen-MoE style).
                    let shared_out_opt = if let (Some(sgu), Some(sd)) =
                        (shared_gate_up_stacked, shared_down)
                    {
                        let sh_inter = sgu
                            .buf1_header
                            .as_ref()
                            .map_or(self.config.intermediate_size, |h| h.orig_m / 2);
                        self.mat_scratch.clear_stage_a_cache();
                        record_linear_bf16(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            sgu,
                            ffn_in,
                            None,
                            BufferBinding::whole(&self.mlp_gate_up_buf),
                            n,
                            is_mode_a_draft,
                            NextGenDtype::Bf16,
                        )?;
                        record_swiglu_mul_bf16_packed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_gate_up_buf),
                            BufferBinding::whole(&self.mlp_gate_buf),
                            n,
                            sh_inter,
                        )?;
                        self.mat_scratch.clear_stage_a_cache();
                        record_linear_bf16(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            sd,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            None,
                            BufferBinding::whole(&self.moe_shared_out_buf),
                            n,
                            is_mode_a_draft,
                            NextGenDtype::Bf16,
                        )?;
                        Some(BufferBinding::whole(&self.moe_shared_out_buf))
                    } else if let (Some(sg), Some(su), Some(sd)) =
                        (shared_gate, shared_up, shared_down)
                    {
                        let sh_inter = sg
                            .buf1_header
                            .as_ref()
                            .map_or(self.config.intermediate_size, |h| h.orig_m);
                        self.mat_scratch.clear_stage_a_cache();
                        record_linear_bf16_siblings(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            &[
                                (sg.as_ref(), None, BufferBinding::whole(&self.mlp_gate_buf)),
                                (su.as_ref(), None, BufferBinding::whole(&self.mlp_up_buf)),
                            ],
                            ffn_in,
                            n,
                            is_mode_a_draft,
                            NextGenDtype::Bf16,
                        )?;
                        record_swiglu_mul_bf16(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            BufferBinding::whole(&self.mlp_up_buf),
                            BufferBinding::whole(&self.mlp_gate_buf),
                            n,
                            sh_inter,
                        )?;
                        self.mat_scratch.clear_stage_a_cache();
                        record_linear_bf16(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            sd,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            None,
                            BufferBinding::whole(&self.moe_shared_out_buf),
                            n,
                            is_mode_a_draft,
                            NextGenDtype::Bf16,
                        )?;
                        Some(BufferBinding::whole(&self.moe_shared_out_buf))
                    } else {
                        None
                    };

                    // 5. Exact StickyAccI64 MoE combine (`moe_combine_sticky_i64` -> `hidden_b_buf`).
                    let rw_off_bytes = (4 * n_assign * 4) as u64;
                    let rw_len_bytes = (n_assign.div_ceil(2) * 4).max(16) as u64;
                    let rw_binding = BufferBinding::slice(
                        &self.moe_packed_routes_buf,
                        rw_off_bytes,
                        rw_len_bytes,
                    );
                    record_moe_combine_sticky_i64(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.moe_expert_out_buf),
                        shared_out_opt,
                        rw_binding,
                        BufferBinding::whole(&self.q_buf),
                        n,
                        h_dim,
                        top_k,
                    )?;
                }
                LayerFfnWeights::Moe3dFused {
                    router,
                    gate_up_slab,
                    down_slab,
                } => {
                    let ffn_in = BufferBinding::whole(&self.hidden_b_buf);
                    let top_k = self.config.num_experts_per_tok.max(1);
                    let n_assign = n * top_k;
                    let num_exp = self.config.num_experts.max(1);
                    record_linear_bf16(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        router,
                        ffn_in,
                        None,
                        BufferBinding::whole(&self.moe_router_logits_buf),
                        n,
                        is_mode_a_draft,
                        NextGenDtype::Fp32,
                    )?;
                    // Overlap gate_up Stage A concurrently with moe_topk_router_f32 behind its trailing barrier.
                    record_moe_3d_stage_a_prefetch_no_barrier(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        gate_up_slab,
                        ffn_in,
                        n,
                        is_mode_a_draft,
                    )?;
                    record_moe_topk_router_f32(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.moe_router_logits_buf),
                        BufferBinding::whole(&self.moe_topk_ids_buf),
                        BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                        n,
                        num_exp,
                        top_k,
                        self.config.norm_topk_prob,
                    )?;
                    record_moe_pack_routes_bf16(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.moe_topk_ids_buf),
                        BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                        BufferBinding::whole(&self.moe_packed_routes_buf),
                        n,
                        top_k,
                    )?;
                    let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                    let fused_m = gate_up_slab
                        .buf1_header
                        .as_ref()
                        .map_or(gate_up_slab.orig_shape[1] as u32, |h| h.orig_m);
                    let down_inter = down_slab
                        .buf1_header
                        .as_ref()
                        .map_or(down_slab.orig_shape[2] as u32, |h| h.orig_k);
                    record_moe_3d_bf16_mode(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        gate_up_slab,
                        ffn_in,
                        packed_routes,
                        0,
                        BufferBinding::whole(&self.mlp_gate_buf),
                        n,
                        n_assign,
                        is_mode_a_draft,
                        NextGenDtype::Bf16,
                    )?;
                    // For fused [E, 2*inter, h] gate_up_slab, apply packed SwiGLU(gate, up)
                    // directly from mlp_gate_buf[n_assign, 2*inter] -> mlp_up_buf[n_assign, inter]
                    // with zero vkCmdCopyBuffer or transfer barriers (`D-04`).
                    let down_in_binding = if fused_m == down_inter * 2 {
                        record_swiglu_mul_bf16_packed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            BufferBinding::whole(&self.mlp_up_buf),
                            n_assign,
                            down_inter,
                        )?;
                        BufferBinding::whole(&self.mlp_up_buf)
                    } else {
                        BufferBinding::whole(&self.mlp_gate_buf)
                    };
                    self.mat_scratch.clear_stage_a_cache();
                    record_moe_3d_bf16_mode(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        down_slab,
                        down_in_binding,
                        packed_routes,
                        2 * n_assign,
                        BufferBinding::whole(&self.moe_expert_out_buf),
                        n_assign,
                        n_assign,
                        is_mode_a_draft,
                        NextGenDtype::Bf16,
                    )?;
                    let rw_off_bytes = (4 * n_assign * 4) as u64;
                    let rw_len_bytes = (n_assign.div_ceil(2) * 4).max(16) as u64;
                    let rw_binding = BufferBinding::slice(
                        &self.moe_packed_routes_buf,
                        rw_off_bytes,
                        rw_len_bytes,
                    );
                    record_moe_combine_sticky_i64(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.moe_expert_out_buf),
                        None,
                        rw_binding,
                        BufferBinding::whole(&self.q_buf),
                        n,
                        h_dim,
                        top_k,
                    )?;
                }
            }

            // Fused Residual Add2 + next layer's input_layernorm (or final_norm after last layer):
            //   hidden_a_buf += q_buf; hidden_b_buf = RMSNorm(hidden_a_buf, next_norm_w).
            let next_norm_w = if layer_idx + 1 < num_layers {
                &self.resolved.layers[layer_idx + 1].input_layernorm.weight_buf1
            } else {
                &self.resolved.final_norm.weight_buf1
            };
            record_add2_rmsnorm_bf16(
                &self.ctx,
                rec,
                BufferBinding::whole(&self.hidden_a_buf),
                BufferBinding::whole(&self.q_buf),
                BufferBinding::whole(next_norm_w),
                BufferBinding::whole(&self.hidden_b_buf),
                n,
                h_dim,
                eps,
                rms_flags,
            )?;
        }

        // 4. Final `lm_head`:
        //    - Mode-A Draft: Pass-1 Buffer-1-only draft logits into `funnel_scratch.draft_logits_buf`.
        //    - Quantized with `BUF1_FLAG_HAS_FUNNEL_NORMS`: 4-step `ExactFunnel` (Pass-1/2/3).
        //    - Otherwise (Passthrough / no funnel norms): full linear `lm_head` -> `FP32` logits.
        self.mat_scratch.clear_stage_a_cache();
        let has_funnel = self.use_exact_funnel();
        if is_mode_a_draft {
            record_linear_bf16(
                &self.ctx,
                rec,
                &mut self.mat_scratch,
                &self.resolved.lm_head,
                BufferBinding::whole(&self.hidden_b_buf),
                None,
                BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                n,
                true,
                NextGenDtype::Fp32,
            )?;
        } else if self.use_bitnest1r_flashprove_lm_head() {
            record_lm_head_bitnest1r_flashprove_with_perm_bf16(
                &self.ctx,
                rec,
                &mut self.mat_scratch,
                &self.funnel_scratch,
                &self.resolved.lm_head,
                BufferBinding::whole(self.arena.lm_head_residual_norm_ceil_buf.as_ref().unwrap()),
                BufferBinding::whole(self.arena.lm_head_max_anchor_exp_buf.as_ref().unwrap()),
                self.arena
                    .lm_head_fiber_perm_buf
                    .as_deref()
                    .map(BufferBinding::whole),
                BufferBinding::whole(&self.hidden_b_buf),
                n,
            )?;
        } else if has_funnel {
            // Self-resetting ExactFunnel (`D-03`): handles all N >= 1 (Direct + batched Verify),
            // 0 copy_buffer counter clears, vkCmdDispatchIndirect for Pass-3.
            record_lm_head_exact_funnel_bf16(
                &self.ctx,
                rec,
                &mut self.mat_scratch,
                &self.funnel_scratch,
                &self.resolved.lm_head,
                BufferBinding::whole(&self.hidden_b_buf),
                seq_pos_binding,
                n,
            )?;
        } else {
            record_linear_bf16(
                &self.ctx,
                rec,
                &mut self.mat_scratch,
                &self.resolved.lm_head,
                BufferBinding::whole(&self.hidden_b_buf),
                None,
                BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                n,
                false,
                NextGenDtype::Fp32,
            )?;
        }
        Ok(())
    }

    /// Return `true` when the loaded transformer trunk uses `BitNest-1R` weights (`BUF1_FLAG_BITNEST_1R`).
    #[inline]
    fn has_bitnest1r_trunk(&self) -> bool {
        self.resolved
            .layers
            .first()
            .and_then(|layer| layer.o_proj.buf1_header.as_ref())
            .is_some_and(|h| h.is_bitnest_1r())
    }

    /// Return `true` when the loaded transformer trunk uses strict `3`-pass `SubtractiveSevenOctave`
    /// weights (`FormatId::Bf16SubtractiveSevenOctave = 10`).
    #[inline]
    fn has_subtractive_seven_octave_trunk(&self) -> bool {
        self.resolved
            .layers
            .first()
            .and_then(|layer| layer.o_proj.buf1_header.as_ref())
            .is_some_and(|h| h.is_subtractive_seven_octave())
    }

    /// Enable `BitNest-1R` `FlashProve` Ball-and-Box `lm_head` pruning whenever `lm_head` uses
    /// `BUF1_FLAG_BITNEST_1R` and both `(row_residual_norm_ceil_u16, row_max_anchor_exp_u8)` sidecars
    /// are resident in VRAM.
    #[inline]
    fn use_bitnest1r_flashprove_lm_head(&self) -> bool {
        self.resolved
            .lm_head
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_bitnest_1r())
            && self.arena.lm_head_residual_norm_ceil_buf.is_some()
            && self.arena.lm_head_max_anchor_exp_buf.is_some()
    }

    /// Enable 4-step `ExactFunnel` (or `BitNest-1R` `FlashProve` pruning) whenever `lm_head` carries
    /// funnel/FlashProve norms so Phase 2 Verify skips redundant vocab-wide `argmax_f32_rows`.
    #[inline]
    fn use_exact_funnel(&self) -> bool {
        if self.use_bitnest1r_flashprove_lm_head() {
            return true;
        }
        self.resolved.lm_head.buf1_header.as_ref().is_some_and(|h| {
            (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_FUNNEL_NORMS) != 0
                && (self.config.vocab_size >= 8192
                    || (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_S8) != 0)
        })
    }

    /// Deterministic `(val, min_idx)` greedy argmax over a single `FP32` logit row (`u32` bits).
    fn argmax_f32_bits(logits_u32: &[u32]) -> u32 {
        let mut best_idx: u32 = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &bits) in logits_u32.iter().enumerate() {
            let v = f32::from_bits(bits);
            if v > best_val {
                best_val = v;
                best_idx = i as u32;
            }
        }
        best_idx
    }

    /// Run prompt prefill (`N = prompt_ids.len()`) starting at KV position `0` and return the
    /// first greedy generated token ID.
    pub fn prefill_prompt(&mut self, prompt_ids: &[u32]) -> Result<u32, String> {
        self.prefill_prompt_from_pos(prompt_ids, 0)
    }

    /// Run prompt prefill starting at `start_kv_pos`, automatically chunking across `max_batch_n`
    /// when `prompt_ids.len() > max_batch_n`, and return the first greedy generated token ID.
    pub fn prefill_prompt_from_pos(
        &mut self,
        prompt_ids: &[u32],
        start_kv_pos: u32,
    ) -> Result<u32, String> {
        if prompt_ids.is_empty() {
            return Err("prompt_ids cannot be empty".to_string());
        }
        let end_pos = start_kv_pos
            .checked_add(prompt_ids.len() as u32)
            .ok_or_else(|| "prompt KV position overflow".to_string())?;
        if end_pos > self.max_seq_len {
            return Err(format!(
                "prompt range [{}..{}) exceeds max_seq_len {}",
                start_kv_pos, end_pos, self.max_seq_len
            ));
        }
        let chunk_max = (self.max_batch_n as usize).max(1);
        let tok_buf_bytes = (prompt_ids.len().min(chunk_max) * 4).max(256);
        let tok_dev = self.ctx.allocator.alloc_device_buffer(tok_buf_bytes)?;

        let use_gpu_argmax =
            self.use_exact_funnel() || self.arena.lm_head_fiber_perm_buf.is_some();
        let mut offset = 0usize;
        while offset < prompt_ids.len() {
            let chunk_end = (offset + chunk_max).min(prompt_ids.len());
            let chunk = &prompt_ids[offset..chunk_end];
            let n = chunk.len() as u32;
            let pos = start_kv_pos + (offset as u32);
            let is_last_chunk = chunk_end == prompt_ids.len();

            self.ctx
                .upload_into_device(&tok_dev, 0, bytemuck::cast_slice(chunk))?;
            let ctx = Arc::clone(&self.ctx);
            let mut rec = ctx.begin_recording(true)?;
            self.record_forward_pass(
                &mut rec,
                BufferBinding::whole(&tok_dev),
                0,
                n,
                false,
                Some(pos),
            )?;
            if is_last_chunk && use_gpu_argmax && !self.use_exact_funnel() {
                self.record_argmax_f32_rows(
                    &mut rec,
                    BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
                    0,
                    n,
                    false,
                    None,
                )?;
            }
            let graph = rec.finish()?;
            self.ctx.submit_and_wait(&graph)?;

            if is_last_chunk {
                if use_gpu_argmax {
                    let token_bytes = self.ctx.download_from_device(
                        &self.funnel_scratch.argmax_tokens_buf,
                        ((n as u64) - 1) * 4,
                        4,
                    )?;
                    let token_ids: &[u32] = bytemuck::cast_slice(&token_bytes);
                    return Ok(token_ids[0]);
                }
                let vocab = self.config.vocab_size as usize;
                let last_row_off = ((n as usize) - 1) * vocab * 4;
                let raw = self.ctx.download_from_device(
                    &self.funnel_scratch.draft_logits_buf,
                    last_row_off as u64,
                    vocab * 4,
                )?;
                let logits_u32: &[u32] = bytemuck::cast_slice(&raw);
                return Ok(Self::argmax_f32_bits(logits_u32));
            }
            offset = chunk_end;
        }
        Err("unreachable: empty prefill chunk loop".to_string())
    }

    /// Run full free-running greedy autoregressive generation (`prefill` + `decode` up to
    /// `max_new_tokens` or `EOS`), returning `(generated_tokens, decode_tokens_per_sec)`.
    pub fn generate_greedy_eager(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
    ) -> Result<(Vec<u32>, f64), String> {
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let mut generated = Vec::with_capacity(max_new_tokens as usize);
        let first_tok = self.prefill_prompt(prompt_ids)?;
        generated.push(first_tok);
        if first_tok == self.config.eos_token_id || max_new_tokens == 1 {
            return Ok((generated, 0.0));
        }

        let mut kv_pos = prompt_ids.len() as u32;
        let mut cur_tok = first_tok;
        let tok_dev = self.ctx.allocator.alloc_device_buffer(256)?;
        let vocab = self.config.vocab_size as usize;

        let t0 = std::time::Instant::now();
        let mut decode_steps: u32 = 0;

        let use_gpu_argmax =
            self.use_exact_funnel() || self.arena.lm_head_fiber_perm_buf.is_some();
        while (generated.len() as u32) < max_new_tokens {
            self.ctx
                .upload_into_device(&tok_dev, 0, bytemuck::bytes_of(&cur_tok))?;
            let ctx = Arc::clone(&self.ctx);
            let mut rec = ctx.begin_recording(true)?;
            self.record_forward_pass(
                &mut rec,
                BufferBinding::whole(&tok_dev),
                0,
                1,
                false,
                Some(kv_pos),
            )?;
            if use_gpu_argmax && !self.use_exact_funnel() {
                self.record_argmax_f32_rows(
                    &mut rec,
                    BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
                    0,
                    1,
                    false,
                    None,
                )?;
            }
            let graph = rec.finish()?;
            self.ctx.submit_and_wait(&graph)?;

            let next_tok = if use_gpu_argmax {
                let token_bytes = self.ctx.download_from_device(
                    &self.funnel_scratch.argmax_tokens_buf,
                    0,
                    4,
                )?;
                let token_ids: &[u32] = bytemuck::cast_slice(&token_bytes);
                token_ids[0]
            } else {
                let raw = self.ctx.download_from_device(
                    &self.funnel_scratch.draft_logits_buf,
                    0,
                    vocab * 4,
                )?;
                let logits_u32: &[u32] = bytemuck::cast_slice(&raw);
                Self::argmax_f32_bits(logits_u32)
            };
            generated.push(next_tok);
            decode_steps += 1;
            kv_pos += 1;
            cur_tok = next_tok;
            if next_tok == self.config.eos_token_id {
                break;
            }
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let tok_s = if elapsed_s > 0.0 {
            (decode_steps as f64) / elapsed_s
        } else {
            0.0
        };
        Ok((generated, tok_s))
    }

    /// Streaming eager greedy generation with multi-EOS support, prefix KV reuse, and lock-free
    /// `cancel_flag`. Calls `on_token(tok)` for every emitted token (including matching EOS so
    /// `streamed == generated_tokens`); returning `false` stops immediately with `FinishReason::Abort`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_eager_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        start_kv_pos: u32,
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        cancel_flag: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, f64, f64, FinishReason), String>
    where
        F: FnMut(u32) -> bool,
    {
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Length));
        }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Abort));
        }
        let t_pre = std::time::Instant::now();
        let first_tok = self.prefill_prompt_from_pos(prompt_ids, start_kv_pos)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), prefill_ms, 0.0, FinishReason::Abort));
        }

        let mut generated = Vec::with_capacity(max_new_tokens as usize);
        generated.push(first_tok);
        let keep = on_token(first_tok);
        if eos_token_ids.contains(&first_tok) {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Stop));
        }
        if !keep || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Abort));
        }
        if max_new_tokens == 1 {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Length));
        }

        let mut kv_pos = start_kv_pos.saturating_add(prompt_ids.len() as u32);
        let mut cur_tok = first_tok;
        let tok_dev = self.ctx.allocator.alloc_device_buffer(256)?;
        let vocab = self.config.vocab_size as usize;
        let use_gpu_argmax =
            self.use_exact_funnel() || self.arena.lm_head_fiber_perm_buf.is_some();

        let t0 = std::time::Instant::now();
        let mut finish_reason = FinishReason::Length;
        while (generated.len() as u32) < max_new_tokens {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                finish_reason = FinishReason::Abort;
                break;
            }
            if kv_pos >= self.max_seq_len {
                finish_reason = FinishReason::Length;
                break;
            }
            self.ctx
                .upload_into_device(&tok_dev, 0, bytemuck::bytes_of(&cur_tok))?;
            let ctx = Arc::clone(&self.ctx);
            let mut rec = ctx.begin_recording(true)?;
            self.record_forward_pass(
                &mut rec,
                BufferBinding::whole(&tok_dev),
                0,
                1,
                false,
                Some(kv_pos),
            )?;
            if use_gpu_argmax && !self.use_exact_funnel() {
                self.record_argmax_f32_rows(
                    &mut rec,
                    BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
                    0,
                    1,
                    false,
                    None,
                )?;
            }
            let graph = rec.finish()?;
            self.ctx.submit_and_wait(&graph)?;

            let next_tok = if use_gpu_argmax {
                let token_bytes = self.ctx.download_from_device(
                    &self.funnel_scratch.argmax_tokens_buf,
                    0,
                    4,
                )?;
                let token_ids: &[u32] = bytemuck::cast_slice(&token_bytes);
                token_ids[0]
            } else {
                let raw = self.ctx.download_from_device(
                    &self.funnel_scratch.draft_logits_buf,
                    0,
                    vocab * 4,
                )?;
                let logits_u32: &[u32] = bytemuck::cast_slice(&raw);
                Self::argmax_f32_bits(logits_u32)
            };
            generated.push(next_tok);
            kv_pos += 1;
            cur_tok = next_tok;
            let keep_going = on_token(next_tok);
            if eos_token_ids.contains(&next_tok) {
                finish_reason = FinishReason::Stop;
                break;
            }
            if !keep_going || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                finish_reason = FinishReason::Abort;
                break;
            }
        }
        let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((generated, prefill_ms, decode_ms, finish_reason))
    }

    /// Record `argmax_f32_rows.comp` (`Layout D`) over `funnel_scratch.draft_logits_buf` (`[n, vocab]`),
    /// writing deterministic `(val, min_idx)` argmax IDs to `out_ids_buf[aux_word_offset + tok]`
    /// (with GPU `lm_head_fiber_perm_u32` remapping when present), optionally running the Spec 04 §4.2
    /// online `MatroidProphet` Twin-Tree Draft fork gate (`matroid_fork_base_node`), and optionally
    /// incrementing `draft_pos_buf[0] += 1` (`advance_draft_pos == true`).
    fn record_argmax_f32_rows(
        &self,
        rec: &mut NextGenCommandRecorder<'_>,
        out_ids_buf: BufferBinding,
        aux_word_offset: u32,
        n: u32,
        advance_draft_pos: bool,
        matroid_fork_base_node: Option<u32>,
    ) -> Result<(), String> {
        let max_workgroup_size = self
            .ctx
            .caps
            .max_compute_work_group_invocations
            .min(self.ctx.caps.max_compute_work_group_size[0])
            .max(64);
        // Respect Universal Vulkan 1.3+ `SPEC_LOCAL_SIZE_X` cap (`<= 256` desktop / `<= 128` Core-1.3).
        let argmax_workgroup_size = self
            .ctx
            .base_spec
            .local_size_x
            .min(256)
            .min(max_workgroup_size);
        let pipe = self.ctx.load_pipeline(
            "argmax_f32_rows",
            crate::next_gen_runtime::abi::NextGenLayoutKind::LayoutD,
            Some(argmax_workgroup_size),
        )?;
        let fiber_perm_binding = self
            .arena
            .lm_head_fiber_perm_buf
            .as_deref()
            .map(BufferBinding::whole);
        let fiber_perm_flag = if fiber_perm_binding.is_some() {
            crate::next_gen_runtime::abi::PC_FLAG_BITNEST_1R
        } else {
            0
        };
        // When `n` is small and vocabulary is large (e.g. `draft_n1` / `draft_n2` over `V = 151,936`),
        // use the Lean-proved 2-stage multi-WG chunked reduction (`wave112_argmax_chunked_two_stage_reduction_exact`)
        // emitting `(best_key, best_idx, second_key, second_idx)` per chunk so both `top1` and `top2`
        // (and the Spec 04 §4.2 `MatroidProphet` fork gate) stay 100% exact across all GPU CUs.
        const ARGMAX_FLAG_STAGE1_PARTIAL: u32 = 1 << 1;
        const ARGMAX_FLAG_STAGE2_FINAL: u32 = 1 << 2;
        if n <= 4 && self.config.vocab_size >= 8192 {
            let num_chunks = (self.ctx.estimated_compute_units() / n.max(1)).clamp(2, 64);
            let partial_bytes = (n as usize)
                .saturating_mul(num_chunks as usize)
                .saturating_mul(16);
            if self.mat_scratch.splitk_partials_buf.byte_len >= partial_bytes {
                let chunk_stride = self.config.vocab_size.div_ceil(num_chunks);
                let mut pc_stage1 = crate::next_gen_runtime::abi::MatrixPushConstants::default();
                pc_stage1.m = self.config.vocab_size;
                pc_stage1.n = n;
                pc_stage1.k = chunk_stride;
                pc_stage1.out_row_stride_u32 = self.config.vocab_size;
                pc_stage1.num_experts_or_survivors = num_chunks;
                pc_stage1.flags = ARGMAX_FLAG_STAGE1_PARTIAL;
                let stage1_bindings = [
                    BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                    self.ctx.dummy_binding(),
                    self.ctx.dummy_binding(),
                    self.ctx.dummy_binding(),
                    BufferBinding::whole(&self.mat_scratch.splitk_partials_buf),
                ];
                rec.dispatch(&pipe, &stage1_bindings, &pc_stage1, n, num_chunks, 1)?;
                rec.compute_barrier();

                let mut pc_stage2 = crate::next_gen_runtime::abi::MatrixPushConstants::default();
                pc_stage2.m = self.config.vocab_size;
                pc_stage2.n = n;
                pc_stage2.num_experts_or_survivors = num_chunks;
                pc_stage2.aux_word_offset = aux_word_offset;
                pc_stage2.flags =
                    ARGMAX_FLAG_STAGE2_FINAL | u32::from(advance_draft_pos) | fiber_perm_flag;
                if let Some(fork_base_node) = matroid_fork_base_node {
                    pc_stage2.flags |= crate::next_gen_runtime::abi::PC_FLAG_IS_MODE_A_DRAFT;
                    pc_stage2.reserved_pad = self.spec_bufs.tree_state_word_off;
                    pc_stage2.token_offset = fork_base_node;
                }
                let stage2_bindings = [
                    BufferBinding::whole(&self.mat_scratch.splitk_partials_buf),
                    self.ctx.dummy_binding(),
                    fiber_perm_binding.unwrap_or_else(|| self.ctx.dummy_binding()),
                    BufferBinding::whole(&self.draft_pos_buf),
                    out_ids_buf,
                ];
                rec.dispatch(&pipe, &stage2_bindings, &pc_stage2, n, 1, 1)?;
                rec.compute_barrier();
                return Ok(());
            }
        }
        let mut pc = crate::next_gen_runtime::abi::MatrixPushConstants::default();
        pc.m = self.config.vocab_size;
        pc.n = n;
        pc.out_row_stride_u32 = self.config.vocab_size;
        pc.aux_word_offset = aux_word_offset;
        pc.flags = u32::from(advance_draft_pos) | fiber_perm_flag;
        if let Some(fork_base_node) = matroid_fork_base_node {
            pc.flags |= crate::next_gen_runtime::abi::PC_FLAG_IS_MODE_A_DRAFT;
            pc.reserved_pad = self.spec_bufs.tree_state_word_off;
            pc.token_offset = fork_base_node;
        }
        let bindings = [
            BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
            self.ctx.dummy_binding(),
            fiber_perm_binding.unwrap_or_else(|| self.ctx.dummy_binding()),
            BufferBinding::whole(&self.draft_pos_buf),
            out_ids_buf,
        ];
        rec.dispatch(&pipe, &bindings, &pc, n, 1, 1)?;
        rec.compute_barrier();
        Ok(())
    }

    /// Ensure the startup-cached decode graph bank is built ONCE with a dedicated non-wrapping
    /// descriptor ring sized to total recorded dispatches (`D-10`: `0` per-prompt rebuilds,
    /// skips `k2/k4/k6` when `!supports_mode_a_speculative`).
    pub fn ensure_cached_decode_graphs(&mut self) -> Result<(), String> {
        if self.cached_graphs.is_some() {
            return Ok(());
        }
        let n_layers = self.config.num_hidden_layers.max(1);
        let has_moe_layers = self.resolved.layers.iter().any(|l| {
            matches!(
                l.ffn,
                LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
            )
        });
        // Conservative upper bound: 40 dispatches/layer dense (72/layer for 3D MoE) + 32 head/embed/spec dispatches.
        let dispatches_per_layer = if has_moe_layers { 72 } else { 40 };
        let dispatches_per_pass = n_layers.saturating_mul(dispatches_per_layer).saturating_add(32);
        let built = if self.resolved.supports_mode_a_speculative {
            // 4 graphs = 1 + 4 + 8 + 16 = 29 forward passes (covers K in {0, 3, 7, 15} across 36-layer models!).
            let ring = self
                .ctx
                .create_descriptor_ring(dispatches_per_pass.saturating_mul(29).saturating_add(512))?;
            let max_dynamic_draft_k = if has_moe_layers && self.config.num_experts >= 32 {
                7
            } else {
                15
            };
            let cmd_direct_n1 = self.record_burst_graph_with_ring(0, Some(Arc::clone(&ring)))?;
            let cmd_burst_k3 = self.record_burst_graph_with_ring(3, Some(Arc::clone(&ring)))?;
            let cmd_burst_k7 = self.record_burst_graph_with_ring(7, Some(Arc::clone(&ring)))?;
            let cmd_burst_k15 = self.record_burst_graph_with_ring(15, Some(Arc::clone(&ring)))?;
            CachedDecodeGraphs::FullBank {
                _desc_ring: ring,
                bank: SpeculativeBurstBank {
                    has_twin_tree_trunk: false,
                    max_dynamic_draft_k,
                    cmd_direct_n1,
                    cmd_burst_k3,
                    cmd_burst_k7,
                    cmd_burst_k15,
                },
            }
        } else {
            let ring = self
                .ctx
                .create_descriptor_ring(dispatches_per_pass.saturating_mul(2).saturating_add(128))?;
            let cmd_direct_n1 = self.record_burst_graph_with_ring(0, Some(Arc::clone(&ring)))?;
            CachedDecodeGraphs::DirectOnly {
                _desc_ring: ring,
                cmd_direct_n1,
            }
        };
        if std::env::var("LSI4_NEXTGEN_PROFILE").is_ok_and(|v| v == "1") {
            let _ = self.profile_cold_l3_stages();
        }
        self.cached_graphs = Some(built);
        Ok(())
    }

    /// Cold-L3 per-stage GPU profiler (`LSI4_NEXTGEN_PROFILE=1`): times each op category across
    /// all layers in a single graph so weights stream from GDDR6 identically to real decode.
    fn profile_cold_l3_stages(&mut self) -> Result<(), String> {
        let ctx = Arc::clone(&self.ctx);
        let h_dim = self.config.hidden_size;
        let n_q = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let eps = self.config.rms_norm_eps_bits;
        let theta = self.config.rope_theta_bits;
        let max_seq = self.max_seq_len;
        let kv_layer_bytes = (n_kv as u64) * (max_seq as u64) * (hd as u64) * 2;
        let rms_flags: u32 = if matches!(
            self.config.model_type.as_str(),
            "llama" | "qwen3" | "olmoe" | "qwen3_moe" | "mistral"
        ) {
            2
        } else {
            0
        };
        let mut modes: Vec<(&str, u32, bool)> = vec![("direct_n1", 1, false)];
        if self.resolved.supports_mode_a_speculative {
            modes.push(("draft_n1", 1, true));
            modes.push(("verify_n4", 4, false));
            modes.push(("verify_n8", 8, false));
            modes.push(("verify_n16", 16, false));
        }
        let n_layers = self.resolved.layers.len() as u32;
        let ring = ctx.create_descriptor_ring(n_layers.saturating_mul(64).saturating_add(512))?;
        let spec_b = BufferBinding::whole(&self.spec_bufs.device_buf);
        let init_st = SpecControlState::new_after_prefill(32, 0, 0);
        self.spec_bufs.initialize(&ctx, &init_st)?;
        // Fill activation buffers with realistic non-zero 10-octave BF16 values (matches real decode `has_b1` rate!)
        let fill_bf16 = |buf: &VulkanDeviceBuffer, seed: u32| -> Result<(), String> {
            let n_u16 = (buf.byte_len / 2).min(65536);
            let mut v = vec![0u16; n_u16];
            for (i, slot) in v.iter_mut().enumerate() {
                let h = (i as u32).wrapping_add(seed).wrapping_mul(2654435761);
                let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                let exp = if (h & 63) == 0 { 118u16 } else { 127u16 - ((h >> 8) % 6) as u16 };
                *slot = sign | (exp << 7) | ((h & 0x7F) as u16);
            }
            ctx.upload_into_device(buf, 0, bytemuck::cast_slice(&v))
        };
        fill_bf16(&self.hidden_a_buf, 11)?;
        fill_bf16(&self.hidden_b_buf, 17)?;
        fill_bf16(&self.q_buf, 23)?;
        fill_bf16(&self.k_buf, 29)?;
        fill_bf16(&self.v_buf, 31)?;
        fill_bf16(&self.mlp_gate_buf, 37)?;
        fill_bf16(&self.mlp_up_buf, 41)?;

        let profile_verify_stages =
            std::env::var("LSI4_NEXTGEN_PROFILE_STAGES").is_ok_and(|value| value == "1");
        for (mname, n, is_draft) in modes {
            fill_bf16(&self.hidden_a_buf, 11)?;
            fill_bf16(&self.hidden_b_buf, 17)?;
            fill_bf16(&self.q_buf, 23)?;
            fill_bf16(&self.k_buf, 29)?;
            fill_bf16(&self.v_buf, 31)?;
            fill_bf16(&self.mlp_gate_buf, 37)?;
            fill_bf16(&self.mlp_up_buf, 41)?;
            let mut time_cat = |label: &str, f: &mut dyn FnMut(&mut NextGenCommandRecorder<'_>, &mut MatrixDispatchScratch) -> Result<(), String>| -> Result<f64, String> {
                let mut rec = ctx.begin_recording_with_ring(false, Some(Arc::clone(&ring)))?;
                f(&mut rec, &mut self.mat_scratch)?;
                let g = rec.finish()?;
                ctx.submit_and_wait(&g)?;
                let iters = 6;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    ctx.submit_and_wait(&g)?;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
                eprintln!("[PROFILE {mname:9}] {label:16}: {ms:7.3} ms");
                Ok(ms)
            };
            let mut sum_ms = 0.0;
            sum_ms += time_cat("qkv_all", &mut |rec, scr| {
                for l in &self.resolved.layers {
                    scr.clear_stage_a_cache();
                    match &l.qkv {
                        LayerQkvWeights::StackedQkv { qkv_proj } => {
                            record_linear_bf16(
                                &ctx,
                                rec,
                                scr,
                                qkv_proj,
                                BufferBinding::whole(&self.hidden_b_buf),
                                None,
                                BufferBinding::whole(&self.qkv_packed_buf),
                                n,
                                is_draft,
                                NextGenDtype::Bf16,
                            )?;
                        }
                        LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                            record_linear_bf16_siblings(
                                &ctx,
                                rec,
                                scr,
                                &[
                                    (
                                        qk_proj.as_ref(),
                                        None,
                                        BufferBinding::whole(&self.qkv_packed_buf),
                                    ),
                                    (v_proj.as_ref(), None, BufferBinding::whole(&self.v_buf)),
                                ],
                                BufferBinding::whole(&self.hidden_b_buf),
                                n,
                                is_draft,
                                NextGenDtype::Bf16,
                            )?;
                        }
                        LayerQkvWeights::Separate {
                            q_proj,
                            k_proj,
                            v_proj,
                        } => {
                            record_linear_bf16_siblings(
                                &ctx,
                                rec,
                                scr,
                                &[
                                    (q_proj.as_ref(), None, BufferBinding::whole(&self.q_buf)),
                                    (k_proj.as_ref(), None, BufferBinding::whole(&self.k_buf)),
                                    (v_proj.as_ref(), None, BufferBinding::whole(&self.v_buf)),
                                ],
                                BufferBinding::whole(&self.hidden_b_buf),
                                n,
                                is_draft,
                                NextGenDtype::Bf16,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
            sum_ms += time_cat("o_proj_all", &mut |rec, scr| {
                for l in &self.resolved.layers {
                    scr.clear_stage_a_cache();
                    record_linear_bf16(
                        &ctx, rec, scr, &l.o_proj,
                        BufferBinding::whole(&self.hidden_b_buf), None,
                        BufferBinding::whole(&self.q_buf), n, is_draft, NextGenDtype::Bf16,
                    )?;
                }
                Ok(())
            })?;
            let has_moe = self.resolved.layers.iter().any(|l| {
                matches!(
                    l.ffn,
                    LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
                )
            });
            let top_k = self.config.num_experts_per_tok.max(1);
            let n_assign = n * top_k;
            let num_exp = self.config.num_experts.max(1);
            if has_moe {
                sum_ms += time_cat("moe_router_all", &mut |rec, scr| {
                    for l in &self.resolved.layers {
                        let router = match &l.ffn {
                            LayerFfnWeights::Moe3dSeparate { router, .. }
                            | LayerFfnWeights::Moe3dFused { router, .. } => router,
                            LayerFfnWeights::Dense { .. } => continue,
                        };
                        scr.clear_stage_a_cache();
                        record_linear_bf16(
                            &ctx,
                            rec,
                            scr,
                            router,
                            BufferBinding::whole(&self.hidden_b_buf),
                            None,
                            BufferBinding::whole(&self.moe_router_logits_buf),
                            n,
                            is_draft,
                            NextGenDtype::Fp32,
                        )?;
                        record_moe_topk_router_f32(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.moe_router_logits_buf),
                            BufferBinding::whole(&self.moe_topk_ids_buf),
                            BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                            n,
                            num_exp,
                            top_k,
                            self.config.norm_topk_prob,
                        )?;
                        record_moe_pack_routes_bf16(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.moe_topk_ids_buf),
                            BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                            BufferBinding::whole(&self.moe_packed_routes_buf),
                            n,
                            top_k,
                        )?;
                    }
                    Ok(())
                })?;
            }
            sum_ms += time_cat("gate_up_all", &mut |rec, scr| {
                let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                for l in &self.resolved.layers {
                    scr.clear_stage_a_cache();
                    match &l.ffn {
                        LayerFfnWeights::Dense {
                            gate_up_stacked,
                            gate_proj,
                            up_proj,
                            ..
                        } => {
                            if let Some(gu) = gate_up_stacked {
                                record_linear_bf16(
                                    &ctx,
                                    rec,
                                    scr,
                                    gu,
                                    BufferBinding::whole(&self.hidden_b_buf),
                                    None,
                                    BufferBinding::whole(&self.mlp_gate_up_buf),
                                    n,
                                    is_draft,
                                    NextGenDtype::Bf16,
                                )?;
                            } else if let (Some(gate), Some(up)) = (gate_proj, up_proj) {
                                record_linear_bf16_siblings(
                                    &ctx,
                                    rec,
                                    scr,
                                    &[
                                        (gate.as_ref(), None, BufferBinding::whole(&self.mlp_gate_buf)),
                                        (up.as_ref(), None, BufferBinding::whole(&self.mlp_up_buf)),
                                    ],
                                    BufferBinding::whole(&self.hidden_b_buf),
                                    n,
                                    is_draft,
                                    NextGenDtype::Bf16,
                                )?;
                            }
                        }
                        LayerFfnWeights::Moe3dSeparate {
                            gate_slab,
                            up_slab,
                            ..
                        } => {
                            record_moe_3d_bf16_pair_mode(
                                &ctx,
                                rec,
                                scr,
                                gate_slab,
                                up_slab,
                                BufferBinding::whole(&self.hidden_b_buf),
                                packed_routes,
                                0,
                                BufferBinding::whole(&self.mlp_gate_buf),
                                BufferBinding::whole(&self.mlp_up_buf),
                                n,
                                n_assign,
                                is_draft,
                                NextGenDtype::Bf16,
                            )?;
                        }
                        LayerFfnWeights::Moe3dFused { gate_up_slab, .. } => {
                            record_moe_3d_bf16_mode(
                                &ctx,
                                rec,
                                scr,
                                gate_up_slab,
                                BufferBinding::whole(&self.hidden_b_buf),
                                packed_routes,
                                0,
                                BufferBinding::whole(&self.mlp_gate_buf),
                                n,
                                n_assign,
                                is_draft,
                                NextGenDtype::Bf16,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
            sum_ms += time_cat("down_proj_all", &mut |rec, scr| {
                let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                for l in &self.resolved.layers {
                    scr.clear_stage_a_cache();
                    match &l.ffn {
                        LayerFfnWeights::Dense { down_proj, .. } => {
                            record_linear_bf16(
                                &ctx, rec, scr, down_proj,
                                BufferBinding::whole(&self.mlp_gate_buf), None,
                                BufferBinding::whole(&self.q_buf), n, is_draft, NextGenDtype::Bf16,
                            )?;
                        }
                        LayerFfnWeights::Moe3dSeparate { down_slab, .. }
                        | LayerFfnWeights::Moe3dFused { down_slab, .. } => {
                            record_moe_3d_bf16_mode(
                                &ctx,
                                rec,
                                scr,
                                down_slab,
                                BufferBinding::whole(&self.mlp_gate_buf),
                                packed_routes,
                                2 * n_assign,
                                BufferBinding::whole(&self.moe_expert_out_buf),
                                n_assign,
                                n_assign,
                                is_draft,
                                NextGenDtype::Bf16,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
            if has_moe {
                sum_ms += time_cat("moe_combine_all", &mut |rec, _| {
                    let rw_off_bytes = (4 * n_assign * 4) as u64;
                    let rw_len_bytes = (n_assign.div_ceil(2) * 4).max(16) as u64;
                    let rw_binding = BufferBinding::slice(
                        &self.moe_packed_routes_buf,
                        rw_off_bytes,
                        rw_len_bytes,
                    );
                    for l in &self.resolved.layers {
                        if matches!(
                            l.ffn,
                            LayerFfnWeights::Moe3dSeparate { .. }
                                | LayerFfnWeights::Moe3dFused { .. }
                        ) {
                            record_moe_combine_sticky_i64(
                                &ctx,
                                rec,
                                BufferBinding::whole(&self.moe_expert_out_buf),
                                None,
                                rw_binding,
                                BufferBinding::whole(&self.q_buf),
                                n,
                                h_dim,
                                top_k,
                            )?;
                        }
                    }
                    Ok(())
                })?;
            }
            if profile_verify_stages && !is_draft && (n > 1 || has_moe) {
                let mut time_verify_stage =
                    |stage_label: &str, stage_filter: VerifyStageFilter| -> Result<f64, String> {
                        time_cat(stage_label, &mut |rec, scr| {
                            let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                            scr.verify_stage_filter = stage_filter;
                            for layer in &self.resolved.layers {
                                scr.clear_stage_a_cache();
                                match &layer.qkv {
                                    LayerQkvWeights::StackedQkv { qkv_proj } => {
                                        record_linear_bf16(
                                            &ctx,
                                            rec,
                                            scr,
                                            qkv_proj,
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            None,
                                            BufferBinding::whole(&self.qkv_packed_buf),
                                            n,
                                            false,
                                            NextGenDtype::Bf16,
                                        )?;
                                    }
                                    LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                                        record_linear_bf16_siblings(
                                            &ctx,
                                            rec,
                                            scr,
                                            &[
                                                (
                                                    qk_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.qkv_packed_buf),
                                                ),
                                                (
                                                    v_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.v_buf),
                                                ),
                                            ],
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            n,
                                            false,
                                            NextGenDtype::Bf16,
                                        )?;
                                    }
                                    LayerQkvWeights::Separate {
                                        q_proj,
                                        k_proj,
                                        v_proj,
                                    } => {
                                        record_linear_bf16_siblings(
                                            &ctx,
                                            rec,
                                            scr,
                                            &[
                                                (
                                                    q_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.q_buf),
                                                ),
                                                (
                                                    k_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.k_buf),
                                                ),
                                                (
                                                    v_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.v_buf),
                                                ),
                                            ],
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            n,
                                            false,
                                            NextGenDtype::Bf16,
                                        )?;
                                    }
                                }
                                scr.clear_stage_a_cache();
                                record_linear_bf16(
                                    &ctx,
                                    rec,
                                    scr,
                                    &layer.o_proj,
                                    BufferBinding::whole(&self.hidden_b_buf),
                                    None,
                                    BufferBinding::whole(&self.q_buf),
                                    n,
                                    false,
                                    NextGenDtype::Bf16,
                                )?;
                                match &layer.ffn {
                                    LayerFfnWeights::Dense {
                                        gate_up_stacked,
                                        gate_proj,
                                        up_proj,
                                        down_proj,
                                    } => {
                                        scr.clear_stage_a_cache();
                                        if let Some(gate_up_weight) = gate_up_stacked {
                                            record_linear_bf16(
                                                &ctx,
                                                rec,
                                                scr,
                                                gate_up_weight,
                                                BufferBinding::whole(&self.hidden_b_buf),
                                                None,
                                                BufferBinding::whole(&self.mlp_gate_up_buf),
                                                n,
                                                false,
                                                NextGenDtype::Bf16,
                                            )?;
                                        } else if let (Some(gate), Some(up)) = (gate_proj, up_proj)
                                        {
                                            record_linear_bf16_siblings(
                                                &ctx,
                                                rec,
                                                scr,
                                                &[
                                                    (
                                                        gate.as_ref(),
                                                        None,
                                                        BufferBinding::whole(&self.mlp_gate_buf),
                                                    ),
                                                    (
                                                        up.as_ref(),
                                                        None,
                                                        BufferBinding::whole(&self.mlp_up_buf),
                                                    ),
                                                ],
                                                BufferBinding::whole(&self.hidden_b_buf),
                                                n,
                                                false,
                                                NextGenDtype::Bf16,
                                            )?;
                                        }
                                        scr.clear_stage_a_cache();
                                        record_linear_bf16(
                                            &ctx,
                                            rec,
                                            scr,
                                            down_proj,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            None,
                                            BufferBinding::whole(&self.q_buf),
                                            n,
                                            false,
                                            NextGenDtype::Bf16,
                                        )?;
                                    }
                                    LayerFfnWeights::Moe3dSeparate {
                                        gate_slab,
                                        up_slab,
                                        down_slab,
                                        ..
                                    } => {
                                        scr.clear_stage_a_cache();
                                        record_moe_3d_bf16_pair_mode(
                                            &ctx,
                                            rec,
                                            scr,
                                            gate_slab,
                                            up_slab,
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            packed_routes,
                                            0,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            BufferBinding::whole(&self.mlp_up_buf),
                                            n,
                                            n_assign,
                                            false,
                                            NextGenDtype::Bf16,
                                        )?;
                                        scr.clear_stage_a_cache();
                                        record_moe_3d_bf16_mode(
                                            &ctx,
                                            rec,
                                            scr,
                                            down_slab,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            packed_routes,
                                            2 * n_assign,
                                            BufferBinding::whole(&self.moe_expert_out_buf),
                                            n_assign,
                                            n_assign,
                                            false,
                                            NextGenDtype::Bf16,
                                        )?;
                                    }
                                    LayerFfnWeights::Moe3dFused {
                                        gate_up_slab,
                                        down_slab,
                                        ..
                                    } => {
                                        scr.clear_stage_a_cache();
                                        record_moe_3d_bf16_mode(
                                            &ctx,
                                            rec,
                                            scr,
                                            gate_up_slab,
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            packed_routes,
                                            0,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            n,
                                            n_assign,
                                            false,
                                            NextGenDtype::Bf16,
                                        )?;
                                        scr.clear_stage_a_cache();
                                        record_moe_3d_bf16_mode(
                                            &ctx,
                                            rec,
                                            scr,
                                            down_slab,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            packed_routes,
                                            2 * n_assign,
                                            BufferBinding::whole(&self.moe_expert_out_buf),
                                            n_assign,
                                            n_assign,
                                            false,
                                            NextGenDtype::Bf16,
                                        )?;
                                    }
                                }
                            }
                            scr.verify_stage_filter = VerifyStageFilter::All;
                            Ok(())
                        })
                    };
                let stage_a_ms =
                    time_verify_stage("verify_stage_a", VerifyStageFilter::StageAOnly)?;
                let pass1a_primary_ms =
                    time_verify_stage("verify_pass1a", VerifyStageFilter::Pass1APrimaryOnly)?;
                let pass1b_deep_ms =
                    time_verify_stage("verify_pass1b", VerifyStageFilter::Pass1BDeepOnly)?;
                let pass1_gemm_ms =
                    time_verify_stage("verify_pass1", VerifyStageFilter::Pass1GemmOnly)?;
                let pass2_epilogue_ms =
                    time_verify_stage("verify_pass2", VerifyStageFilter::Pass2EpilogueOnly)?;
                eprintln!(
                    "[PROFILE {mname:9}] verify_stages   : stage_a_ms={stage_a_ms:.3} pass1a_ms={pass1a_primary_ms:.3} pass1b_ms={pass1b_deep_ms:.3} pass1_gemm_ms={pass1_gemm_ms:.3} pass2_epilogue_ms={pass2_epilogue_ms:.3} (stage_sum={:.3} ms)",
                    stage_a_ms + pass1_gemm_ms + pass2_epilogue_ms
                );
            }
            // Run `lm_head` immediately after `down_proj_all` while GPU clocks are boosted
            // (avoids measuring `lm_head` right after the 1-CU `bb_add2rms`/`bb_swiglu` lull).
            let lm_head_has_flashprove = self
                .resolved
                .lm_head
                .buf1_header
                .as_ref()
                .is_some_and(|h| h.is_bitnest_1r())
                && self.arena.lm_head_residual_norm_ceil_buf.is_some()
                && self.arena.lm_head_max_anchor_exp_buf.is_some();
            let lm_head_has_legacy_funnel = self.resolved.lm_head.buf1_header.as_ref().is_some_and(|h| {
                (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_FUNNEL_NORMS) != 0
            });
            sum_ms += time_cat("lm_head", &mut |rec, scratch| {
                scratch.clear_stage_a_cache();
                if is_draft {
                    record_linear_bf16(&ctx, rec, scratch, &self.resolved.lm_head, BufferBinding::whole(&self.hidden_b_buf), None, BufferBinding::whole(&self.funnel_scratch.draft_logits_buf), n, true, NextGenDtype::Fp32)?;
                } else if lm_head_has_flashprove {
                    record_lm_head_bitnest1r_flashprove_with_perm_bf16(
                        &ctx,
                        rec,
                        scratch,
                        &self.funnel_scratch,
                        &self.resolved.lm_head,
                        BufferBinding::whole(self.arena.lm_head_residual_norm_ceil_buf.as_ref().unwrap()),
                        BufferBinding::whole(self.arena.lm_head_max_anchor_exp_buf.as_ref().unwrap()),
                        self.arena
                            .lm_head_fiber_perm_buf
                            .as_deref()
                            .map(BufferBinding::whole),
                        BufferBinding::whole(&self.hidden_b_buf),
                        n,
                    )?;
                } else if lm_head_has_legacy_funnel {
                    record_lm_head_exact_funnel_bf16(&ctx, rec, scratch, &self.funnel_scratch, &self.resolved.lm_head, BufferBinding::whole(&self.hidden_b_buf), spec_b, n)?;
                } else {
                    record_linear_bf16(&ctx, rec, scratch, &self.resolved.lm_head, BufferBinding::whole(&self.hidden_b_buf), None, BufferBinding::whole(&self.funnel_scratch.draft_logits_buf), n, false, NextGenDtype::Fp32)?;
                }
                Ok(())
            })?;
            if let (Some(tail_off), 2, 128) = (self.qk_norm_tail_word_off, rms_flags, hd) {
                let base_tail = if is_draft { 64u32 } else { tail_off };
                let pos_b = if is_draft {
                    BufferBinding::whole(&self.draft_pos_buf)
                } else {
                    spec_b
                };
                sum_ms += time_cat("bb_qknorm_rope", &mut |rec, _| {
                    for li in 0..self.resolved.layers.len() {
                        let kv_off = (li as u64) * kv_layer_bytes;
                        let kv_k = BufferBinding::slice(&self.kv_cache_k, kv_off, kv_layer_bytes);
                        let kv_v = BufferBinding::slice(&self.kv_cache_v, kv_off, kv_layer_bytes);
                        let qk_w_off = base_tail + (li as u32) * 132;
                        record_rope_split_qkv_qknorm_cache_bf16(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.q_buf),
                            BufferBinding::whole(&self.k_buf),
                            BufferBinding::whole(&self.v_buf),
                            pos_b,
                            BufferBinding::whole(&self.q_buf),
                            kv_k,
                            kv_v,
                            qk_w_off,
                            n,
                            n_q,
                            n_kv,
                            hd,
                            max_seq,
                            theta,
                            Some(32),
                        )?;
                    }
                    Ok(())
                })?;
            } else {
                sum_ms += time_cat("bb_qknorm_all", &mut |rec, _| {
                    for l in &self.resolved.layers {
                        if let (Some(qn), Some(kn)) = (&l.q_norm, &l.k_norm) {
                            let qn_dim = qn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                            let qn_rows = (n * n_q * hd) / qn_dim.max(1);
                            let kn_dim = kn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                            let kn_rows = (n * n_kv * hd) / kn_dim.max(1);
                            record_rmsnorm_bf16_pair(
                                &ctx, rec,
                                BufferBinding::whole(&self.q_buf), BufferBinding::whole(&qn.weight_buf1), BufferBinding::whole(&self.q_buf), qn_rows, qn_dim,
                                BufferBinding::whole(&self.k_buf), BufferBinding::whole(&kn.weight_buf1), BufferBinding::whole(&self.k_buf), kn_rows, kn_dim,
                                eps, rms_flags,
                            )?;
                        }
                    }
                    Ok(())
                })?;
                sum_ms += time_cat("bb_rope_all", &mut |rec, _| {
                    for (li, _) in self.resolved.layers.iter().enumerate() {
                        let kv_off = (li as u64) * kv_layer_bytes;
                        let kv_k = BufferBinding::slice(&self.kv_cache_k, kv_off, kv_layer_bytes);
                        let kv_v = BufferBinding::slice(&self.kv_cache_v, kv_off, kv_layer_bytes);
                        record_rope_split_qkv_cache_bf16(&ctx, rec, BufferBinding::whole(&self.q_buf), BufferBinding::whole(&self.k_buf), BufferBinding::whole(&self.v_buf), spec_b, BufferBinding::whole(&self.q_buf), kv_k, kv_v, n, n_q, n_kv, hd, max_seq, theta, Some(32))?;
                    }
                    Ok(())
                })?;
            }
            sum_ms += time_cat("bb_gqa_all", &mut |rec, _| {
                for (li, _) in self.resolved.layers.iter().enumerate() {
                    let kv_off = (li as u64) * kv_layer_bytes;
                    let kv_k = BufferBinding::slice(&self.kv_cache_k, kv_off, kv_layer_bytes);
                    let kv_v = BufferBinding::slice(&self.kv_cache_v, kv_off, kv_layer_bytes);
                    record_gqa_causal_attention_bf16(&ctx, rec, BufferBinding::whole(&self.q_buf), kv_k, kv_v, spec_b, BufferBinding::whole(&self.hidden_b_buf), n, n_q, n_kv, hd, max_seq, Some(32))?;
                }
                Ok(())
            })?;
            sum_ms += time_cat("bb_add2rms_44x", &mut |rec, _| {
                for l in &self.resolved.layers {
                    record_add2_rmsnorm_bf16(&ctx, rec, BufferBinding::whole(&self.hidden_a_buf), BufferBinding::whole(&self.q_buf), BufferBinding::whole(&l.post_attention_layernorm.weight_buf1), BufferBinding::whole(&self.hidden_b_buf), n, h_dim, eps, rms_flags)?;
                    record_add2_rmsnorm_bf16(&ctx, rec, BufferBinding::whole(&self.hidden_a_buf), BufferBinding::whole(&self.q_buf), BufferBinding::whole(&l.input_layernorm.weight_buf1), BufferBinding::whole(&self.hidden_b_buf), n, h_dim, eps, rms_flags)?;
                }
                Ok(())
            })?;
            sum_ms += time_cat("bb_swiglu_all", &mut |rec, _| {
                for _ in &self.resolved.layers {
                    record_swiglu_mul_bf16(&ctx, rec, BufferBinding::whole(&self.mlp_gate_buf), BufferBinding::whole(&self.mlp_up_buf), BufferBinding::whole(&self.mlp_gate_buf), n, self.config.intermediate_size)?;
                }
                Ok(())
            })?;
            eprintln!("[PROFILE {mname:9}] TOTAL_SUM       : {sum_ms:7.3} ms ({:.2} tok/s eq)", 1000.0 / sum_ms);
        }
        Ok(())
    }

    /// Compute cost-aware pure-integer `SpecThresholdConfig` from resolved layer + `lm_head`
    /// Draft (`buf1`) vs Full (`buf1 + buf2`) VRAM byte footprints (`0` floats, `0` model names).
    fn compute_spec_threshold_cfg(&self) -> SpecThresholdConfig {
        let mut buf1_bytes: u64 = 0;
        let mut full_bytes: u64 = 0;
        let mut add_weight_bytes = |weight: &LoadedNextGenWeight| {
            let buf1_len = weight.weight_buf1.byte_len as u64;
            let buf2_len = weight
                .weight_buf2
                .as_ref()
                .map_or(0u64, |buf| buf.byte_len as u64);
            buf1_bytes = buf1_bytes.saturating_add(buf1_len);
            full_bytes = full_bytes.saturating_add(buf1_len.saturating_add(buf2_len));
        };
        for layer in &self.resolved.layers {
            match &layer.qkv {
                LayerQkvWeights::StackedQkv { qkv_proj } => add_weight_bytes(qkv_proj),
                LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                    add_weight_bytes(qk_proj);
                    add_weight_bytes(v_proj);
                }
                LayerQkvWeights::Separate {
                    q_proj,
                    k_proj,
                    v_proj,
                } => {
                    add_weight_bytes(q_proj);
                    add_weight_bytes(k_proj);
                    add_weight_bytes(v_proj);
                }
            }
            add_weight_bytes(&layer.o_proj);
            match &layer.ffn {
                LayerFfnWeights::Dense {
                    gate_up_stacked,
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    if let Some(gate_up) = gate_up_stacked {
                        add_weight_bytes(gate_up);
                    } else {
                        if let Some(gate) = gate_proj {
                            add_weight_bytes(gate);
                        }
                        if let Some(up) = up_proj {
                            add_weight_bytes(up);
                        }
                    }
                    add_weight_bytes(down_proj);
                }
                LayerFfnWeights::Moe3dSeparate {
                    router,
                    gate_slab,
                    up_slab,
                    down_slab,
                    shared_gate_up_stacked,
                    shared_gate,
                    shared_up,
                    shared_down,
                } => {
                    add_weight_bytes(router);
                    add_weight_bytes(gate_slab);
                    add_weight_bytes(up_slab);
                    add_weight_bytes(down_slab);
                    if let Some(shared_gate_up) = shared_gate_up_stacked {
                        add_weight_bytes(shared_gate_up);
                    }
                    if let Some(shared_gate) = shared_gate {
                        add_weight_bytes(shared_gate);
                    }
                    if let Some(shared_up) = shared_up {
                        add_weight_bytes(shared_up);
                    }
                    if let Some(shared_down) = shared_down {
                        add_weight_bytes(shared_down);
                    }
                }
                LayerFfnWeights::Moe3dFused {
                    router,
                    gate_up_slab,
                    down_slab,
                } => {
                    add_weight_bytes(router);
                    add_weight_bytes(gate_up_slab);
                    add_weight_bytes(down_slab);
                }
            }
        }
        add_weight_bytes(&self.resolved.lm_head);
        let mut threshold_cfg = SpecThresholdConfig::from_model_bytes(
            buf1_bytes,
            full_bytes,
            self.config.num_hidden_layers,
        );
        let has_moe_layers = self.resolved.layers.iter().any(|l| {
            matches!(
                l.ffn,
                LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
            )
        });
        if self.has_bitnest1r_trunk() || self.has_subtractive_seven_octave_trunk() {
            if has_moe_layers {
                // On 3D MoE, Verify cost grows with N as more unique experts activate (`N=16`
                // activates ~1.3-1.4x more experts than `N=8` on `E >= 32` models). Keep `k7` (`N=8`)
                // preferred across `88-97%` acceptance, and on high-expert-count MoE (`E >= 32`)
                // reserve `k15` (`N=16`) for near-100% streaks (`q8 = 255`) so `k15` never drags
                // `k7` down (`#200`, `#228`).
                threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(184);
                threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(208);
                threshold_cfg.threshold_k15_q8 = if self.config.num_experts >= 32 {
                    255
                } else {
                    threshold_cfg.threshold_k15_q8.max(249)
                };
            } else {
                // For dense pure-linear bursts (`k7` = 7 main steps, `k15` = 15 main steps, NO Twin-Tree),
                // `k15` outperforms `k7` down to ~90% (`q8 = 232`) acceptance, preventing a single
                // early mismatch (`ema 248 -> 234`) from thrashing `k15` back to `k7` (`#1310`, `#1331`).
                threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(218);
                threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.min(232);
            }
        }
        threshold_cfg
    }

    fn record_burst_graph_with_ring(
        &mut self,
        draft_k: u32,
        ring: Option<Arc<VulkanDescriptorRing>>,
    ) -> Result<RecordedCommandGraph, String> {
        let ctx = Arc::clone(&self.ctx);
        let mut rec = ctx.begin_recording_with_ring(false, ring)?;
        let spec_binding = BufferBinding::whole(&self.spec_bufs.device_buf);

        if draft_k > 0 {
            // Initialize draft_pos_buf[0] = SpecControlState.kv_len on GPU (0 host syncs).
            rec.copy_buffer(
                self.spec_bufs.device_buf.raw_buffer(),
                self.draft_pos_buf.raw_buffer(),
                0,
                0,
                4,
            );
            rec.transfer_to_compute_barrier();
            // Phase 1: Pure-linear Draft steps (`k3 -> 3`, `k7 -> 7`, `k15 -> 15`, user-approved `#1331`)
            // reading `SpecControlState.draft_tokens[step]` (word 7 + step), writing draft argmax into
            // `draft_tokens[step + 1]` (word 8 + step) and advancing `draft_pos_buf[0]` (0 fork slots).
            for draft_step_idx in 0..draft_k {
                self.record_forward_pass(
                    &mut rec,
                    spec_binding,
                    7 + draft_step_idx,
                    1,
                    true,
                    None,
                )?;
                self.record_argmax_f32_rows(
                    &mut rec,
                    spec_binding,
                    8 + draft_step_idx,
                    1,
                    true,
                    None,
                )?;
            }
        }
        // Phase 2: Batched Verify at N = K + 1 reading `SpecControlState.draft_tokens[0..K]`.
        self.record_forward_pass(&mut rec, spec_binding, 7, draft_k + 1, false, None)?;
        let has_funnel = self.use_exact_funnel();
        // When `ExactFunnel` ran in Phase 2, `record_lm_head_exact_funnel_bf16` already wrote
        // canonical argmax into `funnel_scratch.argmax_tokens_buf[0..draft_k+1]` (0 redundant vocab scan).
        if !has_funnel {
            self.record_argmax_f32_rows(
                &mut rec,
                BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
                0,
                draft_k + 1,
                false,
                None,
            )?;
        }

        // Phase 3: GPU linear prefix-accept + zero-copy KV rollback + 96 B coherent shadow copy (`0` fork KV compaction).
        let threshold_cfg = self.compute_spec_threshold_cfg();
        if draft_k > 0 {
            self.spec_bufs
                .record_burst_trace_snapshot(&mut rec, &self.funnel_scratch.argmax_tokens_buf);
        }
        record_spec_verify_and_kv_rollback_with_cfg(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
            &self.spec_bufs,
            draft_k,
            self.config.eos_token_id,
            Some(threshold_cfg),
        )?;
        rec.finish()
    }

    /// Run startup-cached pre-recorded decode graphs (`0` per-prompt graph rebuilding,
    /// `0` per-token logit D2H, `0` intra-burst CPU-GPU syncs), returning `(generated_tokens, decode_tok_s)`.
    pub fn generate_greedy_graphed(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        enable_speculative: bool,
    ) -> Result<(Vec<u32>, f64), String> {
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0));
        }
        self.ensure_cached_decode_graphs()?;
        let first_tok = self.prefill_prompt(prompt_ids)?;
        if first_tok == self.config.eos_token_id || max_new_tokens == 1 {
            return Ok((vec![first_tok], 0.0));
        }
        let state =
            self.initial_spec_control_state(prompt_ids.len() as u32, first_tok, enable_speculative);
        self.spec_bufs.initialize(&self.ctx, &state)?;

        let t0 = std::time::Instant::now();
        let rest = match self.cached_graphs.as_ref().unwrap() {
            CachedDecodeGraphs::FullBank { bank, .. } => {
                bank.run_decode_loop(&self.ctx, &self.spec_bufs, max_new_tokens - 1)?
            }
            CachedDecodeGraphs::DirectOnly { cmd_direct_n1, .. } => {
                let mut st = self.spec_bufs.read_shadow()?;
                let target = max_new_tokens - 1;
                if st.eos_hit == 0 && st.generated_count < target {
                    // 2-deep async timeline ring: hides per-token host-GPU sync bubbles on Mode-B decode.
                    // `spec_verify_and_kv_rollback.comp` exits immediately when `eos_hit != 0 || gen_cnt >= max_gen`,
                    // and `submitted <= target` guarantees `kv_len` never exceeds `prompt_len + max_new_tokens`.
                    let mut submitted = 0u32;
                    let mut prev_tl: Option<u64> = None;
                    while submitted < target {
                        let tl = self.ctx.submit_async_after(cmd_direct_n1, prev_tl)?;
                        submitted += 1;
                        if let Some(p) = prev_tl {
                            self.ctx.wait_timeline(p)?;
                            st = self.spec_bufs.read_shadow()?;
                            if st.eos_hit != 0 || st.generated_count >= target {
                                self.ctx.wait_timeline(tl)?;
                                prev_tl = None;
                                break;
                            }
                        }
                        prev_tl = Some(tl);
                    }
                    if let Some(last_tl) = prev_tl {
                        self.ctx.wait_timeline(last_tl)?;
                    }
                    st = self.spec_bufs.read_shadow()?;
                }
                let emit_len = st.generated_count.min(target);
                self.spec_bufs.download_output_tokens(&self.ctx, emit_len)?
            }
        };
        let elapsed_s = t0.elapsed().as_secs_f64();
        let tok_s = if elapsed_s > 0.0 {
            (rest.len() as f64) / elapsed_s
        } else {
            0.0
        };
        let mut all = Vec::with_capacity(1 + rest.len());
        all.push(first_tok);
        all.extend_from_slice(&rest);
        Ok((all, tok_s))
    }

    /// Streaming startup-cached graphed/self-speculative decode with multi-EOS support, prefix KV
    /// reuse, and lock-free `cancel_flag`. Matches `generate_greedy_graphed` token-for-token.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_graphed_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        start_kv_pos: u32,
        max_new_tokens: u32,
        enable_speculative: bool,
        eos_token_ids: &[u32],
        cancel_flag: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, f64, f64, FinishReason), String>
    where
        F: FnMut(u32) -> bool,
    {
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Length));
        }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Abort));
        }
        self.ensure_cached_decode_graphs()?;
        let t_pre = std::time::Instant::now();
        let first_tok = self.prefill_prompt_from_pos(prompt_ids, start_kv_pos)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), prefill_ms, 0.0, FinishReason::Abort));
        }

        let mut generated = Vec::with_capacity(max_new_tokens as usize);
        generated.push(first_tok);
        let keep = on_token(first_tok);
        if eos_token_ids.contains(&first_tok) {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Stop));
        }
        if !keep || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Abort));
        }
        if max_new_tokens == 1 {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Length));
        }

        let end_prompt_pos = start_kv_pos.saturating_add(prompt_ids.len() as u32);
        let seq_room = self.max_seq_len.saturating_sub(end_prompt_pos);
        let target = (max_new_tokens - 1)
            .min(seq_room)
            .min(self.spec_bufs.max_output_tokens);
        if target == 0 {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Length));
        }
        let state_init =
            self.initial_spec_control_state(end_prompt_pos, first_tok, enable_speculative);
        self.spec_bufs.initialize(&self.ctx, &state_init)?;

        let pinned_draft_k = match std::env::var("LSI4_NEXTGEN_PIN_VERIFY_N")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
        {
            Some(4) => Some(3),
            Some(8) => Some(7),
            Some(16) => Some(15),
            _ => None,
        };
        let mut emitted_so_far = 0u32;
        let mut finish_reason = FinishReason::Length;
        let state_hdr_bytes = core::mem::size_of::<SpecControlState>() as u64;

        let mut drain_new = |ctx: &NextGenVulkanContext,
                             spec_bufs: &SpecControlBuffers,
                             avail_raw: u32,
                             emitted: &mut u32,
                             out: &mut Vec<u32>,
                             fr: &mut FinishReason|
         -> Result<bool, String> {
            let avail = avail_raw.min(target);
            if avail <= *emitted {
                return Ok(false);
            }
            let cnt = (avail - *emitted) as usize;
            let byte_off = state_hdr_bytes + (*emitted as u64) * 4;
            let raw = ctx.download_from_device(&spec_bufs.device_buf, byte_off, cnt * 4)?;
            let slice: &[u32] = bytemuck::cast_slice(&raw);
            for &tok in slice {
                out.push(tok);
                *emitted += 1;
                let keep_going = on_token(tok);
                if eos_token_ids.contains(&tok) {
                    *fr = FinishReason::Stop;
                    return Ok(true);
                }
                if !keep_going || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    *fr = FinishReason::Abort;
                    return Ok(true);
                }
            }
            Ok(false)
        };

        let t0 = std::time::Instant::now();
        let cached = self.cached_graphs.as_ref().unwrap();
        let mut state = self.spec_bufs.read_shadow()?;
        'decode: {
            match cached {
            CachedDecodeGraphs::FullBank { bank, .. } => {
                while state.eos_hit == 0 && state.generated_count < target && emitted_so_far < target
                {
                    if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        finish_reason = FinishReason::Abort;
                        break 'decode;
                    }
                    let remaining = target.saturating_sub(state.generated_count);
                    let eff_k = if state.active_draft_k == 0 && state.low_accept_cooldown == 0 {
                        0
                    } else if let Some(pk) = pinned_draft_k {
                        pk
                    } else {
                        state.active_draft_k.min(bank.max_dynamic_draft_k.min(15))
                    };
                    let launched_k = clamp_burst_draft_k_for_remaining(eff_k, remaining);
                    if launched_k == 0
                        && (state.low_accept_cooldown == 0
                            || (state.low_accept_cooldown > 1
                                && state.low_accept_cooldown != SPEC_COOLDOWN_PROBE_ACTIVE))
                    {
                        let batch_steps = if state.low_accept_cooldown == 0 {
                            remaining
                        } else {
                            state.low_accept_cooldown.min(remaining)
                        };
                        let mut submitted = 0u32;
                        let mut prev_tl: Option<u64> = None;
                        while submitted < batch_steps {
                            let tl = self
                                .ctx
                                .submit_async_after(&bank.cmd_direct_n1, prev_tl)?;
                            submitted += 1;
                            if let Some(p) = prev_tl {
                                self.ctx.wait_timeline(p)?;
                                state = self.spec_bufs.read_shadow()?;
                                let stopped = drain_new(
                                    &self.ctx,
                                    &self.spec_bufs,
                                    state.generated_count,
                                    &mut emitted_so_far,
                                    &mut generated,
                                    &mut finish_reason,
                                )?;
                                if stopped
                                    || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed))
                                    || state.eos_hit != 0
                                    || state.generated_count >= target
                                {
                                    self.ctx.wait_timeline(tl)?;
                                    if stopped {
                                        break 'decode;
                                    }
                                    if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                                        finish_reason = FinishReason::Abort;
                                        break 'decode;
                                    }
                                    prev_tl = None;
                                    break;
                                }
                            }
                            prev_tl = Some(tl);
                        }
                        if let Some(last_tl) = prev_tl {
                            self.ctx.wait_timeline(last_tl)?;
                        }
                        state = self.spec_bufs.read_shadow()?;
                        if drain_new(
                            &self.ctx,
                            &self.spec_bufs,
                            state.generated_count,
                            &mut emitted_so_far,
                            &mut generated,
                            &mut finish_reason,
                        )? {
                            break 'decode;
                        }
                    } else {
                        let graph = bank.graph_for_k(launched_k);
                        self.ctx.submit_and_wait(graph)?;
                        state = self.spec_bufs.read_shadow()?;
                        if drain_new(
                            &self.ctx,
                            &self.spec_bufs,
                            state.generated_count,
                            &mut emitted_so_far,
                            &mut generated,
                            &mut finish_reason,
                        )? {
                            break 'decode;
                        }
                    }
                }
            }
            CachedDecodeGraphs::DirectOnly { cmd_direct_n1, .. } => {
                if state.eos_hit == 0 && state.generated_count < target {
                    let mut submitted = 0u32;
                    let mut prev_tl: Option<u64> = None;
                    while submitted < target {
                        let tl = self.ctx.submit_async_after(cmd_direct_n1, prev_tl)?;
                        submitted += 1;
                        if let Some(p) = prev_tl {
                            self.ctx.wait_timeline(p)?;
                            state = self.spec_bufs.read_shadow()?;
                            let stopped = drain_new(
                                &self.ctx,
                                &self.spec_bufs,
                                state.generated_count,
                                &mut emitted_so_far,
                                &mut generated,
                                &mut finish_reason,
                            )?;
                            if stopped
                                || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed))
                                || state.eos_hit != 0
                                || state.generated_count >= target
                            {
                                self.ctx.wait_timeline(tl)?;
                                if stopped {
                                    break 'decode;
                                }
                                if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                                    finish_reason = FinishReason::Abort;
                                    break 'decode;
                                }
                                prev_tl = None;
                                break;
                            }
                        }
                        prev_tl = Some(tl);
                    }
                    if let Some(last_tl) = prev_tl {
                        self.ctx.wait_timeline(last_tl)?;
                    }
                    state = self.spec_bufs.read_shadow()?;
                    let _ = drain_new(
                        &self.ctx,
                        &self.spec_bufs,
                        state.generated_count,
                        &mut emitted_so_far,
                        &mut generated,
                        &mut finish_reason,
                    )?;
                }
            }
        }
        }
        let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((generated, prefill_ms, decode_ms, finish_reason))
    }

    /// Gather `[start_tok..end_tok)` from VRAM StaticCache (`[layer, n_kv_heads, max_seq_len, head_dim]`)
    /// into a canonical linear per-token buffer (`2 * num_layers * n_kv_heads * head_dim * 2` bytes/token).
    pub fn gather_kv_range(
        &self,
        start_tok: u32,
        end_tok: u32,
        dst: &mut [u8],
    ) -> Result<(), String> {
        if start_tok > end_tok || end_tok > self.max_seq_len {
            return Err(format!(
                "invalid KV gather range [{}..{}) for max_seq_len {}",
                start_tok, end_tok, self.max_seq_len
            ));
        }
        let n_tok = (end_tok - start_tok) as usize;
        if n_tok == 0 {
            return Ok(());
        }
        let num_layers = self.config.num_hidden_layers as usize;
        let n_kv = self.config.num_key_value_heads as usize;
        let hd = self.config.head_dim as usize;
        let max_seq = self.max_seq_len as usize;
        let head_bytes = hd * 2;
        let tok_record_bytes = 2 * num_layers * n_kv * head_bytes;
        let need = n_tok
            .checked_mul(tok_record_bytes)
            .ok_or_else(|| "KV gather byte length overflow".to_string())?;
        if dst.len() < need {
            return Err(format!(
                "KV gather buffer too small: got {} bytes, need {}",
                dst.len(),
                need
            ));
        }
        let span_bytes = n_tok * head_bytes;
        for layer in 0..num_layers {
            for head in 0..n_kv {
                let src_off = (((layer * n_kv + head) * max_seq + start_tok as usize) * head_bytes) as u64;
                let k_raw = self
                    .ctx
                    .download_from_device(&self.kv_cache_k, src_off, span_bytes)?;
                let v_raw = self
                    .ctx
                    .download_from_device(&self.kv_cache_v, src_off, span_bytes)?;
                let k_in_tok = (layer * 2 * n_kv + head) * head_bytes;
                let v_in_tok = ((layer * 2 + 1) * n_kv + head) * head_bytes;
                for t in 0..n_tok {
                    let s = t * head_bytes;
                    let d_base = t * tok_record_bytes;
                    dst[d_base + k_in_tok..d_base + k_in_tok + head_bytes]
                        .copy_from_slice(&k_raw[s..s + head_bytes]);
                    dst[d_base + v_in_tok..d_base + v_in_tok + head_bytes]
                        .copy_from_slice(&v_raw[s..s + head_bytes]);
                }
            }
        }
        Ok(())
    }

    /// Scatter `[start_tok..end_tok)` from a canonical linear per-token buffer back into VRAM
    /// StaticCache (`[layer, n_kv_heads, max_seq_len, head_dim]`).
    pub fn scatter_kv_range(
        &self,
        start_tok: u32,
        end_tok: u32,
        src: &[u8],
    ) -> Result<(), String> {
        if start_tok > end_tok || end_tok > self.max_seq_len {
            return Err(format!(
                "invalid KV scatter range [{}..{}) for max_seq_len {}",
                start_tok, end_tok, self.max_seq_len
            ));
        }
        let n_tok = (end_tok - start_tok) as usize;
        if n_tok == 0 {
            return Ok(());
        }
        let num_layers = self.config.num_hidden_layers as usize;
        let n_kv = self.config.num_key_value_heads as usize;
        let hd = self.config.head_dim as usize;
        let max_seq = self.max_seq_len as usize;
        let head_bytes = hd * 2;
        let tok_record_bytes = 2 * num_layers * n_kv * head_bytes;
        let need = n_tok
            .checked_mul(tok_record_bytes)
            .ok_or_else(|| "KV scatter byte length overflow".to_string())?;
        if src.len() < need {
            return Err(format!(
                "KV scatter buffer too small: got {} bytes, need {}",
                src.len(),
                need
            ));
        }
        let span_bytes = n_tok * head_bytes;
        let mut k_tmp = vec![0u8; span_bytes];
        let mut v_tmp = vec![0u8; span_bytes];
        for layer in 0..num_layers {
            for head in 0..n_kv {
                let dst_off = (((layer * n_kv + head) * max_seq + start_tok as usize) * head_bytes) as u64;
                let k_in_tok = (layer * 2 * n_kv + head) * head_bytes;
                let v_in_tok = ((layer * 2 + 1) * n_kv + head) * head_bytes;
                for t in 0..n_tok {
                    let s_base = t * tok_record_bytes;
                    let d = t * head_bytes;
                    k_tmp[d..d + head_bytes]
                        .copy_from_slice(&src[s_base + k_in_tok..s_base + k_in_tok + head_bytes]);
                    v_tmp[d..d + head_bytes]
                        .copy_from_slice(&src[s_base + v_in_tok..s_base + v_in_tok + head_bytes]);
                }
                self.ctx
                    .upload_into_device(&self.kv_cache_k, dst_off, &k_tmp)?;
                self.ctx
                    .upload_into_device(&self.kv_cache_v, dst_off, &v_tmp)?;
            }
        }
        Ok(())
    }

    /// Execute ALL resolved multimodal `Conv1d` / `Conv2d` / `Conv3d` weights on GPU (`D-04`)
    /// through `record_linear_bf16` (lowered `im2col` `[N_patches = 4, K] -> [4, C_out]`),
    /// returning `(num_convs_executed, fnv1a_64_output_hash, total_bf16_outputs)` so L3 can
    /// assert bit-for-bit exact output equivalence between quantized and unmodified native checkpoints.
    pub fn run_multimodal_convs_bf16(&mut self) -> Result<(u32, u64, u64), String> {
        let convs = self.resolved.conv_weights.clone();
        if convs.is_empty() {
            return Ok((0, 0, 0));
        }
        let n_patches: u32 = 4;
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut total_elems: u64 = 0;

        for (c_idx, w) in convs.iter().enumerate() {
            let m = w.orig_shape[0] as u32;
            let k: u32 = w.orig_shape[1..].iter().product::<usize>() as u32;
            // Deterministic pure-integer BF16 patch input (identical between native & quantized).
            let mut x_u16 = Vec::with_capacity((n_patches * k) as usize);
            let mut rng: u64 = 0x517c_c1b7_2722_0a95u64 ^ ((c_idx as u64 + 1) * 0x9e37_79b9);
            for _ in 0..(n_patches * k) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                let v = rng.wrapping_mul(0x2545_f491_4f6c_dd1d);
                let sign = ((v >> 63) & 1) as u16;
                let exp = (122 + ((v >> 8) % 6)) as u16;
                let mant = ((v >> 16) & 0x7F) as u16;
                x_u16.push((sign << 15) | (exp << 7) | mant);
            }
            let x_buf = self
                .ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_u16))?;
            let out_bytes = ((n_patches * m) as usize * 2).max(256);
            let out_buf = self.ctx.allocator.alloc_device_buffer(out_bytes)?;

            self.mat_scratch.clear_stage_a_cache();
            let ctx = Arc::clone(&self.ctx);
            let mut rec = ctx.begin_recording(true)?;
            record_linear_bf16(
                &self.ctx,
                &mut rec,
                &mut self.mat_scratch,
                w,
                BufferBinding::whole(&x_buf),
                None,
                BufferBinding::whole(&out_buf),
                n_patches,
                false,
                NextGenDtype::Bf16,
            )?;
            let graph = rec.finish()?;
            self.ctx.submit_and_wait(&graph)?;

            let raw_out = self
                .ctx
                .download_from_device(&out_buf, 0, (n_patches * m) as usize * 2)?;
            for &byte in &raw_out {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            total_elems += (n_patches * m) as u64;
        }
        Ok((convs.len() as u32, hash, total_elems))
    }

    /// Build initial post-prefill `SpecControlState`: `BitNest-1R` and `SubtractiveSevenOctave`
    /// trunks (`~95-98%` acceptance, `#1310`) start at `k7` with `ema_accept_q8 = 238` so one clean
    /// `4/4` burst climbs directly to `k15` (`d = 12 + 3`), while a failing first burst drops safely
    /// to `k3` (`224 < 230`) without triggering an early `k15` Burst-0 cascade.
    fn initial_spec_control_state(
        &self,
        initial_kv_len: u32,
        first_token: u32,
        enable_speculative: bool,
    ) -> SpecControlState {
        let (initial_draft_k, initial_ema_override_q8) =
            if enable_speculative && self.resolved.supports_mode_a_speculative {
                if self.has_bitnest1r_trunk() || self.has_subtractive_seven_octave_trunk() {
                    (7u32, Some(238u32))
                } else {
                    (3u32, None)
                }
            } else {
                (0u32, None)
            };
        let mut state =
            SpecControlState::new_after_prefill(initial_kv_len, first_token, initial_draft_k);
        if let Some(ema_q8) = initial_ema_override_q8 {
            state.ema_accept_q8 = ema_q8;
        }
        state
    }

}
