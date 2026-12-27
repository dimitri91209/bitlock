// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unified model configuration (`NextGenModelConfig`), weight descriptors (`LayerQkvWeights`,
//! `LayerFfnWeights`, `ResolvedModelWeights`), and load-time router-bias / M-RoPE / shared-expert
//! helpers (`engine/src/next_gen_runtime/model_families/config_and_weights.rs`).
//!
//! Used by: `crate::next_gen_runtime::{transformer_runner, attention, model_families}`.
//! Calls: `crate::next_gen_runtime::{backbone_ops, buffer_arena, dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::common::sampling_config::CheckpointSamplingDefaults;
use crate::next_gen_codec::conv_lowering::classify_conv_lowering;
use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
use crate::next_gen_runtime::backbone_ops::{
    record_mul_sigmoid_gate_typed, record_swiglu_mul_packed_typed, record_swiglu_mul_typed,
    MoeRouterExtParams, MoeRouterScoringMode,
};
use crate::next_gen_runtime::buffer_arena::{
    LoadedNextGenWeight, NextGenModelArena, ParsedSafetensorsCheckpoint,
};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, MatrixDispatchScratch,
};
use crate::next_gen_runtime::multimodal_audio::AudioFrontendConfig;
use crate::next_gen_runtime::multimodal_vlm::VlmFrontendConfig;
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use std::path::Path;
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
    pub moe_scoring_mode: MoeRouterScoringMode,
    pub moe_n_group: u32,
    pub moe_topk_group: u32,
    pub moe_group_sum_top2: bool,
    pub routed_scaling_factor_bits: u32,
    pub shared_expert_intermediate_size: u32,
    pub tie_word_embeddings: bool,
    pub eos_token_id: u32,
    pub rms_norm_eps_bits: u32,
    pub rope_theta_bits: u32,
    pub act_dtype: NextGenDtype,
    pub use_parallel_residual: bool,
    pub rotary_dim: u32,
    pub mrope_section: [u32; 3],
    pub mrope_interleaved: bool,
    pub hidden_act: String,
    pub is_universal_vlm: bool,
    pub is_universal_audio: bool,
    pub vision_config: Option<VlmFrontendConfig>,
    pub audio_config: Option<AudioFrontendConfig>,
    pub sampling_defaults: CheckpointSamplingDefaults,
}

impl NextGenModelConfig {
    /// Load and normalize `config.json` from a checkpoint directory.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, String> {
        Self::from_model_dir_with_json(model_dir).map(|(cfg, _)| cfg)
    }

    /// Same as [`Self::from_model_dir`], also returning the parsed root JSON for multimodal towers.
    pub(crate) fn from_model_dir_with_json(model_dir: &Path) -> Result<(Self, serde_json::Value), String> {
        let cfg_path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let root: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("invalid JSON in {}: {e}", cfg_path.display()))?;

        let is_universal_vlm = VlmFrontendConfig::is_vlm_config(&root);
        let is_universal_audio = AudioFrontendConfig::is_audio_config(&root);
        let vision_config = is_universal_vlm.then(|| VlmFrontendConfig::from_json(&root));
        let audio_config = is_universal_audio.then(|| AudioFrontendConfig::from_json(&root));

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
            get_u32("num_local_experts", get_u32("n_routed_experts", 0)),
        );
        let num_experts_per_tok = get_u32(
            "num_experts_per_tok",
            get_u32("num_selected_experts", if num_experts > 0 { 2 } else { 0 }),
        );
        let norm_topk_prob = lm_cfg
            .get("norm_topk_prob")
            .or_else(|| root.get("norm_topk_prob"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let get_str = |key: &str| -> Option<String> {
            lm_cfg
                .get(key)
                .or_else(|| root.get(key))
                .and_then(|v| v.as_str())
                .map(|s| s.to_ascii_lowercase())
        };
        let model_type_lower = model_type.to_ascii_lowercase();
        let scoring_func_str = get_str("scoring_func");
        let moe_scoring_mode = match scoring_func_str.as_deref() {
            Some("sigmoid") => MoeRouterScoringMode::Sigmoid,
            Some("softmax") => MoeRouterScoringMode::Softmax,
            _ if model_type_lower.contains("llama4") => MoeRouterScoringMode::SigmoidAfterTopK,
            _ => MoeRouterScoringMode::Softmax,
        };
        let topk_method_str = get_str("topk_method");
        let moe_n_group = get_u32("n_group", 0);
        let moe_topk_group = get_u32("topk_group", 0);
        let moe_group_sum_top2 = topk_method_str.as_deref() == Some("noaux_tc")
            || (moe_scoring_mode == MoeRouterScoringMode::Sigmoid && moe_n_group > 1);
        let routed_scaling_factor = lm_cfg
            .get("routed_scaling_factor")
            .or_else(|| root.get("routed_scaling_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let moe_inter_cfg = get_u32("moe_intermediate_size", 0);
        let intermediate_size = get_u32(
            "intermediate_size",
            if moe_inter_cfg > 0 {
                moe_inter_cfg
            } else {
                hidden_size * 4
            },
        );
        let n_shared_experts = get_u32("n_shared_experts", 0);
        let shared_expert_intermediate_size = get_u32(
            "shared_expert_intermediate_size",
            if n_shared_experts > 0 && moe_inter_cfg > 0 {
                n_shared_experts.saturating_mul(moe_inter_cfg)
            } else {
                0
            },
        );
        let tie_word_embeddings = lm_cfg
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(is_universal_vlm || is_universal_audio);

        let sampling_defaults = CheckpointSamplingDefaults::resolve_from_dir(model_dir)?;
        let eos_token_id = sampling_defaults
            .eos_token_ids
            .first()
            .copied()
            .or_else(|| {
                lm_cfg
                    .get("eos_token_id")
                    .or_else(|| root.get("eos_token_id"))
                    .and_then(|v| {
                        v.as_u64()
                            .or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64()))
                    })
                    .map(|v| v as u32)
            })
            .unwrap_or(2);

        let rms_norm_eps = lm_cfg
            .get("rms_norm_eps")
            .or_else(|| root.get("rms_norm_eps"))
            .or_else(|| lm_cfg.get("layer_norm_eps"))
            .or_else(|| root.get("layer_norm_eps"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32;
        let rope_params = lm_cfg
            .get("rope_parameters")
            .or_else(|| root.get("rope_parameters"))
            .or_else(|| lm_cfg.get("rope_scaling"))
            .or_else(|| root.get("rope_scaling"));
        let rope_theta = lm_cfg
            .get("rope_theta")
            .or_else(|| root.get("rope_theta"))
            .or_else(|| lm_cfg.get("rotary_emb_base"))
            .or_else(|| root.get("rotary_emb_base"))
            .or_else(|| rope_params.and_then(|rp| rp.get("rope_theta")))
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;
        let rotary_pct = lm_cfg
            .get("partial_rotary_factor")
            .or_else(|| root.get("partial_rotary_factor"))
            .or_else(|| rope_params.and_then(|rp| rp.get("partial_rotary_factor")))
            .or_else(|| lm_cfg.get("rotary_pct"))
            .or_else(|| root.get("rotary_pct"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let rotary_dim = (((head_dim as f32) * rotary_pct).round() as u32)
            .min(head_dim)
            & !1u32;
        let mrope_section = rope_params
            .and_then(|rp| rp.get("mrope_section"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                [
                    arr.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    arr.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    arr.get(2).and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                ]
            })
            .unwrap_or([0, 0, 0]);
        let mrope_interleaved = rope_params
            .and_then(|rp| rp.get("mrope_interleaved"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let use_parallel_residual = lm_cfg
            .get("use_parallel_residual")
            .or_else(|| root.get("use_parallel_residual"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let hidden_act = lm_cfg
            .get("hidden_act")
            .or_else(|| root.get("hidden_act"))
            .and_then(|v| v.as_str())
            .unwrap_or("silu")
            .to_string();
        let torch_dtype_str = lm_cfg
            .get("torch_dtype")
            .or_else(|| lm_cfg.get("dtype"))
            .or_else(|| root.get("torch_dtype"))
            .or_else(|| root.get("dtype"))
            .and_then(|v| v.as_str())
            .unwrap_or("bfloat16")
            .to_ascii_lowercase();
        let act_dtype = if matches!(torch_dtype_str.as_str(), "float16" | "fp16" | "f16") {
            NextGenDtype::Fp16
        } else if matches!(torch_dtype_str.as_str(), "float32" | "fp32" | "f32") {
            NextGenDtype::Fp32
        } else {
            NextGenDtype::Bf16
        };

        Ok((
            Self {
                model_type,
                text_prefix,
                vocab_size: get_u32("vocab_size", 32000),
                hidden_size,
                intermediate_size,
                num_hidden_layers: get_u32("num_hidden_layers", 1),
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                max_position_embeddings: get_u32("max_position_embeddings", 2048),
                num_experts,
                num_experts_per_tok,
                norm_topk_prob,
                moe_scoring_mode,
                moe_n_group,
                moe_topk_group,
                moe_group_sum_top2,
                routed_scaling_factor_bits: routed_scaling_factor.to_bits(),
                shared_expert_intermediate_size,
                tie_word_embeddings,
                eos_token_id,
                rms_norm_eps_bits: rms_norm_eps.to_bits(),
                rope_theta_bits: rope_theta.to_bits(),
                act_dtype,
                use_parallel_residual,
                rotary_dim,
                mrope_section,
                mrope_interleaved,
                hidden_act,
                is_universal_vlm,
                is_universal_audio,
                vision_config,
                audio_config,
                sampling_defaults,
            },
            root,
        ))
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
    /// Fused interleaved `GPTNeoX` `query_key_value` (`[H, 3 * D]` per head) with optional bias.
    FusedGptNeoX {
        qkv_proj: Arc<LoadedNextGenWeight>,
        qkv_bias: Option<Arc<LoadedNextGenWeight>>,
    },
}

/// Resolved shared expert projection bundle reused identically by both `Moe3dSeparate` and
/// `Moe3dFused` across `Qwen2/3/3.8-MoE`, `DeepSeek-V2/V3` (`shared_experts`), `Llama-4`
/// (`feed_forward`), and `diverse_moe`.
pub struct SharedExpertWeights {
    pub gate_up_stacked: Option<Arc<LoadedNextGenWeight>>,
    pub gate: Option<Arc<LoadedNextGenWeight>>,
    pub up: Option<Arc<LoadedNextGenWeight>>,
    pub down: Arc<LoadedNextGenWeight>,
    /// Optional `[1, hidden_size]` scalar gate (`shared = sigmoid(gate(x)) * shared_out`).
    pub gate_scalar: Option<Arc<LoadedNextGenWeight>>,
}

/// Compute `rms_flags` (`bit1 = 2` casts normalized state to `BF16` before weight multiply),
/// shared across eager prefill/decode and cached decode graphs (`Core Rule 2`).
#[inline]
pub(crate) fn model_rms_flags(cfg: &NextGenModelConfig) -> u32 {
    if !cfg.is_universal_vlm
        && !cfg.is_universal_audio
        && matches!(
            cfg.model_type.as_str(),
            "llama" | "qwen3" | "olmoe" | "qwen3_moe" | "mistral"
        )
    {
        2
    } else {
        0
    }
}

/// Build `MoeRouterExtParams` from `NextGenModelConfig` (`OLMoE`, `Mixtral`, `Qwen2/3/3.8`,
/// `DeepSeek-V2/V3`, `Llama-4`).
#[inline]
pub(crate) fn moe_router_ext_params(cfg: &NextGenModelConfig) -> MoeRouterExtParams {
    MoeRouterExtParams {
        scoring_mode: cfg.moe_scoring_mode,
        norm_topk_prob: cfg.norm_topk_prob,
        routed_scaling_factor_bits: cfg.routed_scaling_factor_bits,
        n_group: cfg.moe_n_group,
        topk_group: cfg.moe_topk_group,
        group_sum_top2: cfg.moe_group_sum_top2,
        bias_offset_elems: 0,
    }
}

/// Exact pure-integer lossless widening of IEEE-754 `BF16` raw bits to `F32` raw bits.
///
/// Used by: `widen_router_bias_bytes_to_f32_le`.
#[inline]
pub(crate) fn bf16_bits_to_f32_bits(raw16: u16) -> u32 {
    (raw16 as u32) << 16
}

/// Exact pure-integer lossless widening of IEEE-754 `FP16` raw bits to `F32` raw bits
/// (`0` float intermediates; preserves signed zero, subnormals, `+-Inf`, and `NaN` payloads).
///
/// Used by: `widen_router_bias_bytes_to_f32_le`.
#[inline]
pub(crate) fn f16_bits_to_f32_bits(raw16: u16) -> u32 {
    let sign = ((raw16 & 0x8000) as u32) << 16;
    let exp = ((raw16 >> 10) & 0x1F) as u32;
    let mant = (raw16 & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal value is (-1)^sign * mant * 2^-24; renormalize MSB to bit 23.
            let msb = 31 - mant.leading_zeros();
            let shift = 10 - msb;
            let f32_exp = (127 - 14) - shift;
            let f32_mant = (mant << (13 + shift)) & 0x007F_FFFF;
            sign | (f32_exp << 23) | f32_mant
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    }
}

/// Widen raw little-endian `BF16` or `FP16` router-bias bytes to exact `F32` little-endian bytes.
pub(crate) fn widen_router_bias_bytes_to_f32_le(
    orig_dtype: &str,
    raw_bytes: &[u8],
    logical_name: &str,
) -> Result<Vec<u8>, String> {
    if raw_bytes.len() % 2 != 0 {
        return Err(format!(
            "MoE router bias '{logical_name}' ({orig_dtype}) has odd byte length {}",
            raw_bytes.len()
        ));
    }
    let is_bf16 = matches!(orig_dtype, "BF16");
    let is_fp16 = matches!(orig_dtype, "F16" | "FP16");
    if !is_bf16 && !is_fp16 {
        return Err(format!(
            "MoE router bias '{logical_name}' must be F32, BF16, or F16, got '{orig_dtype}'"
        ));
    }
    let mut out = Vec::with_capacity(raw_bytes.len() * 2);
    for chunk in raw_bytes.chunks_exact(2) {
        let bits16 = u16::from_le_bytes([chunk[0], chunk[1]]);
        let bits32 = if is_bf16 {
            bf16_bits_to_f32_bits(bits16)
        } else {
            f16_bits_to_f32_bits(bits16)
        };
        out.extend_from_slice(&bits32.to_le_bytes());
    }
    Ok(out)
}

/// Widen any `BF16`/`FP16` `e_score_correction_bias` tensors to exact `F32` once at load time
/// (`0` D2H downloads, `0` per-token allocations, `0` runtime overhead when already `F32`).
pub(crate) fn widen_non_f32_router_biases_at_load(
    ctx: &NextGenVulkanContext,
    model_dir: &Path,
    resolved: &mut ResolvedModelWeights,
) -> Result<(), String> {
    let needs_widen = resolved.layers.iter().any(|l| {
        let rb = match &l.ffn {
            LayerFfnWeights::Moe3dSeparate { router_bias, .. }
            | LayerFfnWeights::Moe3dFused { router_bias, .. } => router_bias.as_ref(),
            LayerFfnWeights::Dense { .. } | LayerFfnWeights::Gelu { .. } => None,
        };
        rb.is_some_and(|w| !matches!(w.orig_dtype.as_str(), "F32" | "FP32"))
    });
    if !needs_widen {
        return Ok(());
    }
    let parsed = ParsedSafetensorsCheckpoint::open(model_dir)?;
    for layer in &mut resolved.layers {
        let rb_slot = match &mut layer.ffn {
            LayerFfnWeights::Moe3dSeparate { router_bias, .. }
            | LayerFfnWeights::Moe3dFused { router_bias, .. } => router_bias,
            LayerFfnWeights::Dense { .. } | LayerFfnWeights::Gelu { .. } => continue,
        };
        let Some(rb) = rb_slot.as_ref() else {
            continue;
        };
        if matches!(rb.orig_dtype.as_str(), "F32" | "FP32") {
            continue;
        }
        let raw_bytes = parsed.read_raw_bytes(&rb.logical_name)?;
        let f32_bytes = widen_router_bias_bytes_to_f32_le(&rb.orig_dtype, &raw_bytes, &rb.logical_name)?;
        let f32_buf = ctx.alloc_and_upload_device(&f32_bytes)?;
        *rb_slot = Some(Arc::new(LoadedNextGenWeight {
            logical_name: rb.logical_name.clone(),
            format_id: FormatId::Passthrough,
            orig_dtype: "F32".to_string(),
            orig_shape: rb.orig_shape.clone(),
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(f32_buf),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        }));
    }
    Ok(())
}

/// Build the packed `mrope_pos_buf` word array (`[base_pos, t0, h0, w0, ...]`) for a prefill
/// chunk, using caller-supplied `(t, h, w)` coordinates when present and `rope_delta`-adjusted
/// uniform `[p, p, p]` text positions otherwise (pure integer arithmetic, `0` floats).
pub(crate) fn build_mrope_chunk_words_with_delta(
    pos: u32,
    chunk_len: u32,
    chunk_offset: usize,
    mrope_positions: Option<&[[u32; 3]]>,
    rope_delta: i64,
) -> Vec<u32> {
    let mut words = Vec::with_capacity(1 + (chunk_len as usize) * 3);
    words.push(pos);
    for i in 0..chunk_len {
        let [t, h, w] = mrope_positions
            .and_then(|coords| coords.get(chunk_offset + (i as usize)))
            .copied()
            .unwrap_or_else(|| {
                let p = crate::next_gen_runtime::qwen4_vision::apply_rope_delta(pos + i, rope_delta);
                [p, p, p]
            });
        words.push(t);
        words.push(h);
        words.push(w);
    }
    words
}

#[cfg(test)]
pub(crate) fn build_mrope_chunk_words(
    pos: u32,
    chunk_len: u32,
    chunk_offset: usize,
    mrope_positions: Option<&[[u32; 3]]>,
) -> Vec<u32> {
    build_mrope_chunk_words_with_delta(pos, chunk_len, chunk_offset, mrope_positions, 0)
}

/// Validate and bind an optional `FP32` `e_score_correction_bias` tensor for `DeepSeek-V3` routing
/// (non-`F32` `BF16`/`FP16` biases are widened losslessly once at load time).
pub(crate) fn resolve_router_bias_binding(
    router_bias: Option<&Arc<LoadedNextGenWeight>>,
) -> Result<Option<BufferBinding>, String> {
    let Some(rb) = router_bias else {
        return Ok(None);
    };
    if !matches!(rb.orig_dtype.as_str(), "F32" | "FP32") {
        return Err(format!(
            "MoE router bias '{}' must be F32, got '{}'",
            rb.logical_name, rb.orig_dtype
        ));
    }
    Ok(Some(BufferBinding::whole(&rb.weight_buf1)))
}

/// Run optional shared expert(s) (`shared_expert` / `shared_experts`) and optional
/// `shared_expert_gate` (`sigmoid(gate(x)) * shared_out`) into `moe_shared_out_buf`.
/// Free function avoids overlapping `&mut self` borrows inside layer iteration loops.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_shared_expert_if_present(
    ctx: &Arc<NextGenVulkanContext>,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    mlp_gate_buf: &VulkanDeviceBuffer,
    mlp_up_buf: &VulkanDeviceBuffer,
    mlp_gate_up_buf: &VulkanDeviceBuffer,
    moe_shared_out_buf: &VulkanDeviceBuffer,
    moe_shared_gate_buf: &VulkanDeviceBuffer,
    default_inter: u32,
    shared_expert: Option<&SharedExpertWeights>,
    ffn_in: BufferBinding,
    n: u32,
    h_dim: u32,
    is_mode_a_draft: bool,
    act_dtype: NextGenDtype,
    bb_dtype: u32,
) -> Result<Option<BufferBinding>, String> {
    let Some(se) = shared_expert else {
        return Ok(None);
    };
    if let Some(sgu) = &se.gate_up_stacked {
        let sh_inter = sgu.buf1_header.as_ref().map_or(
            sgu.orig_shape
                .first()
                .copied()
                .unwrap_or(default_inter as usize) as u32
                / 2,
            |h| h.orig_m / 2,
        );
        mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            mat_scratch,
            sgu,
            ffn_in,
            None,
            BufferBinding::whole(mlp_gate_up_buf),
            n,
            is_mode_a_draft,
            act_dtype,
            act_dtype,
        )?;
        record_swiglu_mul_packed_typed(
            ctx,
            rec,
            BufferBinding::whole(mlp_gate_up_buf),
            BufferBinding::whole(mlp_gate_buf),
            n,
            sh_inter,
            bb_dtype,
        )?;
    } else if let (Some(sg), Some(su)) = (&se.gate, &se.up) {
        let sh_inter = sg.buf1_header.as_ref().map_or(
            sg.orig_shape
                .first()
                .copied()
                .unwrap_or(default_inter as usize) as u32,
            |h| h.orig_m,
        );
        mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype_siblings(
            ctx,
            rec,
            mat_scratch,
            &[
                (sg.as_ref(), None, BufferBinding::whole(mlp_gate_buf)),
                (su.as_ref(), None, BufferBinding::whole(mlp_up_buf)),
            ],
            ffn_in,
            n,
            is_mode_a_draft,
            act_dtype,
            act_dtype,
        )?;
        record_swiglu_mul_typed(
            ctx,
            rec,
            BufferBinding::whole(mlp_gate_buf),
            BufferBinding::whole(mlp_up_buf),
            BufferBinding::whole(mlp_gate_buf),
            n,
            sh_inter,
            bb_dtype,
        )?;
    } else {
        return Ok(None);
    }
    mat_scratch.clear_stage_a_cache();
    record_linear_with_dtype(
        ctx,
        rec,
        mat_scratch,
        &se.down,
        BufferBinding::whole(mlp_gate_buf),
        None,
        BufferBinding::whole(moe_shared_out_buf),
        n,
        is_mode_a_draft,
        act_dtype,
        act_dtype,
    )?;
    if let Some(gate_w) = &se.gate_scalar {
        mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            mat_scratch,
            gate_w,
            ffn_in,
            None,
            BufferBinding::whole(moe_shared_gate_buf),
            n,
            is_mode_a_draft,
            act_dtype,
            act_dtype,
        )?;
        record_mul_sigmoid_gate_typed(
            ctx,
            rec,
            BufferBinding::whole(moe_shared_out_buf),
            BufferBinding::whole(moe_shared_gate_buf),
            BufferBinding::whole(moe_shared_out_buf),
            n,
            h_dim,
            bb_dtype,
            bb_dtype,
        )?;
    }
    Ok(Some(BufferBinding::whole(moe_shared_out_buf)))
}

/// Resolve optional shared expert(s) (`shared_expert` / `shared_experts`) and optional
/// `shared_expert_gate` across `mlp.`, `block_sparse_moe.`, and `feed_forward.` prefixes.
pub(crate) fn resolve_shared_expert(
    find: &impl Fn(&[String]) -> Option<Arc<LoadedNextGenWeight>>,
    lp: &str,
) -> Option<SharedExpertWeights> {
    let down = find(&[
        format!("{lp}.mlp.shared_expert.down_proj.weight"),
        format!("{lp}.mlp.shared_experts.down_proj.weight"),
        format!("{lp}.block_sparse_moe.shared_expert.down_proj.weight"),
        format!("{lp}.block_sparse_moe.shared_experts.down_proj.weight"),
        format!("{lp}.feed_forward.shared_expert.down_proj.weight"),
        format!("{lp}.feed_forward.shared_experts.down_proj.weight"),
    ])?;
    let gate_up_stacked = find(&[
        format!("{lp}.mlp.shared_expert.gate_up_stacked.weight"),
        format!("{lp}.mlp.shared_experts.gate_up_stacked.weight"),
        format!("{lp}.block_sparse_moe.shared_expert.gate_up_stacked.weight"),
        format!("{lp}.block_sparse_moe.shared_experts.gate_up_stacked.weight"),
        format!("{lp}.feed_forward.shared_expert.gate_up_stacked.weight"),
        format!("{lp}.feed_forward.shared_experts.gate_up_stacked.weight"),
    ]);
    let gate = find(&[
        format!("{lp}.mlp.shared_expert.gate_proj.weight"),
        format!("{lp}.mlp.shared_experts.gate_proj.weight"),
        format!("{lp}.block_sparse_moe.shared_expert.gate_proj.weight"),
        format!("{lp}.block_sparse_moe.shared_experts.gate_proj.weight"),
        format!("{lp}.feed_forward.shared_expert.gate_proj.weight"),
        format!("{lp}.feed_forward.shared_experts.gate_proj.weight"),
    ]);
    let up = find(&[
        format!("{lp}.mlp.shared_expert.up_proj.weight"),
        format!("{lp}.mlp.shared_experts.up_proj.weight"),
        format!("{lp}.block_sparse_moe.shared_expert.up_proj.weight"),
        format!("{lp}.block_sparse_moe.shared_experts.up_proj.weight"),
        format!("{lp}.feed_forward.shared_expert.up_proj.weight"),
        format!("{lp}.feed_forward.shared_experts.up_proj.weight"),
    ]);
    if gate_up_stacked.is_none() && (gate.is_none() || up.is_none()) {
        return None;
    }
    let gate_scalar = find(&[
        format!("{lp}.mlp.shared_expert_gate.weight"),
        format!("{lp}.block_sparse_moe.shared_expert_gate.weight"),
        format!("{lp}.feed_forward.shared_expert_gate.weight"),
    ]);
    Some(SharedExpertWeights {
        gate_up_stacked,
        gate,
        up,
        down,
        gate_scalar,
    })
}

/// Resolved MLP / MoE weight layout for a single transformer layer.
pub enum LayerFfnWeights {
    Dense {
        gate_up_stacked: Option<Arc<LoadedNextGenWeight>>,
        gate_proj: Option<Arc<LoadedNextGenWeight>>,
        up_proj: Option<Arc<LoadedNextGenWeight>>,
        down_proj: Arc<LoadedNextGenWeight>,
    },
    /// `GPTNeoX` 2-projection GELU MLP (`dense_h_to_4h` + `dense_4h_to_h`) with optional biases.
    Gelu {
        up_proj: Arc<LoadedNextGenWeight>,
        up_bias: Option<Arc<LoadedNextGenWeight>>,
        down_proj: Arc<LoadedNextGenWeight>,
        down_bias: Option<Arc<LoadedNextGenWeight>>,
        tanh_approx: bool,
    },
    Moe3dSeparate {
        router: Arc<LoadedNextGenWeight>,
        router_bias: Option<Arc<LoadedNextGenWeight>>,
        gate_slab: Arc<LoadedNextGenWeight>,
        up_slab: Arc<LoadedNextGenWeight>,
        down_slab: Arc<LoadedNextGenWeight>,
        shared_expert: Option<SharedExpertWeights>,
    },
    Moe3dFused {
        router: Arc<LoadedNextGenWeight>,
        router_bias: Option<Arc<LoadedNextGenWeight>>,
        gate_up_slab: Arc<LoadedNextGenWeight>,
        down_slab: Arc<LoadedNextGenWeight>,
        shared_expert: Option<SharedExpertWeights>,
    },
}

/// Resolved attention + FFN weights for one transformer layer.
pub struct ResolvedLayerWeights {
    pub input_layernorm: Arc<LoadedNextGenWeight>,
    pub input_layernorm_bias: Option<Arc<LoadedNextGenWeight>>,
    pub post_attention_layernorm: Arc<LoadedNextGenWeight>,
    pub post_attention_layernorm_bias: Option<Arc<LoadedNextGenWeight>>,
    pub qkv: LayerQkvWeights,
    pub o_proj: Arc<LoadedNextGenWeight>,
    pub o_proj_bias: Option<Arc<LoadedNextGenWeight>>,
    pub q_norm: Option<Arc<LoadedNextGenWeight>>,
    pub k_norm: Option<Arc<LoadedNextGenWeight>>,
    pub ffn: LayerFfnWeights,
}

/// Complete resolved model weight handles for fast `0`-lookup runtime dispatch.
pub struct ResolvedModelWeights {
    pub embed_tokens: Arc<LoadedNextGenWeight>,
    pub final_norm: Arc<LoadedNextGenWeight>,
    pub final_norm_bias: Option<Arc<LoadedNextGenWeight>>,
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
        let is_gpt_neox = cfg.model_type.eq_ignore_ascii_case("gpt_neox");
        let embed_tokens = req(
            "embed_tokens",
            &[
                format!("{p}model.embed_tokens.weight"),
                "model.embed_tokens.weight".to_string(),
                "model.decoder.embed_tokens.weight".to_string(),
                "embed_tokens.weight".to_string(),
                format!("{p}gpt_neox.embed_in.weight"),
                "gpt_neox.embed_in.weight".to_string(),
            ],
        )?;
        let final_norm = req(
            "final_norm",
            &[
                format!("{p}model.norm.weight"),
                "model.norm.weight".to_string(),
                "model.decoder.norm.weight".to_string(),
                "norm.weight".to_string(),
                format!("{p}gpt_neox.final_layer_norm.weight"),
                "gpt_neox.final_layer_norm.weight".to_string(),
            ],
        )?;
        let final_norm_bias = find(&[
            format!("{p}gpt_neox.final_layer_norm.bias"),
            "gpt_neox.final_layer_norm.bias".to_string(),
        ]);
        let lm_head = find(&[
            format!("{p}lm_head.weight"),
            "lm_head.weight".to_string(),
            "embed_out.weight".to_string(),
            format!("{p}embed_out.weight"),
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
                    | FormatId::Int8Centered7BitSwarTile
                    | FormatId::Nvfp4E2M1Delta4Scales
                    | FormatId::Bf16SubtractiveSevenOctave
                    | FormatId::Fp16SubtractiveFourOctave
                    | FormatId::Fp32SevenOctaveSplitDraft
                    | FormatId::GptqInt4SplitThreeBitCore
                    | FormatId::Fp8E4M3SevenOctaveSplitDraft
            )
        };
        let is_mode_a_or_pass = |w: &LoadedNextGenWeight| {
            is_split_draft_format(w.format_id) || w.format_id == FormatId::Passthrough
        };
        let is_moe_mode_a_or_pass = |w: &LoadedNextGenWeight| {
            matches!(
                w.format_id,
                FormatId::Bf16SubtractiveSevenOctave
                    | FormatId::Fp16SubtractiveFourOctave
                    | FormatId::Fp8E4M3SevenOctaveSplitDraft
                    | FormatId::Passthrough
            )
        };

        for idx in 0..cfg.num_hidden_layers {
            let lp = if is_gpt_neox {
                format!("{p}gpt_neox.layers.{idx}")
            } else if cfg.is_universal_audio {
                format!("model.decoder.layers.{idx}")
            } else {
                format!("{p}model.layers.{idx}")
            };
            let input_layernorm = req(
                "input_layernorm",
                &[format!("{lp}.input_layernorm.weight")],
            )?;
            let input_layernorm_bias = find(&[format!("{lp}.input_layernorm.bias")]);
            let post_attention_layernorm = req(
                "post_attention_layernorm",
                &[format!("{lp}.post_attention_layernorm.weight")],
            )?;
            let post_attention_layernorm_bias =
                find(&[format!("{lp}.post_attention_layernorm.bias")]);
            let (qkv, o_proj, o_proj_bias, q_norm, k_norm) = if is_gpt_neox {
                let qkv_proj = req(
                    "attention.query_key_value",
                    &[format!("{lp}.attention.query_key_value.weight")],
                )?;
                let qkv_bias = find(&[format!("{lp}.attention.query_key_value.bias")]);
                let dense_proj = req(
                    "attention.dense",
                    &[format!("{lp}.attention.dense.weight")],
                )?;
                let dense_bias = find(&[format!("{lp}.attention.dense.bias")]);
                (
                    LayerQkvWeights::FusedGptNeoX { qkv_proj, qkv_bias },
                    dense_proj,
                    dense_bias,
                    None,
                    None,
                )
            } else {
                let qkv =
                    if let Some(qkv_proj) = find(&[format!("{lp}.self_attn.qkv_stacked.weight")]) {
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
                (qkv, o_proj, None, q_norm, k_norm)
            };

            let ffn = if is_gpt_neox {
                let up_proj = req(
                    "mlp.dense_h_to_4h",
                    &[format!("{lp}.mlp.dense_h_to_4h.weight")],
                )?;
                let up_bias = find(&[format!("{lp}.mlp.dense_h_to_4h.bias")]);
                let down_proj = req(
                    "mlp.dense_4h_to_h",
                    &[format!("{lp}.mlp.dense_4h_to_h.weight")],
                )?;
                let down_bias = find(&[format!("{lp}.mlp.dense_4h_to_h.bias")]);
                if !is_mode_a_or_pass(&up_proj) || !is_mode_a_or_pass(&down_proj) {
                    all_layers_mode_a = false;
                }
                if is_split_draft_format(up_proj.format_id)
                    || is_split_draft_format(down_proj.format_id)
                {
                    any_mode_a_draft = true;
                }
                let tanh_approx = cfg.hidden_act.contains("tanh") || cfg.hidden_act == "gelu_new";
                LayerFfnWeights::Gelu {
                    up_proj,
                    up_bias,
                    down_proj,
                    down_bias,
                    tanh_approx,
                }
            } else if let (Some(gate_up), Some(down)) = (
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
                    format!("{lp}.feed_forward.router.weight"),
                    format!("{lp}.feed_forward.gate.weight"),
                ]),
                find(&[
                    format!("{lp}.mlp.experts.gate_up_proj"),
                    format!("{lp}.mlp.experts.gate_up_proj.weight"),
                    format!("{lp}.feed_forward.experts.gate_up_proj"),
                    format!("{lp}.feed_forward.experts.gate_up_proj.weight"),
                    format!("{lp}.block_sparse_moe.experts.gate_up_proj"),
                    format!("{lp}.block_sparse_moe.experts.gate_up_proj.weight"),
                ]),
                find(&[
                    format!("{lp}.mlp.experts.down_proj"),
                    format!("{lp}.mlp.experts.down_proj.weight"),
                    format!("{lp}.feed_forward.experts.down_proj"),
                    format!("{lp}.feed_forward.experts.down_proj.weight"),
                    format!("{lp}.block_sparse_moe.experts.down_proj"),
                    format!("{lp}.block_sparse_moe.experts.down_proj.weight"),
                ]),
            ) {
                let router_bias = find(&[
                    format!("{lp}.mlp.gate.e_score_correction_bias"),
                    format!("{lp}.block_sparse_moe.gate.e_score_correction_bias"),
                    format!("{lp}.mlp.router.e_score_correction_bias"),
                    format!("{lp}.feed_forward.router.e_score_correction_bias"),
                ]);
                let shared_expert = resolve_shared_expert(&find, &lp);
                let shared_mode_a_ok = shared_expert.as_ref().is_none_or(|se| {
                    se.gate_up_stacked.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                        && se.gate.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                        && se.up.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                        && is_mode_a_or_pass(&se.down)
                        && se.gate_scalar.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                });
                if !is_mode_a_or_pass(&router)
                    || !is_moe_mode_a_or_pass(&gate_up)
                    || !is_moe_mode_a_or_pass(&down)
                    || !shared_mode_a_ok
                {
                    all_layers_mode_a = false;
                }
                if gate_up.format_id == FormatId::Bf16SubtractiveSevenOctave
                    || down.format_id == FormatId::Bf16SubtractiveSevenOctave
                    || shared_expert.as_ref().is_some_and(|se| {
                        se.gate_up_stacked.as_ref().is_some_and(|w| is_split_draft_format(w.format_id))
                            || se.gate.as_ref().is_some_and(|w| is_split_draft_format(w.format_id))
                            || se.up.as_ref().is_some_and(|w| is_split_draft_format(w.format_id))
                            || is_split_draft_format(se.down.format_id)
                    })
                {
                    any_mode_a_draft = true;
                }
                LayerFfnWeights::Moe3dFused {
                    router,
                    router_bias,
                    gate_up_slab: gate_up,
                    down_slab: down,
                    shared_expert,
                }
            } else {
                let router = req(
                    "moe_router",
                    &[
                        format!("{lp}.mlp.gate.weight"),
                        format!("{lp}.block_sparse_moe.gate.weight"),
                        format!("{lp}.mlp.router.weight"),
                        format!("{lp}.feed_forward.router.weight"),
                        format!("{lp}.feed_forward.gate.weight"),
                    ],
                )?;
                let router_bias = find(&[
                    format!("{lp}.mlp.gate.e_score_correction_bias"),
                    format!("{lp}.block_sparse_moe.gate.e_score_correction_bias"),
                    format!("{lp}.mlp.router.e_score_correction_bias"),
                    format!("{lp}.feed_forward.router.e_score_correction_bias"),
                ]);
                let gate_slab = req(
                    "moe_gate_slab",
                    &[
                        format!("{lp}.mlp.gate_proj.moe_3d_slab"),
                        format!("{lp}.block_sparse_moe.w1.moe_3d_slab"),
                        format!("{lp}.feed_forward.gate_proj.moe_3d_slab"),
                        format!("{lp}.mlp.gate_proj.native_3d_passthrough"),
                        format!("{lp}.block_sparse_moe.w1.native_3d_passthrough"),
                        format!("{lp}.feed_forward.gate_proj.native_3d_passthrough"),
                        format!("{lp}.mlp.experts.gate_proj.weight"),
                        format!("{lp}.mlp.experts.gate_proj"),
                        format!("{lp}.mlp.experts.w1.weight"),
                        format!("{lp}.mlp.experts.w1"),
                        format!("{lp}.block_sparse_moe.experts.w1.weight"),
                        format!("{lp}.block_sparse_moe.experts.w1"),
                        format!("{lp}.feed_forward.experts.gate_proj.weight"),
                        format!("{lp}.feed_forward.experts.gate_proj"),
                        format!("{lp}.feed_forward.experts.w1.weight"),
                        format!("{lp}.feed_forward.experts.w1"),
                    ],
                )?;
                let up_slab = req(
                    "moe_up_slab",
                    &[
                        format!("{lp}.mlp.up_proj.moe_3d_slab"),
                        format!("{lp}.block_sparse_moe.w3.moe_3d_slab"),
                        format!("{lp}.feed_forward.up_proj.moe_3d_slab"),
                        format!("{lp}.mlp.up_proj.native_3d_passthrough"),
                        format!("{lp}.block_sparse_moe.w3.native_3d_passthrough"),
                        format!("{lp}.feed_forward.up_proj.native_3d_passthrough"),
                        format!("{lp}.mlp.experts.up_proj.weight"),
                        format!("{lp}.mlp.experts.up_proj"),
                        format!("{lp}.mlp.experts.w3.weight"),
                        format!("{lp}.mlp.experts.w3"),
                        format!("{lp}.block_sparse_moe.experts.w3.weight"),
                        format!("{lp}.block_sparse_moe.experts.w3"),
                        format!("{lp}.feed_forward.experts.up_proj.weight"),
                        format!("{lp}.feed_forward.experts.up_proj"),
                        format!("{lp}.feed_forward.experts.w3.weight"),
                        format!("{lp}.feed_forward.experts.w3"),
                    ],
                )?;
                let down_slab = req(
                    "moe_down_slab",
                    &[
                        format!("{lp}.mlp.down_proj.moe_3d_slab"),
                        format!("{lp}.block_sparse_moe.w2.moe_3d_slab"),
                        format!("{lp}.feed_forward.down_proj.moe_3d_slab"),
                        format!("{lp}.mlp.down_proj.native_3d_passthrough"),
                        format!("{lp}.block_sparse_moe.w2.native_3d_passthrough"),
                        format!("{lp}.feed_forward.down_proj.native_3d_passthrough"),
                        format!("{lp}.mlp.experts.down_proj.weight"),
                        format!("{lp}.mlp.experts.down_proj"),
                        format!("{lp}.mlp.experts.w2.weight"),
                        format!("{lp}.mlp.experts.w2"),
                        format!("{lp}.block_sparse_moe.experts.w2.weight"),
                        format!("{lp}.block_sparse_moe.experts.w2"),
                        format!("{lp}.feed_forward.experts.down_proj.weight"),
                        format!("{lp}.feed_forward.experts.down_proj"),
                        format!("{lp}.feed_forward.experts.w2.weight"),
                        format!("{lp}.feed_forward.experts.w2"),
                    ],
                )?;
                let shared_expert = resolve_shared_expert(&find, &lp);
                let shared_mode_a_ok = shared_expert.as_ref().is_none_or(|se| {
                    se.gate_up_stacked.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                        && se.gate.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                        && se.up.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                        && is_mode_a_or_pass(&se.down)
                        && se.gate_scalar.as_ref().is_none_or(|w| is_mode_a_or_pass(w))
                });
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
                    || gate_slab.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft
                    || up_slab.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft
                    || down_slab.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft
                    || shared_expert.as_ref().is_some_and(|se| {
                        se.gate_up_stacked.as_ref().is_some_and(|w| is_split_draft_format(w.format_id))
                            || se.gate.as_ref().is_some_and(|w| is_split_draft_format(w.format_id))
                            || se.up.as_ref().is_some_and(|w| is_split_draft_format(w.format_id))
                            || is_split_draft_format(se.down.format_id)
                    })
                {
                    any_mode_a_draft = true;
                }
                LayerFfnWeights::Moe3dSeparate {
                    router,
                    router_bias,
                    gate_slab,
                    up_slab,
                    down_slab,
                    shared_expert,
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
                LayerQkvWeights::FusedGptNeoX { qkv_proj, .. } => is_mode_a_or_pass(qkv_proj),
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
                LayerQkvWeights::FusedGptNeoX { qkv_proj, .. } => {
                    is_split_draft_format(qkv_proj.format_id)
                }
            };
            if qkv_any_draft || is_split_draft_format(o_proj.format_id) {
                any_mode_a_draft = true;
            }

            layers.push(ResolvedLayerWeights {
                input_layernorm,
                input_layernorm_bias,
                post_attention_layernorm,
                post_attention_layernorm_bias,
                qkv,
                o_proj,
                o_proj_bias,
                q_norm,
                k_norm,
                ffn,
            });
        }

        // Collect all multimodal Conv1d / Conv2d / Conv3d weights across all active dtypes
        // (BF16, FP16, FP8, INT8, GPTQ/NVFP4 companion BF16/F16, F32), deterministically sorted.
        let mut conv_names: Vec<String> = arena
            .weights
            .iter()
            .filter_map(|(name, w)| {
                if !name.ends_with(".weight_scale")
                    && !name.ends_with(".weight_scale_2")
                    && !name.ends_with(".input_scale")
                    && classify_conv_lowering(name, &w.orig_shape).is_some()
                {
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

        let has_3d_moe = layers.iter().any(|layer| {
            matches!(
                layer.ffn,
                LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
            )
        });
        Ok(Self {
            embed_tokens,
            final_norm,
            final_norm_bias,
            lm_head,
            layers,
            conv_weights,
            // Note: `"nvfp4_e2m1_delta4_scales"` stays `false` (`DirectOnly` 2-deep async `cmd_direct_n1`)
            // because 4-bit `direct_n1` (560 B/tile) is only 1.29x larger than `draft_n1` (432 B/tile)
            // and already runs at ~230-245 tok/s, beating `draft_n1 + verify_n4` (`Rule #1`, `0 < N=1` regression).
            // Likewise, 3D MoE `"fp8_seven_octave"` (`top_k = 8`, 64 experts) stays `DirectOnly` because
            // speculative Verify N=4..8 activates ~3-4x more experts per step (~38 tok/s vs >120 tok/s DirectOnly).
            supports_mode_a_speculative: all_layers_mode_a
                && any_mode_a_draft
                && matches!(
                    arena.speculative_mode.as_str(),
                    "mode_a_split_draft"
                        | "subtractive_seven_octave"
                        | "subtractive_four_octave"
                        | "seven_octave_split_draft_fp32"
                        | "gptq_int4_split_three_bit_core"
                )
                || (all_layers_mode_a
                    && any_mode_a_draft
                    && !has_3d_moe
                    && arena.speculative_mode == "fp8_seven_octave"),
        })
    }
}
