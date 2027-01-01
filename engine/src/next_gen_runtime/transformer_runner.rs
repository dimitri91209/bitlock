// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! End-to-end modular next-generation Vulkan `1.3+` transformer runtime entrypoint
//! (`engine/src/next_gen_runtime/transformer_runner.rs`).
//!
//! Orchestrates model loading, prefill, and eager/graphed/sampled decode loops while delegating
//! configuration/weights (`model_families::config_and_weights`), KV-cache layouts (`kv_cache`),
//! attention mechanisms (`attention`), per-family decoder stacks (`model_families::{standard_decoder,
//! gpt_neox}`), and startup decode graph banks (`model_families::decode_graphs`) to drop-in modules.
//!
//! Used by: `crate::next_gen_runtime::c_abi`, `crate::runtime::model_runner`, CLI subcommands.
//! Calls: `crate::next_gen_runtime::{attention, kv_cache, model_families, embed_and_lm_head,
//!        speculative_burst, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::common::sampling_config::{CheckpointSamplingDefaults, SamplingParams};
use crate::next_gen_runtime::abi::{
    clamp_burst_draft_k_for_remaining, FormatId, NextGenDtype, SpecControlState,
    NEXTGEN_STORAGE_FLAG_COOP_MAT, SPEC_COOLDOWN_PROBE_ACTIVE,
};
use crate::next_gen_runtime::backbone_ops::MoeRouterScoringMode;
use crate::next_gen_runtime::buffer_arena::{LoadedNextGenWeight, NextGenModelArena};
use crate::next_gen_runtime::dispatch_matrix::{record_linear_with_dtype, MatrixDispatchScratch};
use crate::next_gen_runtime::embed_and_lm_head::{
    record_embed_gather_bf16, record_lm_head_exact_funnel_bf16,
    record_lm_head_exact_funnel_topk_bf16, ExactFunnelScratch,
};
use crate::next_gen_runtime::kv_cache::{gather_dense_kv_range, scatter_dense_kv_range};
pub use crate::next_gen_runtime::model_families::config_and_weights::{
    LayerFfnWeights, LayerQkvWeights, NextGenModelConfig, ResolvedLayerWeights,
    ResolvedModelWeights, SharedExpertWeights,
};
use crate::next_gen_runtime::model_families::config_and_weights::{
    build_mrope_chunk_words_with_delta, widen_non_f32_router_biases_at_load,
};
pub use crate::next_gen_runtime::model_families::decode_graphs::CachedDecodeGraphs;
use crate::next_gen_runtime::model_families::{detect_model_family, ModelFamilyKind};
use crate::next_gen_runtime::multimodal_audio::{AudioFrontend, AudioMelInput};
use crate::next_gen_runtime::multimodal_vlm::{VlmFrontend, VlmMediaInput};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::runner_integration::Nvfp4HybridRunnerState;
use crate::next_gen_runtime::prefill_arena::PrefillScratchArena;
use crate::next_gen_runtime::qwen4_config::Qwen4ExpConfig;
use crate::next_gen_runtime::qwen4_layer_dispatch::Qwen4RuntimeState;
use crate::next_gen_runtime::speculative_burst::{
    run_direct_n1_async_ring, select_effective_draft_k_with_cap, SpecControlBuffers,
};
use crate::next_gen_runtime::stochastic_sampling::{
    initialize_stochastic_request_on_gpu, patch_request_max_new_tokens_on_gpu,
    record_sample_logits, record_spec_verify_reject_and_kv_rollback, CachedStochasticDecodeGraphs,
    SampleLogitsPushConstants, SamplerEmitMode, SamplerInputDtype, StochasticSamplingScratch,
    StochasticVerifyPushConstants,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use crate::runtime::model_runner::FinishReason;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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
    /// at burst start and incremented by `lmhead_fp32_argmax_rows_core13` during Draft steps (`0` CPU syncs).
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
    pub moe_shared_gate_buf: VulkanDeviceBuffer,
    /// Optional base word offset inside `spec_bufs.device_buf` holding load-time GPU-copied
    /// `[q_norm_w(64 u32), k_norm_w(64 u32), rms_eps(1 u32), pad(3 u32)]` (132 words/layer)
    /// enabling single-wave fused `rope_split_qkv_cache` (`flags bit1=1`, `0` barriers, `0` LDS).
    pub qk_norm_tail_word_off: Option<u32>,
    pub vlm_frontend: Option<VlmFrontend>,
    pub audio_frontend: Option<AudioFrontend>,
    /// Optional `[base_kv_pos, t0, h0, w0, ...]` buffer for 3D multimodal `M-RoPE` (`mrope_section != [0, 0, 0]`).
    pub mrope_pos_buf: Option<VulkanDeviceBuffer>,
    /// Cumulative `M-RoPE` position delta (`rope_pos = kv_pos + rope_delta`) set after multimodal prefill.
    pub rope_delta: i64,
    /// Optional Argon Strata `NVFP4` CPU + GPU hybrid execution state (`BITLOCK_NVFP4_HYBRID_CPU_GPU=1`).
    pub nvfp4_hybrid: Option<Nvfp4HybridRunnerState>,
    /// Optional autoloaded `qwen4_exp` (`Qwen3.8-Flash-Next-NVFP4`) runtime state (single entrypoint, `#1680`).
    pub qwen4_state: Option<Box<Qwen4RuntimeState>>,
    pub cached_graphs: Option<CachedDecodeGraphs>,
    /// Lazily-allocated GPU stochastic sampling scratch (`None` on pure-greedy runs -> `0` overhead).
    pub stochastic_scratch: Option<StochasticSamplingScratch>,
    /// Lazily-recorded GPU stochastic decode graphs (`None` on pure-greedy runs -> `0` overhead).
    pub cached_stochastic_graphs: Option<CachedStochasticDecodeGraphs>,
    /// Lazily-allocated `--max-memory`-bounded parity-pooled prefill scratch arena (`N_prompt >= 16`,
    /// `Appendix B.3`). Keeps `max_batch_n <= 32` and `ExactFunnelScratch` decoupled and untouched.
    pub prefill_arena: Option<PrefillScratchArena>,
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
    /// command buffers (used by `BitLockModelRunner` for fixed-length parity verification).
    pub fn load_with_eos_override(
        ctx: Arc<NextGenVulkanContext>,
        model_dir: &Path,
        max_seq_len: u32,
        max_batch_n: u32,
        eos_override: Option<u32>,
    ) -> Result<Self, String> {
        if Qwen4ExpConfig::is_qwen4_exp_dir(model_dir) {
            return Self::load_qwen4_exp(ctx, model_dir, max_seq_len, max_batch_n, eos_override);
        }
        let (mut config, root_cfg) = NextGenModelConfig::from_model_dir_with_json(model_dir)?;
        if let Some(eos) = eos_override {
            config.eos_token_id = eos;
        }
        let arena = NextGenModelArena::load_checkpoint(&ctx, model_dir)?;
        let mut resolved = ResolvedModelWeights::resolve(&config, &arena)?;
        widen_non_f32_router_biases_at_load(&ctx, model_dir, &mut resolved)?;
        let vlm_frontend = VlmFrontend::try_load(
            &ctx,
            &arena,
            &root_cfg,
            config.hidden_size,
            config.act_dtype,
        )?;
        let audio_frontend = AudioFrontend::try_load(
            &ctx,
            &arena,
            &root_cfg,
            config.hidden_size,
            config.act_dtype,
        )?;
        // H3: When hardware lacks Tier A CoopMat (`NEXTGEN_STORAGE_FLAG_COOP_MAT == 0`), gate
        // self-speculative decode via roofline-verified Tier B/C register-tiled Verify support
        // (`VulkanExecProfile::supports_tier_bc_register_tiled_speculative`), unlocking 1.5x-2.5x
        // self-speculation on Apple Silicon, RDNA 2, Intel iGPU, and Android while keeping
        // `DirectOnly` formats (`NVFP4`, `Passthrough`) on `N = 1`.
        if resolved.supports_mode_a_speculative
            && (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) == 0
        {
            let tier_bc_spec_ok = !resolved.layers.is_empty()
                && resolved.layers.iter().all(|layer| {
                    let fmt = layer.o_proj.format_id;
                    fmt == FormatId::Passthrough
                        || ctx.profile.supports_tier_bc_register_tiled_speculative(fmt)
                });
            if !tier_bc_spec_ok {
                resolved.supports_mode_a_speculative = false;
            }
        }

        // Ensure scratch buffers can handle N = 32 Verify for dense FP16 (or explicit N >= 32
        // requests) and N = 16 for dense BF16 / MoE until 1.00x-weight-read N=32 Verify lands.
        let has_moe_layers = resolved.layers.iter().any(|l| {
            matches!(
                l.ffn,
                LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
            )
        });
        let effective_max_batch_n = if resolved.supports_mode_a_speculative {
            if config.act_dtype == NextGenDtype::Fp16 && !has_moe_layers {
                max_batch_n.max(32)
            } else {
                max_batch_n.max(16)
            }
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
        let max_moe_inter = resolved
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                LayerFfnWeights::Moe3dSeparate { gate_slab, .. } => {
                    gate_slab.buf1_header.as_ref().map(|h| h.orig_m).or_else(|| gate_slab.orig_shape.get(1).map(|&v| v as u32))
                }
                LayerFfnWeights::Moe3dFused { down_slab, .. } => {
                    down_slab.buf1_header.as_ref().map(|h| h.orig_k).or_else(|| down_slab.orig_shape.get(2).map(|&v| v as u32))
                }
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let eff_inter = config
            .intermediate_size
            .max(config.shared_expert_intermediate_size)
            .max(max_moe_inter);
        let (mm_max_n, mm_max_k, mm_max_m) = {
            let mut mn = 0u32;
            let mut mk = 0u32;
            let mut mm = 0u32;
            if let Some(vc) = config.vision_config {
                let (_np, n_vis, n_vid) = vc.derived_seq_lens();
                mn = mn.max(n_vis).max(n_vid);
                mk = mk.max(vc.vision_hidden_size).max(vc.vision_intermediate_size);
                mm = mm.max(vc.vision_hidden_size).max(vc.vision_intermediate_size);
            }
            if let Some(ac) = config.audio_config {
                mn = mn.max(70).max(ac.audio_max_positions);
                mk = mk.max(ac.audio_hidden_size).max(ac.audio_intermediate_size);
                mm = mm.max(ac.audio_hidden_size).max(ac.audio_intermediate_size);
            }
            (mn, mk, mm)
        };
        let max_k = config
            .hidden_size
            .max(eff_inter)
            .max(config.num_attention_heads * config.head_dim)
            .max(max_conv_k)
            .max(mm_max_k);
        let max_m = config
            .vocab_size
            .max(eff_inter * if has_fused_moe { 2 } else { 1 })
            .max(config.hidden_size)
            .max(config.num_experts)
            .max(max_conv_m)
            .max(mm_max_m);
        let mat_scratch = MatrixDispatchScratch::allocate(
            &ctx,
            max_moe_assign.max(effective_max_batch_n).max(mm_max_n).max(4),
            max_k,
            max_m,
        )?;
        let funnel_scratch =
            ExactFunnelScratch::allocate(&ctx, config.vocab_size, effective_max_batch_n)?;
        let can_fuse_qknorm = ctx.pipeline_cache.storage_profile_suffix() == "full"
            && config.act_dtype == NextGenDtype::Bf16
            && ctx.base_spec.subgroup_size >= 16
            && ctx.base_spec.subgroup_size <= 64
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
        let (spec_bufs, tail_word_off) = SpecControlBuffers::allocate_with_sampling_tail(
            &ctx,
            max_seq_len,
            qk_tail_bytes,
            config.vocab_size,
            arena.lm_head_fiber_perm_buf.is_some(),
        )?;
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
        let elem_bytes: usize = if config.act_dtype == NextGenDtype::Fp32 {
            4
        } else {
            2
        };
        let h_bytes = (n_u * config.hidden_size as usize * elem_bytes).max(256);
        let q_bytes = (n_u * (config.num_attention_heads * config.head_dim) as usize * elem_bytes)
            .max(h_bytes)
            .max(256);
        let kv_step_bytes =
            (n_u * (config.num_key_value_heads * config.head_dim) as usize * elem_bytes).max(256);
        // Reserve 2x + 256 B alignment headroom when Moe3dFused [E, 2*inter, h] is present.
        let mlp_bytes = if has_fused_moe {
            (assign_u * eff_inter as usize * elem_bytes * 2 + 512).max(512)
        } else {
            (assign_u * eff_inter as usize * elem_bytes).max(256)
        };
        let kv_total_bytes = (config.num_hidden_layers as usize)
            .saturating_mul(max_seq_len as usize)
            .saturating_mul((config.num_key_value_heads * config.head_dim) as usize)
            .saturating_mul(elem_bytes)
            .max(4096);
        let moe_router_bytes = (n_u * config.num_experts.max(1) as usize * 4).max(256);
        let moe_ids_bytes = (assign_u * 4).max(256);
        let moe_packed_bytes = (assign_u * 20).max(256);
        let moe_exp_out_bytes = (assign_u * config.hidden_size as usize * elem_bytes).max(256);

        let hidden_a_buf = ctx.allocator.alloc_device_buffer(h_bytes)?;
        let hidden_b_buf = ctx.allocator.alloc_device_buffer(h_bytes)?;
        let q_buf = ctx.allocator.alloc_device_buffer(q_bytes)?;
        let k_buf = ctx.allocator.alloc_device_buffer(kv_step_bytes)?;
        let v_buf = ctx.allocator.alloc_device_buffer(kv_step_bytes)?;
        let qkv_packed_bytes = (n_u
            * ((config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim)
                as usize
            * elem_bytes)
        .max(256);
        let qkv_packed_buf = ctx.allocator.alloc_device_buffer(qkv_packed_bytes)?;
        let mlp_gate_buf = ctx.allocator.alloc_device_buffer(mlp_bytes)?;
        let mlp_up_buf = ctx.allocator.alloc_device_buffer(mlp_bytes)?;
        let mlp_gate_up_bytes = (n_u * eff_inter as usize * elem_bytes * 2).max(256);
        let mlp_gate_up_buf = ctx.allocator.alloc_device_buffer(mlp_gate_up_bytes)?;
        let kv_cache_k = ctx.allocator.alloc_device_buffer(kv_total_bytes)?;
        let kv_cache_v = ctx.allocator.alloc_device_buffer(kv_total_bytes)?;
        let moe_router_logits_buf = ctx.allocator.alloc_device_buffer(moe_router_bytes)?;
        let moe_topk_ids_buf = ctx.allocator.alloc_device_buffer(moe_ids_bytes)?;
        let moe_topk_vals_f32_buf = ctx.allocator.alloc_device_buffer(moe_ids_bytes)?;
        let moe_packed_routes_buf = ctx.allocator.alloc_device_buffer(moe_packed_bytes)?;
        let moe_expert_out_buf = ctx.allocator.alloc_device_buffer(moe_exp_out_bytes)?;
        let moe_shared_out_buf = ctx.allocator.alloc_device_buffer(h_bytes)?;
        let moe_shared_gate_buf = ctx.allocator.alloc_device_buffer((n_u * elem_bytes).max(256))?;

        let mrope_pos_buf = if config.mrope_section != [0, 0, 0] {
            let bytes = ((1 + (effective_max_batch_n as usize).saturating_mul(3)) * 4).max(256);
            Some(ctx.alloc_device_or_uma_buffer(bytes)?)
        } else {
            None
        };

        let has_nvfp4_moe = resolved.layers.iter().any(|l| match &l.ffn {
            LayerFfnWeights::Moe3dSeparate { gate_slab, up_slab, down_slab, .. } => {
                gate_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales
                    && up_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales
                    && down_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales
            }
            LayerFfnWeights::Moe3dFused { gate_up_slab, down_slab, .. } => {
                gate_up_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales
                    && down_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales
            }
            _ => false,
        });
        let nvfp4_hybrid = Nvfp4HybridRunnerState::from_env_and_model(
            resolved.layers.len(),
            config.num_experts,
            has_nvfp4_moe,
        )?;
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
            moe_shared_gate_buf,
            qk_norm_tail_word_off,
            vlm_frontend,
            audio_frontend,
            mrope_pos_buf,
            rope_delta: 0,
            nvfp4_hybrid,
            qwen4_state: None,
            cached_graphs: None,
            stochastic_scratch: None,
            cached_stochastic_graphs: None,
            prefill_arena: None,
            max_seq_len,
            max_batch_n: effective_max_batch_n,
        };
        runner.ensure_cached_decode_graphs()?;
        Ok(runner)
    }

    /// Autoload a `qwen4_exp` (`Qwen3.8-Flash-Next-NVFP4`) checkpoint into the unified
    /// [`NextGenTransformerRunner`] entrypoint without duplicating any weight buffers (`#1680`).
    fn load_qwen4_exp(
        ctx: Arc<NextGenVulkanContext>,
        model_dir: &Path,
        max_seq_len: u32,
        max_batch_n: u32,
        eos_override: Option<u32>,
    ) -> Result<Self, String> {
        let qwen4 = Qwen4RuntimeState::load(Arc::clone(&ctx), model_dir, max_seq_len, max_batch_n, eos_override)?;
        let q4_cfg = &qwen4.config;
        let config = NextGenModelConfig {
            model_type: "qwen4_exp".to_string(),
            text_prefix: "model.language_model".to_string(),
            vocab_size: q4_cfg.vocab_size,
            hidden_size: q4_cfg.hidden_size,
            intermediate_size: q4_cfg.moe_intermediate_size,
            num_hidden_layers: q4_cfg.num_hidden_layers,
            num_attention_heads: 24,
            num_key_value_heads: 2,
            head_dim: 256,
            max_position_embeddings: qwen4.max_seq_len,
            num_experts: q4_cfg.num_experts,
            num_experts_per_tok: q4_cfg.num_experts_per_tok,
            norm_topk_prob: q4_cfg.norm_topk_prob,
            moe_scoring_mode: MoeRouterScoringMode::Softmax,
            moe_n_group: 0,
            moe_topk_group: 0,
            moe_group_sum_top2: false,
            routed_scaling_factor_bits: 1.0f32.to_bits(),
            shared_expert_intermediate_size: q4_cfg.shared_expert_intermediate_size,
            tie_word_embeddings: false,
            eos_token_id: q4_cfg.special_tokens.eos_token_id,
            rms_norm_eps_bits: q4_cfg.rms_norm_eps_f32_bits,
            rope_theta_bits: 10_000_000.0f32.to_bits(),
            act_dtype: NextGenDtype::Bf16,
            use_parallel_residual: false,
            rotary_dim: 64,
            mrope_section: [11, 11, 10],
            mrope_interleaved: true,
            hidden_act: "silu".to_string(),
            is_universal_vlm: false,
            is_universal_audio: false,
            vision_config: None,
            audio_config: None,
            sampling_defaults: q4_cfg.sampling_defaults.clone(),
        };
        let arena_meta = NextGenModelArena {
            is_nextgen_quantized: qwen4.arena.is_nextgen_quantized,
            speculative_mode: qwen4.arena.speculative_mode.clone(),
            total_file_bytes: qwen4.arena.total_file_bytes,
            vram_weight_bytes: qwen4.arena.vram_weight_bytes,
            weights: std::collections::HashMap::new(),
            shared_column_shifts: std::collections::HashMap::new(),
            contiguous_gate_up_slabs: std::collections::HashMap::new(),
            lm_head_fiber_perm_buf: None,
            lm_head_fiber_perm_host: None,
        };
        let final_norm_stub = Arc::new(LoadedNextGenWeight {
            logical_name: "qwen4_final_hc_norm".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![q4_cfg.hidden_size as usize],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::clone(&qwen4.final_hc.hc_norm),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        });
        let resolved = ResolvedModelWeights {
            embed_tokens: Arc::clone(&qwen4.embed_tokens),
            final_norm: final_norm_stub,
            final_norm_bias: None,
            lm_head: Arc::clone(&qwen4.lm_head),
            layers: Vec::new(),
            conv_weights: Vec::new(),
            supports_mode_a_speculative: false,
        };
        let mat_scratch = MatrixDispatchScratch::allocate(&ctx, 1, 64, 1)?;
        let funnel_scratch = ExactFunnelScratch::allocate(&ctx, 1, 1)?;
        let spec_bufs = SpecControlBuffers::allocate(&ctx, 16)?;
        let stub_buf = |ctx: &NextGenVulkanContext| ctx.allocator.alloc_device_buffer(256);
        let eff_seq = qwen4.max_seq_len;
        let eff_batch = qwen4.max_batch_n;
        Ok(Self {
            ctx: Arc::clone(&ctx),
            config,
            arena: arena_meta,
            resolved,
            mat_scratch,
            funnel_scratch,
            spec_bufs,
            draft_pos_buf: stub_buf(&ctx)?,
            hidden_a_buf: stub_buf(&ctx)?,
            hidden_b_buf: stub_buf(&ctx)?,
            q_buf: stub_buf(&ctx)?,
            k_buf: stub_buf(&ctx)?,
            v_buf: stub_buf(&ctx)?,
            qkv_packed_buf: stub_buf(&ctx)?,
            mlp_gate_buf: stub_buf(&ctx)?,
            mlp_up_buf: stub_buf(&ctx)?,
            mlp_gate_up_buf: stub_buf(&ctx)?,
            kv_cache_k: stub_buf(&ctx)?,
            kv_cache_v: stub_buf(&ctx)?,
            moe_router_logits_buf: stub_buf(&ctx)?,
            moe_topk_ids_buf: stub_buf(&ctx)?,
            moe_topk_vals_f32_buf: stub_buf(&ctx)?,
            moe_packed_routes_buf: stub_buf(&ctx)?,
            moe_expert_out_buf: stub_buf(&ctx)?,
            moe_shared_out_buf: stub_buf(&ctx)?,
            moe_shared_gate_buf: stub_buf(&ctx)?,
            qk_norm_tail_word_off: None,
            vlm_frontend: None,
            audio_frontend: None,
            mrope_pos_buf: None,
            rope_delta: 0,
            nvfp4_hybrid: None,
            qwen4_state: Some(Box::new(qwen4)),
            cached_graphs: None,
            stochastic_scratch: None,
            cached_stochastic_graphs: None,
            prefill_arena: None,
            max_seq_len: eff_seq,
            max_batch_n: eff_batch,
        })
    }

    /// Return the checkpoint's resolved 4-tier [`CheckpointSamplingDefaults`].
    #[inline]
    pub fn sampling_defaults(&self) -> &CheckpointSamplingDefaults {
        &self.config.sampling_defaults
    }

    /// Lazily allocate the `--max-memory`-bounded parity-pooled [`PrefillScratchArena`] on first
    /// `N_prompt >= 16` call (`Appendix B.3`), leaving `max_batch_n <= 32` and `ExactFunnelScratch`
    /// completely untouched.
    pub fn ensure_prefill_arena(
        &mut self,
        requested_tokens: u32,
    ) -> Result<&mut PrefillScratchArena, String> {
        if self.prefill_arena.is_none() {
            const SAFETY_MARGIN_BYTES: u64 = 512 * 1024 * 1024;
            let (free_vram, total_vram) = (
                self.ctx
                    .caps
                    .memory_types
                    .device_local_heap_bytes
                    .saturating_sub(self.ctx.allocator.vram_allocated_bytes()),
                self.ctx.caps.memory_types.device_local_heap_bytes,
            );
            let avail_vram = free_vram.saturating_sub(SAFETY_MARGIN_BYTES);
            let bytes_per_tok = PrefillScratchArena::estimate_bytes_per_token(&self.config);
            let default_window = if total_vram >= 24u64 * 1024 * 1024 * 1024 {
                2048u32
            } else {
                1024u32
            };
            let max_window = default_window.min(self.max_seq_len.max(64));
            let chunk_tokens = PrefillScratchArena::choose_chunk_tokens(
                avail_vram,
                bytes_per_tok,
                max_window,
            )
            .max(requested_tokens.min(64));
            let arena = PrefillScratchArena::allocate(&self.ctx, &self.config, chunk_tokens)?;
            self.prefill_arena = Some(arena);
        }
        Ok(self.prefill_arena.as_mut().unwrap())
    }

    /// Lazily allocate GPU stochastic sampling scratch buffers on the first non-greedy request
    /// (`0` VRAM and `0` pipeline compilations on pure-greedy runs).
    pub fn ensure_stochastic_sampling_scratch(&mut self) -> Result<(), String> {
        if self.stochastic_scratch.is_some() {
            return Ok(());
        }
        let vocab = self.config.vocab_size;
        let perm_host = self.arena.lm_head_fiber_perm_host.as_deref();
        let max_draft_k = if self.resolved.supports_mode_a_speculative {
            self.max_batch_n.saturating_sub(1)
        } else {
            0
        };
        let scratch = StochasticSamplingScratch::allocate(
            &self.ctx,
            vocab,
            max_draft_k,
            perm_host,
        )?;
        self.stochastic_scratch = Some(scratch);
        Ok(())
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
        self.record_forward_pass_for_mode(
            rec,
            token_ids_buf,
            aux_word_offset,
            n,
            is_mode_a_draft,
            false,
            pos_override,
        )
    }

    /// Same as [`Self::record_forward_pass`], selecting stochastic unseen-witness `ExactFunnel` /
    /// `FlashProve` top-`K` lower-bound pruning when `is_stochastic == true`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_forward_pass_for_mode(
        &mut self,
        rec: &mut NextGenCommandRecorder<'_>,
        token_ids_buf: BufferBinding,
        aux_word_offset: u32,
        n: u32,
        is_mode_a_draft: bool,
        is_stochastic: bool,
        pos_override: Option<u32>,
    ) -> Result<(), String> {
        self.mat_scratch.clear_stage_a_cache();

        // 1. Token embedding gather (`embed_bf16_chained_popcount_gather_core13.comp`, always exact Buffer 1 + Buffer 2) -> hidden_a_buf.
        record_embed_gather_bf16(
            &self.ctx,
            rec,
            &self.resolved.embed_tokens,
            token_ids_buf,
            aux_word_offset,
            BufferBinding::whole(&self.hidden_a_buf),
            n,
        )?;
        self.record_decoder_and_head_for_mode(rec, n, is_mode_a_draft, is_stochastic, pos_override)
    }

    /// Execute the decoder stack + final norm starting from `self.hidden_a_buf` into
    /// `self.hidden_b_buf`, routing cleanly to the active drop-in model-family decoder stack.
    fn record_decoder_stack(
        &mut self,
        rec: &mut NextGenCommandRecorder<'_>,
        n: u32,
        is_mode_a_draft: bool,
        pos_override: Option<u32>,
        seq_pos_binding: BufferBinding,
    ) -> Result<(), String> {
        self.mat_scratch.clear_stage_a_cache();

        match detect_model_family(None, &self.config.model_type) {
            ModelFamilyKind::GptNeoX => {
                self.record_gpt_neox_decoder_stack(rec, n, is_mode_a_draft, pos_override, seq_pos_binding)?;
            }
            ModelFamilyKind::StandardDecoder | ModelFamilyKind::Qwen4Hybrid => {
                self.record_standard_decoder_stack(rec, n, is_mode_a_draft, pos_override, seq_pos_binding)?;
            }
        }
        Ok(())
    }

    /// Execute final `lm_head` on the first `n` rows of `self.hidden_b_buf` into
    /// `self.funnel_scratch.draft_logits_buf` (and `argmax_tokens_buf` under greedy ExactFunnel).
    fn record_lm_head_for_mode(
        &mut self,
        rec: &mut NextGenCommandRecorder<'_>,
        n: u32,
        is_mode_a_draft: bool,
        is_stochastic: bool,
        seq_pos_binding: BufferBinding,
    ) -> Result<(), String> {
        let act_dtype = self.config.act_dtype;
        // 4. Final `lm_head`:
        //    - Mode-A Draft: Pass-1 Buffer-1-only draft logits into `funnel_scratch.draft_logits_buf`.
        //    - Quantized with `BUF1_FLAG_HAS_FUNNEL_NORMS`: greedy top-1 or
        //      stochastic unseen-witness top-`K` `ExactFunnel` (Pass-1/2/3).
        //    - Otherwise (Passthrough / no funnel norms): full linear `lm_head` -> `FP32` logits.
        self.mat_scratch.clear_stage_a_cache();
        let has_funnel = self.use_exact_funnel();
        if is_mode_a_draft {
            let draft_out_dtype = if self.use_bf16_draft_lm_head() {
                NextGenDtype::Bf16
            } else if self.use_fp16_stochastic_draft_lm_head() {
                NextGenDtype::Fp16
            } else {
                NextGenDtype::Fp32
            };
            record_linear_with_dtype(
                &self.ctx,
                rec,
                &mut self.mat_scratch,
                &self.resolved.lm_head,
                BufferBinding::whole(&self.hidden_b_buf),
                None,
                BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                n,
                true,
                act_dtype,
                draft_out_dtype,
            )?;
        } else if has_funnel {
            if is_stochastic {
                record_lm_head_exact_funnel_topk_bf16(
                    &self.ctx,
                    rec,
                    &mut self.mat_scratch,
                    &self.funnel_scratch,
                    &self.resolved.lm_head,
                    BufferBinding::whole(&self.hidden_b_buf),
                    BufferBinding::whole(&self.spec_bufs.device_buf),
                    self.spec_bufs.sampling_ctrl_word_off,
                    n,
                )?;
            } else {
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
            }
        } else {
            record_linear_with_dtype(
                &self.ctx,
                rec,
                &mut self.mat_scratch,
                &self.resolved.lm_head,
                BufferBinding::whole(&self.hidden_b_buf),
                None,
                BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                n,
                false,
                act_dtype,
                NextGenDtype::Fp32,
            )?;
        }
        Ok(())
    }

    /// Execute the decoder stack + final norm + `lm_head` starting from `self.hidden_a_buf`,
    /// routing cleanly to the active drop-in model-family decoder stack.
    fn record_decoder_and_head_for_mode(
        &mut self,
        rec: &mut NextGenCommandRecorder<'_>,
        n: u32,
        is_mode_a_draft: bool,
        is_stochastic: bool,
        pos_override: Option<u32>,
    ) -> Result<(), String> {
        // Draft steps read/advance `draft_pos_buf` (`kv_len + d`); Verify/Direct read `SpecControlState.kv_len`.
        let seq_pos_binding = if is_mode_a_draft {
            BufferBinding::whole(&self.draft_pos_buf)
        } else {
            BufferBinding::whole(&self.spec_bufs.device_buf)
        };
        self.record_decoder_stack(rec, n, is_mode_a_draft, pos_override, seq_pos_binding)?;
        self.record_lm_head_for_mode(rec, n, is_mode_a_draft, is_stochastic, seq_pos_binding)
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
        self.prefill_prompt_from_pos_with_logits(prompt_ids, start_kv_pos, false)
            .map(|(tok, _)| tok)
    }

    /// Run prompt prefill starting at `start_kv_pos`, optionally copying out the exact full-vocab
    /// `f32` logits for the final prompt token (`0` extra overhead when `return_first_logits == false`).
    pub fn prefill_prompt_from_pos_with_logits(
        &mut self,
        prompt_ids: &[u32],
        start_kv_pos: u32,
        return_first_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), String> {
        self.prefill_prompt_from_pos_with_media(
            prompt_ids,
            start_kv_pos,
            return_first_logits,
            None,
            None,
            None,
        )
    }

    /// Prefill `prompt_ids` starting at `start_kv_pos` with optional real multimodal payloads
    /// (`vlm_media`, `audio_mel`) and optional dynamic 3D `M-RoPE` `(t, h, w)` coordinates.
    /// Multi-turn media injection is supported whenever `vlm_media` or `audio_mel` is supplied,
    /// including follow-up turns at `start_kv_pos > 0`.
    pub fn prefill_prompt_from_pos_with_media(
        &mut self,
        prompt_ids: &[u32],
        start_kv_pos: u32,
        return_first_logits: bool,
        vlm_media: Option<&VlmMediaInput>,
        audio_mel: Option<&AudioMelInput>,
        mrope_positions: Option<&[[u32; 3]]>,
    ) -> Result<(u32, Option<Vec<f32>>), String> {
        self.prefill_prompt_from_pos_with_media_impl(
            prompt_ids,
            start_kv_pos,
            return_first_logits,
            false,
            vlm_media,
            audio_mel,
            mrope_positions,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_prompt_from_pos_with_media_impl(
        &mut self,
        prompt_ids: &[u32],
        start_kv_pos: u32,
        return_first_logits: bool,
        gpu_stochastic: bool,
        vlm_media: Option<&VlmMediaInput>,
        audio_mel: Option<&AudioMelInput>,
        mrope_positions: Option<&[[u32; 3]]>,
    ) -> Result<(u32, Option<Vec<f32>>), String> {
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
        let mut chunk_max = (self.max_batch_n as usize).max(1);
        if !self.ctx.profile.can_use_tier_a_int8() {
            // Bound Tier B (OpSDot) and Tier C (Core 1.3) single-submission prefill chunks well
            // under Linux `amdgpu` / Windows `2.0s` compute-ring TDR limits while keeping
            // `chunk_max >= 16` so universal FlashAttention-2 (`attn_flash_gqa_*`) stays active.
            let tier_bc_tdr_cap =
                if self.ctx.profile.decode_tier == crate::backends::vulkan::device_caps::VulkanTier::TierB {
                    32usize
                } else {
                    16usize
                };
            chunk_max = chunk_max.min(tier_bc_tdr_cap);
        }
        if !self.arena.is_nextgen_quantized && self.arena.vram_weight_bytes > 0 {
            // Dynamically bound verbatim Passthrough prefill work per `vkQueueSubmit` based on
            // weight footprint so large unquantized checkpoints (e.g. 16 GiB Qwen3-8B) stay well
            // under Linux `amdgpu`'s compute-ring lockup timeout while preserving bit-exact KV state.
            const TARGET_PASSTHROUGH_BYTES_PER_TILE_SUBMIT: u64 = 16 * 1024 * 1024 * 1024;
            let passthrough_chunk =
                if self.arena.vram_weight_bytes > 20 * 1024 * 1024 * 1024 {
                    4usize
                } else {
                    let max_tiles = (TARGET_PASSTHROUGH_BYTES_PER_TILE_SUBMIT
                        / self.arena.vram_weight_bytes)
                        .clamp(1, 8) as usize;
                    max_tiles * 16
                };
            chunk_max = chunk_max.min(passthrough_chunk);
        }
        let tok_buf_bytes = (prompt_ids.len().min(chunk_max) * 4).max(256);
        let use_prefill_arena_tok = prompt_ids.len() >= 16 || self.prefill_arena.is_some();
        if use_prefill_arena_tok {
            let _ = self.ensure_prefill_arena(prompt_ids.len().min(chunk_max) as u32)?;
        }
        let mut temp_tok_dev: Option<VulkanDeviceBuffer> = if !use_prefill_arena_tok {
            Some(self.ctx.alloc_device_or_uma_buffer(tok_buf_bytes)?)
        } else {
            None
        };

        let use_gpu_argmax =
            self.use_exact_funnel() || self.arena.lm_head_fiber_perm_buf.is_some();
        let need_full_exact_logits = return_first_logits && self.use_exact_funnel();
        if let Some(coords) = mrope_positions {
            if let Some(max_coord) = coords.iter().map(|&[t, h, w]| t.max(h).max(w)).max() {
                self.rope_delta =
                    (max_coord as i64 + 1) - (start_kv_pos as i64 + prompt_ids.len() as i64);
            }
        } else if start_kv_pos == 0 {
            self.rope_delta = 0;
        }
        let mut offset = 0usize;
        while offset < prompt_ids.len() {
            let chunk_end = (offset + chunk_max).min(prompt_ids.len());
            let chunk = &prompt_ids[offset..chunk_end];
            let n = chunk.len() as u32;
            let pos = start_kv_pos + (offset as u32);
            let is_last_chunk = chunk_end == prompt_ids.len();

            if let Some(ref mut pf_arena) = self.prefill_arena {
                self.ctx.upload_into_device_mut(
                    &mut pf_arena.prefill_tok_dev,
                    0,
                    bytemuck::cast_slice(chunk),
                )?;
            } else if let Some(ref mut tmp_tok) = temp_tok_dev {
                self.ctx
                    .upload_into_device_mut(tmp_tok, 0, bytemuck::cast_slice(chunk))?;
            }
            if let Some(ref mut mp_buf) = self.mrope_pos_buf {
                let mrope_words = build_mrope_chunk_words_with_delta(
                    pos,
                    n,
                    offset,
                    mrope_positions,
                    self.rope_delta,
                );
                self.ctx
                    .upload_into_device_mut(mp_buf, 0, bytemuck::cast_slice(&mrope_words))?;
            }
            let has_real_media = vlm_media.is_some() || audio_mel.is_some();
            let run_vlm = self.vlm_frontend.is_some()
                && (vlm_media.is_some() || (!has_real_media && start_kv_pos == 0 && prompt_ids.len() > 1));
            let run_aud = self.audio_frontend.is_some()
                && (audio_mel.is_some() || (!has_real_media && start_kv_pos == 0 && prompt_ids.len() > 1));
            let run_mm = offset == 0 && (run_vlm || run_aud);
            if run_mm {
                // Upload frontend inputs prior to opening `rec` so `embed_bf16_chained_popcount_gather_core13`, multimodal
                // encoder frontends, and decoder layers record into a single command buffer with
                // zero intermediate `emb_graph` or frontend `submit_and_wait` stalls.
                if run_vlm {
                    if let Some(vlm) = &self.vlm_frontend {
                        vlm.upload_prefill_inputs(&self.ctx, prompt_ids[0], vlm_media)?;
                    }
                }
                if run_aud {
                    if let Some(aud) = &self.audio_frontend {
                        aud.upload_prefill_inputs(&self.ctx, prompt_ids[0], audio_mel)?;
                    }
                }
            }
            let tok_binding = if let Some(ref pf_arena) = self.prefill_arena {
                BufferBinding::whole(&pf_arena.prefill_tok_dev)
            } else {
                BufferBinding::whole(temp_tok_dev.as_ref().unwrap())
            };
            let ctx = Arc::clone(&self.ctx);
            let mut rec = ctx.begin_recording(true)?;
            self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, true);
            let seq_pos_binding = BufferBinding::whole(&self.spec_bufs.device_buf);
            self.mat_scratch.clear_stage_a_cache();
            record_embed_gather_bf16(
                &self.ctx,
                &mut rec,
                &self.resolved.embed_tokens,
                tok_binding,
                0,
                BufferBinding::whole(&self.hidden_a_buf),
                n,
            )?;
            if run_mm {
                if run_vlm {
                    if let Some(vlm) = &self.vlm_frontend {
                        vlm.record_prefill_frontend(
                            &self.ctx,
                            &mut rec,
                            &mut self.mat_scratch,
                            BufferBinding::whole(&self.hidden_a_buf),
                            n,
                        )?;
                    }
                }
                if run_aud {
                    if let Some(aud) = &self.audio_frontend {
                        aud.record_prefill_frontend(
                            &self.ctx,
                            &mut rec,
                            &mut self.mat_scratch,
                            BufferBinding::whole(&self.hidden_a_buf),
                            n,
                        )?;
                    }
                }
            }
            self.record_decoder_stack(&mut rec, n, false, Some(pos), seq_pos_binding)?;

            // Non-last prefill chunks only populate KV cache (`lm_head` outputs would be discarded).
            // On the final chunk, copy the last prompt token's hidden row to slot 0 so `lm_head`
            // evaluates strictly `head_n = 1` token (bit-identical, zero wasted vocab compute).
            let head_n = if is_last_chunk {
                let elem_bytes: u64 = if self.config.act_dtype == NextGenDtype::Fp32 {
                    4
                } else {
                    2
                };
                let row_bytes = (self.config.hidden_size as u64) * elem_bytes;
                let can_compact_last_row = n > 1
                    && (self.config.act_dtype == NextGenDtype::Fp32
                        || (self.config.hidden_size & 1) == 0);
                if can_compact_last_row {
                    rec.compute_to_transfer_barrier();
                    rec.copy_buffer(
                        self.hidden_b_buf.raw_buffer(),
                        self.hidden_b_buf.raw_buffer(),
                        ((n as u64) - 1) * row_bytes,
                        0,
                        row_bytes,
                    );
                    rec.transfer_to_compute_barrier();
                    1u32
                } else {
                    n
                }
            } else {
                0u32
            };
            if is_last_chunk {
                self.record_lm_head_for_mode(&mut rec, head_n, false, gpu_stochastic, seq_pos_binding)?;
            }
            if is_last_chunk && gpu_stochastic {
                let vocab = self.config.vocab_size;
                let last_row_idx = head_n.saturating_sub(1);
                let scratch = self.stochastic_scratch.as_ref().ok_or_else(|| {
                    "stochastic_scratch must be allocated before stochastic prefill".to_string()
                })?;
                let sample_pc = SampleLogitsPushConstants {
                    vocab_size: vocab,
                    raw_row_stride_u32: vocab,
                    raw_base_word_off: last_row_idx.saturating_mul(vocab),
                    q30_row_stride_u32: vocab,
                    q30_base_word_off: 0,
                    sampling_ctrl_word_off: self.spec_bufs.sampling_ctrl_word_off,
                    out_token_word_off: 0,
                    draft_step: 0,
                    target_seq_pos_plus_one: 0,
                };
                record_sample_logits(
                    &self.ctx,
                    &mut rec,
                    SamplerInputDtype::Fp32,
                    self.arena
                        .lm_head_fiber_perm_buf
                        .as_deref()
                        .map(BufferBinding::whole),
                    SamplerEmitMode::VerifyQ30,
                    BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                    scratch.logit_bias_binding(),
                    scratch.recent_counts_binding(),
                    BufferBinding::whole(&scratch.target_probs_q30_buf),
                    seq_pos_binding,
                    None,
                    &sample_pc,
                    1,
                )?;
                let verify_pc = StochasticVerifyPushConstants {
                    vocab_size: vocab,
                    row_stride_u32: vocab,
                    burst_draft_k: 0,
                    max_ring_tokens: self.spec_bufs.max_output_tokens,
                    sampling_ctrl_word_off: self.spec_bufs.sampling_ctrl_word_off,
                    threshold_cfg_packed: 0,
                    gdn_conv_parity_word_off: 0,
                    reserved_zero: 0,
                };
                record_spec_verify_reject_and_kv_rollback(
                    &self.ctx,
                    &mut rec,
                    BufferBinding::whole(&scratch.target_probs_q30_buf),
                    None,
                    scratch.recent_counts_binding(),
                    scratch.inv_fiber_perm_binding(),
                    &self.spec_bufs,
                    &verify_pc,
                )?;
            } else if is_last_chunk && use_gpu_argmax && !self.use_exact_funnel() {
                self.record_argmax_f32_rows(
                    &mut rec,
                    BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
                    0,
                    head_n,
                    false,
                    None,
                )?;
            }
            let mut _temp_full_surv_buf: Option<VulkanDeviceBuffer> = None;
            if is_last_chunk && need_full_exact_logits {
                // ExactFunnel/FlashProve only write exact logits on survivor rows; when the caller
                // explicitly requests full-vocab first-step logits (`return_first_logits == true`),
                // overwrite `draft_logits_buf` with one exact full `lm_head` pass (0 cost otherwise).
                // Format-2 `BUF1_FLAG_PLANE_A_IS_S8` `lm_head` tensors are decoded by
                // `lmhead_bf16_funnel_pass3_exact_survivors_core13` (Format-2 `lm_head` ExactFunnel).
                rec.compute_barrier();
                self.mat_scratch.clear_stage_a_cache();
                let s8_lm_head_b1 = self.resolved.lm_head.buf1_header.filter(|h| {
                    h.format_id == FormatId::Bf16ChainedPopcount12OctDirect.as_u32()
                        && (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_S8) != 0
                });
                if let Some(b1) = s8_lm_head_b1 {
                    let vocab = b1.orig_m;
                    let slot_stride = vocab.saturating_add(16);
                    let total_words = if (2..=32).contains(&head_n) {
                        16usize + (slot_stride as usize) + 16 + (vocab as usize)
                    } else {
                        16usize + 16 + (vocab as usize)
                    };
                    let mut surv_words = vec![0u32; total_words];
                    surv_words[16 + 4] = vocab;
                    for row_idx in 0..vocab {
                        surv_words[16 + 16 + (row_idx as usize)] = row_idx;
                    }
                    if (2..=32).contains(&head_n) {
                        let last_tok_bit = 1u32 << (head_n - 1);
                        let mask_base = 16 + (slot_stride as usize) + 16;
                        for row_idx in 0..vocab {
                            surv_words[mask_base + (row_idx as usize)] = last_tok_bit;
                        }
                    }
                    let surv_buf = self
                        .ctx
                        .allocator
                        .alloc_device_buffer((total_words * 4).max(256))?;
                    self.ctx
                        .upload_into_device(&surv_buf, 0, bytemuck::cast_slice(&surv_words))?;

                    let shift_binding = self
                        .resolved
                        .lm_head
                        .column_shift_buf
                        .as_deref()
                        .map(BufferBinding::whole);
                    let (act_b1_off, act_xt_off) =
                        crate::next_gen_runtime::dispatch_matrix::record_stage_a_bf16(
                            &self.ctx,
                            &mut rec,
                            &mut self.mat_scratch,
                            BufferBinding::whole(&self.hidden_b_buf),
                            shift_binding,
                            head_n,
                            b1.orig_k,
                            false,
                            false,
                        )?;
                    let mut pc_p3 = crate::next_gen_runtime::abi::MatrixPushConstants::from_headers(
                        &b1,
                        self.resolved.lm_head.buf2_header.as_ref(),
                        head_n,
                        self.config.act_dtype,
                        NextGenDtype::Fp32,
                    );
                    pc_p3.act_b1_or_rem_u32 = act_b1_off;
                    pc_p3.act_xt_u32 = act_xt_off;
                    pc_p3.num_experts_or_survivors = slot_stride;
                    pc_p3.flags |= crate::next_gen_runtime::abi::PC_FLAG_IS_FUNNEL_PASS3;
                    let max_wg_invocations =
                        self.ctx.caps.max_compute_work_group_invocations.max(64);
                    let p3_wg = self
                        .ctx
                        .base_spec
                        .subgroup_size
                        .saturating_mul(4)
                        .clamp(64, 128)
                        .min(max_wg_invocations);
                    let p3_lease = self.mat_scratch.lease_kulisch_lane(0);
                    pc_p3.flags &= !crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1;
                    pc_p3.flags |=
                        p3_lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1);
                    let p3_pipe = self.ctx.load_pipeline(
                        "lmhead_bf16_funnel_pass3_exact_survivors_core13",
                        crate::next_gen_runtime::abi::NextGenLayoutKind::LayoutE,
                        Some(p3_wg),
                    )?;
                    let w2_binding = self
                        .resolved
                        .lm_head
                        .weight_buf2
                        .as_deref()
                        .map(BufferBinding::whole)
                        .unwrap_or_else(|| self.ctx.dummy_binding());
                    let p3_bindings = [
                        BufferBinding::whole(&self.resolved.lm_head.weight_buf1),
                        w2_binding,
                        BufferBinding::whole(&self.mat_scratch.sliced_act_buf),
                        self.ctx.dummy_binding(),
                        BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                        BufferBinding::whole(&surv_buf),
                        p3_lease.producer_binding,
                    ];
                    rec.compute_barrier();
                    rec.dispatch(&p3_pipe, &p3_bindings, &pc_p3, vocab, 1, 1)?;
                    rec.compute_to_indirect_barrier();
                    let cold_p3_pipe = self.ctx.load_pipeline(
                        "lmhead_bf16_funnel_pass3_kulisch_cold_core13",
                        crate::next_gen_runtime::abi::NextGenLayoutKind::LayoutB,
                        Some(64u32.min(max_wg_invocations)),
                    )?;
                    let cold_p3_bindings = [
                        BufferBinding::whole(&self.resolved.lm_head.weight_buf1),
                        w2_binding,
                        BufferBinding::whole(&self.mat_scratch.sliced_act_buf),
                        self.ctx.dummy_binding(),
                        BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                        p3_lease.worklist_binding,
                    ];
                    rec.dispatch_indirect(
                        &cold_p3_pipe,
                        &cold_p3_bindings,
                        &pc_p3,
                        p3_lease.indirect_buffer,
                        p3_lease.indirect_offset,
                    )?;
                    rec.compute_and_indirect_read_to_compute_barrier();
                    _temp_full_surv_buf = Some(surv_buf);
                } else {
                    record_linear_with_dtype(
                        &self.ctx,
                        &mut rec,
                        &mut self.mat_scratch,
                        &self.resolved.lm_head,
                        BufferBinding::whole(&self.hidden_b_buf),
                        None,
                        BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                        head_n,
                        false,
                        self.config.act_dtype,
                        NextGenDtype::Fp32,
                    )?;
                }
            }
            let graph = rec.finish()?;
            self.ctx.submit_and_wait(&graph)?;

            if is_last_chunk {
                if gpu_stochastic {
                    let shadow = self.spec_bufs.read_shadow()?;
                    return Ok((shadow.draft_tokens[0], None));
                }
                let vocab = self.config.vocab_size as usize;
                let last_row_off = ((head_n as usize) - 1) * vocab * 4;
                if use_gpu_argmax {
                    let token_bytes = self.ctx.download_from_device(
                        &self.funnel_scratch.argmax_tokens_buf,
                        ((head_n as u64) - 1) * 4,
                        4,
                    )?;
                    let token_ids: &[u32] = bytemuck::cast_slice(&token_bytes);
                    let first_logits = if return_first_logits {
                        let raw = self.ctx.download_from_device(
                            &self.funnel_scratch.draft_logits_buf,
                            last_row_off as u64,
                            vocab * 4,
                        )?;
                        let bits: &[u32] = bytemuck::cast_slice(&raw);
                        if let Some(perm) = self.arena.lm_head_fiber_perm_host.as_deref() {
                            let mut unpermuted = vec![0.0f32; vocab];
                            for (row_idx, &bit_val) in bits.iter().enumerate() {
                                let orig_tok = perm.get(row_idx).copied().unwrap_or(row_idx as u32) as usize;
                                if orig_tok < vocab {
                                    unpermuted[orig_tok] = f32::from_bits(bit_val);
                                }
                            }
                            Some(unpermuted)
                        } else {
                            Some(bits.iter().map(|&b| f32::from_bits(b)).collect())
                        }
                    } else {
                        None
                    };
                    return Ok((token_ids[0], first_logits));
                }
                let raw = self.ctx.download_from_device(
                    &self.funnel_scratch.draft_logits_buf,
                    last_row_off as u64,
                    vocab * 4,
                )?;
                let logits_u32: &[u32] = bytemuck::cast_slice(&raw);
                let first_tok = Self::argmax_f32_bits(logits_u32);
                let first_logits = if return_first_logits {
                    Some(logits_u32.iter().map(|&b| f32::from_bits(b)).collect())
                } else {
                    None
                };
                return Ok((first_tok, first_logits));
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
        self.generate_greedy_eager_with_logits(prompt_ids, max_new_tokens, false)
            .map(|(toks, tok_s, _)| (toks, tok_s))
    }

    /// Like [`Self::generate_greedy_eager`], optionally returning exact full-vocab `f32` logits
    /// for the first generated token (zero overhead when `return_first_logits == false`).
    pub fn generate_greedy_eager_with_logits(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        return_first_logits: bool,
    ) -> Result<(Vec<u32>, f64, Option<Vec<f32>>), String> {
        if let Some(ref mut q4) = self.qwen4_state {
            if return_first_logits {
                if prompt_ids.is_empty() {
                    return Err("prompt_ids cannot be empty".to_string());
                }
                q4.reset_state()?;
                let mut prev = [-1i64, -1i64];
                let mut last_pred = 0u32;
                let mut first_logits = Vec::new();
                for (idx, &tok) in prompt_ids.iter().enumerate() {
                    if idx + 1 == prompt_ids.len() {
                        let (pred, lg) = q4.decode_next_token_logits(tok, prev, idx as u32)?;
                        last_pred = pred;
                        first_logits = lg;
                    } else {
                        last_pred = q4.decode_next_token_greedy(tok, prev, idx as u32)?;
                    }
                    prev = [prev[1], tok as i64];
                }
                let mut generated = Vec::with_capacity(max_new_tokens as usize);
                let t_start = std::time::Instant::now();
                let mut cur_tok = last_pred;
                let mut pos = prompt_ids.len() as u32;
                for _ in 0..max_new_tokens {
                    generated.push(cur_tok);
                    if cur_tok == q4.config.special_tokens.eos_token_id {
                        break;
                    }
                    let next_tok = q4.decode_next_token_greedy(cur_tok, prev, pos)?;
                    prev = [prev[1], cur_tok as i64];
                    cur_tok = next_tok;
                    pos += 1;
                }
                let elapsed = t_start.elapsed().as_secs_f64();
                let tok_s = if elapsed > 0.0 { generated.len() as f64 / elapsed } else { 0.0 };
                return Ok((generated, tok_s, Some(first_logits)));
            }
            let (toks, tok_s) = q4.prefill_and_generate_greedy(prompt_ids, max_new_tokens)?;
            return Ok((toks, tok_s, None));
        }
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0, None));
        }
        let mut generated = Vec::with_capacity(max_new_tokens as usize);
        let (first_tok, first_logits) =
            self.prefill_prompt_from_pos_with_logits(prompt_ids, 0, return_first_logits)?;
        generated.push(first_tok);
        if max_new_tokens == 1 {
            return Ok((generated, 0.0, first_logits));
        }

        let mut kv_pos = prompt_ids.len() as u32;
        let mut cur_tok = first_tok;
        let tok_dev = self.ctx.allocator.alloc_device_buffer(256)?;
        let mut io_host = self.ctx.allocator.alloc_host_visible_buffer(256)?;

        let t0 = std::time::Instant::now();
        let mut decode_steps: u32 = 0;

        while (generated.len() as u32) < max_new_tokens {
            self.upload_eager_decode_mrope_pos(kv_pos)?;
            io_host.write_host_bytes(bytemuck::bytes_of(&cur_tok))?;
            let ctx = Arc::clone(&self.ctx);
            let mut rec = ctx.begin_recording(true)?;
            self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, false);
            rec.copy_buffer(io_host.raw_buffer(), tok_dev.raw_buffer(), 0, 0, 4);
            rec.transfer_to_compute_barrier();
            self.record_forward_pass(
                &mut rec,
                BufferBinding::whole(&tok_dev),
                0,
                1,
                false,
                Some(kv_pos),
            )?;
            if !self.use_exact_funnel() {
                self.record_argmax_f32_rows(
                    &mut rec,
                    BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
                    0,
                    1,
                    false,
                    None,
                )?;
            }
            rec.compute_to_transfer_barrier();
            rec.copy_buffer(
                self.funnel_scratch.argmax_tokens_buf.raw_buffer(),
                io_host.raw_buffer(),
                0,
                64,
                4,
            );
            let graph = rec.finish()?;
            self.ctx.submit_and_wait(&graph)?;

            let mapped = io_host
                .as_mapped_slice()
                .ok_or_else(|| "io_host buffer is not host-mapped".to_string())?;
            let next_tok = u32::from_le_bytes([mapped[64], mapped[65], mapped[66], mapped[67]]);
            generated.push(next_tok);
            decode_steps += 1;
            kv_pos += 1;
            cur_tok = next_tok;
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let tok_s = if elapsed_s > 0.0 {
            (decode_steps as f64) / elapsed_s
        } else {
            0.0
        };
        Ok((generated, tok_s, first_logits))
    }

    /// Upload `[kv_pos, rope_pos, rope_pos, rope_pos]` to `self.mrope_pos_buf` for a single eager
    /// decode step (`Core Rule 2`): word `0` MUST be physical KV-cache slot `kv_pos`, while words
    /// `1..4` carry the `rope_delta`-shifted uniform 3D M-RoPE position.
    #[inline]
    fn upload_eager_decode_mrope_pos(&self, kv_pos: u32) -> Result<(), String> {
        if let Some(mp_buf) = &self.mrope_pos_buf {
            let mrope_words = build_eager_decode_mrope_words(kv_pos, self.rope_delta);
            self.ctx
                .upload_into_device(mp_buf, 0, bytemuck::cast_slice(&mrope_words))?;
        }
        Ok(())
    }

    /// Whether this runner loaded a vision frontend (`VlmFrontend`).
    pub fn has_vlm_frontend(&self) -> bool {
        self.vlm_frontend.is_some()
    }

    /// Whether this runner loaded an audio frontend (`AudioFrontend`).
    pub fn has_audio_frontend(&self) -> bool {
        self.audio_frontend.is_some()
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
        on_token: F,
    ) -> Result<(Vec<u32>, f64, f64, FinishReason), String>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_greedy_eager_stream_with_media(
            prompt_ids,
            start_kv_pos,
            max_new_tokens,
            eos_token_ids,
            None,
            None,
            None,
            cancel_flag,
            on_token,
        )
    }

    /// Streaming eager greedy generation with optional multimodal payloads (`vlm_media`,
    /// `audio_mel`) and dynamic 3D `M-RoPE` coordinates forwarded to
    /// [`Self::prefill_prompt_from_pos_with_media`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_eager_stream_with_media<F>(
        &mut self,
        prompt_ids: &[u32],
        start_kv_pos: u32,
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        vlm_media: Option<&VlmMediaInput>,
        audio_mel: Option<&AudioMelInput>,
        mrope_positions: Option<&[[u32; 3]]>,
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
        if let Some(ref mut q4) = self.qwen4_state {
            if start_kv_pos != 0 || vlm_media.is_some() || audio_mel.is_some() || mrope_positions.is_some() {
                return Err("qwen4_exp streaming currently supports text-only start_kv_pos=0".to_string());
            }
            return q4.prefill_and_generate_greedy_stream(
                prompt_ids,
                max_new_tokens,
                eos_token_ids,
                cancel_flag,
                on_token,
            );
        }
        let t_pre = std::time::Instant::now();
        let (first_tok, _) = self.prefill_prompt_from_pos_with_media(
            prompt_ids,
            start_kv_pos,
            false,
            vlm_media,
            audio_mel,
            mrope_positions,
        )?;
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
        let mut io_host = self.ctx.allocator.alloc_host_visible_buffer(256)?;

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
            self.upload_eager_decode_mrope_pos(kv_pos)?;
            io_host.write_host_bytes(bytemuck::bytes_of(&cur_tok))?;
            let ctx = Arc::clone(&self.ctx);
            let mut rec = ctx.begin_recording(true)?;
            self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, false);
            rec.copy_buffer(io_host.raw_buffer(), tok_dev.raw_buffer(), 0, 0, 4);
            rec.transfer_to_compute_barrier();
            self.record_forward_pass(
                &mut rec,
                BufferBinding::whole(&tok_dev),
                0,
                1,
                false,
                Some(kv_pos),
            )?;
            if !self.use_exact_funnel() {
                self.record_argmax_f32_rows(
                    &mut rec,
                    BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
                    0,
                    1,
                    false,
                    None,
                )?;
            }
            rec.compute_to_transfer_barrier();
            rec.copy_buffer(
                self.funnel_scratch.argmax_tokens_buf.raw_buffer(),
                io_host.raw_buffer(),
                0,
                64,
                4,
            );
            let graph = rec.finish()?;
            self.ctx.submit_and_wait(&graph)?;

            let mapped = io_host
                .as_mapped_slice()
                .ok_or_else(|| "io_host buffer is not host-mapped".to_string())?;
            let next_tok = u32::from_le_bytes([mapped[64], mapped[65], mapped[66], mapped[67]]);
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

    /// Unified GPU-resident streaming generation (`greedy` and `stochastic`, `eager`, `use_graph`
    /// `2`-deep async timeline ring, and `use_self_spec` coupled self-speculative burst).
    ///
    /// - When `sampling.is_pure_greedy_with_bias(has_logit_bias)` holds, routes straight to the
    ///   unmodified pure-greedy fast path with `0` extra `VkBuffer`s, `0` extra dispatches, and
    ///   `0.0%` overhead.
    /// - Otherwise, seeds GPU `seen_token_bitmap`, optional `seen_row_bitmap`, optional
    ///   `recent_counts_buf`, and sparse `logit_bias_buf` from `full_prompt_ids[0..prompt_len]`
    ///   (preserving Turn `2+` KV disk-cache history!), prefilling only `&full_prompt_ids[kv_prefix_len..]`,
    ///   and samples `100%` in VRAM (`0` per-token full-vocab D2H downloads).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampling_stream<F>(
        &mut self,
        full_prompt_ids: &[u32],
        kv_prefix_len: u32,
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        use_graph: bool,
        use_self_spec: bool,
        sampling: &SamplingParams,
        logit_bias: Option<&[(u32, f32)]>,
        vlm_media: Option<&VlmMediaInput>,
        audio_mel: Option<&AudioMelInput>,
        mrope_positions: Option<&[[u32; 3]]>,
        cancel_flag: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, f64, f64, FinishReason), String>
    where
        F: FnMut(u32) -> bool,
    {
        sampling.validate()?;
        if full_prompt_ids.is_empty() {
            return Err("full_prompt_ids cannot be empty".to_string());
        }
        let prefix_usize = kv_prefix_len as usize;
        if prefix_usize >= full_prompt_ids.len() {
            return Err(format!(
                "kv_prefix_len {} must be strictly less than full_prompt_ids.len() {}",
                kv_prefix_len,
                full_prompt_ids.len()
            ));
        }
        let tail_ids = &full_prompt_ids[prefix_usize..];
        let has_logit_bias = logit_bias.is_some_and(|entries| !entries.is_empty());

        if sampling.is_pure_greedy_with_bias(has_logit_bias) {
            let greedy_graph = use_graph
                && mrope_positions.is_none()
                && vlm_media.is_none()
                && (kv_prefix_len == 0 || self.rope_delta == 0);
            return if greedy_graph {
                self.generate_greedy_graphed_stream_with_media(
                    tail_ids,
                    kv_prefix_len,
                    max_new_tokens,
                    use_self_spec,
                    eos_token_ids,
                    vlm_media,
                    audio_mel,
                    mrope_positions,
                    cancel_flag,
                    on_token,
                )
            } else {
                self.generate_greedy_eager_stream_with_media(
                    tail_ids,
                    kv_prefix_len,
                    max_new_tokens,
                    eos_token_ids,
                    vlm_media,
                    audio_mel,
                    mrope_positions,
                    cancel_flag,
                    on_token,
                )
            };
        }
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Length));
        }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Abort));
        }
        if let Some(ref mut q4) = self.qwen4_state {
            if kv_prefix_len != 0
                || vlm_media.is_some()
                || audio_mel.is_some()
                || mrope_positions.is_some()
            {
                return Err(
                    "qwen4_exp stochastic streaming currently supports text-only kv_prefix_len=0"
                        .to_string(),
                );
            }
            return q4.prefill_and_generate_with_sampling(
                full_prompt_ids,
                max_new_tokens,
                eos_token_ids,
                sampling,
                logit_bias,
                cancel_flag,
                on_token,
            );
        }

        let end_prompt_pos = full_prompt_ids.len() as u32;
        self.ensure_stochastic_sampling_scratch()?;
        initialize_stochastic_request_on_gpu(
            &self.ctx,
            self.stochastic_scratch.as_mut().unwrap(),
            &self.spec_bufs,
            full_prompt_ids,
            sampling,
            logit_bias,
            self.config.vocab_size,
            max_new_tokens.max(1),
            eos_token_ids,
            eos_token_ids.is_empty(),
        )?;
        // Pre-set `kv_len = end_prompt_pos - 1` so `spec_verify_reject_and_kv_rollback(k = 0)`
        // samples `first_tok` at exact `abs_pos = kv_len + 1 == full_prompt_ids.len()`, commits
        // `first_tok` into `seen_token_bitmap` / `seen_row_bitmap` / `recent_counts_buf`, and
        // advances `kv_len` to `end_prompt_pos` in one GPU submission (`0` full-vocab D2H).
        let prefill_spec_state =
            SpecControlState::new_after_prefill(end_prompt_pos.saturating_sub(1), 0, 0);
        self.spec_bufs.initialize(&self.ctx, &prefill_spec_state)?;

        let t_pre = std::time::Instant::now();
        let (first_tok, _) = self.prefill_prompt_from_pos_with_media_impl(
            tail_ids,
            kv_prefix_len,
            false,
            true,
            vlm_media,
            audio_mel,
            mrope_positions,
        )?;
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

        let seq_room = self.max_seq_len.saturating_sub(end_prompt_pos);
        let target = (max_new_tokens - 1)
            .min(seq_room)
            .min(self.spec_bufs.max_output_tokens);
        if target == 0 {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Length));
        }

        let effective_use_graph = use_graph && self.rope_delta == 0;
        let effective_use_self_spec =
            effective_use_graph && use_self_spec && self.resolved.supports_mode_a_speculative;
        let decode_spec_state = self.initial_spec_control_state(
            end_prompt_pos,
            first_tok,
            effective_use_self_spec,
            true,
        );
        self.spec_bufs.initialize(&self.ctx, &decode_spec_state)?;
        patch_request_max_new_tokens_on_gpu(&self.ctx, &self.spec_bufs, target)?;

        if effective_use_graph {
            self.ensure_cached_stochastic_decode_graphs()?;
            let t0 = std::time::Instant::now();
            let finish_reason = self.run_cached_graph_stream_loop(
                true,
                target,
                eos_token_ids,
                cancel_flag,
                &mut generated,
                &mut on_token,
            )?;
            let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((generated, prefill_ms, decode_ms, finish_reason));
        }

        // GPU-resident eager `N = 1` stochastic loop (`--no-graph` or multimodal `rope_delta != 0`;
        // `0` full-vocab logit D2H downloads, reads `4 B` token from `160 B` coherent `host_shadow`).
        let vocab = self.config.vocab_size;
        let sampling_ctrl_word_off = self.spec_bufs.sampling_ctrl_word_off;
        let (target_probs_binding, recent_counts_binding, logit_bias_binding, inv_fiber_perm_binding) =
        {
            let scratch = self.stochastic_scratch.as_ref().unwrap();
            (
                BufferBinding::whole(&scratch.target_probs_q30_buf),
                scratch.recent_counts_binding(),
                scratch.logit_bias_binding(),
                scratch.inv_fiber_perm_binding(),
            )
        };
        let fiber_perm_binding = self
            .arena
            .lm_head_fiber_perm_buf
            .as_deref()
            .map(BufferBinding::whole);
        let spec_binding = BufferBinding::whole(&self.spec_bufs.device_buf);
        let raw_logits_binding = BufferBinding::whole(&self.funnel_scratch.draft_logits_buf);
        let sample_pc = SampleLogitsPushConstants {
            vocab_size: vocab,
            raw_row_stride_u32: vocab,
            raw_base_word_off: 0,
            q30_row_stride_u32: vocab,
            q30_base_word_off: 0,
            sampling_ctrl_word_off,
            out_token_word_off: 0,
            draft_step: 0,
            target_seq_pos_plus_one: 0,
        };
        let verify_pc = StochasticVerifyPushConstants {
            vocab_size: vocab,
            row_stride_u32: vocab,
            burst_draft_k: 0,
            max_ring_tokens: self.spec_bufs.max_output_tokens,
            sampling_ctrl_word_off,
            threshold_cfg_packed: 0,
            gdn_conv_parity_word_off: 0,
            reserved_zero: 0,
        };

        let mut kv_pos = end_prompt_pos;
        let t0 = std::time::Instant::now();
        let mut finish_reason = FinishReason::Length;
        for _ in 0..target {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                finish_reason = FinishReason::Abort;
                break;
            }
            if kv_pos >= self.max_seq_len {
                finish_reason = FinishReason::Length;
                break;
            }
            self.upload_eager_decode_mrope_pos(kv_pos)?;
            let ctx = Arc::clone(&self.ctx);
            let mut rec = ctx.begin_recording(true)?;
            self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, true);
            self.record_forward_pass_for_mode(
                &mut rec,
                spec_binding,
                7,
                1,
                false,
                true,
                Some(kv_pos),
            )?;
            record_sample_logits(
                &self.ctx,
                &mut rec,
                SamplerInputDtype::Fp32,
                fiber_perm_binding,
                SamplerEmitMode::VerifyQ30,
                raw_logits_binding,
                logit_bias_binding,
                recent_counts_binding,
                target_probs_binding,
                spec_binding,
                None,
                &sample_pc,
                1,
            )?;
            record_spec_verify_reject_and_kv_rollback(
                &self.ctx,
                &mut rec,
                target_probs_binding,
                None,
                recent_counts_binding,
                inv_fiber_perm_binding,
                &self.spec_bufs,
                &verify_pc,
            )?;
            let graph = rec.finish()?;
            self.ctx.submit_and_wait(&graph)?;

            let shadow = self.spec_bufs.read_shadow()?;
            let next_tok = shadow.draft_tokens[0];
            generated.push(next_tok);
            kv_pos += 1;
            let keep_going = on_token(next_tok);
            if eos_token_ids.contains(&next_tok) || shadow.eos_hit != 0 {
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


    /// Run startup-cached pre-recorded decode graphs (`0` per-prompt graph rebuilding,
    /// `0` per-token logit D2H, `0` intra-burst CPU-GPU syncs), returning `(generated_tokens, decode_tok_s)`.
    pub fn generate_greedy_graphed(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        enable_speculative: bool,
    ) -> Result<(Vec<u32>, f64), String> {
        self.generate_greedy_graphed_with_logits(
            prompt_ids,
            max_new_tokens,
            enable_speculative,
            false,
        )
        .map(|(toks, tok_s, _)| (toks, tok_s))
    }

    /// Like [`Self::generate_greedy_graphed`], optionally returning exact full-vocab `f32` logits
    /// for the first generated token (zero overhead when `return_first_logits == false`).
    pub fn generate_greedy_graphed_with_logits(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        enable_speculative: bool,
        return_first_logits: bool,
    ) -> Result<(Vec<u32>, f64, Option<Vec<f32>>), String> {
        if let Some(ref mut q4) = self.qwen4_state {
            if return_first_logits {
                return Err("qwen4_exp return_first_logits is not yet implemented".to_string());
            }
            let _ = enable_speculative;
            let (toks, tok_s) = q4.prefill_and_generate_greedy(prompt_ids, max_new_tokens)?;
            return Ok((toks, tok_s, None));
        }
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0, None));
        }
        self.ensure_cached_decode_graphs()?;
        let (first_tok, first_logits) =
            self.prefill_prompt_from_pos_with_logits(prompt_ids, 0, return_first_logits)?;
        if max_new_tokens == 1 {
            return Ok((vec![first_tok], 0.0, first_logits));
        }
        let state = self.initial_spec_control_state(
            prompt_ids.len() as u32,
            first_tok,
            enable_speculative,
            false,
        );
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
                    let outcome = run_direct_n1_async_ring(
                        &self.ctx,
                        cmd_direct_n1,
                        &self.spec_bufs,
                        target,
                        st,
                        |completed| Ok(completed.eos_hit != 0 || completed.generated_count >= target),
                    )?;
                    st = outcome.final_state;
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
        Ok((all, tok_s, first_logits))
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
        on_token: F,
    ) -> Result<(Vec<u32>, f64, f64, FinishReason), String>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_greedy_graphed_stream_with_media(
            prompt_ids,
            start_kv_pos,
            max_new_tokens,
            enable_speculative,
            eos_token_ids,
            None,
            None,
            None,
            cancel_flag,
            on_token,
        )
    }

    /// Streaming startup-cached graphed/self-speculative decode with optional multimodal payloads
    /// (`vlm_media`, `audio_mel`) and dynamic 3D `M-RoPE` coordinates forwarded to
    /// [`Self::prefill_prompt_from_pos_with_media`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_graphed_stream_with_media<F>(
        &mut self,
        prompt_ids: &[u32],
        start_kv_pos: u32,
        max_new_tokens: u32,
        enable_speculative: bool,
        eos_token_ids: &[u32],
        vlm_media: Option<&VlmMediaInput>,
        audio_mel: Option<&AudioMelInput>,
        mrope_positions: Option<&[[u32; 3]]>,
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
        if self.qwen4_state.is_some() {
            let _ = enable_speculative;
            return self.generate_greedy_eager_stream_with_media(
                prompt_ids,
                start_kv_pos,
                max_new_tokens,
                eos_token_ids,
                vlm_media,
                audio_mel,
                mrope_positions,
                cancel_flag,
                on_token,
            );
        }
        self.ensure_cached_decode_graphs()?;
        let t_pre = std::time::Instant::now();
        let (first_tok, _) = self.prefill_prompt_from_pos_with_media(
            prompt_ids,
            start_kv_pos,
            false,
            vlm_media,
            audio_mel,
            mrope_positions,
        )?;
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
        let state_init = self.initial_spec_control_state(
            end_prompt_pos,
            first_tok,
            enable_speculative,
            false,
        );
        self.spec_bufs.initialize(&self.ctx, &state_init)?;

        let t0 = std::time::Instant::now();
        let finish_reason = self.run_cached_graph_stream_loop(
            false,
            target,
            eos_token_ids,
            cancel_flag,
            &mut generated,
            &mut on_token,
        )?;
        let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((generated, prefill_ms, decode_ms, finish_reason))
    }

    /// Shared `2`-deep async timeline ring + adaptive self-speculative burst drain loop (`Core Rule 2`),
    /// driving either `self.cached_graphs` (`use_stochastic_graphs == false`) or
    /// `self.cached_stochastic_graphs` (`use_stochastic_graphs == true`).
    fn run_cached_graph_stream_loop<F>(
        &self,
        use_stochastic_graphs: bool,
        target: u32,
        eos_token_ids: &[u32],
        cancel_flag: Option<&AtomicBool>,
        generated: &mut Vec<u32>,
        on_token: &mut F,
    ) -> Result<FinishReason, String>
    where
        F: FnMut(u32) -> bool,
    {
        let cached = if use_stochastic_graphs {
            &self
                .cached_stochastic_graphs
                .as_ref()
                .ok_or_else(|| "cached_stochastic_graphs not initialized".to_string())?
                .graphs
        } else {
            self.cached_graphs
                .as_ref()
                .ok_or_else(|| "cached_graphs not initialized".to_string())?
        };
        let pinned_draft_k = crate::next_gen_runtime::speculative_burst::resolve_pinned_draft_k(
            std::env::var("BITLOCK_NEXTGEN_PIN_VERIFY_N")
                .ok()
                .and_then(|v| v.parse::<u32>().ok()),
        );
        let has_twin_tree_trunk = match cached {
            CachedDecodeGraphs::FullBank { bank, .. } => bank.has_twin_tree_trunk,
            CachedDecodeGraphs::DirectOnly { .. } => false,
        };
        let mut emitted_so_far = 0u32;
        let mut finish_reason = FinishReason::Length;

        fn drain_shadow_tokens<F: FnMut(u32) -> bool>(
            ctx: &NextGenVulkanContext,
            spec_bufs: &SpecControlBuffers,
            shadow_state: SpecControlState,
            target: u32,
            has_twin_tree_trunk: bool,
            eos_token_ids: &[u32],
            cancel_flag: Option<&AtomicBool>,
            emitted: &mut u32,
            out: &mut Vec<u32>,
            fr: &mut FinishReason,
            on_token: &mut F,
        ) -> Result<bool, String> {
            let avail = shadow_state.generated_count.min(target);
            if avail <= *emitted {
                return Ok(false);
            }
            let cnt = (avail - *emitted) as usize;
            let ring_byte_off =
                (core::mem::size_of::<SpecControlState>() as u64) + (*emitted as u64) * 4;
            let state_unclamped = shadow_state.generated_count == avail;
            let mut emit_one = |tok: u32, is_last: bool| -> bool {
                out.push(tok);
                *emitted += 1;
                let keep_going = on_token(tok);
                if eos_token_ids.contains(&tok)
                    || (is_last && state_unclamped && shadow_state.eos_hit != 0)
                {
                    *fr = FinishReason::Stop;
                    return true;
                }
                if !keep_going || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    *fr = FinishReason::Abort;
                    return true;
                }
                false
            };
            // Race-free `host_shadow` fast path (`Core Rule 1`):
            // - For `cnt == 1` (`2`-slot ping-pong `N = 1` ring or 1-token burst), `shadow_state`
            //   comes strictly from the completed slot after `wait_timeline` (immutable while the
            //   next step writes the other slot), so `draft_tokens[0]` is guaranteed exact.
            // - For synchronous linear bursts (`2 <= cnt <= 32`, `!has_twin_tree_trunk`), both
            //   verify shaders preserve the accepted prefix in `draft_tokens[1..cnt]` and write
            //   the final emitted token into `draft_tokens[0]`.
            if state_unclamped && (cnt == 1 || (cnt <= 32 && !has_twin_tree_trunk)) {
                for step_idx in 0..cnt {
                    let tok = if step_idx + 1 < cnt {
                        shadow_state.draft_tokens[1 + step_idx]
                    } else {
                        shadow_state.draft_tokens[0]
                    };
                    if emit_one(tok, step_idx + 1 == cnt) {
                        return Ok(true);
                    }
                }
                return Ok(false);
            }
            let raw = ctx.download_from_device(&spec_bufs.device_buf, ring_byte_off, cnt * 4)?;
            let slice: &[u32] = bytemuck::cast_slice(&raw);
            for (step_idx, &tok) in slice.iter().enumerate() {
                if emit_one(tok, step_idx + 1 == slice.len()) {
                    return Ok(true);
                }
            }
            Ok(false)
        }

        let run_async_n1_batch =
            |cmd_direct_n1: &[crate::next_gen_runtime::vulkan_context::RecordedCommandGraph; 2],
             batch_steps: u32,
             cur_state: &mut SpecControlState,
             emitted: &mut u32,
             out: &mut Vec<u32>,
             fr: &mut FinishReason,
             cb: &mut F|
             -> Result<bool, String> {
                let outcome = run_direct_n1_async_ring(
                    &self.ctx,
                    cmd_direct_n1,
                    &self.spec_bufs,
                    batch_steps,
                    *cur_state,
                    |completed| {
                        if drain_shadow_tokens(
                            &self.ctx,
                            &self.spec_bufs,
                            completed,
                            target,
                            has_twin_tree_trunk,
                            eos_token_ids,
                            cancel_flag,
                            emitted,
                            out,
                            fr,
                            cb,
                        )? {
                            return Ok(true);
                        }
                        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                            *fr = FinishReason::Abort;
                            return Ok(true);
                        }
                        Ok(completed.eos_hit != 0 || completed.generated_count >= target)
                    },
                )?;
                *cur_state = outcome.final_state;
                Ok(outcome.stopped_early)
            };

        let mut state = self.spec_bufs.read_shadow()?;
        'decode: {
            match cached {
                CachedDecodeGraphs::FullBank { bank, .. } => {
                    while state.eos_hit == 0
                        && state.generated_count < target
                        && emitted_so_far < target
                    {
                        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                            finish_reason = FinishReason::Abort;
                            break 'decode;
                        }
                        let remaining = target.saturating_sub(state.generated_count);
                        let eff_k = select_effective_draft_k_with_cap(
                            state.active_draft_k,
                            state.low_accept_cooldown,
                            pinned_draft_k,
                            bank.max_dynamic_draft_k,
                        );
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
                            if run_async_n1_batch(
                                &bank.cmd_direct_n1,
                                batch_steps,
                                &mut state,
                                &mut emitted_so_far,
                                generated,
                                &mut finish_reason,
                                on_token,
                            )? {
                                break 'decode;
                            }
                        } else {
                            let graph = bank.graph_for_k(launched_k);
                            self.ctx.submit_and_wait(graph)?;
                            state = self.spec_bufs.read_shadow_slot(0)?;
                            if drain_shadow_tokens(
                                &self.ctx,
                                &self.spec_bufs,
                                state,
                                target,
                                has_twin_tree_trunk,
                                eos_token_ids,
                                cancel_flag,
                                &mut emitted_so_far,
                                generated,
                                &mut finish_reason,
                                on_token,
                            )? {
                                break 'decode;
                            }
                        }
                    }
                }
                CachedDecodeGraphs::DirectOnly { cmd_direct_n1, .. } => {
                    if state.eos_hit == 0 && state.generated_count < target {
                        let _ = run_async_n1_batch(
                            cmd_direct_n1,
                            target,
                            &mut state,
                            &mut emitted_so_far,
                            generated,
                            &mut finish_reason,
                            on_token,
                        )?;
                    }
                }
            }
        }
        Ok(finish_reason)
    }


    /// Gather `[start_tok..end_tok)` from VRAM StaticCache via `kv_cache::dense_static`.
    pub fn gather_kv_range(
        &self,
        start_tok: u32,
        end_tok: u32,
        dst: &mut [u8],
    ) -> Result<(), String> {
        gather_dense_kv_range(
            &self.ctx,
            &self.kv_cache_k,
            &self.kv_cache_v,
            self.config.num_hidden_layers,
            self.config.num_key_value_heads,
            self.config.head_dim,
            self.max_seq_len,
            start_tok,
            end_tok,
            dst,
        )
    }

    /// Scatter `[start_tok..end_tok)` back into VRAM StaticCache via `kv_cache::dense_static`.
    pub fn scatter_kv_range(
        &self,
        start_tok: u32,
        end_tok: u32,
        src: &[u8],
    ) -> Result<(), String> {
        scatter_dense_kv_range(
            &self.ctx,
            &self.kv_cache_k,
            &self.kv_cache_v,
            self.config.num_hidden_layers,
            self.config.num_key_value_heads,
            self.config.head_dim,
            self.max_seq_len,
            start_tok,
            end_tok,
            src,
        )
    }

    /// Execute ALL resolved multimodal `Conv1d` / `Conv2d` / `Conv3d` weights on GPU across all
    /// active dtypes (`BF16`, `FP16`, `FP8`, `INT8`, `GPTQ INT4`, `NVFP4`, and `F32`) through the
    /// shared `gpu_vulkan/conv/` `im2col -> record_linear_with_dtype -> nhwc_to_nchw` pipeline.
    ///
    /// Returns `(num_convs_executed, fnv1a_64_output_hash, total_outputs)`.
    pub fn run_multimodal_convs_bf16(&mut self) -> Result<(u32, u64, u64), String> {
        let convs = self.resolved.conv_weights.clone();
        crate::next_gen_runtime::conv_dispatch::execute_multimodal_convs_all_dtypes(
            &self.ctx,
            &mut self.mat_scratch,
            &convs,
            self.config.act_dtype,
        )
    }


}

/// Build the 4-word `mrope_pos_buf` payload `[kv_pos, rope_pos, rope_pos, rope_pos]` for a single
/// eager decode token (word `0` MUST be physical KV-cache slot `kv_pos`, while words `1..4` carry
/// the `rope_delta`-shifted uniform 3D M-RoPE coordinate; `Core Rule 2`).
#[inline]
pub(crate) fn build_eager_decode_mrope_words(kv_pos: u32, rope_delta: i64) -> [u32; 4] {
    let rope_pos = crate::next_gen_runtime::qwen4_vision::apply_rope_delta(kv_pos, rope_delta);
    [kv_pos, rope_pos, rope_pos, rope_pos]
}

#[cfg(test)]
mod tests {
    use super::build_eager_decode_mrope_words;
    use crate::next_gen_runtime::model_families::config_and_weights::{
        bf16_bits_to_f32_bits, build_mrope_chunk_words, build_mrope_chunk_words_with_delta,
        f16_bits_to_f32_bits, widen_router_bias_bytes_to_f32_le,
    };

    #[test]
    fn test_router_bias_exact_bit_widening_and_native_3d_names() {
        assert_eq!(bf16_bits_to_f32_bits(0x3F80), 0x3F80_0000);
        assert_eq!(bf16_bits_to_f32_bits(0xBF00), 0xBF00_0000);
        assert_eq!(bf16_bits_to_f32_bits(0x0001), 0x0001_0000);
        assert_eq!(bf16_bits_to_f32_bits(0xFF80), 0xFF80_0000);

        // FP16 normals, signed zero, subnormals (min & max), Inf, and qNaN.
        assert_eq!(f16_bits_to_f32_bits(0x0000), 0x0000_0000);
        assert_eq!(f16_bits_to_f32_bits(0x8000), 0x8000_0000);
        assert_eq!(f16_bits_to_f32_bits(0x3C00), 0x3F80_0000); // 1.0
        assert_eq!(f16_bits_to_f32_bits(0xC000), 0xC000_0000); // -2.0
        assert_eq!(f16_bits_to_f32_bits(0x0400), 0x3880_0000); // min normal 2^-14
        assert_eq!(f16_bits_to_f32_bits(0x0001), 0x3380_0000); // min subnormal 2^-24
        assert_eq!(f16_bits_to_f32_bits(0x03FF), 0x387F_C000); // max subnormal 1023*2^-24
        assert_eq!(f16_bits_to_f32_bits(0x7C00), 0x7F80_0000); // +Inf
        assert_eq!(f16_bits_to_f32_bits(0xFC00), 0xFF80_0000); // -Inf
        assert_eq!(f16_bits_to_f32_bits(0x7E00), 0x7FC0_0000); // qNaN

        let f16_in = [0x00u8, 0x3C, 0x01, 0x00];
        let widened = widen_router_bias_bytes_to_f32_le("F16", &f16_in, "bias").expect("widen");
        assert_eq!(
            widened,
            [0x00u8, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x80, 0x33]
        );
        assert!(widen_router_bias_bytes_to_f32_le("I8", &f16_in, "bias").is_err());

        let is_3d = crate::next_gen_codec::quantize_model::is_native_3d_moe_tensor;
        for positive in [
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.experts.gate_up_proj.weight",
            "model.layers.0.mlp.experts.gate_proj",
            "model.layers.0.mlp.experts.up_proj.weight",
            "model.layers.0.mlp.experts.down_proj",
            "model.layers.0.block_sparse_moe.experts.w1",
            "model.layers.0.block_sparse_moe.experts.w2.weight",
            "model.layers.0.feed_forward.experts.w3",
            "model.layers.0.mlp.experts.w1_w3",
        ] {
            assert!(is_3d(positive), "expected match for {positive}");
        }
        for negative in [
            "model.layers.0.mlp.experts.w1.weight_scale",
            "model.layers.0.mlp.experts.gate_proj.qzeros",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.experts.0.w1.scales",
        ] {
            assert!(!is_3d(negative), "expected non-match for {negative}");
        }
    }

    #[test]
    fn test_build_mrope_chunk_words_dynamic_and_fallback() {
        let coords = [[10u32, 2, 3], [10, 2, 4]];
        // First 2 tokens use explicit (t, h, w); token 2 falls back to uniform [pos+2; 3].
        assert_eq!(
            build_mrope_chunk_words(5, 3, 0, Some(&coords)),
            vec![5, 10, 2, 3, 10, 2, 4, 7, 7, 7]
        );
        // Chunk starting at offset 1 indexes coords[1] then falls back.
        assert_eq!(
            build_mrope_chunk_words(6, 2, 1, Some(&coords)),
            vec![6, 10, 2, 4, 7, 7, 7]
        );
        // Uniform fallback when None.
        assert_eq!(
            build_mrope_chunk_words(4, 2, 0, None),
            vec![4, 4, 4, 4, 5, 5, 5]
        );
    }

    #[test]
    fn test_build_eager_decode_mrope_words_preserves_kv_pos() {
        // Negative multimodal rope_delta shifts RoPE positions (18) while keeping KV write slot (74) intact.
        let words = build_eager_decode_mrope_words(74, -56);
        assert_eq!(words, [74, 18, 18, 18]);
        assert_eq!(
            words.as_slice(),
            build_mrope_chunk_words_with_delta(74, 1, 0, None, -56).as_slice()
        );
        // Zero rope_delta preserves identity across all 4 words.
        assert_eq!(build_eager_decode_mrope_words(9, 0), [9, 9, 9, 9]);
    }
}
