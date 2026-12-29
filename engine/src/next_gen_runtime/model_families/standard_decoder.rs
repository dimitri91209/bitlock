// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in Standard RMSNorm Decoder model family (`Llama`, `Qwen2`, `Qwen3`, `OLMoE`, `Mistral`,
//! `DeepSeek`, and multimodal text decoders, `engine/src/next_gen_runtime/model_families/standard_decoder.rs`).
//!
//! Used by: `crate::next_gen_runtime::{model_families, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{attention::standard_gqa, backbone_ops, dispatch_matrix, kv_cache}`.

use crate::next_gen_runtime::abi::NextGenDtype;
use crate::next_gen_runtime::attention::{record_standard_gqa_attention, AttentionKind};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, record_add2_rmsnorm_typed,
    record_moe_topk_router_f32_ext_with_optional_pack, record_rmsnorm_typed,
    record_swiglu_mul_packed_typed, record_swiglu_mul_typed,
};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings,
    record_moe_3d_stage_a_prefetch_no_barrier, record_moe_combine_sticky_i64_typed,
    record_moe_combine_sticky_i64_with_cold,
    record_moe_pack_routes_typed,
};
use crate::next_gen_runtime::kv_cache::{layer_kv_bindings, layer_kv_byte_stride, KvCacheKind};
use crate::next_gen_runtime::model_families::config_and_weights::{
    model_rms_flags, moe_router_ext_params, record_shared_expert_if_present,
    resolve_router_bias_binding, LayerFfnWeights,
};
use crate::next_gen_runtime::model_families::{ModelFamilyKind, ModelFamilySpec};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::runner_integration::Nvfp4HybridRunnerState;
use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenCommandRecorder};

/// Drop-in descriptor for standard RMSNorm + SwiGLU / MoE decoder models.
pub struct StandardDecoderFamily;

impl ModelFamilySpec for StandardDecoderFamily {
    fn kind(&self) -> ModelFamilyKind {
        ModelFamilyKind::StandardDecoder
    }

    fn name(&self) -> &'static str {
        "standard_decoder"
    }

    fn uses_layernorm(&self) -> bool {
        false
    }

    fn default_attention_kind(&self) -> AttentionKind {
        AttentionKind::StandardGqa
    }

    fn default_kv_cache_kind(&self) -> KvCacheKind {
        KvCacheKind::DenseStatic
    }
}

impl NextGenTransformerRunner {
    /// Execute the standard RMSNorm decoder stack (Attention + Dense/MoE FFN + fused Add2+RMSNorm)
    /// leaving final normalized hidden states in `self.hidden_b_buf`.
    pub(crate) fn record_standard_decoder_stack(
        &mut self,
        rec: &mut NextGenCommandRecorder<'_>,
        n: u32,
        is_mode_a_draft: bool,
        pos_override: Option<u32>,
        seq_pos_binding: BufferBinding,
    ) -> Result<(), String> {
        let h_dim = self.config.hidden_size;
        let n_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let eps = self.config.rms_norm_eps_bits;
        let max_seq = self.max_seq_len;
        let act_dtype = self.config.act_dtype;
        let bb_dtype = backbone_dtype_code(act_dtype);
        let kv_layer_bytes = layer_kv_byte_stride(n_kv, max_seq, hd, act_dtype);
        let rms_flags = model_rms_flags(&self.config);
        let num_layers = self.resolved.layers.len();

        if let Some(first_layer) = self.resolved.layers.first() {
            record_rmsnorm_typed(
                &self.ctx,
                rec,
                BufferBinding::whole(&self.hidden_a_buf),
                BufferBinding::whole(&first_layer.input_layernorm.weight_buf1),
                BufferBinding::whole(&self.hidden_b_buf),
                n,
                h_dim,
                eps,
                rms_flags,
                bb_dtype,
            )?;
        } else {
            record_rmsnorm_typed(
                &self.ctx,
                rec,
                BufferBinding::whole(&self.hidden_a_buf),
                BufferBinding::whole(&self.resolved.final_norm.weight_buf1),
                BufferBinding::whole(&self.hidden_b_buf),
                n,
                h_dim,
                eps,
                rms_flags,
                bb_dtype,
            )?;
        }
        for (layer_idx, layer) in self.resolved.layers.iter().enumerate() {
            let (kv_k_layer, kv_v_layer) = layer_kv_bindings(&self.kv_cache_k, &self.kv_cache_v, layer_idx, kv_layer_bytes);

            // Drop-in Standard GQA Attention (QKV -> optional QK-Norm -> RoPE/M-RoPE -> GQA -> o_proj).
            record_standard_gqa_attention(
                &self.ctx,
                rec,
                &mut self.mat_scratch,
                &self.config,
                layer,
                layer_idx,
                &self.hidden_b_buf,
                &self.q_buf,
                &self.k_buf,
                &self.v_buf,
                &self.qkv_packed_buf,
                kv_k_layer,
                kv_v_layer,
                seq_pos_binding,
                self.mrope_pos_buf.as_ref(),
                self.qk_norm_tail_word_off,
                n,
                max_seq,
                rms_flags,
                is_mode_a_draft,
                pos_override,
            )?;

            // Fused Residual Add2 + Post-Attention RMSNorm:
            //   hidden_a_buf += q_buf; hidden_b_buf = RMSNorm(hidden_a_buf).
            record_add2_rmsnorm_typed(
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
                bb_dtype,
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
                        record_linear_with_dtype(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            gu,
                            ffn_in,
                            None,
                            BufferBinding::whole(&self.mlp_gate_up_buf),
                            n,
                            is_mode_a_draft,
                            act_dtype,
                            act_dtype,
                        )?;
                        record_swiglu_mul_packed_typed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_gate_up_buf),
                            BufferBinding::whole(&self.mlp_gate_buf),
                            n,
                            self.config.intermediate_size,
                            bb_dtype,
                        )?;
                    } else if let (Some(gate), Some(up)) = (gate_proj, up_proj) {
                        record_linear_with_dtype_siblings(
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
                            act_dtype,
                            act_dtype,
                        )?;
                        record_swiglu_mul_typed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            BufferBinding::whole(&self.mlp_up_buf),
                            BufferBinding::whole(&self.mlp_gate_buf),
                            n,
                            self.config.intermediate_size,
                            bb_dtype,
                        )?;
                    }
                    self.mat_scratch.clear_stage_a_cache();
                    record_linear_with_dtype(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        down_proj,
                        BufferBinding::whole(&self.mlp_gate_buf),
                        None,
                        BufferBinding::whole(&self.q_buf),
                        n,
                        is_mode_a_draft,
                        act_dtype,
                        act_dtype,
                    )?;
                }
                LayerFfnWeights::Moe3dSeparate {
                    router,
                    router_bias,
                    gate_slab,
                    up_slab,
                    down_slab,
                    shared_expert,
                } => {
                    let ffn_in = BufferBinding::whole(&self.hidden_b_buf);
                    let top_k = self.config.num_experts_per_tok.max(1);
                    let n_assign = n * top_k;
                    let num_exp = self.config.num_experts.max(1);
                    let moe_inter = gate_slab
                        .buf1_header
                        .as_ref()
                        .map_or(self.config.intermediate_size, |h| h.orig_m);

                    // 1. Router logits -> universal StickyAccI64 Top-K router -> pack {tok, eid} + act_dtype weights.
                    let act_dtype = self.config.act_dtype;
                    let bb_dtype = backbone_dtype_code(act_dtype);
                    record_linear_with_dtype(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        router,
                        ffn_in,
                        None,
                        BufferBinding::whole(&self.moe_router_logits_buf),
                        n,
                        is_mode_a_draft,
                        act_dtype,
                        NextGenDtype::Fp32,
                    )?;
                    // Overlap gate/up Stage A concurrently with moe_topk_router_f32_ext behind its trailing barrier.
                    record_moe_3d_stage_a_prefetch_no_barrier(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        gate_slab,
                        ffn_in,
                        n,
                        is_mode_a_draft,
                    )?;
                    let bias_bind = resolve_router_bias_binding(router_bias.as_ref())?;
                    let packed_inline = record_moe_topk_router_f32_ext_with_optional_pack(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.moe_router_logits_buf),
                        BufferBinding::whole(&self.moe_topk_ids_buf),
                        BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                        bias_bind,
                        Some((BufferBinding::whole(&self.moe_packed_routes_buf), act_dtype)),
                        n,
                        num_exp,
                        top_k,
                        moe_router_ext_params(&self.config),
                    )?;
                    if !packed_inline {
                        record_moe_pack_routes_typed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.moe_topk_ids_buf),
                            BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                            BufferBinding::whole(&self.moe_packed_routes_buf),
                            n,
                            top_k,
                            act_dtype,
                        )?;
                    }

                    // 2. 3D MoE gate & up slabs (Stage A deduplicated + overlapped with 1 trailing barrier).
                    let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                    Nvfp4HybridRunnerState::record_moe_3d_pair_or_fallback(
                        self.nvfp4_hybrid.as_mut(),
                        layer_idx,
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
                        act_dtype,
                    )?;
                    record_swiglu_mul_typed(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.mlp_gate_buf),
                        BufferBinding::whole(&self.mlp_up_buf),
                        BufferBinding::whole(&self.mlp_gate_buf),
                        n_assign,
                        moe_inter,
                        bb_dtype,
                    )?;

                    // 3. 3D MoE down slab (`n*top_k` intermediate tokens -> `moe_expert_out_buf`).
                    self.mat_scratch.clear_stage_a_cache();
                    Nvfp4HybridRunnerState::record_moe_3d_or_fallback(
                        self.nvfp4_hybrid.as_mut(),
                        layer_idx,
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
                        act_dtype,
                    )?;

                    // 4. Optional shared expert (`Qwen2/3/3.8`, `DeepSeek-V2/V3`, `Llama-4`, `diverse_moe`).
                    let shared_out_opt = record_shared_expert_if_present(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        &self.mlp_gate_buf,
                        &self.mlp_up_buf,
                        &self.mlp_gate_up_buf,
                        &self.moe_shared_out_buf,
                        &self.moe_shared_gate_buf,
                        self.config.intermediate_size,
                        shared_expert.as_ref(),
                        ffn_in,
                        n,
                        h_dim,
                        is_mode_a_draft,
                        act_dtype,
                        bb_dtype,
                    )?;

                    // 5. Exact StickyAccI64 MoE combine (`moe_bf16_combine_sticky_i64_core13` -> `q_buf`).
                    let rw_off_bytes = (4 * n_assign * 4) as u64;
                    let rw_len_bytes = (n_assign.div_ceil(2) * 4).max(16) as u64;
                    let rw_binding = BufferBinding::slice(
                        &self.moe_packed_routes_buf,
                        rw_off_bytes,
                        rw_len_bytes,
                    );
                    if is_mode_a_draft {
                        record_moe_combine_sticky_i64_typed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.moe_expert_out_buf),
                            shared_out_opt,
                            rw_binding,
                            BufferBinding::whole(&self.q_buf),
                            n,
                            h_dim,
                            top_k,
                            act_dtype,
                        )?;
                    } else {
                        record_moe_combine_sticky_i64_with_cold(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            BufferBinding::whole(&self.moe_expert_out_buf),
                            shared_out_opt,
                            rw_binding,
                            BufferBinding::whole(&self.q_buf),
                            n,
                            h_dim,
                            top_k,
                            act_dtype,
                        )?;
                    }
                }
                LayerFfnWeights::Moe3dFused {
                    router,
                    router_bias,
                    gate_up_slab,
                    down_slab,
                    shared_expert,
                } => {
                    let ffn_in = BufferBinding::whole(&self.hidden_b_buf);
                    let top_k = self.config.num_experts_per_tok.max(1);
                    let n_assign = n * top_k;
                    let num_exp = self.config.num_experts.max(1);
                    let act_dtype = self.config.act_dtype;
                    let bb_dtype = backbone_dtype_code(act_dtype);
                    record_linear_with_dtype(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        router,
                        ffn_in,
                        None,
                        BufferBinding::whole(&self.moe_router_logits_buf),
                        n,
                        is_mode_a_draft,
                        act_dtype,
                        NextGenDtype::Fp32,
                    )?;
                    // Overlap gate_up Stage A concurrently with moe_topk_router_f32_ext behind its trailing barrier.
                    record_moe_3d_stage_a_prefetch_no_barrier(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        gate_up_slab,
                        ffn_in,
                        n,
                        is_mode_a_draft,
                    )?;
                    let bias_bind = resolve_router_bias_binding(router_bias.as_ref())?;
                    let packed_inline = record_moe_topk_router_f32_ext_with_optional_pack(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.moe_router_logits_buf),
                        BufferBinding::whole(&self.moe_topk_ids_buf),
                        BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                        bias_bind,
                        Some((BufferBinding::whole(&self.moe_packed_routes_buf), act_dtype)),
                        n,
                        num_exp,
                        top_k,
                        moe_router_ext_params(&self.config),
                    )?;
                    if !packed_inline {
                        record_moe_pack_routes_typed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.moe_topk_ids_buf),
                            BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                            BufferBinding::whole(&self.moe_packed_routes_buf),
                            n,
                            top_k,
                            act_dtype,
                        )?;
                    }
                    let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                    let fused_m = gate_up_slab
                        .buf1_header
                        .as_ref()
                        .map_or(gate_up_slab.orig_shape[1] as u32, |h| h.orig_m);
                    let down_inter = down_slab
                        .buf1_header
                        .as_ref()
                        .map_or(down_slab.orig_shape[2] as u32, |h| h.orig_k);
                    Nvfp4HybridRunnerState::record_moe_3d_or_fallback(
                        self.nvfp4_hybrid.as_mut(),
                        layer_idx,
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
                        act_dtype,
                    )?;
                    // For fused [E, 2*inter, h] gate_up_slab, apply packed SwiGLU(gate, up)
                    // directly from mlp_gate_buf[n_assign, 2*inter] -> mlp_up_buf[n_assign, inter]
                    // with zero vkCmdCopyBuffer or transfer barriers (`D-04`).
                    let down_in_binding = if fused_m == down_inter * 2 {
                        record_swiglu_mul_packed_typed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            BufferBinding::whole(&self.mlp_up_buf),
                            n_assign,
                            down_inter,
                            bb_dtype,
                        )?;
                        BufferBinding::whole(&self.mlp_up_buf)
                    } else {
                        BufferBinding::whole(&self.mlp_gate_buf)
                    };
                    self.mat_scratch.clear_stage_a_cache();
                    Nvfp4HybridRunnerState::record_moe_3d_or_fallback(
                        self.nvfp4_hybrid.as_mut(),
                        layer_idx,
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
                        act_dtype,
                    )?;
                    let shared_out_opt = record_shared_expert_if_present(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        &self.mlp_gate_buf,
                        &self.mlp_up_buf,
                        &self.mlp_gate_up_buf,
                        &self.moe_shared_out_buf,
                        &self.moe_shared_gate_buf,
                        self.config.intermediate_size,
                        shared_expert.as_ref(),
                        ffn_in,
                        n,
                        h_dim,
                        is_mode_a_draft,
                        act_dtype,
                        bb_dtype,
                    )?;
                    let rw_off_bytes = (4 * n_assign * 4) as u64;
                    let rw_len_bytes = (n_assign.div_ceil(2) * 4).max(16) as u64;
                    let rw_binding = BufferBinding::slice(
                        &self.moe_packed_routes_buf,
                        rw_off_bytes,
                        rw_len_bytes,
                    );
                    if is_mode_a_draft {
                        record_moe_combine_sticky_i64_typed(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.moe_expert_out_buf),
                            shared_out_opt,
                            rw_binding,
                            BufferBinding::whole(&self.q_buf),
                            n,
                            h_dim,
                            top_k,
                            act_dtype,
                        )?;
                    } else {
                        record_moe_combine_sticky_i64_with_cold(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            BufferBinding::whole(&self.moe_expert_out_buf),
                            shared_out_opt,
                            rw_binding,
                            BufferBinding::whole(&self.q_buf),
                            n,
                            h_dim,
                            top_k,
                            act_dtype,
                        )?;
                    }
                }
                LayerFfnWeights::Gelu { .. } => {
                    return Err("unexpected Gelu FFN inside non-GPTNeoX forward path".to_string());
                }
            }

            // Fused Residual Add2 + next layer's input_layernorm (or final_norm after last layer):
            //   hidden_a_buf += q_buf; hidden_b_buf = RMSNorm(hidden_a_buf, next_norm_w).
            let next_norm_w = if layer_idx + 1 < num_layers {
                &self.resolved.layers[layer_idx + 1].input_layernorm.weight_buf1
            } else {
                &self.resolved.final_norm.weight_buf1
            };
            record_add2_rmsnorm_typed(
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
                bb_dtype,
            )?;
        }

        Ok(())
    }
}
