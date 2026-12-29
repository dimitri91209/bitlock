// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in GPT-NeoX model family (`LayerNorm` + interleaved QKV + partial RoPE + `GELU` MLP +
//! optional parallel residual, `engine/src/next_gen_runtime/model_families/gpt_neox.rs`).
//!
//! Used by: `crate::next_gen_runtime::{model_families, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{attention::gpt_neox_attention, backbone_ops, dispatch_matrix, kv_cache}`.

use crate::next_gen_runtime::attention::{
    record_gpt_neox_attention_standard, AttentionKind,
};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, record_add3_layernorm_pair_fp16, record_add3_layernorm_single_fp16,
    record_elem_gelu, record_elem_residual_add, record_gqa_causal_attention,
    record_gqa_causal_attention_no_barrier, record_layernorm, record_layernorm_pair,
    record_rope_gptneox_qkv_cache_no_barrier, BACKBONE_DTYPE_F16,
};
use crate::next_gen_runtime::dispatch_matrix::record_linear_with_dtype;
use crate::next_gen_runtime::kv_cache::{layer_kv_bindings, layer_kv_byte_stride, KvCacheKind};
use crate::next_gen_runtime::model_families::config_and_weights::{
    LayerFfnWeights, LayerQkvWeights,
};
use crate::next_gen_runtime::model_families::{ModelFamilyKind, ModelFamilySpec};
use crate::next_gen_runtime::subtractive_seven_octave::draft_dispatch::{
    can_overlap_independent_draft_pair, draft_stage_a_slice_bytes,
    is_subtractive_seven_octave_draft_eligible, record_subtractive_draft_down_and_o_overlap,
    record_subtractive_draft_independent_pair,
};
use crate::next_gen_runtime::subtractive_seven_octave::verify_dispatch::record_subtractive_verify_independent_pair;
use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenCommandRecorder};

/// Drop-in descriptor for GPT-NeoX decoder models (`Pythia`).
pub struct GptNeoXFamily;

impl ModelFamilySpec for GptNeoXFamily {
    fn kind(&self) -> ModelFamilyKind {
        ModelFamilyKind::GptNeoX
    }

    fn name(&self) -> &'static str {
        "gpt_neox"
    }

    fn uses_layernorm(&self) -> bool {
        true
    }

    fn default_attention_kind(&self) -> AttentionKind {
        AttentionKind::GptNeoXPartialRopeGqa
    }

    fn default_kv_cache_kind(&self) -> KvCacheKind {
        KvCacheKind::DenseStatic
    }
}

impl NextGenTransformerRunner {
    /// Execute the full GPT-NeoX decoder stack + final `LayerNorm` into `self.hidden_b_buf`.
    pub(crate) fn record_gpt_neox_decoder_stack(
        &mut self,
        rec: &mut NextGenCommandRecorder<'_>,
        n: u32,
        is_mode_a_draft: bool,
        pos_override: Option<u32>,
        seq_pos_binding: BufferBinding,
    ) -> Result<(), String> {
        let h_dim = self.config.hidden_size;
        let n_q = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let eps = self.config.rms_norm_eps_bits;
        let theta = self.config.rope_theta_bits;
        let max_seq = self.max_seq_len;
        let act_dtype = self.config.act_dtype;
        let bb_dtype = backbone_dtype_code(act_dtype);
        let kv_layer_bytes = layer_kv_byte_stride(n_kv, max_seq, hd, act_dtype);
        // For `n == 1` Draft decode (1 WG/row), unfused `elem_residual_add_fp16` (7.2 KB, 24 VGPRs)
        // + `backbone_layernorm_fp16` (21.1 KB) is empirically faster (+5.2 tok/s on Pythia-410M)
        // than the heavier fused `backbone_add3_layernorm_fp16` (23.6 KB); keep fusion active for
        // batched `n > 1` Verify/Prefill where it saves a full `hidden_a` round-trip and barrier.
        let can_fuse_fp16_add3_ln = bb_dtype == BACKBONE_DTYPE_F16
            && n > 1
            && self.config.use_parallel_residual
            && h_dim > 0
            && h_dim <= 4096
            && (h_dim & 1) == 0
            && (self.mlp_gate_buf.byte_len as u64) >= (n as u64) * (h_dim as u64) * 2
            && (self.mlp_up_buf.byte_len as u64) >= (n as u64) * (h_dim as u64) * 2;
        let mut has_pending_add3 = false;

            for (layer_idx, layer) in self.resolved.layers.iter().enumerate() {
                let (kv_k_layer, kv_v_layer) = layer_kv_bindings(&self.kv_cache_k, &self.kv_cache_v, layer_idx, kv_layer_bytes);

                let use_parallel_ln_pair = self.config.use_parallel_residual
                    && (self.mlp_gate_buf.byte_len as u64) >= (n as u64) * (h_dim as u64) * 2;

                // 1. Input LayerNorm (+ concurrent Post-Attention LayerNorm -> `mlp_gate_buf`
                //    when `use_parallel_residual` is true; fused with prior layer's `add3`
                //    in `backbone_add3_layernorm_fp16` on pure-`FP16` parallel-residual layers).
                if has_pending_add3 {
                    record_add3_layernorm_pair_fp16(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.hidden_a_buf),
                        BufferBinding::whole(&self.q_buf),
                        BufferBinding::whole(&self.mlp_up_buf),
                        BufferBinding::whole(&layer.input_layernorm.weight_buf1),
                        layer
                            .input_layernorm_bias
                            .as_deref()
                            .map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.hidden_b_buf),
                        BufferBinding::whole(&layer.post_attention_layernorm.weight_buf1),
                        layer
                            .post_attention_layernorm_bias
                            .as_deref()
                            .map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.mlp_gate_buf),
                        n,
                        h_dim,
                        eps,
                    )?;
                    has_pending_add3 = false;
                } else if use_parallel_ln_pair {
                    record_layernorm_pair(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.hidden_a_buf),
                        BufferBinding::whole(&layer.input_layernorm.weight_buf1),
                        layer
                            .input_layernorm_bias
                            .as_deref()
                            .map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.hidden_b_buf),
                        BufferBinding::whole(&layer.post_attention_layernorm.weight_buf1),
                        layer
                            .post_attention_layernorm_bias
                            .as_deref()
                            .map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.mlp_gate_buf),
                        n,
                        h_dim,
                        eps,
                        bb_dtype,
                    )?;
                } else {
                    record_layernorm(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.hidden_a_buf),
                        BufferBinding::whole(&layer.input_layernorm.weight_buf1),
                        layer
                            .input_layernorm_bias
                            .as_deref()
                            .map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.hidden_b_buf),
                        n,
                        h_dim,
                        eps,
                        bb_dtype,
                    )?;
                }

                // 2..4. Fast overlapped parallel-residual Mode-A Draft `N == 1` path:
                // cuts barriers/layer from 13 to 8 (`-120` full GPU pipeline stalls/Draft step)
                // by overlapping `(qkv_proj, up_proj)`, `(rope, gelu)`, `(gqa, down_stage_a)`,
                // `(down_gemv, o_stage_a)`, and `(down_splitk_reduce, o_gemv)`.
                let can_overlap_draft_layer = use_parallel_ln_pair
                    && is_mode_a_draft
                    && n == 1
                    && (self.mlp_up_buf.byte_len as u64) >= (h_dim as u64) * 2
                    && match (&layer.qkv, &layer.ffn) {
                        (
                            LayerQkvWeights::FusedGptNeoX { qkv_proj, .. },
                            LayerFfnWeights::Gelu {
                                up_proj, down_proj, ..
                            },
                        ) => {
                            can_overlap_independent_draft_pair(
                                &self.ctx,
                                &self.mat_scratch,
                                qkv_proj,
                                up_proj,
                            ) && is_subtractive_seven_octave_draft_eligible(
                                &self.ctx,
                                &layer.o_proj,
                                true,
                            ) && is_subtractive_seven_octave_draft_eligible(
                                &self.ctx, down_proj, true,
                            ) && layer
                                .o_proj
                                .buf1_header
                                .as_ref()
                                .is_some_and(|b| b.orig_m >= 1024 && b.orig_k.div_ceil(64) <= 32)
                                && down_proj.buf1_header.as_ref().is_some_and(|bd| {
                                    let align = (self
                                        .ctx
                                        .caps
                                        .min_storage_buffer_offset_alignment
                                        as usize)
                                        .max(256);
                                    let need = draft_stage_a_slice_bytes(bd.orig_k, align)
                                        .saturating_add(draft_stage_a_slice_bytes(h_dim, align));
                                    need <= self.mat_scratch.sliced_act_buf.byte_len()
                                })
                        }
                        _ => false,
                    };

                if can_overlap_draft_layer {
                    if let (
                        LayerQkvWeights::FusedGptNeoX { qkv_proj, qkv_bias },
                        LayerFfnWeights::Gelu {
                            up_proj,
                            up_bias,
                            down_proj,
                            down_bias,
                            tanh_approx,
                        },
                    ) = (&layer.qkv, &layer.ffn)
                    {
                        let inter = self.config.intermediate_size;
                        // Concurrent `qkv_proj` + `up_proj` (2 barriers total).
                        record_subtractive_draft_independent_pair(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            qkv_proj,
                            BufferBinding::whole(&self.hidden_b_buf),
                            qkv_bias
                                .as_deref()
                                .map(|b| BufferBinding::whole(&b.weight_buf1)),
                            BufferBinding::whole(&self.qkv_packed_buf),
                            up_proj,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            up_bias
                                .as_deref()
                                .map(|b| BufferBinding::whole(&b.weight_buf1)),
                            BufferBinding::whole(&self.mlp_up_buf),
                            act_dtype,
                            act_dtype,
                        )?;
                        // Concurrent `rope_gptneox_qkv_cache` + `elem_gelu` (1 barrier).
                        record_rope_gptneox_qkv_cache_no_barrier(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.qkv_packed_buf),
                            seq_pos_binding,
                            BufferBinding::whole(&self.q_buf),
                            kv_k_layer,
                            kv_v_layer,
                            n,
                            n_q,
                            hd,
                            self.config.rotary_dim,
                            max_seq,
                            theta,
                            pos_override,
                            bb_dtype,
                        )?;
                        record_elem_gelu(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.mlp_up_buf),
                            BufferBinding::whole(&self.mlp_gate_buf),
                            n * inter,
                            *tanh_approx,
                            bb_dtype,
                        )?;
                        // Concurrent `gqa` + `down_stage_a`, then `down_gemv` + `o_stage_a`,
                        // then `down_splitk_reduce` + `o_gemv` (3 barriers total).
                        record_gqa_causal_attention_no_barrier(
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
                            bb_dtype,
                        )?;
                        record_subtractive_draft_down_and_o_overlap(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            down_proj,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            down_bias
                                .as_deref()
                                .map(|b| BufferBinding::whole(&b.weight_buf1)),
                            BufferBinding::whole(&self.mlp_up_buf),
                            &layer.o_proj,
                            BufferBinding::whole(&self.hidden_b_buf),
                            layer
                                .o_proj_bias
                                .as_deref()
                                .map(|b| BufferBinding::whole(&b.weight_buf1)),
                            BufferBinding::whole(&self.q_buf),
                            act_dtype,
                            act_dtype,
                        )?;
                        // Final parallel residual `add3(hidden_a, q_buf, mlp_up_buf -> hidden_a)`,
                        // deferred into the next layer's fused `backbone_add3_layernorm_fp16` when active.
                        if can_fuse_fp16_add3_ln {
                            has_pending_add3 = true;
                        } else {
                            record_elem_residual_add(
                                &self.ctx,
                                rec,
                                BufferBinding::whole(&self.hidden_a_buf),
                                BufferBinding::whole(&self.q_buf),
                                Some(BufferBinding::whole(&self.mlp_up_buf)),
                                BufferBinding::whole(&self.hidden_a_buf),
                                n * h_dim,
                                bb_dtype,
                            )?;
                        }
                        continue;
                    }
                }

                // Fast overlapped parallel-residual Verify (`N >= 1`) path:
                // overlaps `(qkv_proj, up_proj)`, `(rope, gelu)`, and `(o_proj, down_proj)`
                // across all 64 CUs (`o_proj` & `down_proj` are only 16 WGs each alone!),
                // cutting Verify barriers from 16 to 9/layer (`0` extra VRAM).
                if use_parallel_ln_pair
                    && !is_mode_a_draft
                    && n >= 1
                    && (self.mlp_up_buf.byte_len as u64) >= (n as u64) * (h_dim as u64) * 2
                {
                    if let (
                        LayerQkvWeights::FusedGptNeoX { qkv_proj, qkv_bias },
                        LayerFfnWeights::Gelu {
                            up_proj,
                            up_bias,
                            down_proj,
                            down_bias,
                            tanh_approx,
                        },
                    ) = (&layer.qkv, &layer.ffn)
                    {
                        let inter = self.config.intermediate_size;
                        if record_subtractive_verify_independent_pair(
                            &self.ctx,
                            rec,
                            &mut self.mat_scratch,
                            qkv_proj,
                            BufferBinding::whole(&self.hidden_b_buf),
                            qkv_bias
                                .as_deref()
                                .map(|b| BufferBinding::whole(&b.weight_buf1)),
                            BufferBinding::whole(&self.qkv_packed_buf),
                            up_proj,
                            BufferBinding::whole(&self.mlp_gate_buf),
                            up_bias
                                .as_deref()
                                .map(|b| BufferBinding::whole(&b.weight_buf1)),
                            BufferBinding::whole(&self.mlp_up_buf),
                            n,
                            act_dtype,
                            act_dtype,
                        )? {
                            record_rope_gptneox_qkv_cache_no_barrier(
                                &self.ctx,
                                rec,
                                BufferBinding::whole(&self.qkv_packed_buf),
                                seq_pos_binding,
                                BufferBinding::whole(&self.q_buf),
                                kv_k_layer,
                                kv_v_layer,
                                n,
                                n_q,
                                hd,
                                self.config.rotary_dim,
                                max_seq,
                                theta,
                                pos_override,
                                bb_dtype,
                            )?;
                            record_elem_gelu(
                                &self.ctx,
                                rec,
                                BufferBinding::whole(&self.mlp_up_buf),
                                BufferBinding::whole(&self.mlp_gate_buf),
                                n * inter,
                                *tanh_approx,
                                bb_dtype,
                            )?;
                            record_gqa_causal_attention(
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
                                bb_dtype,
                            )?;
                            if !record_subtractive_verify_independent_pair(
                                &self.ctx,
                                rec,
                                &mut self.mat_scratch,
                                &layer.o_proj,
                                BufferBinding::whole(&self.hidden_b_buf),
                                layer
                                    .o_proj_bias
                                    .as_deref()
                                    .map(|b| BufferBinding::whole(&b.weight_buf1)),
                                BufferBinding::whole(&self.q_buf),
                                down_proj,
                                BufferBinding::whole(&self.mlp_gate_buf),
                                down_bias
                                    .as_deref()
                                    .map(|b| BufferBinding::whole(&b.weight_buf1)),
                                BufferBinding::whole(&self.mlp_up_buf),
                                n,
                                act_dtype,
                                act_dtype,
                            )? {
                                self.mat_scratch.clear_stage_a_cache();
                                record_linear_with_dtype(
                                    &self.ctx,
                                    rec,
                                    &mut self.mat_scratch,
                                    &layer.o_proj,
                                    BufferBinding::whole(&self.hidden_b_buf),
                                    layer
                                        .o_proj_bias
                                        .as_deref()
                                        .map(|b| BufferBinding::whole(&b.weight_buf1)),
                                    BufferBinding::whole(&self.q_buf),
                                    n,
                                    false,
                                    act_dtype,
                                    act_dtype,
                                )?;
                                self.mat_scratch.clear_stage_a_cache();
                                record_linear_with_dtype(
                                    &self.ctx,
                                    rec,
                                    &mut self.mat_scratch,
                                    down_proj,
                                    BufferBinding::whole(&self.mlp_gate_buf),
                                    down_bias
                                        .as_deref()
                                        .map(|b| BufferBinding::whole(&b.weight_buf1)),
                                    BufferBinding::whole(&self.mlp_up_buf),
                                    n,
                                    false,
                                    act_dtype,
                                    act_dtype,
                                )?;
                            }
                            if can_fuse_fp16_add3_ln {
                                has_pending_add3 = true;
                            } else {
                                record_elem_residual_add(
                                    &self.ctx,
                                    rec,
                                    BufferBinding::whole(&self.hidden_a_buf),
                                    BufferBinding::whole(&self.q_buf),
                                    Some(BufferBinding::whole(&self.mlp_up_buf)),
                                    BufferBinding::whole(&self.hidden_a_buf),
                                    n * h_dim,
                                    bb_dtype,
                                )?;
                            }
                            continue;
                        }
                    }
                }

                // 2. Drop-in GPT-NeoX Attention (interleaved QKV -> partial RoPE -> GQA -> dense -> q_buf).
                record_gpt_neox_attention_standard(
                    &self.ctx,
                    rec,
                    &mut self.mat_scratch,
                    &self.config,
                    layer,
                    &self.hidden_b_buf,
                    &self.qkv_packed_buf,
                    &self.q_buf,
                    kv_k_layer,
                    kv_v_layer,
                    seq_pos_binding,
                    n,
                    max_seq,
                    is_mode_a_draft,
                    pos_override,
                )?;

                // 3. Post-Attention LayerNorm (already computed into `mlp_gate_buf` when
                //    `use_parallel_ln_pair` is active).
                if !self.config.use_parallel_residual {
                    record_elem_residual_add(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.hidden_a_buf),
                        BufferBinding::whole(&self.q_buf),
                        None,
                        BufferBinding::whole(&self.hidden_a_buf),
                        n * h_dim,
                        bb_dtype,
                    )?;
                }
                if !use_parallel_ln_pair {
                    record_layernorm(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.hidden_a_buf),
                        BufferBinding::whole(&layer.post_attention_layernorm.weight_buf1),
                        layer
                            .post_attention_layernorm_bias
                            .as_deref()
                            .map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.hidden_b_buf),
                        n,
                        h_dim,
                        eps,
                        bb_dtype,
                    )?;
                }

                // 4. GELU MLP + Residual (`add3` when `use_parallel_residual`, else `add2`).
                self.mat_scratch.clear_stage_a_cache();
                if let LayerFfnWeights::Gelu {
                    up_proj,
                    up_bias,
                    down_proj,
                    down_bias,
                    tanh_approx,
                } = &layer.ffn
                {
                    let inter = self.config.intermediate_size;
                    let ffn_in = if use_parallel_ln_pair {
                        BufferBinding::whole(&self.mlp_gate_buf)
                    } else {
                        BufferBinding::whole(&self.hidden_b_buf)
                    };
                    record_linear_with_dtype(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        up_proj,
                        ffn_in,
                        up_bias
                            .as_deref()
                            .map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.mlp_up_buf),
                        n,
                        is_mode_a_draft,
                        act_dtype,
                        act_dtype,
                    )?;
                    record_elem_gelu(
                        &self.ctx,
                        rec,
                        BufferBinding::whole(&self.mlp_up_buf),
                        BufferBinding::whole(&self.mlp_gate_buf),
                        n * inter,
                        *tanh_approx,
                        bb_dtype,
                    )?;
                    self.mat_scratch.clear_stage_a_cache();
                    // When deferring `add3` into the next layer's `backbone_add3_layernorm_fp16`,
                    // write `down_proj` into `mlp_up_buf` instead of `hidden_b_buf` so `out1`
                    // (`hidden_b_buf`) never aliases `mlp_out`.
                    let down_out_buf = if can_fuse_fp16_add3_ln {
                        BufferBinding::whole(&self.mlp_up_buf)
                    } else {
                        BufferBinding::whole(&self.hidden_b_buf)
                    };
                    record_linear_with_dtype(
                        &self.ctx,
                        rec,
                        &mut self.mat_scratch,
                        down_proj,
                        BufferBinding::whole(&self.mlp_gate_buf),
                        down_bias
                            .as_deref()
                            .map(|b| BufferBinding::whole(&b.weight_buf1)),
                        down_out_buf,
                        n,
                        is_mode_a_draft,
                        act_dtype,
                        act_dtype,
                    )?;
                    if can_fuse_fp16_add3_ln {
                        has_pending_add3 = true;
                    } else if self.config.use_parallel_residual {
                        record_elem_residual_add(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.hidden_a_buf),
                            BufferBinding::whole(&self.q_buf),
                            Some(BufferBinding::whole(&self.hidden_b_buf)),
                            BufferBinding::whole(&self.hidden_a_buf),
                            n * h_dim,
                            bb_dtype,
                        )?;
                    } else {
                        record_elem_residual_add(
                            &self.ctx,
                            rec,
                            BufferBinding::whole(&self.hidden_a_buf),
                            BufferBinding::whole(&self.hidden_b_buf),
                            None,
                            BufferBinding::whole(&self.hidden_a_buf),
                            n * h_dim,
                            bb_dtype,
                        )?;
                    }
                } else {
                    return Err("GPTNeoX layer missing Gelu FFN weights".to_string());
                }
            }

            // Final LayerNorm -> hidden_b_buf for `lm_head` (fused with last layer's `add3`
            // via `backbone_add3_layernorm_fp16` `single_ln_only` when pending).
            if has_pending_add3 {
                record_add3_layernorm_single_fp16(
                    &self.ctx,
                    rec,
                    BufferBinding::whole(&self.hidden_a_buf),
                    BufferBinding::whole(&self.q_buf),
                    BufferBinding::whole(&self.mlp_up_buf),
                    BufferBinding::whole(&self.resolved.final_norm.weight_buf1),
                    self.resolved
                        .final_norm_bias
                        .as_deref()
                        .map(|b| BufferBinding::whole(&b.weight_buf1)),
                    BufferBinding::whole(&self.hidden_b_buf),
                    n,
                    h_dim,
                    eps,
                )?;
            } else {
                record_layernorm(
                    &self.ctx,
                    rec,
                    BufferBinding::whole(&self.hidden_a_buf),
                    BufferBinding::whole(&self.resolved.final_norm.weight_buf1),
                    self.resolved
                        .final_norm_bias
                        .as_deref()
                        .map(|b| BufferBinding::whole(&b.weight_buf1)),
                    BufferBinding::whole(&self.hidden_b_buf),
                    n,
                    h_dim,
                    eps,
                    bb_dtype,
                )?;
            }

        Ok(())
    }
}
