// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in Standard Grouped-Query Attention (GQA) with RoPE / M-RoPE and optional QK-Norm
//! (`engine/src/next_gen_runtime/attention/standard_gqa.rs`).
//!
//! Used by: `crate::next_gen_runtime::model_families::standard_decoder`.
//! Calls: `crate::next_gen_runtime::{backbone_ops, dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::attention::{AttentionDescriptor, AttentionKind};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, effective_rotary_dim, record_gqa_causal_attention,
    record_rmsnorm_pair_strided_typed, record_rmsnorm_pair_typed, record_rmsnorm_typed,
    record_rope_mrope_split_qkv_cache_typed, record_rope_split_qkv_cache_typed_with_layout,
    record_rope_split_qkv_qknorm_cache_bf16_with_layout, ROPE_FLAG_PACKED_QK, ROPE_FLAG_PACKED_QKV,
};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, MatrixDispatchScratch,
};
use crate::next_gen_runtime::model_families::config_and_weights::{
    LayerQkvWeights, NextGenModelConfig, ResolvedLayerWeights,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Descriptor for Standard GQA (`Llama` / `Qwen2` / `Qwen3` / `OLMoE` / `Mistral` / `DeepSeek`).
pub struct StandardGqaAttention;

impl AttentionDescriptor for StandardGqaAttention {
    fn kind(&self) -> AttentionKind {
        AttentionKind::StandardGqa
    }

    fn name(&self) -> &'static str {
        "standard_gqa"
    }

    fn supports_mrope(&self) -> bool {
        true
    }

    fn uses_sparse_blocks(&self) -> bool {
        false
    }
}

/// Record one Standard GQA attention block (`QKV proj -> optional QK-Norm -> RoPE/M-RoPE + KV write
/// -> Causal GQA -> o_proj -> q_buf`).
#[allow(clippy::too_many_arguments)]
pub fn record_standard_gqa_attention(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    config: &NextGenModelConfig,
    layer: &ResolvedLayerWeights,
    layer_idx: usize,
    hidden_b_buf: &VulkanDeviceBuffer,
    q_buf: &VulkanDeviceBuffer,
    k_buf: &VulkanDeviceBuffer,
    v_buf: &VulkanDeviceBuffer,
    qkv_packed_buf: &VulkanDeviceBuffer,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    seq_pos_binding: BufferBinding,
    mrope_pos_buf: Option<&VulkanDeviceBuffer>,
    qk_norm_tail_word_off: Option<u32>,
    n: u32,
    max_seq: u32,
    rms_flags: u32,
    is_mode_a_draft: bool,
    pos_override: Option<u32>,
) -> Result<(), String> {
    let n_q = config.num_attention_heads;
    let n_kv = config.num_key_value_heads;
    let hd = config.head_dim;
    let eps = config.rms_norm_eps_bits;
    let theta = config.rope_theta_bits;
    let act_dtype = config.act_dtype;
    let bb_dtype = backbone_dtype_code(act_dtype);

    mat_scratch.clear_stage_a_cache();
    let norm_in = BufferBinding::whole(hidden_b_buf);

    let (q_in_b, k_in_b, v_in_b, rope_packed_flag, qkv_row_stride) = match &layer.qkv {
        LayerQkvWeights::StackedQkv { qkv_proj } => {
            record_linear_with_dtype(
                ctx,
                rec,
                mat_scratch,
                qkv_proj,
                norm_in,
                None,
                BufferBinding::whole(qkv_packed_buf),
                n,
                is_mode_a_draft,
                act_dtype,
                act_dtype,
            )?;
            let b = BufferBinding::whole(qkv_packed_buf);
            (b, b, b, ROPE_FLAG_PACKED_QKV, (n_q + 2 * n_kv) * hd)
        }
        LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
            record_linear_with_dtype_siblings(
                ctx,
                rec,
                mat_scratch,
                &[
                    (qk_proj.as_ref(), None, BufferBinding::whole(qkv_packed_buf)),
                    (v_proj.as_ref(), None, BufferBinding::whole(v_buf)),
                ],
                norm_in,
                n,
                is_mode_a_draft,
                act_dtype,
                act_dtype,
            )?;
            let qk_b = BufferBinding::whole(qkv_packed_buf);
            (
                qk_b,
                qk_b,
                BufferBinding::whole(v_buf),
                ROPE_FLAG_PACKED_QK,
                (n_q + n_kv) * hd,
            )
        }
        LayerQkvWeights::Separate {
            q_proj,
            k_proj,
            v_proj,
        } => {
            record_linear_with_dtype_siblings(
                ctx,
                rec,
                mat_scratch,
                &[
                    (q_proj.as_ref(), None, BufferBinding::whole(q_buf)),
                    (k_proj.as_ref(), None, BufferBinding::whole(k_buf)),
                    (v_proj.as_ref(), None, BufferBinding::whole(v_buf)),
                ],
                norm_in,
                n,
                is_mode_a_draft,
                act_dtype,
                act_dtype,
            )?;
            (
                BufferBinding::whole(q_buf),
                BufferBinding::whole(k_buf),
                BufferBinding::whole(v_buf),
                0u32,
                0u32,
            )
        }
        LayerQkvWeights::FusedGptNeoX { .. } => {
            return Err("unexpected FusedGptNeoX inside StandardGqa attention path".to_string());
        }
    };

    let eff_rotary_dim = effective_rotary_dim(hd, config.rotary_dim);
    if let (Some(tail_off), 2, 128, 128, [0, 0, 0]) = (
        qk_norm_tail_word_off,
        rms_flags,
        hd,
        eff_rotary_dim,
        config.mrope_section,
    ) {
        let base_tail = if is_mode_a_draft { 64u32 } else { tail_off };
        let qk_w_word_off = base_tail + (layer_idx as u32) * 132;
        record_rope_split_qkv_qknorm_cache_bf16_with_layout(
            ctx,
            rec,
            q_in_b,
            k_in_b,
            v_in_b,
            seq_pos_binding,
            BufferBinding::whole(q_buf),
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
                    let total_packed_bytes = qkv_packed_buf.byte_len() as u64;
                    let k_slice = BufferBinding::slice(
                        qkv_packed_buf,
                        q_off_bytes,
                        total_packed_bytes - q_off_bytes,
                    );
                    record_rmsnorm_pair_strided_typed(
                        ctx,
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
                        bb_dtype,
                    )?;
                } else {
                    record_rmsnorm_pair_typed(
                        ctx,
                        rec,
                        BufferBinding::whole(q_buf),
                        BufferBinding::whole(&qn.weight_buf1),
                        BufferBinding::whole(q_buf),
                        qn_rows,
                        qn_dim,
                        BufferBinding::whole(k_buf),
                        BufferBinding::whole(&kn.weight_buf1),
                        BufferBinding::whole(k_buf),
                        kn_rows,
                        kn_dim,
                        eps,
                        rms_flags,
                        bb_dtype,
                    )?;
                }
            }
            (Some(qn), None) => {
                let qn_dim = qn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                let qn_rows = (n * n_q * hd) / qn_dim.max(1);
                record_rmsnorm_typed(
                    ctx,
                    rec,
                    BufferBinding::whole(q_buf),
                    BufferBinding::whole(&qn.weight_buf1),
                    BufferBinding::whole(q_buf),
                    qn_rows,
                    qn_dim,
                    eps,
                    rms_flags,
                    bb_dtype,
                )?;
            }
            (None, Some(kn)) => {
                let kn_dim = kn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                let kn_rows = (n * n_kv * hd) / kn_dim.max(1);
                record_rmsnorm_typed(
                    ctx,
                    rec,
                    BufferBinding::whole(k_buf),
                    BufferBinding::whole(&kn.weight_buf1),
                    BufferBinding::whole(k_buf),
                    kn_rows,
                    kn_dim,
                    eps,
                    rms_flags,
                    bb_dtype,
                )?;
            }
            (None, None) => {}
        }

        if let (Some(mp_buf), Some(_base_pos)) = (mrope_pos_buf, pos_override) {
            record_rope_mrope_split_qkv_cache_typed(
                ctx,
                rec,
                q_in_b,
                k_in_b,
                v_in_b,
                BufferBinding::whole(mp_buf),
                BufferBinding::whole(q_buf),
                kv_k_layer,
                kv_v_layer,
                n,
                n_q,
                n_kv,
                hd,
                config.rotary_dim,
                max_seq,
                theta,
                1,
                config.mrope_section,
                config.mrope_interleaved,
                rope_packed_flag,
                bb_dtype,
            )?;
        } else {
            record_rope_split_qkv_cache_typed_with_layout(
                ctx,
                rec,
                q_in_b,
                k_in_b,
                v_in_b,
                seq_pos_binding,
                BufferBinding::whole(q_buf),
                kv_k_layer,
                kv_v_layer,
                n,
                n_q,
                n_kv,
                hd,
                config.rotary_dim,
                max_seq,
                theta,
                pos_override,
                rope_packed_flag,
                bb_dtype,
            )?;
        }
    }

    record_gqa_causal_attention(
        ctx,
        rec,
        BufferBinding::whole(q_buf),
        kv_k_layer,
        kv_v_layer,
        seq_pos_binding,
        BufferBinding::whole(hidden_b_buf),
        n,
        n_q,
        n_kv,
        hd,
        max_seq,
        pos_override,
        bb_dtype,
    )?;

    // o_proj(attn_out) -> q_buf (temporary delta buffer of size [n, h_dim]).
    mat_scratch.clear_stage_a_cache();
    record_linear_with_dtype(
        ctx,
        rec,
        mat_scratch,
        &layer.o_proj,
        BufferBinding::whole(hidden_b_buf),
        None,
        BufferBinding::whole(q_buf),
        n,
        is_mode_a_draft,
        act_dtype,
        act_dtype,
    )?;
    Ok(())
}
