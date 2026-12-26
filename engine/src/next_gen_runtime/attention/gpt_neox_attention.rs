// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in GPT-NeoX interleaved QKV + partial RoPE + Causal GQA attention
//! (`engine/src/next_gen_runtime/attention/gpt_neox_attention.rs`).
//!
//! Used by: `crate::next_gen_runtime::model_families::gpt_neox`.
//! Calls: `crate::next_gen_runtime::{backbone_ops, dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::attention::{AttentionDescriptor, AttentionKind};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, record_gqa_causal_attention, record_rope_gptneox_qkv_cache,
};
use crate::next_gen_runtime::dispatch_matrix::{record_linear_with_dtype, MatrixDispatchScratch};
use crate::next_gen_runtime::model_families::config_and_weights::{
    LayerQkvWeights, NextGenModelConfig, ResolvedLayerWeights,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Descriptor for GPT-NeoX interleaved-QKV partial-RoPE attention (`Pythia`).
pub struct GptNeoXAttention;

impl AttentionDescriptor for GptNeoXAttention {
    fn kind(&self) -> AttentionKind {
        AttentionKind::GptNeoXPartialRopeGqa
    }

    fn name(&self) -> &'static str {
        "gpt_neox_partial_rope_gqa"
    }

    fn supports_mrope(&self) -> bool {
        false
    }

    fn uses_sparse_blocks(&self) -> bool {
        false
    }
}

/// Record non-overlapped GPT-NeoX attention (`FusedGptNeoX QKV -> partial RoPE + KV write -> GQA -> dense -> q_buf`).
#[allow(clippy::too_many_arguments)]
pub fn record_gpt_neox_attention_standard(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    config: &NextGenModelConfig,
    layer: &ResolvedLayerWeights,
    hidden_b_buf: &VulkanDeviceBuffer,
    qkv_packed_buf: &VulkanDeviceBuffer,
    q_buf: &VulkanDeviceBuffer,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    seq_pos_binding: BufferBinding,
    n: u32,
    max_seq: u32,
    is_mode_a_draft: bool,
    pos_override: Option<u32>,
) -> Result<(), String> {
    let n_q = config.num_attention_heads;
    let n_kv = config.num_key_value_heads;
    let hd = config.head_dim;
    let theta = config.rope_theta_bits;
    let act_dtype = config.act_dtype;
    let bb_dtype = backbone_dtype_code(act_dtype);

    mat_scratch.clear_stage_a_cache();
    if let LayerQkvWeights::FusedGptNeoX { qkv_proj, qkv_bias } = &layer.qkv {
        record_linear_with_dtype(
            ctx,
            rec,
            mat_scratch,
            qkv_proj,
            BufferBinding::whole(hidden_b_buf),
            qkv_bias
                .as_deref()
                .map(|b| BufferBinding::whole(&b.weight_buf1)),
            BufferBinding::whole(qkv_packed_buf),
            n,
            is_mode_a_draft,
            act_dtype,
            act_dtype,
        )?;
    } else {
        return Err("GPTNeoX layer missing FusedGptNeoX QKV weights".to_string());
    }

    record_rope_gptneox_qkv_cache(
        ctx,
        rec,
        BufferBinding::whole(qkv_packed_buf),
        seq_pos_binding,
        BufferBinding::whole(q_buf),
        kv_k_layer,
        kv_v_layer,
        n,
        n_q,
        hd,
        config.rotary_dim,
        max_seq,
        theta,
        pos_override,
        bb_dtype,
    )?;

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

    mat_scratch.clear_stage_a_cache();
    record_linear_with_dtype(
        ctx,
        rec,
        mat_scratch,
        &layer.o_proj,
        BufferBinding::whole(hidden_b_buf),
        layer
            .o_proj_bias
            .as_deref()
            .map(|b| BufferBinding::whole(&b.weight_buf1)),
        BufferBinding::whole(q_buf),
        n,
        is_mode_a_draft,
        act_dtype,
        act_dtype,
    )?;
    Ok(())
}
