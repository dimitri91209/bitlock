// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact `StickyAccI64` Rotary Position Embedding (`RoPE`, `MRoPE`, `GPTNeoX` partial RoPE)
//! and `GQA` causal / bidirectional attention backbone dispatchers
//! (`engine/src/next_gen_runtime/backbone_ops/rotary_and_attention.rs`).
//!
//! Used by: `crate::next_gen_runtime::backbone_ops` (re-exported flat).
//! Calls: `crate::next_gen_runtime::vulkan_context`, `super::{BACKBONE_DTYPE_BF16}`.

use super::BACKBONE_DTYPE_BF16;
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeSplitQkvPush {
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq_len: u32,
    dtypes_packed: u32,
    flags: u32,
    rope_theta_bits: u32,
    freq_scale_bits: u32,
    pos_override: u32,
    mrope_sections_packed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnDecodeN1Push {
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    dtypes_packed: u32,
    flags: u32,
    scale_bits: u32,
    kv_len_override: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnBatchedPush {
    n_q: u32,
    n_kv: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    dtypes_packed: u32,
    flags: u32,
    scale_bits: u32,
    pos_override: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeGptNeoXPush {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq_len: u32,
    dtypes_packed: u32,
    flags: u32,
    rope_theta_bits: u32,
    freq_scale_bits: u32,
    pos_override: u32,
}


/// Packed QKV input layout flag for `rope_split_qkv_cache` (`0` = separate, `4` = `[N, Q+K+V]`, `8` = `[N, Q+K]` + separate `V`).
pub const ROPE_FLAG_PACKED_QKV: u32 = 4;
pub const ROPE_FLAG_PACKED_QK: u32 = 8;

/// Record `rope_split_qkv_cache` (`StickyAccI64` exact RoPE + StaticCache KV update).
#[allow(clippy::too_many_arguments)]
pub fn record_rope_split_qkv_cache_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_in: BufferBinding,
    k_in: BufferBinding,
    v_in: BufferBinding,
    seq_pos_buf: BufferBinding,
    q_out: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
) -> Result<(), String> {
    record_rope_split_qkv_cache_bf16_with_layout(
        ctx,
        rec,
        q_in,
        k_in,
        v_in,
        seq_pos_buf,
        q_out,
        kv_k_layer,
        kv_v_layer,
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        rope_theta_bits,
        pos_override,
        0,
    )
}

/// Record `rope_split_qkv_cache` with optional `ROPE_FLAG_PACKED_QKV` / `ROPE_FLAG_PACKED_QK`.
#[allow(clippy::too_many_arguments)]
pub fn record_rope_split_qkv_cache_bf16_with_layout(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_in: BufferBinding,
    k_in: BufferBinding,
    v_in: BufferBinding,
    seq_pos_buf: BufferBinding,
    q_out: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
    packed_layout_flag: u32,
) -> Result<(), String> {
    let wg_ov = if head_dim <= 64 {
        Some(ctx.base_spec.subgroup_size)
    } else if head_dim <= 128 {
        Some(64.max(ctx.base_spec.subgroup_size))
    } else {
        None
    };
    let shader_name = if head_dim > 0 && (head_dim & 3) == 0 {
        "rope_split_qkv_bf16"
    } else {
        "rope_split_qkv_cache"
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        7,
        core::mem::size_of::<RopeSplitQkvPush>() as u32,
        wg_ov,
    )?;
    let pc = RopeSplitQkvPush {
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        rotary_dim: head_dim,
        max_seq_len,
        dtypes_packed: BACKBONE_DTYPE_BF16 | (BACKBONE_DTYPE_BF16 << 8),
        flags: (if pos_override.is_some() { 1 } else { 0 }) | packed_layout_flag,
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: pos_override.unwrap_or(0),
        mrope_sections_packed: 0,
    };
    // rope_split_qkv_cache indexes tok = gl_WorkGroupID.x, head_wg = gl_WorkGroupID.y in [0..n_q_heads + n_kv_heads).
    rec.dispatch_raw_pc(
        &pipe,
        &[q_in, k_in, v_in, seq_pos_buf, q_out, kv_k_layer, kv_v_layer],
        bytemuck::bytes_of(&pc),
        n,
        n_q_heads + n_kv_heads,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `rope_split_qkv_cache` with explicit `bb_dtype` (`BACKBONE_DTYPE_{BF16,F16,F32}`).
#[allow(clippy::too_many_arguments)]
pub fn record_rope_split_qkv_cache_typed_with_layout(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_in: BufferBinding,
    k_in: BufferBinding,
    v_in: BufferBinding,
    seq_pos_buf: BufferBinding,
    q_out: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
    packed_layout_flag: u32,
    bb_dtype: u32,
) -> Result<(), String> {
    let wg_ov = if head_dim <= 64 {
        Some(ctx.base_spec.subgroup_size)
    } else if head_dim <= 128 {
        Some(64.max(ctx.base_spec.subgroup_size))
    } else {
        None
    };
    let shader_name = if bb_dtype == BACKBONE_DTYPE_BF16 && head_dim > 0 && (head_dim & 3) == 0 {
        "rope_split_qkv_bf16"
    } else {
        "rope_split_qkv_cache"
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        7,
        core::mem::size_of::<RopeSplitQkvPush>() as u32,
        wg_ov,
    )?;
    let pc = RopeSplitQkvPush {
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        rotary_dim: head_dim,
        max_seq_len,
        dtypes_packed: bb_dtype | (bb_dtype << 8),
        flags: (if pos_override.is_some() { 1 } else { 0 }) | packed_layout_flag,
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: pos_override.unwrap_or(0),
        mrope_sections_packed: 0,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[q_in, k_in, v_in, seq_pos_buf, q_out, kv_k_layer, kv_v_layer],
        bytemuck::bytes_of(&pc),
        n,
        n_q_heads + n_kv_heads,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// `RopeSplitQkvPush.flags` bit `5`: enable 3D multimodal `M-RoPE` (`[pos_t, pos_h, pos_w]`)
/// read from `seq_pos_buf[pos_override + 3 * tok + axis]`.
pub const ROPE_FLAG_MROPE: u32 = 32;

/// Pack `[s_t, s_h, s_w]` section lengths (`<= 1023` each) and `interleaved` mode into
/// `RopeSplitQkvPush.mrope_sections_packed` (`bit 30` = interleaved HF Qwen3-VL/3.5/3.8 layout).
#[inline]
pub const fn pack_mrope_sections(mrope_section: [u32; 3], interleaved: bool) -> u32 {
    (mrope_section[0] & 0x3FF)
        | ((mrope_section[1] & 0x3FF) << 10)
        | ((mrope_section[2] & 0x3FF) << 20)
        | if interleaved { 1u32 << 30 } else { 0u32 }
}

/// Record exact `StickyAccI64` 3D multimodal `M-RoPE` (interleaved or contiguous sections,
/// optional partial `rotary_dim <= head_dim`) + StaticCache `K`/`V` update across `BF16`/`FP16`/`F32`.
///
/// `seq_pos_and_mrope_buf` stores `seq_pos_buf[0]` (base KV cache slot) and per-token triples
/// `[pos_t, pos_h, pos_w]` starting at word offset `mrope_word_off` (`>= 1`).
#[allow(clippy::too_many_arguments)]
pub fn record_rope_mrope_split_qkv_cache_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_in: BufferBinding,
    k_in: BufferBinding,
    v_in: BufferBinding,
    seq_pos_and_mrope_buf: BufferBinding,
    q_out: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    mrope_word_off: u32,
    mrope_section: [u32; 3],
    mrope_interleaved: bool,
    packed_layout_flag: u32,
    bb_dtype: u32,
) -> Result<(), String> {
    let wg_ov = if head_dim <= 64 {
        Some(ctx.base_spec.subgroup_size)
    } else if head_dim <= 128 {
        Some(64.max(ctx.base_spec.subgroup_size))
    } else {
        None
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        "rope_split_qkv_cache",
        7,
        core::mem::size_of::<RopeSplitQkvPush>() as u32,
        wg_ov,
    )?;
    let pc = RopeSplitQkvPush {
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        rotary_dim: rotary_dim.min(head_dim) & !1u32,
        max_seq_len,
        dtypes_packed: bb_dtype | (bb_dtype << 8),
        flags: ROPE_FLAG_MROPE | packed_layout_flag,
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: mrope_word_off,
        mrope_sections_packed: pack_mrope_sections(mrope_section, mrope_interleaved),
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[
            q_in,
            k_in,
            v_in,
            seq_pos_and_mrope_buf,
            q_out,
            kv_k_layer,
            kv_v_layer,
        ],
        bytemuck::bytes_of(&pc),
        n,
        n_q_heads + n_kv_heads,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// `RopeSplitQkvPush.flags` bit `4`: read per-node `tree_position_id_u32[tok]` from
/// `seq_pos_buf[pos_override + tok]` (`Spec 04 §4.3`, `bit 0 = 0`).
pub const ROPE_FLAG_TREE_POS: u32 = 16;

/// `AttnBatchedPush.flags` bit `3`: mask burst keys `[base_pos..base_pos+N_q-1]` using packed
/// `tree_ancestor_mask_u16[q_tok]` at `seq_pos_buf[pos_override + 16 + (q_tok >> 1)]` (`Spec 04 §4.3`, `bit 2 = 0`).
pub const ATTN_FLAG_TREE_MASK: u32 = 8;

/// Record fused per-head `BF16` `q_norm`/`k_norm` (`D = 128`, `cast_mid=true`) + `RoPE` +
/// StaticCache `K`/`V` update (`rope_split_qkv_cache` with `flags bit1=1`, `WG = 64`, `0` LDS).
#[allow(clippy::too_many_arguments)]
pub fn record_rope_split_qkv_qknorm_cache_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_in: BufferBinding,
    k_in: BufferBinding,
    v_in: BufferBinding,
    seq_pos_with_qknorm_buf: BufferBinding,
    q_out: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    qk_norm_word_off: u32,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
) -> Result<(), String> {
    record_rope_split_qkv_qknorm_cache_bf16_with_layout(
        ctx,
        rec,
        q_in,
        k_in,
        v_in,
        seq_pos_with_qknorm_buf,
        q_out,
        kv_k_layer,
        kv_v_layer,
        qk_norm_word_off,
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        rope_theta_bits,
        pos_override,
        0,
    )
}

/// Record fused per-head `BF16` `q_norm`/`k_norm` + `RoPE` + StaticCache with optional packed QKV/QK layout.
#[allow(clippy::too_many_arguments)]
pub fn record_rope_split_qkv_qknorm_cache_bf16_with_layout(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_in: BufferBinding,
    k_in: BufferBinding,
    v_in: BufferBinding,
    seq_pos_with_qknorm_buf: BufferBinding,
    q_out: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    qk_norm_word_off: u32,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
    packed_layout_flag: u32,
) -> Result<(), String> {
    let shader_name = if head_dim == 128 && ctx.base_spec.subgroup_size <= 64 {
        "rope_split_qkv_qknorm_bf16"
    } else {
        "rope_split_qkv_cache"
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        7,
        core::mem::size_of::<RopeSplitQkvPush>() as u32,
        Some(64),
    )?;
    let pc = RopeSplitQkvPush {
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        rotary_dim: head_dim,
        max_seq_len,
        dtypes_packed: BACKBONE_DTYPE_BF16 | (BACKBONE_DTYPE_BF16 << 8),
        flags: (if pos_override.is_some() { 1 } else { 0 })
            | 2
            | packed_layout_flag
            | (qk_norm_word_off << 16),
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: pos_override.unwrap_or(0),
        mrope_sections_packed: 0,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[
            q_in,
            k_in,
            v_in,
            seq_pos_with_qknorm_buf,
            q_out,
            kv_k_layer,
            kv_v_layer,
        ],
        bytemuck::bytes_of(&pc),
        n,
        n_q_heads + n_kv_heads,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

// Disabled (unused Twin-Tree helper, dead_code_audit A4-031):
// Companion tree verify/compact shader `spec_tree_verify_and_kv_compact.{comp,spv}` was relocated to
// `gpu_vulkan/dead_shaders/`; the underlying `rope_split_qkv_cache` backbone shader remains live.
/*
/// Record Twin-Tree `RoPE` + StaticCache `K`/`V` update (with optional fused `q_norm`/`k_norm`),
/// reading per-node `tree_position_id_u32[tok]` from `seq_pos_buf[tree_state_word_off + tok]`
/// (`ROPE_FLAG_TREE_POS = 16`, `bit 0 = 0`, `Spec 04 §4.3`, `0` intra-burst host syncs).
#[allow(clippy::too_many_arguments)]
pub fn record_rope_split_qkv_tree_cache_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_in: BufferBinding,
    k_in: BufferBinding,
    v_in: BufferBinding,
    seq_pos_with_tree_buf: BufferBinding,
    q_out: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    qk_norm_word_off: Option<u32>,
    tree_state_word_off: u32,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    packed_layout_flag: u32,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline_wg(
        "rope_split_qkv_cache",
        7,
        core::mem::size_of::<RopeSplitQkvPush>() as u32,
        Some(64),
    )?;
    let qk_norm_flags = match qk_norm_word_off {
        Some(word_off) => 2 | (word_off << 16),
        None => 0,
    };
    let pc = RopeSplitQkvPush {
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        rotary_dim: head_dim,
        max_seq_len,
        dtypes_packed: BACKBONE_DTYPE_BF16 | (BACKBONE_DTYPE_BF16 << 8),
        flags: ROPE_FLAG_TREE_POS | qk_norm_flags | packed_layout_flag,
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: tree_state_word_off,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[
            q_in,
            k_in,
            v_in,
            seq_pos_with_tree_buf,
            q_out,
            kv_k_layer,
            kv_v_layer,
        ],
        bytemuck::bytes_of(&pc),
        n,
        n_q_heads + n_kv_heads,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}
*/

/// Record exact `StickyAccI64` bidirectional flat `[N, H, D]` self-attention via
/// `attn_batched_gqa_or_bi` (`flags = 2`: `is_causal = 0`, `kv_layout_interleaved = 1`).
///
/// Used by: `multimodal_vlm`, `multimodal_audio` (matching `model_runner.rs:6859, 7142`).
#[allow(clippy::too_many_arguments)]
pub fn record_attn_bidirectional_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_buf: BufferBinding,
    k_buf: BufferBinding,
    v_buf: BufferBinding,
    seq_pos_buf: BufferBinding,
    out_buf: BufferBinding,
    n_seq: u32,
    n_heads: u32,
    head_dim: u32,
    backbone_dtype: u32,
) -> Result<(), String> {
    if n_seq == 0 || n_heads == 0 || head_dim == 0 {
        return Ok(());
    }
    let scale_bits = (1.0f32 / (head_dim as f32).sqrt()).to_bits();
    let dtypes_packed = backbone_dtype | (backbone_dtype << 8) | (backbone_dtype << 16);
    let pipe = ctx.load_backbone_pipeline(
        "attn_batched_gqa_or_bi",
        5,
        core::mem::size_of::<AttnBatchedPush>() as u32,
    )?;
    let pc = AttnBatchedPush {
        n_q: n_seq,
        n_kv: n_seq,
        n_q_heads: n_heads,
        n_kv_heads: n_heads,
        head_dim,
        max_seq_len: n_seq,
        dtypes_packed,
        flags: 2,
        scale_bits,
        pos_override: 0,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[q_buf, k_buf, v_buf, seq_pos_buf, out_buf],
        bytemuck::bytes_of(&pc),
        n_seq,
        n_heads,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record exact `StickyAccI64` GQA causal attention (`N == 1` decode or `N > 1` batched prefill/verify)
/// for either `BF16` or `FP16` activations and KV cache without a trailing barrier.
#[allow(clippy::too_many_arguments)]
pub fn record_gqa_causal_attention_no_barrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_buf: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    seq_pos_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    pos_override: Option<u32>,
    backbone_dtype: u32,
) -> Result<(), String> {
    let scale_bits = (1.0f32 / (head_dim as f32).sqrt()).to_bits();
    let dtypes_packed =
        backbone_dtype | (backbone_dtype << 8) | (backbone_dtype << 16);
    let use_bf16_gqa = backbone_dtype == BACKBONE_DTYPE_BF16
        && head_dim > 0
        && head_dim <= 256
        && (head_dim & 1) == 0;
    if n == 1 {
        let max_wg = ctx
            .caps
            .max_compute_work_group_invocations
            .min(ctx.caps.max_compute_work_group_size[0]);
        let wg_ov = if head_dim == 128 && max_wg >= 512 && ctx.base_spec.subgroup_size >= 32 {
            Some(512)
        } else {
            None
        };
        let shader_name = if use_bf16_gqa {
            "attn_decode_n1_gqa_bf16"
        } else {
            "attn_decode_n1_gqa"
        };
        let pipe = ctx.load_backbone_pipeline_wg(
            shader_name,
            5,
            core::mem::size_of::<AttnDecodeN1Push>() as u32,
            wg_ov,
        )?;
        let pc = AttnDecodeN1Push {
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            dtypes_packed,
            flags: if pos_override.is_some() { 1 } else { 0 },
            scale_bits,
            kv_len_override: pos_override.map_or(0, |p| p + 1),
        };
        rec.dispatch_raw_pc(
            &pipe,
            &[q_buf, kv_k_layer, kv_v_layer, seq_pos_buf, out_buf],
            bytemuck::bytes_of(&pc),
            n_q_heads,
            1,
            1,
        )?;
    } else {
        let shader_name = if use_bf16_gqa {
            "attn_batched_gqa_bf16"
        } else {
            "attn_batched_gqa_or_bi"
        };
        let pipe = ctx.load_backbone_pipeline(
            shader_name,
            5,
            core::mem::size_of::<AttnBatchedPush>() as u32,
        )?;
        let pc = AttnBatchedPush {
            n_q: n,
            n_kv: pos_override.map_or(0, |p| p + n),
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            dtypes_packed,
            flags: 1 | if pos_override.is_some() { 4 } else { 0 },
            scale_bits,
            pos_override: pos_override.unwrap_or(0),
        };
        // attn_batched_gqa_or_bi indexes q_tok = gl_WorkGroupID.x, h_q = gl_WorkGroupID.y.
        rec.dispatch_raw_pc(
            &pipe,
            &[q_buf, kv_k_layer, kv_v_layer, seq_pos_buf, out_buf],
            bytemuck::bytes_of(&pc),
            n,
            n_q_heads,
            1,
        )?;
    }
    Ok(())
}

/// Record exact `StickyAccI64` GQA causal attention (`N == 1` decode or `N > 1` batched prefill/verify)
/// for either `BF16` or `FP16` activations and KV cache.
#[allow(clippy::too_many_arguments)]
pub fn record_gqa_causal_attention(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_buf: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    seq_pos_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    pos_override: Option<u32>,
    backbone_dtype: u32,
) -> Result<(), String> {
    record_gqa_causal_attention_no_barrier(
        ctx,
        rec,
        q_buf,
        kv_k_layer,
        kv_v_layer,
        seq_pos_buf,
        out_buf,
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        pos_override,
        backbone_dtype,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record exact `StickyAccI64` `BF16` GQA causal attention (`N == 1` decode or `N > 1` batched prefill/verify).
#[allow(clippy::too_many_arguments)]
pub fn record_gqa_causal_attention_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_buf: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    seq_pos_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    pos_override: Option<u32>,
) -> Result<(), String> {
    record_gqa_causal_attention(
        ctx,
        rec,
        q_buf,
        kv_k_layer,
        kv_v_layer,
        seq_pos_buf,
        out_buf,
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        pos_override,
        BACKBONE_DTYPE_BF16,
    )
}

// Disabled (unused Twin-Tree helper, dead_code_audit A4-032):
// Companion tree verify/compact shader `spec_tree_verify_and_kv_compact.{comp,spv}` was relocated to
// `gpu_vulkan/dead_shaders/`; the underlying `attn_batched_gqa_or_bi` backbone shader remains live.
/*
/// Record exact `StickyAccI64` GQA Twin-Tree Verify attention (`N <= 16`) reading packed
/// `tree_ancestor_mask_u16[q_tok]` from `seq_pos_buf[tree_state_word_off + 16 + (q_tok >> 1)]`
/// (`ATTN_FLAG_TREE_MASK = 8`, `bit 2 = 0`, `Spec 04 §4.3`, `0` intra-burst host syncs).
#[allow(clippy::too_many_arguments)]
pub fn record_gqa_tree_attention_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q_buf: BufferBinding,
    kv_k_layer: BufferBinding,
    kv_v_layer: BufferBinding,
    seq_pos_with_tree_buf: BufferBinding,
    out_buf: BufferBinding,
    tree_state_word_off: u32,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
) -> Result<(), String> {
    let scale_bits = (1.0f32 / (head_dim as f32).sqrt()).to_bits();
    let dtypes_packed =
        BACKBONE_DTYPE_BF16 | (BACKBONE_DTYPE_BF16 << 8) | (BACKBONE_DTYPE_BF16 << 16);
    let pipe = ctx.load_backbone_pipeline(
        "attn_batched_gqa_or_bi",
        5,
        core::mem::size_of::<AttnBatchedPush>() as u32,
    )?;
    let pc = AttnBatchedPush {
        n_q: n,
        n_kv: 0,
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        dtypes_packed,
        flags: 1 | ATTN_FLAG_TREE_MASK,
        scale_bits,
        pos_override: tree_state_word_off,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[q_buf, kv_k_layer, kv_v_layer, seq_pos_with_tree_buf, out_buf],
        bytemuck::bytes_of(&pc),
        n,
        n_q_heads,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}
*/


/// Record exact `StickyAccI64` `GPTNeoX` interleaved QKV partial-RoPE + `StaticCache` write
/// without a trailing barrier so callers can overlap independent ops (e.g. `elem_gelu`).
#[allow(clippy::too_many_arguments)]
pub fn record_rope_gptneox_qkv_cache_no_barrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    qkv_in: BufferBinding,
    seq_pos_buf: BufferBinding,
    q_out: BufferBinding,
    k_cache: BufferBinding,
    v_cache: BufferBinding,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
    backbone_dtype: u32,
) -> Result<(), String> {
    let wg_ov = if head_dim <= 64 {
        Some(ctx.base_spec.subgroup_size)
    } else if head_dim <= 128 {
        Some(64.max(ctx.base_spec.subgroup_size))
    } else {
        None
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        "rope_gptneox_interleaved_qkv_cache",
        5,
        core::mem::size_of::<RopeGptNeoXPush>() as u32,
        wg_ov,
    )?;
    let pc = RopeGptNeoXPush {
        n_tokens,
        n_heads,
        head_dim,
        rotary_dim,
        max_seq_len,
        dtypes_packed: backbone_dtype | (backbone_dtype << 8),
        flags: u32::from(pos_override.is_some()),
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: pos_override.unwrap_or(0),
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[qkv_in, seq_pos_buf, q_out, k_cache, v_cache],
        bytemuck::bytes_of(&pc),
        n_tokens,
        n_heads,
        1,
    )
}

/// Record exact `StickyAccI64` `GPTNeoX` interleaved QKV partial-RoPE + `StaticCache` write
/// (`rope_gptneox_interleaved_qkv_cache`, reading `seq_pos_buf[0]` when `pos_override` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn record_rope_gptneox_qkv_cache(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    qkv_in: BufferBinding,
    seq_pos_buf: BufferBinding,
    q_out: BufferBinding,
    k_cache: BufferBinding,
    v_cache: BufferBinding,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
    backbone_dtype: u32,
) -> Result<(), String> {
    record_rope_gptneox_qkv_cache_no_barrier(
        ctx,
        rec,
        qkv_in,
        seq_pos_buf,
        q_out,
        k_cache,
        v_cache,
        n_tokens,
        n_heads,
        head_dim,
        rotary_dim,
        max_seq_len,
        rope_theta_bits,
        pos_override,
        backbone_dtype,
    )?;
    rec.compute_barrier();
    Ok(())
}

