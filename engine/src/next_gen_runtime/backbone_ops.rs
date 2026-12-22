// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact `StickyAccI64` Transformer backbone dispatchers (`RMSNorm`, fused `Add2 + RMSNorm`,
//! `RoPE + StaticCache KV`, `GQA` Causal Attention, `SwiGLU`, and `Residual Add2`)
//! (`engine/src/next_gen_runtime/backbone_ops.rs`).
//!
//! Dispatches the existing RADV-verified `gpu_vulkan/bin/{backbone_*,rope_*,attn_*,elem_*}.spv`
//! pipelines (`0` double-rounding, `0` `u128`, `0` token flips) directly from
//! `NextGenCommandRecorder`.
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `crate::next_gen_runtime::vulkan_context`.

use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

/// Canonical `LSI4_GPU_DTYPE_BF16 = 3u` from `gpu_vulkan/include/common_types.glsl`.
pub const BACKBONE_DTYPE_BF16: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BackboneRmsNormPush {
    n: u32,
    d: u32,
    dtypes_packed: u32,
    flags: u32,
    eps_bits: u32,
    row_stride: u32,
}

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
struct ElemSwiGluPush {
    total_elems: u32,
    d: u32,
    dtypes_packed: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemFusionPush {
    op_kind: u32,
    count: u32,
    dim0: u32,
    dim1: u32,
    dim2: u32,
    dtypes_packed: u32,
    flags: u32,
    param0: u32,
    param1: u32,
    alpha_bits: u32,
    beta_bits: u32,
}

/// Record exact `StickyAccI64` `RMSNorm([n, d])` (`BF16 -> BF16`).
/// `rms_flags`: `bit0 = add_one_weight (Gemma)`, `bit1 = cast_norm_before_weight (Llama/OLMoE)`.
#[allow(clippy::too_many_arguments)]
pub fn record_rmsnorm_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x_buf: BufferBinding,
    w_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    eps_bits: u32,
    rms_flags: u32,
) -> Result<(), String> {
    let max_wg = ctx
        .caps
        .max_compute_work_group_invocations
        .min(ctx.caps.max_compute_work_group_size[0]);
    let wg_ov = if d <= 256 {
        Some(ctx.base_spec.subgroup_size)
    } else if d >= 2048 && max_wg >= 1024 && ctx.base_spec.subgroup_size >= 32 {
        Some(1024)
    } else if d >= 1024 && max_wg >= 512 && ctx.base_spec.subgroup_size >= 32 {
        Some(512)
    } else {
        None
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        "backbone_rmsnorm",
        3,
        core::mem::size_of::<BackboneRmsNormPush>() as u32,
        wg_ov,
    )?;
    let pc = BackboneRmsNormPush {
        n,
        d,
        dtypes_packed: BACKBONE_DTYPE_BF16
            | (BACKBONE_DTYPE_BF16 << 8)
            | (BACKBONE_DTYPE_BF16 << 16),
        flags: rms_flags,
        eps_bits,
        row_stride: d,
    };
    rec.dispatch_raw_pc(&pipe, &[x_buf, w_buf, out_buf], bytemuck::bytes_of(&pc), n, 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record two independent `RMSNorm` dispatches (e.g. `q_norm` + `k_norm` on disjoint `q_buf`/`k_buf`
/// or strided `[N, Q+K+V]` slices) concurrently with `1` shared trailing barrier instead of `2`.
#[allow(clippy::too_many_arguments)]
pub fn record_rmsnorm_bf16_pair(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x0: BufferBinding,
    w0: BufferBinding,
    out0: BufferBinding,
    n0: u32,
    d0: u32,
    x1: BufferBinding,
    w1: BufferBinding,
    out1: BufferBinding,
    n1: u32,
    d1: u32,
    eps_bits: u32,
    rms_flags: u32,
) -> Result<(), String> {
    record_rmsnorm_bf16_pair_strided(
        ctx, rec, x0, w0, out0, n0, d0, d0, x1, w1, out1, n1, d1, d1, eps_bits, rms_flags,
    )
}

/// Record two independent `RMSNorm` dispatches with explicit per-row strides (`stride0`, `stride1`)
/// concurrently with `1` shared trailing barrier instead of `2`.
#[allow(clippy::too_many_arguments)]
pub fn record_rmsnorm_bf16_pair_strided(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x0: BufferBinding,
    w0: BufferBinding,
    out0: BufferBinding,
    n0: u32,
    d0: u32,
    stride0: u32,
    x1: BufferBinding,
    w1: BufferBinding,
    out1: BufferBinding,
    n1: u32,
    d1: u32,
    stride1: u32,
    eps_bits: u32,
    rms_flags: u32,
) -> Result<(), String> {
    let wg_ov = if d0 <= 256 && d1 <= 256 {
        Some(ctx.base_spec.subgroup_size)
    } else {
        None
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        "backbone_rmsnorm",
        3,
        core::mem::size_of::<BackboneRmsNormPush>() as u32,
        wg_ov,
    )?;
    let dtypes = BACKBONE_DTYPE_BF16 | (BACKBONE_DTYPE_BF16 << 8) | (BACKBONE_DTYPE_BF16 << 16);
    let pc0 = BackboneRmsNormPush {
        n: n0,
        d: d0,
        dtypes_packed: dtypes,
        flags: rms_flags,
        eps_bits,
        row_stride: stride0,
    };
    let pc1 = BackboneRmsNormPush {
        n: n1,
        d: d1,
        dtypes_packed: dtypes,
        flags: rms_flags,
        eps_bits,
        row_stride: stride1,
    };
    rec.dispatch_raw_pc(&pipe, &[x0, w0, out0], bytemuck::bytes_of(&pc0), n0, 1, 1)?;
    rec.dispatch_raw_pc(&pipe, &[x1, w1, out1], bytemuck::bytes_of(&pc1), n1, 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record fused in-place `residual += delta` (`StickyAccI32` exact for `BF16`) + `RMSNorm` -> `out_buf`.
#[allow(clippy::too_many_arguments)]
pub fn record_add2_rmsnorm_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    residual_inout: BufferBinding,
    delta_buf: BufferBinding,
    w_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    eps_bits: u32,
    rms_flags: u32,
) -> Result<(), String> {
    let max_wg = ctx
        .caps
        .max_compute_work_group_invocations
        .min(ctx.caps.max_compute_work_group_size[0]);
    let wg_ov = if d <= 256 {
        Some(ctx.base_spec.subgroup_size)
    } else if d >= 2048 && max_wg >= 1024 && ctx.base_spec.subgroup_size >= 32 {
        Some(1024)
    } else if d >= 1024 && max_wg >= 512 && ctx.base_spec.subgroup_size >= 32 {
        Some(512)
    } else {
        None
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        "backbone_add2_rmsnorm",
        4,
        core::mem::size_of::<BackboneRmsNormPush>() as u32,
        wg_ov,
    )?;
    let pc = BackboneRmsNormPush {
        n,
        d,
        dtypes_packed: BACKBONE_DTYPE_BF16
            | (BACKBONE_DTYPE_BF16 << 8)
            | (BACKBONE_DTYPE_BF16 << 16)
            | (BACKBONE_DTYPE_BF16 << 24),
        flags: rms_flags,
        eps_bits,
        row_stride: d,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[residual_inout, delta_buf, w_buf, out_buf],
        bytemuck::bytes_of(&pc),
        n,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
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
        rotary_dim: head_dim,
        max_seq_len,
        dtypes_packed: BACKBONE_DTYPE_BF16 | (BACKBONE_DTYPE_BF16 << 8),
        flags: (if pos_override.is_some() { 1 } else { 0 }) | packed_layout_flag,
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: pos_override.unwrap_or(0),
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
    let pipe = ctx.load_backbone_pipeline_wg(
        "rope_split_qkv_cache",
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

/// Record exact `StickyAccI64` GQA causal attention (`N == 1` decode or `N > 1` batched prefill/verify).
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
    let scale_bits = (1.0f32 / (head_dim as f32).sqrt()).to_bits();
    let dtypes_packed =
        BACKBONE_DTYPE_BF16 | (BACKBONE_DTYPE_BF16 << 8) | (BACKBONE_DTYPE_BF16 << 16);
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
        let pipe = ctx.load_backbone_pipeline_wg(
            "attn_decode_n1_gqa",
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
        let pipe = ctx.load_backbone_pipeline(
            "attn_batched_gqa_or_bi",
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
    rec.compute_barrier();
    Ok(())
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

/// Record `elem_swiglu_mul` (`silu(gate) * up -> out_buf`, `BF16`).
pub fn record_swiglu_mul_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    gate_buf: BufferBinding,
    up_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
) -> Result<(), String> {
    record_swiglu_mul_bf16_with_flags(ctx, rec, gate_buf, up_buf, out_buf, n, d, 0)
}

/// Record `elem_swiglu_mul` reading packed `[N, 2*D]` (`gate|up` per token row, `flags = 8`)
/// and writing `silu(gate) * up -> out_buf` (`[N, D]`, `BF16`).
pub fn record_swiglu_mul_bf16_packed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    gate_up_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
) -> Result<(), String> {
    record_swiglu_mul_bf16_with_flags(ctx, rec, gate_up_buf, gate_up_buf, out_buf, n, d, 8)
}

#[allow(clippy::too_many_arguments)]
fn record_swiglu_mul_bf16_with_flags(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    gate_buf: BufferBinding,
    up_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    flags: u32,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline(
        "elem_swiglu_mul",
        4,
        core::mem::size_of::<ElemSwiGluPush>() as u32,
    )?;
    let total_elems = n * d;
    let pc = ElemSwiGluPush {
        total_elems,
        d,
        dtypes_packed: BACKBONE_DTYPE_BF16
            | (BACKBONE_DTYPE_BF16 << 8)
            | (BACKBONE_DTYPE_BF16 << 16),
        flags,
    };
    let lx = ctx.profile.default_local_size_x.max(64);
    rec.dispatch_raw_pc(
        &pipe,
        &[gate_buf, up_buf, ctx.dummy_binding(), out_buf],
        bytemuck::bytes_of(&pc),
        total_elems.div_ceil(lx),
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeRouterArgmaxPush {
    op_kind: u32,
    n: u32,
    dim: u32,
    top_k: u32,
    dtypes_packed: u32,
    flags: u32,
    logits_offset_elems: u32,
    max_gen_tokens: u32,
}

/// Record exact `StickyAccI64` MoE Top-K softmax router (`moe_topk_router_and_argmax`, `op_kind = 0`).
/// Reads `logits_f32[n, num_experts]`, writes `out_ids[n * top_k]` (`u32`) and `out_vals[n * top_k]` (`FP32`).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_topk_router_f32(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    logits_f32: BufferBinding,
    out_ids: BufferBinding,
    out_vals_f32: BufferBinding,
    n: u32,
    num_experts: u32,
    top_k: u32,
    norm_topk_prob: bool,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline(
        "moe_topk_router_and_argmax",
        4,
        core::mem::size_of::<MoeRouterArgmaxPush>() as u32,
    )?;
    let pc = MoeRouterArgmaxPush {
        op_kind: 0,
        n,
        dim: num_experts,
        top_k,
        dtypes_packed: 5, // LSI4_GPU_DTYPE_F32 = 5
        flags: u32::from(norm_topk_prob),
        logits_offset_elems: 0,
        max_gen_tokens: 0,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[logits_f32, out_ids, out_vals_f32, ctx.dummy_binding()],
        bytemuck::bytes_of(&pc),
        n,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}
