// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Typed push-constant structs and `NextGenCommandRecorder` launchers for the `11`
//! Qwen3.8-Flash-Next (`qwen4_exp`) **S3** (`§4a`) Vulkan shaders:
//! - Pure-integer `next_gen/bf16/` (`0 OpTypeFloat`, `112 B` `MatrixPushConstants`):
//!   - `embed_bf16_hyperconn_gather_core13` (`LayoutB`, fused `mm_scatter_replace` replicated across `4` HC streams)
//!   - `qwen4_bf16_hyperconn_residual_add_core13` (`LayoutA`, `StickyAccI64` residual update)
//!   - `qwen4_bf16_per_layer_embed_dequant_core13` (`LayoutC`, `F8_E4M3 x BF16 -> BF16` `l == 1`)
//!   - `qwen4_bf16_per_layer_embed_state_ring_commit_core13` (`LayoutC`, `20`-row dilated conv ring commit, `n_adv == 0` no-op)
//! - Transcendental-only `backbone/` (`_full.spv` / `_core13.spv`, `SpecId 0..5`):
//!   - `qwen4_hc_premix` (`1`-stream `5,120 B` LDS, `(1 + w)` RMSNorm)
//!   - `qwen4_hc_mix` (`StickyAccI64`, `exp2 -= 2` mean + `inj = 2 * sigmoid(logit / 4)`)
//!   - `qwen4_ple_gate_conv_add` (`1 + w` all `3` norms, `W=4, dil=3` causal conv1d)
//!   - `qwen4_gdn_fused_decode` (`grid = (Hv * 2, 1, 1)`, strided `16,480`, `parent_idx` tree, `n_adv > 0`)
//!   - `qwen4_gdn_wy_prep` (`K_CHUNK = 16`, `LDS = 14,336 B`, pure-int `SINT8` `K=128` Gram)
//!   - `qwen4_gdn_scan_chunk16` (`grid = (Hv * 2, 1, 1)`, chunked state scan)
//!   - `qwen4_gdn_gated_rmsnorm` (direct `norm.weight`, `sigmoid(z)`, two-level SG-agnostic)
//!
//! Used by: `crate::next_gen_runtime::transformer_runner` (single-entrypoint `qwen4_exp` wiring).
//! Calls: `crate::next_gen_runtime::{abi, vulkan_context}`.

use crate::next_gen_runtime::abi::{MatrixPushConstants, NextGenLayoutKind};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

/// Canonical `qwen4_exp` GDN / HC / PLE constants (matching `qwen4_gdn_common.glsl` & L1/L2/L3).
pub const QWEN4_GDN_KEY_HEADS: u32 = 16;
pub const QWEN4_GDN_VALUE_HEADS: u32 = 48;
pub const QWEN4_GDN_HEAD_DIM: u32 = 128;
pub const QWEN4_GDN_QKV_CHANNELS: u32 = 10_240;
pub const QWEN4_GDN_Z_CHANNELS: u32 = 6_144;
pub const QWEN4_GDN_STRIDED_IN: u32 = 16_480;
pub const QWEN4_GDN_CHUNK_TOKENS: u32 = 16;
pub const QWEN4_HC_DEFAULT_COUNT: u32 = 4;
pub const QWEN4_PLE_LAYER_INDEX: usize = 1;
pub const QWEN4_PLE_RING_ROWS: u32 = 20;

/// Default specialization workgroup sizes used during S3 RADV `shaderstats` audits.
pub const QWEN4_S3_LOCAL_X_128: u32 = 128;
pub const QWEN4_S3_LOCAL_X_256: u32 = 256;

/// Exact double-buffered `conv_state` ping-pong update (`r9700:4767` & L1 `gdnConvNextPingPong`):
/// never swaps when `n_adv == 0`, preventing stale-history corruption on speculative reject.
#[inline]
pub const fn qwen4_gdn_next_conv_ping_pong(current_idx: usize, n_adv: u32) -> usize {
    if n_adv == 0 {
        current_idx & 1
    } else {
        1 - (current_idx & 1)
    }
}

/// Push constants for `gpu_vulkan/backbone/qwen4_hc_premix.comp` (`32 B`, `3` bindings).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Qwen4HcPremixPush {
    pub num_tokens: u32,
    pub hidden_dim: u32,
    pub hc_count: u32,
    pub inv_hidden_dim_bits: u32,
    pub eps_bits: u32,
    pub token_offset: u32,
    pub state_base_u32: u32,
    pub out_base_u32: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_hc_mix.comp` (`32 B`, `5` bindings).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Qwen4HcMixPush {
    pub num_tokens: u32,
    pub hidden_dim: u32,
    pub hc_count: u32,
    pub token_offset: u32,
    pub hn_base_u32: u32,
    pub out_base_u32: u32,
    pub inj_base_u32: u32,
    pub reserved_pad: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_ple_gate_conv_add.comp` (`32 B`, `7` bindings).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Qwen4PlePush {
    pub num_tokens: u32,
    pub hidden_dim: u32,
    pub hc_count: u32,
    pub ring_rows: u32,
    pub ring_head: u32,
    pub eps_bits: u32,
    pub inv_hidden_dim_bits: u32,
    pub inv_sqrt_d_bits: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_gdn_fused_decode.comp` (`32 B`, `8` bindings).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Qwen4GdnDecodePush {
    pub num_tokens: u32,
    pub n_adv: u32,
    pub token_offset: u32,
    pub in_base_u32: u32,
    pub out_base_u32: u32,
    pub rms_eps_bits: u32,
    pub inv_sqrt_d_bits: u32,
    pub reserved_pad: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_gdn_wy_prep.comp` (`32 B`, `6` bindings).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Qwen4GdnWyPrepPush {
    pub num_tokens: u32,
    pub num_chunks: u32,
    pub token_offset: u32,
    pub in_base_u32: u32,
    pub rms_eps_bits: u32,
    pub inv_sqrt_d_bits: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_gdn_scan_chunk16.comp` (`16 B`, `4` bindings).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Qwen4GdnScanPush {
    pub num_tokens: u32,
    pub num_chunks: u32,
    pub token_offset: u32,
    pub reserved_pad: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_gdn_gated_rmsnorm.comp` (`32 B`, `4` bindings).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Qwen4GdnGatedNormPush {
    pub num_tokens: u32,
    pub token_offset: u32,
    pub z_base_u32: u32,
    pub out_base_u32: u32,
    pub rms_eps_bits: u32,
    pub inv_head_dim_bits: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

/// Record `embed_bf16_hyperconn_gather_core13` (`0 OpTypeFloat`, `LayoutB`, replicates across all `hc_count` streams).
#[allow(clippy::too_many_arguments)]
pub fn record_embed_hc_gather(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    embed_raw: BufferBinding,
    visual_embeds: BufferBinding,
    scatter_map: BufferBinding,
    unused_buf3: BufferBinding,
    out_hc_pairs: BufferBinding,
    aux_tokens: BufferBinding,
    vocab_size: u32,
    num_tokens: u32,
    hidden_dim: u32,
    hc_count: u32,
    has_mm: bool,
    token_offset: u32,
    aux_word_offset: u32,
    scatter_map_word_offset: u32,
) -> Result<(), String> {
    if num_tokens == 0 {
        return Ok(());
    }
    let pipe = ctx.load_pipeline(
        "embed_bf16_hyperconn_gather_core13",
        NextGenLayoutKind::LayoutB,
        Some(QWEN4_S3_LOCAL_X_128),
    )?;
    let num_blk64 = hidden_dim.div_ceil(64);
    let mut pc = MatrixPushConstants::default();
    pc.m = vocab_size;
    pc.n = num_tokens;
    pc.k = hidden_dim;
    pc.num_blk64 = num_blk64;
    pc.flags = u32::from(has_mm);
    pc.num_experts_or_survivors = hc_count;
    pc.buf2_tile_off_u32 = scatter_map_word_offset;
    pc.out_row_stride_u32 = hidden_dim.div_ceil(2);
    pc.aux_word_offset = aux_word_offset;
    pc.token_offset = token_offset;
    rec.dispatch_raw_pc(
        &pipe,
        &[embed_raw, visual_embeds, scatter_map, unused_buf3, out_hc_pairs, aux_tokens],
        bytemuck::bytes_of(&pc),
        num_blk64,
        num_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_bf16_hyperconn_residual_add_core13` (`0 OpTypeFloat`, `LayoutA`, exact `StickyAccI64`).
#[allow(clippy::too_many_arguments)]
pub fn record_hc_residual_add(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    hc_state_in: BufferBinding,
    prev_out: BufferBinding,
    prev_inj: BufferBinding,
    hc_state_out: BufferBinding,
    num_tokens: u32,
    hidden_dim: u32,
    hc_count: u32,
    token_offset: u32,
    state_in_base_u32: u32,
    prev_out_base_u32: u32,
    prev_inj_base_u32: u32,
    state_out_base_u32: u32,
) -> Result<(), String> {
    if num_tokens == 0 {
        return Ok(());
    }
    let pipe = ctx.load_pipeline(
        "qwen4_bf16_hyperconn_residual_add_core13",
        NextGenLayoutKind::LayoutA,
        Some(QWEN4_S3_LOCAL_X_128),
    )?;
    let total_pairs = hc_count * hidden_dim.div_ceil(2);
    let mut pc = MatrixPushConstants::default();
    pc.n = num_tokens;
    pc.k = hidden_dim;
    pc.num_experts_or_survivors = hc_count;
    pc.buf1_tiles_data_u32 = state_in_base_u32;
    pc.buf2_tiles_data_u32 = prev_out_base_u32;
    pc.aux_word_offset = prev_inj_base_u32;
    pc.out_row_stride_u32 = state_out_base_u32;
    pc.token_offset = token_offset;
    rec.dispatch_raw_pc(
        &pipe,
        &[hc_state_in, prev_out, prev_inj, hc_state_out],
        bytemuck::bytes_of(&pc),
        total_pairs.div_ceil(QWEN4_S3_LOCAL_X_128),
        num_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_bf16_per_layer_embed_dequant_core13` (`0 OpTypeFloat`, `LayoutC`, exact `F8_E4M3 x BF16 -> BF16`).
#[allow(clippy::too_many_arguments)]
pub fn record_ple_dequant(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    ple_raw_f8: BufferBinding,
    ple_scale_buf: BufferBinding,
    ple_out_bf16: BufferBinding,
    num_tokens: u32,
    embed_dim: u32,
    in_base_u32: u32,
    scale_word_offset: u32,
    out_base_u32: u32,
) -> Result<(), String> {
    if num_tokens == 0 {
        return Ok(());
    }
    let pipe = ctx.load_pipeline(
        "qwen4_bf16_per_layer_embed_dequant_core13",
        NextGenLayoutKind::LayoutC,
        Some(QWEN4_S3_LOCAL_X_128),
    )?;
    let total_pairs = (num_tokens * embed_dim).div_ceil(2);
    let mut pc = MatrixPushConstants::default();
    pc.n = num_tokens;
    pc.k = embed_dim;
    pc.buf1_tiles_data_u32 = in_base_u32;
    pc.scale_word_offset = scale_word_offset;
    pc.out_row_stride_u32 = out_base_u32;
    rec.dispatch_raw_pc(
        &pipe,
        &[ple_raw_f8, ple_scale_buf, ple_out_bf16],
        bytemuck::bytes_of(&pc),
        total_pairs.div_ceil(QWEN4_S3_LOCAL_X_128),
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_bf16_per_layer_embed_state_ring_commit_core13` (`0 OpTypeFloat`, `LayoutC`, no-op when `n_adv == 0`).
#[allow(clippy::too_many_arguments)]
pub fn record_ple_state_ring_commit(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    gvn_new: BufferBinding,
    ring_state: BufferBinding,
    ring_meta: BufferBinding,
    n_adv: u32,
    row_width: u32,
    ring_rows: u32,
    ring_head: u32,
    advance_meta_head: bool,
    src_base_u32: u32,
    dst_base_u32: u32,
) -> Result<(), String> {
    if n_adv == 0 {
        return Ok(());
    }
    let pipe = ctx.load_pipeline(
        "qwen4_bf16_per_layer_embed_state_ring_commit_core13",
        NextGenLayoutKind::LayoutC,
        Some(QWEN4_S3_LOCAL_X_128),
    )?;
    let row_pairs = row_width.div_ceil(2);
    let mut pc = MatrixPushConstants::default();
    pc.m = ring_rows;
    pc.n = n_adv;
    pc.k = row_width;
    pc.flags = u32::from(advance_meta_head);
    pc.buf1_tiles_data_u32 = src_base_u32;
    pc.out_row_stride_u32 = dst_base_u32;
    pc.aux_word_offset = ring_head;
    rec.dispatch_raw_pc(
        &pipe,
        &[gvn_new, ring_state, ring_meta],
        bytemuck::bytes_of(&pc),
        row_pairs.div_ceil(QWEN4_S3_LOCAL_X_128),
        n_adv,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_hc_premix` (`backbone/`, `3` bindings, `1`-stream `5,120 B` LDS, `(1 + w)` norm).
#[allow(clippy::too_many_arguments)]
pub fn record_qwen4_hc_premix(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    hc_state: BufferBinding,
    norm_w: BufferBinding,
    hn_out: BufferBinding,
    pc: Qwen4HcPremixPush,
) -> Result<(), String> {
    if pc.num_tokens == 0 || pc.hc_count == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qwen4_hc_premix",
        3,
        core::mem::size_of::<Qwen4HcPremixPush>() as u32,
        Some(QWEN4_S3_LOCAL_X_256),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[hc_state, norm_w, hn_out],
        bytemuck::bytes_of(&pc),
        pc.hc_count,
        pc.num_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_hc_mix` (`backbone/`, `5` bindings, `StickyAccI64`, `exp2 -= 2` exact mean).
#[allow(clippy::too_many_arguments)]
pub fn record_qwen4_hc_mix(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    hn_buf: BufferBinding,
    up_logits: BufferBinding,
    inj_logits: BufferBinding,
    mixed_out: BufferBinding,
    inj_out: BufferBinding,
    pc: Qwen4HcMixPush,
) -> Result<(), String> {
    if pc.num_tokens == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qwen4_hc_mix",
        5,
        core::mem::size_of::<Qwen4HcMixPush>() as u32,
        Some(QWEN4_S3_LOCAL_X_128),
    )?;
    let d_pairs = pc.hidden_dim.div_ceil(2);
    rec.dispatch_raw_pc(
        &pipe,
        &[hn_buf, up_logits, inj_logits, mixed_out, inj_out],
        bytemuck::bytes_of(&pc),
        d_pairs.div_ceil(QWEN4_S3_LOCAL_X_128),
        pc.num_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_ple_gate_conv_add` (`backbone/`, `7` bindings, causal `1`-WG-per-stream loop).
#[allow(clippy::too_many_arguments)]
pub fn record_qwen4_ple_gate_conv_add(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    hc_state: BufferBinding,
    k_proj: BufferBinding,
    v_proj: BufferBinding,
    norms_packed: BufferBinding,
    conv_w: BufferBinding,
    ring_buf: BufferBinding,
    gvn_out: BufferBinding,
    pc: Qwen4PlePush,
) -> Result<(), String> {
    if pc.num_tokens == 0 || pc.hc_count == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qwen4_ple_gate_conv_add",
        7,
        core::mem::size_of::<Qwen4PlePush>() as u32,
        Some(QWEN4_S3_LOCAL_X_256),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[hc_state, k_proj, v_proj, norms_packed, conv_w, ring_buf, gvn_out],
        bytemuck::bytes_of(&pc),
        pc.hc_count,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_gdn_fused_decode` (`backbone/`, `8` bindings, `grid = (Hv * 2, 1, 1)`).
#[allow(clippy::too_many_arguments)]
pub fn record_qwen4_gdn_fused_decode(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    proj_in: BufferBinding,
    conv_w: BufferBinding,
    conv_in: BufferBinding,
    conv_out: BufferBinding,
    decay_params: BufferBinding,
    state_s: BufferBinding,
    parent_idx: BufferBinding,
    raw_o_out: BufferBinding,
    pc: Qwen4GdnDecodePush,
) -> Result<(), String> {
    if pc.num_tokens == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qwen4_gdn_fused_decode",
        8,
        core::mem::size_of::<Qwen4GdnDecodePush>() as u32,
        Some(QWEN4_S3_LOCAL_X_256),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[proj_in, conv_w, conv_in, conv_out, decay_params, state_s, parent_idx, raw_o_out],
        bytemuck::bytes_of(&pc),
        QWEN4_GDN_VALUE_HEADS * 2,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_gdn_wy_prep` (`backbone/`, `6` bindings, `K_CHUNK = 16`, `LDS = 14,336 B`).
#[allow(clippy::too_many_arguments)]
pub fn record_qwen4_gdn_wy_prep(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    proj_in: BufferBinding,
    conv_w: BufferBinding,
    conv_in: BufferBinding,
    decay_params: BufferBinding,
    wy_qkv_out: BufferBinding,
    wy_mat_out: BufferBinding,
    pc: Qwen4GdnWyPrepPush,
) -> Result<(), String> {
    if pc.num_tokens == 0 || pc.num_chunks == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qwen4_gdn_wy_prep",
        6,
        core::mem::size_of::<Qwen4GdnWyPrepPush>() as u32,
        Some(QWEN4_S3_LOCAL_X_256),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[proj_in, conv_w, conv_in, decay_params, wy_qkv_out, wy_mat_out],
        bytemuck::bytes_of(&pc),
        pc.num_chunks,
        QWEN4_GDN_VALUE_HEADS,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_gdn_scan_chunk16` (`backbone/`, `4` bindings, `grid = (Hv * 2, 1, 1)`).
pub fn record_qwen4_gdn_scan_chunk16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    wy_qkv: BufferBinding,
    wy_mat: BufferBinding,
    state_s: BufferBinding,
    raw_o_out: BufferBinding,
    pc: Qwen4GdnScanPush,
) -> Result<(), String> {
    if pc.num_tokens == 0 || pc.num_chunks == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qwen4_gdn_scan_chunk16",
        4,
        core::mem::size_of::<Qwen4GdnScanPush>() as u32,
        Some(QWEN4_S3_LOCAL_X_256),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[wy_qkv, wy_mat, state_s, raw_o_out],
        bytemuck::bytes_of(&pc),
        QWEN4_GDN_VALUE_HEADS * 2,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_gdn_gated_rmsnorm` (`backbone/`, `4` bindings, direct `norm.weight` + `sigmoid(z)`).
pub fn record_qwen4_gdn_gated_rmsnorm(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    raw_o: BufferBinding,
    z_proj: BufferBinding,
    norm_w: BufferBinding,
    out_bf16: BufferBinding,
    pc: Qwen4GdnGatedNormPush,
) -> Result<(), String> {
    if pc.num_tokens == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qwen4_gdn_gated_rmsnorm",
        4,
        core::mem::size_of::<Qwen4GdnGatedNormPush>() as u32,
        Some(QWEN4_S3_LOCAL_X_128),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[raw_o, z_proj, norm_w, out_bf16],
        bytemuck::bytes_of(&pc),
        QWEN4_GDN_VALUE_HEADS,
        pc.num_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_constant_sizes_match_glsl_abi_and_fit_vulkan13_min_limit() {
        assert_eq!(core::mem::size_of::<Qwen4HcPremixPush>(), 32);
        assert_eq!(core::mem::size_of::<Qwen4HcMixPush>(), 32);
        assert_eq!(core::mem::size_of::<Qwen4PlePush>(), 32);
        assert_eq!(core::mem::size_of::<Qwen4GdnDecodePush>(), 32);
        assert_eq!(core::mem::size_of::<Qwen4GdnWyPrepPush>(), 32);
        assert_eq!(core::mem::size_of::<Qwen4GdnScanPush>(), 16);
        assert_eq!(core::mem::size_of::<Qwen4GdnGatedNormPush>(), 32);
        assert_eq!(core::mem::size_of::<MatrixPushConstants>(), 112);
        assert!(core::mem::size_of::<MatrixPushConstants>() <= 128);
    }

    #[test]
    fn conv_ping_pong_guards_zero_advance_and_flips_on_commit() {
        assert_eq!(qwen4_gdn_next_conv_ping_pong(0, 0), 0);
        assert_eq!(qwen4_gdn_next_conv_ping_pong(1, 0), 1);
        assert_eq!(qwen4_gdn_next_conv_ping_pong(0, 1), 1);
        assert_eq!(qwen4_gdn_next_conv_ping_pong(1, 3), 0);
        assert_eq!(QWEN4_PLE_LAYER_INDEX, 1);
        assert_eq!(QWEN4_PLE_RING_ROWS, 20);
        assert_eq!(QWEN4_GDN_VALUE_HEADS * 2, 96);
        assert_eq!(QWEN4_GDN_STRIDED_IN, 16_480);
    }
}
