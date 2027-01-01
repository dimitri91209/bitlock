// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact `StickyAccI64` Rotary Position Embedding (`RoPE`, `MRoPE`, `GPTNeoX` partial RoPE)
//! and `GQA` causal / bidirectional attention backbone dispatchers
//! (`engine/src/next_gen_runtime/backbone_ops/rotary_and_attention.rs`).
//!
//! Used by: `crate::next_gen_runtime::backbone_ops` (re-exported flat).
//! Calls: `crate::next_gen_runtime::vulkan_context`, `super::{BACKBONE_DTYPE_BF16, BACKBONE_DTYPE_F16}`.

use super::{BACKBONE_DTYPE_BF16, BACKBONE_DTYPE_F16, BACKBONE_DTYPE_F32};
use crate::backends::vulkan::device_caps::{VulkanExecProfile, VulkanTier};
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

/// `56 B` push-constant contract for Universal Pure-Integer FlashAttention-2 causal GQA shaders
/// (`gpu_vulkan/backbone/gqa/attn_flash_gqa_{bf16,fp16,fp32}_{coop,sdot,core13}.comp`, `Appendix B.5`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct FlashAttnPush {
    pub n_q: u32,
    pub base_pos: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub kv_stride: u32,
    pub g_pack_shift: u32,
    pub q_tiles_total: u32,
    pub scale_bits: u32,
    pub softcap_bits: u32,
    pub flags: u32,
    pub reserved: [u32; 3],
}

const _: () = assert!(core::mem::size_of::<FlashAttnPush>() == 56);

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

/// Clamp `rotary_dim` to an even value in `[0, head_dim]`.
#[inline]
pub const fn effective_rotary_dim(head_dim: u32, rotary_dim: u32) -> u32 {
    let clamped = if rotary_dim < head_dim {
        rotary_dim
    } else {
        head_dim
    };
    clamped & !1u32
}

/// Choose a compact workgroup width for per-head RoPE kernels while respecting subgroup size.
#[inline]
fn rope_workgroup_override(ctx: &NextGenVulkanContext, head_dim: u32) -> Option<u32> {
    if head_dim <= 64 {
        Some(ctx.base_spec.subgroup_size)
    } else if head_dim <= 128 {
        Some(64.max(ctx.base_spec.subgroup_size))
    } else {
        None
    }
}

/// Select the 1D Split-QKV RoPE shader and construct its `RopeSplitQkvPush` payload.
///
/// Full-RoPE `BF16` (`eff_rotary_dim == head_dim`, `head_dim > 0`, `(head_dim & 3) == 0`) uses
/// the single-purpose `"rope_split_qkv_bf16"` fast path; partial-RoPE (`eff_rotary_dim < head_dim`)
/// and non-`BF16` / non-multiple-of-4 shapes route to `"rope_split_qkv_cache"` so unrotated tail
/// dimensions `d >= eff_rotary_dim` pass through verbatim.
fn select_rope_split_qkv_dispatch(
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
    packed_layout_flag: u32,
    bb_dtype: u32,
) -> (&'static str, RopeSplitQkvPush) {
    let eff_rotary_dim = effective_rotary_dim(head_dim, rotary_dim);
    let shader_name = if bb_dtype == BACKBONE_DTYPE_BF16
        && head_dim > 0
        && (head_dim & 3) == 0
        && eff_rotary_dim == head_dim
    {
        "rope_split_qkv_bf16"
    } else {
        "rope_split_qkv_cache"
    };
    let pc = RopeSplitQkvPush {
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        rotary_dim: eff_rotary_dim,
        max_seq_len,
        dtypes_packed: bb_dtype | (bb_dtype << 8),
        flags: (if pos_override.is_some() { 1 } else { 0 }) | packed_layout_flag,
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: pos_override.unwrap_or(0),
        mrope_sections_packed: 0,
    };
    (shader_name, pc)
}

/// Record `rope_split_qkv_cache` with explicit `rotary_dim` and `bb_dtype`
/// (`BACKBONE_DTYPE_{BF16,F16,F32}`).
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
    rotary_dim: u32,
    max_seq_len: u32,
    rope_theta_bits: u32,
    pos_override: Option<u32>,
    packed_layout_flag: u32,
    bb_dtype: u32,
) -> Result<(), String> {
    let wg_ov = rope_workgroup_override(ctx, head_dim);
    let (shader_name, pc) = select_rope_split_qkv_dispatch(
        n,
        n_q_heads,
        n_kv_heads,
        head_dim,
        rotary_dim,
        max_seq_len,
        rope_theta_bits,
        pos_override,
        packed_layout_flag,
        bb_dtype,
    );
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        7,
        core::mem::size_of::<RopeSplitQkvPush>() as u32,
        wg_ov,
    )?;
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
    let wg_ov = rope_workgroup_override(ctx, head_dim);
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
        rotary_dim: effective_rotary_dim(head_dim, rotary_dim),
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

/// Plan a pure-integer FlashAttention-2 causal GQA dispatch (`attn_flash_gqa_{bf16,fp16,fp32}_{coop,sdot,core13}`)
/// when `n >= 16 && head_dim in {64, 128}` and GQA ratio is a power of two (`Appendix B.5`).
///
/// Returns `(shader_name, local_size_x, grid_x, grid_y, FlashAttnPush)` or `None` to fall back
/// cleanly to `attn_batched_gqa_*` (preserving locked `N < 16` / `N = 4` `fp16_backbone_tests`).
#[allow(clippy::too_many_arguments)]
pub fn select_flash_attn_dispatch(
    profile: &VulkanExecProfile,
    storage_profile_suffix: &str,
    max_wg: u32,
    n: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    pos_override: Option<u32>,
    backbone_dtype: u32,
) -> Option<(&'static str, u32, u32, u32, FlashAttnPush)> {
    if n < 16 || (head_dim != 64 && head_dim != 128) || n_kv_heads == 0 || n_q_heads < n_kv_heads {
        return None;
    }
    if (n_q_heads % n_kv_heads) != 0 {
        return None;
    }
    let gqa_ratio = n_q_heads / n_kv_heads;
    if !gqa_ratio.is_power_of_two() || max_wg < 128 {
        return None;
    }

    let use_coop = profile.can_use_tier_a_int8()
        && storage_profile_suffix == "full"
        && max_wg >= 256
        && profile.target_subgroup_size <= 64;
    let use_sdot = !use_coop && profile.decode_tier == VulkanTier::TierB;
    // Tier B/C FlashAttention-2 requires `local_size_x in {128, 256}` so `rows_per_pass = lx >> 4`
    // divides `BM_Q = 16` evenly (never non-power-of-two `192`).
    let tier_bc_lx = if profile.default_local_size_x >= 256 && max_wg >= 256 {
        256u32
    } else {
        128u32
    };

    let (shader_name, local_size_x) = match (backbone_dtype, use_coop, use_sdot) {
        (BACKBONE_DTYPE_BF16, true, _) => ("attn_flash_gqa_bf16_coop", 256u32),
        (BACKBONE_DTYPE_BF16, false, true) => ("attn_flash_gqa_bf16_sdot", tier_bc_lx),
        (BACKBONE_DTYPE_BF16, false, false) => ("attn_flash_gqa_bf16_core13", tier_bc_lx),
        (BACKBONE_DTYPE_F16, true, _) => ("attn_flash_gqa_fp16_coop", 256u32),
        (BACKBONE_DTYPE_F16, false, true) => ("attn_flash_gqa_fp16_sdot", tier_bc_lx),
        (BACKBONE_DTYPE_F16, false, false) => ("attn_flash_gqa_fp16_core13", tier_bc_lx),
        (BACKBONE_DTYPE_F32, true, _) => ("attn_flash_gqa_fp32_coop", 256u32),
        (BACKBONE_DTYPE_F32, false, true) => ("attn_flash_gqa_fp32_sdot", tier_bc_lx),
        (BACKBONE_DTYPE_F32, false, false) => ("attn_flash_gqa_fp32_core13", tier_bc_lx),
        _ => return None,
    };

    let gqa_shift = gqa_ratio.trailing_zeros();
    let g_pack_shift = gqa_shift.min(3);
    let kv_head_shift = gqa_shift - g_pack_shift;
    let bm_tok = 16u32 >> g_pack_shift;
    let q_tiles_total = n.div_ceil(bm_tok);
    let grid_y = n_q_heads >> g_pack_shift;
    let scale_bits = (1.0f32 / (head_dim as f32).sqrt()).to_bits();

    let push = FlashAttnPush {
        n_q: n,
        base_pos: pos_override.unwrap_or(0),
        n_q_heads,
        n_kv_heads,
        head_dim,
        kv_stride: max_seq_len,
        g_pack_shift,
        q_tiles_total,
        scale_bits,
        softcap_bits: 0,
        flags: 1u32 | if pos_override.is_some() { 4u32 } else { 0u32 },
        reserved: [kv_head_shift, 0, 0],
    };

    Some((shader_name, local_size_x, q_tiles_total, grid_y, push))
}

/// Record exact `StickyAccI64` GQA causal attention (`N == 1` decode, `2 <= N < 16` batched verify,
/// or `N >= 16` universal pure-integer FlashAttention-2) for `BF16`, `FP16`, or `FP32` without a
/// trailing barrier.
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
    let use_fp16_gqa = backbone_dtype == BACKBONE_DTYPE_F16
        && head_dim > 0
        && head_dim <= 256
        && (head_dim & 1) == 0;
    let max_wg = ctx
        .caps
        .max_compute_work_group_invocations
        .min(ctx.caps.max_compute_work_group_size[0]);
    if n == 1 {
        let shader_name = if use_bf16_gqa {
            "attn_decode_n1_gqa_bf16"
        } else if use_fp16_gqa {
            "attn_decode_n1_gqa_fp16"
        } else {
            "attn_decode_n1_gqa"
        };
        let wg_ov = if use_bf16_gqa
            && head_dim == 128
            && max_wg >= 1024
            && ctx.base_spec.subgroup_size >= 32
        {
            Some(1024)
        } else if (use_bf16_gqa || use_fp16_gqa)
            && (head_dim == 64 || head_dim == 128)
            && max_wg >= 512
            && ctx.base_spec.subgroup_size >= 16
        {
            Some(512)
        } else {
            None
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
    } else if let Some((flash_shader, flash_lx, grid_x, grid_y, flash_pc)) =
        select_flash_attn_dispatch(
            &ctx.profile,
            ctx.pipeline_cache.storage_profile_suffix(),
            max_wg,
            n,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            pos_override,
            backbone_dtype,
        )
    {
        let pipe = ctx.load_backbone_pipeline_wg(
            flash_shader,
            5,
            core::mem::size_of::<FlashAttnPush>() as u32,
            Some(flash_lx),
        )?;
        rec.dispatch_raw_pc(
            &pipe,
            &[q_buf, kv_k_layer, kv_v_layer, seq_pos_buf, out_buf],
            bytemuck::bytes_of(&flash_pc),
            grid_x,
            grid_y,
            1,
        )?;
    } else {
        let shader_name = if use_bf16_gqa {
            "attn_batched_gqa_bf16"
        } else if use_fp16_gqa {
            "attn_batched_gqa_fp16"
        } else {
            "attn_batched_gqa_or_bi"
        };
        let wg_ov = if (use_bf16_gqa || use_fp16_gqa)
            && (head_dim == 64 || head_dim == 128)
            && n <= 16
            && max_wg >= 512
            && ctx.base_spec.subgroup_size >= 16
        {
            Some(512)
        } else {
            None
        };
        let pipe = ctx.load_backbone_pipeline_wg(
            shader_name,
            5,
            core::mem::size_of::<AttnBatchedPush>() as u32,
            wg_ov,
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
    let wg_ov = rope_workgroup_override(ctx, head_dim);
    let shader_name = if backbone_dtype == BACKBONE_DTYPE_F16 && head_dim > 0 && (head_dim & 1) == 0
    {
        "rope_gptneox_interleaved_qkv_cache_fp16"
    } else {
        "rope_gptneox_interleaved_qkv_cache"
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_runtime::backbone_ops::{BACKBONE_DTYPE_F16, BACKBONE_DTYPE_F32};

    #[test]
    fn test_effective_rotary_dim_clamps_and_aligns_even() {
        assert_eq!(effective_rotary_dim(128, 128), 128);
        assert_eq!(effective_rotary_dim(128, 64), 64);
        assert_eq!(effective_rotary_dim(128, 67), 66);
        assert_eq!(effective_rotary_dim(64, 128), 64);
        assert_eq!(effective_rotary_dim(66, 99), 66);
        assert_eq!(effective_rotary_dim(128, 0), 0);
        assert_eq!(effective_rotary_dim(128, 1), 0);
    }

    #[test]
    fn test_select_rope_split_qkv_dispatch_partial_vs_full_rope() {
        let theta = 1_000_000.0f32.to_bits();

        // Full-RoPE BF16 with head_dim % 4 == 0 uses the BF16 fast path.
        let (shader_full, pc_full) = select_rope_split_qkv_dispatch(
            1,
            16,
            4,
            128,
            128,
            4096,
            theta,
            Some(17),
            ROPE_FLAG_PACKED_QKV,
            BACKBONE_DTYPE_BF16,
        );
        assert_eq!(shader_full, "rope_split_qkv_bf16");
        assert_eq!(pc_full.head_dim, 128);
        assert_eq!(pc_full.rotary_dim, 128);
        assert_eq!(pc_full.flags, 1 | ROPE_FLAG_PACKED_QKV);
        assert_eq!(pc_full.pos_override, 17);

        // Partial-RoPE BF16 (eff_rotary_dim < head_dim) MUST route to rope_split_qkv_cache
        // with pc.rotary_dim == eff_rotary_dim so tail dimensions pass through verbatim.
        let (shader_partial, pc_partial) = select_rope_split_qkv_dispatch(
            1,
            16,
            4,
            128,
            64,
            4096,
            theta,
            None,
            ROPE_FLAG_PACKED_QK,
            BACKBONE_DTYPE_BF16,
        );
        assert_eq!(shader_partial, "rope_split_qkv_cache");
        assert_eq!(pc_partial.head_dim, 128);
        assert_eq!(pc_partial.rotary_dim, 64);
        assert_eq!(pc_partial.flags, ROPE_FLAG_PACKED_QK);
        assert_eq!(pc_partial.pos_override, 0);

        // Odd partial rotary_dim clamps down to even and routes to rope_split_qkv_cache.
        let (shader_odd, pc_odd) = select_rope_split_qkv_dispatch(
            4,
            8,
            2,
            128,
            67,
            2048,
            theta,
            Some(5),
            0,
            BACKBONE_DTYPE_BF16,
        );
        assert_eq!(shader_odd, "rope_split_qkv_cache");
        assert_eq!(pc_odd.rotary_dim, 66);

        // rotary_dim > head_dim clamps to head_dim (full RoPE).
        let (shader_clamped, pc_clamped) = select_rope_split_qkv_dispatch(
            1,
            8,
            2,
            64,
            128,
            2048,
            theta,
            None,
            0,
            BACKBONE_DTYPE_BF16,
        );
        assert_eq!(shader_clamped, "rope_split_qkv_bf16");
        assert_eq!(pc_clamped.rotary_dim, 64);

        // Non-BF16 (FP16/FP32) and non-mult-4 head_dim route to rope_split_qkv_cache.
        let (shader_fp16, pc_fp16) = select_rope_split_qkv_dispatch(
            1,
            8,
            2,
            128,
            128,
            2048,
            theta,
            None,
            0,
            BACKBONE_DTYPE_F16,
        );
        assert_eq!(shader_fp16, "rope_split_qkv_cache");
        assert_eq!(pc_fp16.rotary_dim, 128);

        let (shader_f32, pc_f32) = select_rope_split_qkv_dispatch(
            1,
            8,
            2,
            128,
            96,
            2048,
            theta,
            None,
            0,
            BACKBONE_DTYPE_F32,
        );
        assert_eq!(shader_f32, "rope_split_qkv_cache");
        assert_eq!(pc_f32.rotary_dim, 96);

        let (shader_hd66, pc_hd66) = select_rope_split_qkv_dispatch(
            1,
            8,
            2,
            66,
            66,
            2048,
            theta,
            None,
            0,
            BACKBONE_DTYPE_BF16,
        );
        assert_eq!(shader_hd66, "rope_split_qkv_cache");
        assert_eq!(pc_hd66.rotary_dim, 66);
    }

    #[test]
    fn test_select_flash_attn_dispatch_routing_and_locked_n4_preservation() {
        use crate::backends::vulkan::device_caps::{CoopMatShape, VulkanStorageProfile};
        use crate::backends::vulkan::loader::{
            VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT8_KHR,
        };

        let tier_a_profile = VulkanExecProfile {
            decode_tier: VulkanTier::TierB,
            prefill_int_tier: VulkanTier::TierA,
            prefill_fp16_tier: VulkanTier::TierA,
            prefill_bf16_tier: VulkanTier::TierA,
            storage_profile: VulkanStorageProfile::Full,
            storage_flags: 0,
            target_subgroup_size: 32,
            require_subgroup_size_control: true,
            default_local_size_x: 256,
            max_shared_mem_bytes: 32_768,
            coop_int8_shape: Some(CoopMatShape {
                m: 16,
                n: 16,
                k: 16,
                a_type: VK_COMPONENT_TYPE_SINT8_KHR,
                b_type: VK_COMPONENT_TYPE_SINT8_KHR,
                c_type: VK_COMPONENT_TYPE_SINT32_KHR,
                result_type: VK_COMPONENT_TYPE_SINT32_KHR,
            }),
            bf16_two_plane_coop_sint8_shape: None,
            coop_fp16_shape: None,
            coop_bf16_shape: None,
            use_push_descriptors: true,
            use_bda: true,
            detected_compute_units: 64,
            supports_nextgen_full_storage: true,
        };

        // Locked N = 4 fp16_backbone_tests MUST NOT route to FlashAttention-2.
        assert!(select_flash_attn_dispatch(
            &tier_a_profile,
            "full",
            1024,
            4,
            16,
            16,
            64,
            2048,
            Some(2),
            BACKBONE_DTYPE_F16,
        )
        .is_none());
        assert!(select_flash_attn_dispatch(
            &tier_a_profile,
            "full",
            1024,
            15,
            32,
            8,
            128,
            2048,
            Some(0),
            BACKBONE_DTYPE_BF16,
        )
        .is_none());

        // Qwen3-8B BF16 (32/8 x 128, GQA=4 -> g_pack_shift=2, bm_tok=4, grid_y=8) @ N=512.
        let (sh_qwen, lx, gx, gy, pc) = select_flash_attn_dispatch(
            &tier_a_profile,
            "full",
            1024,
            512,
            32,
            8,
            128,
            4096,
            Some(0),
            BACKBONE_DTYPE_BF16,
        )
        .expect("Qwen3-8B N=512 must select BF16 CoopMat FA-2");
        assert_eq!(sh_qwen, "attn_flash_gqa_bf16_coop");
        assert_eq!(lx, 256);
        assert_eq!(gx, 128);
        assert_eq!(gy, 8);
        assert_eq!(pc.g_pack_shift, 2);
        assert_eq!(pc.reserved[0], 0);
        assert_eq!(pc.kv_stride, 4096);
        assert_eq!(pc.flags, 1 | 4);

        // TinyLlama-1.1B FP32 (32/4 x 64, GQA=8 -> g_pack_shift=3, bm_tok=2, grid_y=4) @ N=16.
        let (sh_fp32, lx32, gx32, gy32, pc32) = select_flash_attn_dispatch(
            &tier_a_profile,
            "full",
            1024,
            16,
            32,
            4,
            64,
            2048,
            None,
            BACKBONE_DTYPE_F32,
        )
        .expect("TinyLlama FP32 N=16 must select FP32 CoopMat FA-2");
        assert_eq!(sh_fp32, "attn_flash_gqa_fp32_coop");
        assert_eq!(lx32, 256);
        assert_eq!(gx32, 8);
        assert_eq!(gy32, 4);
        assert_eq!(pc32.flags, 1);

        // Tier B / Tier C fallback routing (Pythia FP16 16/16 x 64 & GQA=16 Core13).
        let mut tier_b = tier_a_profile.clone();
        tier_b.prefill_int_tier = VulkanTier::TierB;
        let (sh_b, lx_b, _, _, _) = select_flash_attn_dispatch(
            &tier_b,
            "full",
            256,
            64,
            16,
            16,
            64,
            2048,
            Some(0),
            BACKBONE_DTYPE_F16,
        )
        .expect("Tier B FP16 must select sdot FA-2");
        assert_eq!(sh_b, "attn_flash_gqa_fp16_sdot");
        assert_eq!(lx_b, 256);

        let mut tier_c = tier_b;
        tier_c.decode_tier = VulkanTier::TierC;
        tier_c.default_local_size_x = 128;
        let (sh_c, lx_c, _, _, pc_c) = select_flash_attn_dispatch(
            &tier_c,
            "core13",
            128,
            64,
            16,
            1,
            64,
            2048,
            Some(0),
            BACKBONE_DTYPE_BF16,
        )
        .expect("Tier C GQA=16 must select core13 FA-2 with kv_head_shift=1");
        assert_eq!(sh_c, "attn_flash_gqa_bf16_core13");
        assert_eq!(lx_c, 128);
        assert_eq!(pc_c.g_pack_shift, 3);
        assert_eq!(pc_c.reserved[0], 1);
    }
}

