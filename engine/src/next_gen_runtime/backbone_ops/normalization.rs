// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact `StickyAccI64` `RMSNorm`, fused `Add2 + RMSNorm`, and `LayerNorm` backbone dispatchers
//! (`engine/src/next_gen_runtime/backbone_ops/normalization.rs`).
//!
//! Used by: `crate::next_gen_runtime::backbone_ops` (re-exported flat).
//! Calls: `crate::next_gen_runtime::vulkan_context`, `super::{BACKBONE_DTYPE_BF16, BACKBONE_DTYPE_F16}`.

use super::{BACKBONE_DTYPE_BF16, BACKBONE_DTYPE_F16};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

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
struct BackboneAdd3LayerNormFp16Push {
    n: u32,
    d: u32,
    flags: u32,
    eps_bits: u32,
    row_stride: u32,
    reserved: u32,
}

/// Select the single-purpose pure-`FP16` `LayerNorm` entrypoint (`< 24 KB` L0 I-cache)
/// whenever dtype is `BACKBONE_DTYPE_F16` and both `hidden_dim` and effective row stride
/// are positive and even; falls back to the generic multi-dtype shader otherwise
/// (`Core Rules 2 & 16`).
#[inline]
fn select_layernorm_shader_name(
    backbone_dtype: u32,
    hidden_dim: u32,
    row_stride: u32,
) -> &'static str {
    let eff_stride = if row_stride != 0 {
        row_stride
    } else {
        hidden_dim
    };
    if backbone_dtype == BACKBONE_DTYPE_F16
        && hidden_dim > 0
        && (hidden_dim & 1) == 0
        && (eff_stride & 1) == 0
    {
        "backbone_layernorm_fp16"
    } else {
        "backbone_layernorm"
    }
}


/// Select the single-purpose `BF16` `RMSNorm` / `Add2+RMSNorm` entrypoint (`< 16 KB` L0 I-cache)
/// whenever dtype, alignment, `D <= 4096`, and `cast_mid=true, add_one=false` flags match;
/// falls back to the generic multi-dtype shader otherwise (`Core Rules 2 & 16`).
#[inline]
fn select_rmsnorm_shader_name(
    is_fused_add2: bool,
    bb_dtype: u32,
    hidden_dim: u32,
    row_stride: u32,
    rms_flags: u32,
) -> &'static str {
    let eff_stride = if row_stride != 0 { row_stride } else { hidden_dim };
    let use_bf16_fast = bb_dtype == BACKBONE_DTYPE_BF16
        && hidden_dim > 0
        && hidden_dim <= 4096
        && (hidden_dim & 1) == 0
        && (eff_stride & 1) == 0
        && rms_flags == 2;
    match (is_fused_add2, use_bf16_fast) {
        (true, true) => "backbone_add2_rmsnorm_bf16",
        (true, false) => "backbone_add2_rmsnorm",
        (false, true) => "backbone_rmsnorm_bf16",
        (false, false) => "backbone_rmsnorm",
    }
}

/// Select the workgroup size for `backbone_rmsnorm` / `backbone_add2_rmsnorm` that maximizes
/// single-CU SIMD parallelism (`d >= 4096 -> 1024`, `d >= 2048 -> 512`, `d <= 256 -> subgroup_size`,
/// else profile 256) while staying portable across `Core13` / smaller-subgroup GPUs (`Core Rules 2 & 16`).
#[inline]
fn select_rmsnorm_workgroup_size(ctx: &NextGenVulkanContext, hidden_dim: u32) -> Option<u32> {
    let max_workgroup_size = ctx
        .caps
        .max_compute_work_group_invocations
        .min(ctx.caps.max_compute_work_group_size[0]);
    let subgroup_size = ctx.base_spec.subgroup_size;
    if hidden_dim <= 256 {
        Some(subgroup_size)
    } else if hidden_dim >= 4096 && max_workgroup_size >= 1024 && subgroup_size >= 32 {
        Some(1024)
    } else if hidden_dim >= 2048 && max_workgroup_size >= 512 && subgroup_size >= 16 {
        Some(512)
    } else {
        None
    }
}

/// Record exact `StickyAccI64` `RMSNorm([n, d])` with explicit `bb_dtype` (`BACKBONE_DTYPE_{BF16,F16,F32}`).
/// `rms_flags`: `bit0 = add_one_weight (Gemma)`, `bit1 = cast_norm_before_weight (Llama/OLMoE)`.
#[allow(clippy::too_many_arguments)]
pub fn record_rmsnorm_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x_buf: BufferBinding,
    w_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    eps_bits: u32,
    rms_flags: u32,
    bb_dtype: u32,
) -> Result<(), String> {
    let wg_ov = select_rmsnorm_workgroup_size(ctx, d);
    let shader_name = select_rmsnorm_shader_name(false, bb_dtype, d, d, rms_flags);
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        3,
        core::mem::size_of::<BackboneRmsNormPush>() as u32,
        wg_ov,
    )?;
    let pc = BackboneRmsNormPush {
        n,
        d,
        dtypes_packed: bb_dtype | (bb_dtype << 8) | (bb_dtype << 16),
        flags: rms_flags,
        eps_bits,
        row_stride: d,
    };
    rec.dispatch_raw_pc(&pipe, &[x_buf, w_buf, out_buf], bytemuck::bytes_of(&pc), n, 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record `backbone_rmsnorm` (`BF16`).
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
    record_rmsnorm_typed(
        ctx,
        rec,
        x_buf,
        w_buf,
        out_buf,
        n,
        d,
        eps_bits,
        rms_flags,
        BACKBONE_DTYPE_BF16,
    )
}

/// Record two independent `RMSNorm` dispatches (e.g. `q_norm` + `k_norm` on disjoint `q_buf`/`k_buf`
/// or strided `[N, Q+K+V]` slices) concurrently with `1` shared trailing barrier instead of `2`.
/// Record two independent `RMSNorm` dispatches with explicit `bb_dtype` and default packed strides.
#[allow(clippy::too_many_arguments)]
pub fn record_rmsnorm_pair_typed(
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
    bb_dtype: u32,
) -> Result<(), String> {
    record_rmsnorm_pair_strided_typed(
        ctx, rec, x0, w0, out0, n0, d0, d0, x1, w1, out1, n1, d1, d1, eps_bits, rms_flags, bb_dtype,
    )
}

/// Record two independent `RMSNorm` dispatches (`BF16`).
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
    record_rmsnorm_pair_strided_typed(
        ctx,
        rec,
        x0,
        w0,
        out0,
        n0,
        d0,
        d0,
        x1,
        w1,
        out1,
        n1,
        d1,
        d1,
        eps_bits,
        rms_flags,
        BACKBONE_DTYPE_BF16,
    )
}

/// Record two independent `RMSNorm` dispatches with explicit per-row strides and `bb_dtype`
/// concurrently with `1` shared trailing barrier instead of `2`.
#[allow(clippy::too_many_arguments)]
pub fn record_rmsnorm_pair_strided_typed(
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
    bb_dtype: u32,
) -> Result<(), String> {
    let wg_ov = if d0 <= 256 && d1 <= 256 {
        Some(ctx.base_spec.subgroup_size)
    } else {
        None
    };
    let shader_name = if select_rmsnorm_shader_name(false, bb_dtype, d0, stride0, rms_flags)
        == "backbone_rmsnorm_bf16"
        && select_rmsnorm_shader_name(false, bb_dtype, d1, stride1, rms_flags)
            == "backbone_rmsnorm_bf16"
    {
        "backbone_rmsnorm_bf16"
    } else {
        "backbone_rmsnorm"
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        3,
        core::mem::size_of::<BackboneRmsNormPush>() as u32,
        wg_ov,
    )?;
    let dtypes = bb_dtype | (bb_dtype << 8) | (bb_dtype << 16);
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

/// Record two independent `RMSNorm` dispatches (`BF16`) with explicit per-row strides.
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
    record_rmsnorm_pair_strided_typed(
        ctx,
        rec,
        x0,
        w0,
        out0,
        n0,
        d0,
        stride0,
        x1,
        w1,
        out1,
        n1,
        d1,
        stride1,
        eps_bits,
        rms_flags,
        BACKBONE_DTYPE_BF16,
    )
}

/// Record fused in-place `residual += delta` + `RMSNorm` -> `out_buf` with explicit `bb_dtype`.
#[allow(clippy::too_many_arguments)]
pub fn record_add2_rmsnorm_typed(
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
    bb_dtype: u32,
) -> Result<(), String> {
    let wg_ov = select_rmsnorm_workgroup_size(ctx, d);
    let shader_name = select_rmsnorm_shader_name(true, bb_dtype, d, d, rms_flags);
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        4,
        core::mem::size_of::<BackboneRmsNormPush>() as u32,
        wg_ov,
    )?;
    let pc = BackboneRmsNormPush {
        n,
        d,
        dtypes_packed: bb_dtype | (bb_dtype << 8) | (bb_dtype << 16) | (bb_dtype << 24),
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
    record_add2_rmsnorm_typed(
        ctx,
        rec,
        residual_inout,
        delta_buf,
        w_buf,
        out_buf,
        n,
        d,
        eps_bits,
        rms_flags,
        BACKBONE_DTYPE_BF16,
    )
}


/// Record exact `StickyAccI64` `LayerNorm([n, d])` with optional bias (`BF16` or `FP16`).
#[allow(clippy::too_many_arguments)]
pub fn record_layernorm(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x_buf: BufferBinding,
    w_buf: BufferBinding,
    bias_buf: Option<BufferBinding>,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    eps_bits: u32,
    backbone_dtype: u32,
) -> Result<(), String> {
    let shader_name = select_layernorm_shader_name(backbone_dtype, d, d);
    let wg_override = select_rmsnorm_workgroup_size(ctx, d);
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        4,
        core::mem::size_of::<BackboneRmsNormPush>() as u32,
        wg_override,
    )?;
    let has_bias = bias_buf.is_some();
    let dtypes_packed = backbone_dtype
        | (backbone_dtype << 8)
        | (backbone_dtype << 16)
        | ((if has_bias { backbone_dtype } else { 0 }) << 24);
    let pc = BackboneRmsNormPush {
        n,
        d,
        dtypes_packed,
        flags: u32::from(has_bias),
        eps_bits,
        row_stride: d,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[x_buf, w_buf, bias_buf.unwrap_or_else(|| ctx.dummy_binding()), out_buf],
        bytemuck::bytes_of(&pc),
        n,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record two independent `StickyAccI64` `LayerNorm([n, d])` passes sharing the same input
/// `x_buf` back-to-back with a single trailing compute barrier (e.g. `GPTNeoX` parallel-residual
/// `input_layernorm` + `post_attention_layernorm`).
#[allow(clippy::too_many_arguments)]
pub fn record_layernorm_pair(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x_buf: BufferBinding,
    w0_buf: BufferBinding,
    bias0_buf: Option<BufferBinding>,
    out0_buf: BufferBinding,
    w1_buf: BufferBinding,
    bias1_buf: Option<BufferBinding>,
    out1_buf: BufferBinding,
    n: u32,
    d: u32,
    eps_bits: u32,
    backbone_dtype: u32,
) -> Result<(), String> {
    let shader_name = select_layernorm_shader_name(backbone_dtype, d, d);
    let wg_override = select_rmsnorm_workgroup_size(ctx, d);
    let pipe = ctx.load_backbone_pipeline_wg(
        shader_name,
        4,
        core::mem::size_of::<BackboneRmsNormPush>() as u32,
        wg_override,
    )?;
    let has_bias0 = bias0_buf.is_some();
    let pc0 = BackboneRmsNormPush {
        n,
        d,
        dtypes_packed: backbone_dtype
            | (backbone_dtype << 8)
            | (backbone_dtype << 16)
            | ((if has_bias0 { backbone_dtype } else { 0 }) << 24),
        flags: u32::from(has_bias0),
        eps_bits,
        row_stride: d,
    };
    let has_bias1 = bias1_buf.is_some();
    let pc1 = BackboneRmsNormPush {
        n,
        d,
        dtypes_packed: backbone_dtype
            | (backbone_dtype << 8)
            | (backbone_dtype << 16)
            | ((if has_bias1 { backbone_dtype } else { 0 }) << 24),
        flags: u32::from(has_bias1),
        eps_bits,
        row_stride: d,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[x_buf, w0_buf, bias0_buf.unwrap_or_else(|| ctx.dummy_binding()), out0_buf],
        bytemuck::bytes_of(&pc0),
        n,
        1,
        1,
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[x_buf, w1_buf, bias1_buf.unwrap_or_else(|| ctx.dummy_binding()), out1_buf],
        bytemuck::bytes_of(&pc1),
        n,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Shared internal dispatcher for `backbone_add3_layernorm_fp16` (fused in-place exact
/// `FP16` parallel residual `add3` + 1 or 2 `LayerNorm` outputs, `9` SSBO bindings, `24 B` push).
#[allow(clippy::too_many_arguments)]
fn record_add3_layernorm_fp16_impl(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    hidden_inout: BufferBinding,
    attn_out: BufferBinding,
    mlp_out: BufferBinding,
    weight1_buf: BufferBinding,
    bias1_buf: Option<BufferBinding>,
    out1_buf: BufferBinding,
    weight2_buf: BufferBinding,
    bias2_buf: Option<BufferBinding>,
    out2_buf: BufferBinding,
    n: u32,
    d: u32,
    eps_bits: u32,
    single_layernorm_only: bool,
) -> Result<(), String> {
    let wg_override = select_rmsnorm_workgroup_size(ctx, d);
    let pipe = ctx.load_backbone_pipeline_wg(
        "backbone_add3_layernorm_fp16",
        9,
        core::mem::size_of::<BackboneAdd3LayerNormFp16Push>() as u32,
        wg_override,
    )?;
    let flags = u32::from(bias1_buf.is_some())
        | (u32::from(bias2_buf.is_some()) << 1)
        | (u32::from(single_layernorm_only) << 2);
    let push_consts = BackboneAdd3LayerNormFp16Push {
        n,
        d,
        flags,
        eps_bits,
        row_stride: d,
        reserved: 0,
    };
    let dummy = ctx.dummy_binding();
    rec.dispatch_raw_pc(
        &pipe,
        &[
            hidden_inout,
            attn_out,
            mlp_out,
            weight1_buf,
            bias1_buf.unwrap_or(dummy),
            out1_buf,
            weight2_buf,
            bias2_buf.unwrap_or(dummy),
            out2_buf,
        ],
        bytemuck::bytes_of(&push_consts),
        n,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record fused in-place pure-`FP16` parallel residual `add3` (`hidden_inout += attn_out + mlp_out`)
/// followed by dual `LayerNorm` (`out1_buf = LN1(hidden_inout)`, `out2_buf = LN2(hidden_inout)`)
/// in a single shader pass (`backbone_add3_layernorm_fp16`, `0` double-rounding).
#[allow(clippy::too_many_arguments)]
pub fn record_add3_layernorm_pair_fp16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    hidden_inout: BufferBinding,
    attn_out: BufferBinding,
    mlp_out: BufferBinding,
    weight1_buf: BufferBinding,
    bias1_buf: Option<BufferBinding>,
    out1_buf: BufferBinding,
    weight2_buf: BufferBinding,
    bias2_buf: Option<BufferBinding>,
    out2_buf: BufferBinding,
    n: u32,
    d: u32,
    eps_bits: u32,
) -> Result<(), String> {
    record_add3_layernorm_fp16_impl(
        ctx,
        rec,
        hidden_inout,
        attn_out,
        mlp_out,
        weight1_buf,
        bias1_buf,
        out1_buf,
        weight2_buf,
        bias2_buf,
        out2_buf,
        n,
        d,
        eps_bits,
        false,
    )
}

/// Record fused in-place pure-`FP16` parallel residual `add3` (`hidden_inout += attn_out + mlp_out`)
/// followed by a single `LayerNorm` (`out1_buf = LN1(hidden_inout)`, e.g. final `ln_f`)
/// using `flags |= 4u` (`single_ln_only`) on `backbone_add3_layernorm_fp16`.
#[allow(clippy::too_many_arguments)]
pub fn record_add3_layernorm_single_fp16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    hidden_inout: BufferBinding,
    attn_out: BufferBinding,
    mlp_out: BufferBinding,
    weight1_buf: BufferBinding,
    bias1_buf: Option<BufferBinding>,
    out1_buf: BufferBinding,
    n: u32,
    d: u32,
    eps_bits: u32,
) -> Result<(), String> {
    let dummy = ctx.dummy_binding();
    record_add3_layernorm_fp16_impl(
        ctx,
        rec,
        hidden_inout,
        attn_out,
        mlp_out,
        weight1_buf,
        bias1_buf,
        out1_buf,
        dummy,
        None,
        dummy,
        n,
        d,
        eps_bits,
        true,
    )
}

